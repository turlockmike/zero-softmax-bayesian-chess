"""
H42: Fast Controlled Single-Equation Discovery Lab (Exact Same Data, 200g Paired H2H Each)
==========================================================================================
Generates ONE clean pure-RL dataset from scratch (~60s total: 25s linear bootstrap -> 40s
fresh d=5+q5 self-play = ~400k positions), then tests 8 distinct mathematical learning
equations head-to-head on the EXACT SAME V13 HalfKP-256 architecture, same constant prior,
and same epoch budget, measuring 200-game paired H2H Elo vs B0_Std_TD80_MSE (~5 min total!).

Equations tested:
  B0_Std_TD80_MSE         : Standard TD-Leaf(0.80) + scalar MSE + residual HalfKP + Cholesky
  Q1_ZeroBias_Contrast    : + Zero-bias pairwise refuted-move contrast [(f_ref-f_pv)-(u_ref-v_pv)]_+^2
  Q2a_Blend50_PV_Out      : Direct 50% search PV + 50% discounted outcome target
  Q2b_Blend75_PV_Out      : Direct 75% search PV + 25% discounted outcome target
  Q3a_Fisher_Critical     : Inverse-variance critical-position Fisher weighting 1/(1 + 12*v_pv^2)^2
  Q3b_Rational_ValueSpace : Zero-softmax rational value-space loss (psi(f) - psi(y))^2, psi(u)=u/(1+3|u|)
  Q4_HierBayes_Shrinkage  : Hierarchical Empirical-Bayes prior on W_1 (shrink buckets toward shared (p,sq) mean!)
  Q5_Joint_EndToEnd       : Joint simultaneous (linear + HalfKP) training + exact 1,070 Cholesky
"""

import ctypes
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v11_nnue import DEVICE, F_DIM, HKP_H1, HKP_IN, HalfKPResidualNNUE, extract_v11_lin_and_hkp
from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h41_equation_ablation import (
    FP,
    I16P,
    OBS_VAR,
    U8P,
    U16P,
    U64P,
    RichReplayBuffer,
    constant_prior_1070,
    h2h_v13,
    load_cpp_v13_lab,
    solve_cholesky_1070,
    sync_v13,
)


def rational_psi(u: torch.Tensor, c: float = 3.0) -> torch.Tensor:
    return u / (1.0 + c * torch.abs(u))


@torch.no_grad()
def solve_cholesky_weighted_1070(
    lib, net: HalfKPResidualNNUE, bb, mt, y, sample_w: np.ndarray | None = None, hkp_prior: float = 500.0
):
    net.eval()
    inv_v = 1.0 / OBS_VAR
    prior64 = constant_prior_1070(hkp_prior=hkp_prior)
    eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
    n = len(y)
    for j in range(0, n, 16384):
        lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
        z = net.encode_z(im, io)
        phi = torch.cat([lin, z, tot7], dim=1).to(torch.float64)
        yb = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        if sample_w is not None:
            wb = torch.from_numpy(sample_w[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
            gram += (phi * wb.unsqueeze(1)).T @ phi
            rhs += phi.T @ (wb * yb)
        else:
            gram += phi.T @ phi
            rhs += phi.T @ yb

    lam64 = torch.diag(prior64) + inv_v * gram
    L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
    sig64 = torch.cholesky_inverse(L)
    w64 = torch.cholesky_solve((inv_v * rhs).unsqueeze(-1), L).squeeze(-1)
    w64[1063:1070] = 0.0
    return w64.to(torch.float32), sig64.to(torch.float32)


def hier_bayes_bucket_penalty(emb_weight: torch.Tensor) -> torch.Tensor:
    """
    Exact Hierarchical Empirical-Bayes Prior Covariance on HalfKP W_1 (16 buckets x 640 piece-sq x 256):
      Shrinks each king-bucket embedding toward the shared piece-square mean W_bar[p,sq]
      rather than toward zero! Zero extra inference parameters.
    """
    w = emb_weight[:HKP_IN].view(16, 640, HKP_H1)
    w_bar = w.mean(dim=0, keepdim=True)
    diff = w - w_bar
    return 0.08 * (diff * diff).mean() + 0.005 * (w_bar * w_bar).mean()


def train_arm_on_dataset(lib, name: str, mode: str, data: dict, seed: int = 4201):
    t0 = time.perf_counter()
    bb_tr, mt_tr = data["bb_tr"], data["mt_tr"]
    bb_va, mt_va = data["bb_va"], data["mt_va"]
    tr_my, tr_op = data["tr_my"], data["tr_op"]
    va_my, va_op = data["va_my"], data["va_op"]

    # Choose target y according to equation
    if mode == "blend50":
        y_tr = np.clip(0.50 * data["vpv_tr"] + 0.50 * data["zdisc_tr"], -1.0, 1.0).astype(np.float32)
        y_va = np.clip(0.50 * data["vpv_va"] + 0.50 * data["zdisc_va"], -1.0, 1.0).astype(np.float32)
    elif mode == "blend75":
        y_tr = np.clip(0.75 * data["vpv_tr"] + 0.25 * data["zdisc_tr"], -1.0, 1.0).astype(np.float32)
        y_va = np.clip(0.75 * data["vpv_va"] + 0.25 * data["zdisc_va"], -1.0, 1.0).astype(np.float32)
    else:
        y_tr = data["ytd_tr"]
        y_va = data["ytd_va"]

    # Sample weights for Fisher critical-position weighting (Q3a)
    if mode == "fisher_crit":
        w_tr_np = (1.0 / ((1.0 + 12.0 * (data["vpv_tr"] ** 2)) ** 2)).astype(np.float32)
        w_tr_np = w_tr_np / w_tr_np.mean()
    else:
        w_tr_np = None

    # Linear anchor fit on this arm's target
    w_lin, _ = solve_cholesky_1070(lib, None, False, bb_tr, mt_tr, y_tr)
    with torch.no_grad():
        tr_mu_lin = (data["tr_lin"] @ w_lin[:807].cpu()).clone()
        va_mu_lin = (data["va_lin"] @ w_lin[:807].cpu()).clone()
        r_mu_lin = (data["ref_lin"] @ w_lin[:807].cpu()).clone() if mode == "pair_contrast" else None

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HalfKPResidualNNUE().to(DEVICE)

    if mode == "joint_e2e":
        lin_w_param = nn.Parameter(w_lin[:807].detach().clone().to(DEVICE))
        opt = torch.optim.AdamW([
            {"params": [net.emb.weight], "lr": 1.6e-3, "weight_decay": 3e-2},
            {"params": [net.b1, net.res_head.weight], "lr": 1.6e-3, "weight_decay": 2e-3},
            {"params": [lin_w_param], "lr": 8e-4, "weight_decay": 1e-4},
        ])
    elif mode == "hier_bayes":
        # Zero standard L2 on emb.weight (replaced by exact Hierarchical Empirical-Bayes penalty!)
        opt = torch.optim.AdamW([
            {"params": [net.emb.weight], "lr": 1.8e-3, "weight_decay": 0.0},
            {"params": [net.b1, net.res_head.weight], "lr": 1.8e-3, "weight_decay": 2e-3},
        ])
        lin_w_param = None
    else:
        opt = torch.optim.AdamW([
            {"params": [net.emb.weight], "lr": 1.5e-3, "weight_decay": 4e-2},
            {"params": [net.b1, net.res_head.weight], "lr": 1.5e-3, "weight_decay": 2e-3},
        ])
        lin_w_param = None

    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)
    tr_y_t = torch.from_numpy(y_tr)
    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    va_mu_t = va_mu_lin.to(DEVICE)
    w_tr_t = torch.from_numpy(w_tr_np) if w_tr_np is not None else None
    n_tr, n_va = len(y_tr), len(y_va)

    best_val = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, 4096):
            idx = perm[j:j + 4096]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            yb = tr_y_t[idx].to(device=DEVICE)
            pr, _ = net(im, io)
            if mode == "joint_e2e":
                linb = data["tr_lin"][idx].to(device=DEVICE)
                pred = linb @ lin_w_param + pr
            else:
                pred = tr_mu_lin[idx].to(device=DEVICE) + pr

            if mode == "rational":
                loss = ((rational_psi(pred, 3.0) - rational_psi(yb, 3.0)) ** 2).mean()
            elif mode == "fisher_crit":
                wb = w_tr_t[idx].to(device=DEVICE)
                loss = (wb * (pred - yb) ** 2).mean()
            else:
                loss = ((pred - yb) ** 2).mean()

            if mode == "pair_contrast":
                hm = data["href_tr"][idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = data["ref_my"][idx].to(device=DEVICE, dtype=torch.long)
                    rio = data["ref_op"][idx].to(device=DEVICE, dtype=torch.long)
                    rpr, _ = net(rim, rio)
                    pred_ref = r_mu_lin[idx].to(device=DEVICE) + rpr
                    vpvb = data["vpv_tr_t"][idx].to(device=DEVICE)
                    rbnd = data["rbnd_tr_t"][idx].to(device=DEVICE)
                    # ZERO-BIAS pairwise margin contrast: (pred_ref - pred) must not exceed (rbnd - vpvb)!
                    gap_viol = torch.relu((pred_ref - pred) - (rbnd - vpvb))
                    loss_pair = (hm * (gap_viol ** 2)).sum() / hm.sum().clamp(min=1.0)
                    loss = loss + 0.75 * loss_pair

            if mode == "hier_bayes":
                loss = loss + hier_bayes_bucket_penalty(net.emb.weight)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
        sched.step()

        net.eval()
        se = 0.0
        with torch.no_grad():
            for j in range(0, n_va, 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                pr, _ = net(im, io)
                if mode == "joint_e2e":
                    linb = data["va_lin"][j:j + 16384].to(device=DEVICE)
                    pv = linb @ lin_w_param + pr
                else:
                    pv = va_mu_t[j:j + 16384] + pr
                se += float(((pv - va_y_t[j:j + 16384]) ** 2).sum().item())
        vm = se / max(1, n_va)
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # Exact 1,070x1,070 Constant-Prior Cholesky readout (weighted only for fisher_crit!)
    w_fin, sig_fin = solve_cholesky_weighted_1070(lib, net, bb_tr, mt_tr, y_tr, sample_w=w_tr_np, hkp_prior=500.0)
    el = time.perf_counter() - t0
    mg_w = [round(float((w_fin[768 + i] - 0.5 * w_fin[774 + i]).item()), 4) for i in range(5)]
    print(
        f"  [{name:24s}] train={el:4.1f}s | val_mse={best_val:.5f} | ||w_hkp||={w_fin[807:1063].norm():.2f} | MG={mg_w}",
        flush=True,
    )
    return {"name": name, "net": net, "w": w_fin, "sig": sig_fin, "train_s": round(el, 2), "val_mse": round(best_val, 6), "mg": mg_w}


def main():
    t_all = time.perf_counter()
    lib = load_cpp_v13_lab(EXP_DIR)
    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    print("=" * 94, flush=True)
    print("H42: Fast Controlled 8-Equation Discovery Lab (100% Pure Self-Play Fresh d=5 Dataset)", flush=True)
    print("=" * 94, flush=True)

    # Step 1: 30s clean linear bootstrap from exact zero weights, then 45s fresh d=5+q5 self-play dataset!
    rng = np.random.default_rng(4200)
    buf_boot = RichReplayBuffer(cap=600_000)
    w = torch.zeros(F_DIM, device=DEVICE, dtype=torch.float32)
    sig = torch.eye(F_DIM, device=DEVICE, dtype=torch.float32) * 0.01
    max_p = 256 * 150
    bb = np.zeros((max_p, 12), dtype=np.uint64); mt = np.zeros(max_p, dtype=np.uint16)
    ytd = np.zeros(max_p, dtype=np.float32); vpv = np.zeros(max_p, dtype=np.float32)
    vst = np.zeros(max_p, dtype=np.float32); zm = np.zeros(max_p, dtype=np.float32)
    rp = np.zeros(max_p, dtype=np.int16); dec = np.zeros(max_p, dtype=np.uint8)
    rbb = np.zeros((max_p, 12), dtype=np.uint64); rmt = np.zeros(max_p, dtype=np.uint16)
    rbnd = np.zeros(max_p, dtype=np.float32); rst = np.zeros(max_p, dtype=np.float32); href = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    tb = time.perf_counter()
    for rd, (ng, sd, qd, nlim, eg, mp, tdl, esc) in enumerate([
        (256, 2, 3, 2500, 0.45, 95, 0.98, 0.25),
        (256, 2, 3, 2500, 0.40, 100, 0.95, 0.22),
        (224, 3, 4, 8000, 0.22, 115, 0.85, 0.16),
        (224, 3, 4, 8000, 0.18, 120, 0.85, 0.14),
        (192, 4, 5, 16000, 0.12, 125, 0.80, 0.12),
        (192, 4, 5, 16000, 0.10, 130, 0.80, 0.10),
        (192, 4, 5, 16000, 0.10, 130, 0.80, 0.10),
        (192, 4, 5, 16000, 0.10, 130, 0.80, 0.10),
    ], 1):
        sync_v13(lib, None, False, w, sig)
        nw = lib.run_selfplay_batch_rich(
            ng, sd, qd, ctypes.c_uint64(nlim), mp, ctypes.c_float(eg), ctypes.c_float(0.16), 5,
            ctypes.c_float(esc), ctypes.c_float(0.985), ctypes.c_float(tdl), 42000 + rd * 97, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        buf_boot.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                     rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])
        idx = buf_boot.sample_indices(min(180_000, buf_boot.n), dec_frac=0.72, rng=rng)
        w, sig = solve_cholesky_1070(lib, None, False, buf_boot.bb[idx], buf_boot.mt[idx], buf_boot.y_td[idx])
    print(f"Linear bootstrap done in {time.perf_counter()-tb:.1f}s | MG={[round(float((w[768+i]-0.5*w[774+i]).item()),4) for i in range(5)]}", flush=True)

    # Step 2: Generate 100% FRESH d=5+q5 self-play dataset (~4,096 games = ~400k positions, ZERO stale Stage-1 games!)
    td = time.perf_counter()
    buf_fresh = RichReplayBuffer(cap=600_000)
    sync_v13(lib, None, False, w, sig)
    tot_g = tot_m = 0
    for bi in range(24):
        nw = lib.run_selfplay_batch_rich(
            160, 5, 5, ctypes.c_uint64(28000), 135, ctypes.c_float(0.08), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.08), ctypes.c_float(0.985), ctypes.c_float(0.80), 42500 + bi * 997, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_g += 160; tot_m += cm.value
        buf_fresh.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                      rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])
    print(f"Fresh d=5 dataset: {tot_g}g ({tot_m/tot_g*100:.1f}% mates), {buf_fresh.n:,} pos in {time.perf_counter()-td:.1f}s", flush=True)

    # Game-boundary 90/10 split (last 10% = unseen games)
    n_all = buf_fresh.n
    n_va = n_all // 10
    n_tr = n_all - n_va

    def extract_all(bb_a, mt_a):
        n = len(mt_a)
        lin_all = np.zeros((n, 807), dtype=np.float32)
        my_all = np.zeros((n, 32), dtype=np.int32)
        op_all = np.zeros((n, 32), dtype=np.int32)
        with torch.no_grad():
            for j in range(0, n, 16384):
                lin, _, im, io = extract_v11_lin_and_hkp(lib, bb_a[j:j + 16384], mt_a[j:j + 16384])
                lin_all[j:j + 16384] = lin.cpu().numpy()
                my_all[j:j + 16384] = im.cpu().numpy()
                op_all[j:j + 16384] = io.cpu().numpy()
        return torch.from_numpy(lin_all), torch.from_numpy(my_all), torch.from_numpy(op_all)

    tr_lin, tr_my, tr_op = extract_all(buf_fresh.bb[:n_tr], buf_fresh.mt[:n_tr])
    va_lin, va_my, va_op = extract_all(buf_fresh.bb[n_tr:n_all], buf_fresh.mt[n_tr:n_all])
    ref_lin, ref_my, ref_op = extract_all(buf_fresh.ref_bb[:n_tr], buf_fresh.ref_mt[:n_tr])

    zdisc_tr = (buf_fresh.z_mv[:n_tr] * (0.985 ** (0.5 * buf_fresh.rem[:n_tr].astype(np.float32)))).astype(np.float32)
    zdisc_va = (buf_fresh.z_mv[n_tr:n_all] * (0.985 ** (0.5 * buf_fresh.rem[n_tr:n_all].astype(np.float32)))).astype(np.float32)

    data = {
        "bb_tr": buf_fresh.bb[:n_tr], "mt_tr": buf_fresh.mt[:n_tr],
        "bb_va": buf_fresh.bb[n_tr:n_all], "mt_va": buf_fresh.mt[n_tr:n_all],
        "ytd_tr": buf_fresh.y_td[:n_tr], "ytd_va": buf_fresh.y_td[n_tr:n_all],
        "vpv_tr": buf_fresh.v_pv[:n_tr], "vpv_va": buf_fresh.v_pv[n_tr:n_all],
        "vpv_tr_t": torch.from_numpy(buf_fresh.v_pv[:n_tr]),
        "zdisc_tr": zdisc_tr, "zdisc_va": zdisc_va,
        "tr_lin": tr_lin, "tr_my": tr_my, "tr_op": tr_op,
        "va_lin": va_lin, "va_my": va_my, "va_op": va_op,
        "ref_lin": ref_lin, "ref_my": ref_my, "ref_op": ref_op,
        "href_tr": torch.from_numpy(buf_fresh.has_ref[:n_tr].astype(np.float32)),
        "rbnd_tr_t": torch.from_numpy(buf_fresh.ref_bnd[:n_tr]),
    }

    arms = [
        ("B0_Std_TD80_MSE",         "std"),
        ("Q1_ZeroBias_Contrast",    "pair_contrast"),
        ("Q2a_Blend50_PV_Out",      "blend50"),
        ("Q2b_Blend75_PV_Out",      "blend75"),
        ("Q3a_Fisher_Critical",     "fisher_crit"),
        ("Q3b_Rational_ValueSpace", "rational"),
        ("Q4_HierBayes_Shrinkage",  "hier_bayes"),
        ("Q5_Joint_EndToEnd",       "joint_e2e"),
    ]

    ckpts = {}
    print("\n--- Training 8 Equations on Identical Fresh d=5 Dataset ---", flush=True)
    for name, mode in arms:
        ckpts[name] = train_arm_on_dataset(lib, name, mode, data, seed=4201)

    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")
    print("\n--- 200-Game Paired H2H vs B0_Std_TD80_MSE (d=7+q5, 50k nodes, 100 openings x 2 colors) ---", flush=True)
    h2h = {}
    for name, _ in arms[1:]:
        r = h2h_v13(lib, ckpts[name], ckpts["B0_Std_TD80_MSE"], fens_bytes, len(fens))
        h2h[name] = r
        print(
            f"  {name:24s} vs B0 (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
            f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo "
            f"| z={r['z_score']:+5.2f} | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )

    out = {
        "experiment": "H42_fast_8_equation_discovery_lab",
        "dataset": {"games": tot_g, "mates": tot_m, "n_tr": n_tr, "n_va": n_va},
        "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("net", "w", "sig")} for k, v in ckpts.items()},
        "h2h_vs_B0": h2h,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    out_p = REPO_ROOT / "results" / "exp_h42_fast_equation_lab.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H42 results -> {out_p} (total time {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

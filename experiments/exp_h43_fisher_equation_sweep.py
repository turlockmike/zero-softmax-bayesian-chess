"""
H43: Exact Fisher-Metric Learning Equation Dissection, Scaling & Contrast Fusion
================================================================================
Follow-up to H42's massive +145.1 +/- 44.9 Elo (z=+7.16, p < 1e-12) breakthrough from
Q3a_Fisher_Critical!

Dissects WHERE the +145 Elo comes from and searches for the exact mathematical peak of
our single zero-softmax Fisher-Metric learning equation:

  L_Fisher(W_1, w) = (1/N) sum_i I(v_i) * [ (f(s_i^+) - y_i)^2
                                            + alpha * 1_ref * [(f(s_i^ref) - f(s_i^+)) - (u_i^ref - v_i)]_+^2 ]
                     + 0.5 * w^T Lambda_0 w
  where I(v_i) = 1 / (1 + kappa * v_i^2)^p  (Exact Algebraic-Sigmoid Fisher Information!)

Arms tested on identical fresh pure-RL d=5 dataset (~400k pos), evaluated in 200-game paired H2H
against BOTH B0_Std_MSE AND Q3a_k12_p2:
  1. B0_Std_MSE           : Standard unweighted MSE + Cholesky baseline
  2. F_CholOnly_k12_p2    : Unweighted HalfKP SGD + Fisher-weighted Cholesky ONLY
  3. F_SgdOnly_k12_p2     : Fisher-weighted HalfKP SGD ONLY + unweighted Cholesky
  4. F_Joint_k12_p2       : H42 winner: Fisher (k=12, p=2) on BOTH HalfKP + Cholesky
  5. F_Joint_k6_p2        : Gentler Fisher (k=6, p=2)
  6. F_Joint_k25_p2       : Sharper Fisher (k=25, p=2)
  7. F_Joint_k50_p2       : Very sharp Fisher (k=50, p=2)
  8. F_AlgSig_k12_p3      : Exact Algebraic-Sigmoid Fisher (1 + 12*v^2)^(-3)
  9. F_Joint_k25_plus_Q1  : Unified Single Equation: Fisher (k=25, p=2) + Fisher-weighted Zero-Bias Contrast!
 10. F_Rat_plus_FChol     : Rational Value-Space HalfKP + Fisher-weighted Cholesky (k=25, p=2)
"""

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v11_nnue import DEVICE, F_DIM, HKP_IN, HalfKPResidualNNUE, extract_v11_lin_and_hkp
from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h41_equation_ablation import (
    FP,
    I16P,
    U8P,
    U16P,
    U64P,
    RichReplayBuffer,
    h2h_v13,
    load_cpp_v13_lab,
    solve_cholesky_1070,
    sync_v13,
)
from exp_h42_fast_equation_lab import rational_psi, solve_cholesky_weighted_1070


def make_fisher_weights(vpv: np.ndarray, kappa: float, power: float) -> np.ndarray:
    w = (1.0 / ((1.0 + kappa * (vpv ** 2)) ** power)).astype(np.float32)
    return w / float(w.mean())


def train_fisher_arm(lib, name: str, cfg: dict, data: dict, seed: int = 4301):
    t0 = time.perf_counter()
    bb_tr, mt_tr = data["bb_tr"], data["mt_tr"]
    y_tr, y_va = data["ytd_tr"], data["ytd_va"]
    tr_my, tr_op = data["tr_my"], data["tr_op"]
    va_my, va_op = data["va_my"], data["va_op"]

    kappa = cfg.get("kappa", 0.0)
    power = cfg.get("power", 2.0)
    use_sgd_w = cfg.get("sgd_w", False)
    use_chol_w = cfg.get("chol_w", False)
    use_rational = cfg.get("rational", False)
    use_q1 = cfg.get("q1", False)
    q1_alpha = cfg.get("q1_alpha", 0.75)

    w_fish_np = make_fisher_weights(data["vpv_tr"], kappa, power) if kappa > 0 else None
    w_sgd_t = torch.from_numpy(w_fish_np) if (use_sgd_w and w_fish_np is not None) else None
    w_chol_np = w_fish_np if (use_chol_w and w_fish_np is not None) else None

    # Linear anchor fit (uses same Fisher weight if use_chol_w!)
    if w_chol_np is not None:
        # Zero HalfKP net for linear anchor solve
        w_lin, _ = solve_cholesky_weighted_1070_linonly(lib, bb_tr, mt_tr, y_tr, sample_w=w_chol_np)
    else:
        w_lin, _ = solve_cholesky_1070(lib, None, False, bb_tr, mt_tr, y_tr)

    with torch.no_grad():
        tr_mu_lin = (data["tr_lin"] @ w_lin[:807].cpu()).clone()
        va_mu_lin = (data["va_lin"] @ w_lin[:807].cpu()).clone()
        r_mu_lin = (data["ref_lin"] @ w_lin[:807].cpu()).clone() if use_q1 else None

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HalfKPResidualNNUE().to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 1.5e-3, "weight_decay": 4e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 1.5e-3, "weight_decay": 2e-3},
    ])
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)
    tr_y_t = torch.from_numpy(y_tr)
    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    va_mu_t = va_mu_lin.to(DEVICE)
    va_w_t = torch.from_numpy(make_fisher_weights(data["vpv_va"], kappa if kappa > 0 else 12.0, power)).to(DEVICE)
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
            pred = tr_mu_lin[idx].to(device=DEVICE) + pr

            if use_rational:
                loss = ((rational_psi(pred, 3.0) - rational_psi(yb, 3.0)) ** 2).mean()
            elif w_sgd_t is not None:
                wb = w_sgd_t[idx].to(device=DEVICE)
                loss = (wb * (pred - yb) ** 2).mean()
            else:
                loss = ((pred - yb) ** 2).mean()

            if use_q1:
                hm = data["href_tr"][idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = data["ref_my"][idx].to(device=DEVICE, dtype=torch.long)
                    rio = data["ref_op"][idx].to(device=DEVICE, dtype=torch.long)
                    rpr, _ = net(rim, rio)
                    pred_ref = r_mu_lin[idx].to(device=DEVICE) + rpr
                    vpvb = data["vpv_tr_t"][idx].to(device=DEVICE)
                    rbnd = data["rbnd_tr_t"][idx].to(device=DEVICE)
                    gap_viol = torch.relu((pred_ref - pred) - (rbnd - vpvb))
                    if w_sgd_t is not None:
                        wb = w_sgd_t[idx].to(device=DEVICE)
                        loss_pair = (wb * hm * (gap_viol ** 2)).sum() / (wb * hm).sum().clamp(min=1.0)
                    else:
                        loss_pair = (hm * (gap_viol ** 2)).sum() / hm.sum().clamp(min=1.0)
                    loss = loss + q1_alpha * loss_pair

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
                err2 = ((va_mu_t[j:j + 16384] + pr) - va_y_t[j:j + 16384]) ** 2
                if use_sgd_w:
                    se += float((va_w_t[j:j + 16384] * err2).sum().item())
                else:
                    se += float(err2.sum().item())
        vm = se / max(1, n_va)
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    w_fin, sig_fin = solve_cholesky_weighted_1070(lib, net, bb_tr, mt_tr, y_tr, sample_w=w_chol_np, hkp_prior=500.0)
    el = time.perf_counter() - t0
    mg_w = [round(float((w_fin[768 + i] - 0.5 * w_fin[774 + i]).item()), 4) for i in range(5)]
    print(
        f"  [{name:22s}] train={el:4.1f}s | val={best_val:.5f} | ||w_hkp||={w_fin[807:1063].norm():.2f} | MG={mg_w}",
        flush=True,
    )
    return {"name": name, "net": net, "w": w_fin, "sig": sig_fin, "train_s": round(el, 2), "val": round(best_val, 6), "mg": mg_w}


@torch.no_grad()
def solve_cholesky_weighted_1070_linonly(lib, bb, mt, y, sample_w: np.ndarray, obs_var: float = 0.14):
    from exp_h41_equation_ablation import constant_prior_1070
    inv_v = 1.0 / obs_var
    prior64 = constant_prior_1070(hkp_prior=500.0)
    eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
    for j in range(0, len(y), 16384):
        lin, tot7, _, _ = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
        z0 = torch.zeros((len(lin), 256), device=DEVICE, dtype=torch.float32)
        phi = torch.cat([lin, z0, tot7], dim=1).to(torch.float64)
        yb = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        wb = torch.from_numpy(sample_w[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        gram += (phi * wb.unsqueeze(1)).T @ phi
        rhs += phi.T @ (wb * yb)
    lam64 = torch.diag(prior64) + inv_v * gram
    L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
    sig64 = torch.cholesky_inverse(L)
    w64 = torch.cholesky_solve((inv_v * rhs).unsqueeze(-1), L).squeeze(-1)
    w64[1063:1070] = 0.0
    return w64.to(torch.float32), sig64.to(torch.float32)


def main():
    t_all = time.perf_counter()
    lib = load_cpp_v13_lab(EXP_DIR)
    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    print("=" * 96, flush=True)
    print("H43: Exact Fisher-Metric Equation Dissection, Scaling & Contrast Fusion", flush=True)
    print("=" * 96, flush=True)

    # Fresh pure-RL bootstrap + d=5 dataset (different seed 4300 from H42 for independent verification!)
    rng = np.random.default_rng(4300)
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
            ctypes.c_float(esc), ctypes.c_float(0.985), ctypes.c_float(tdl), 43000 + rd * 97, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        buf_boot.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                     rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])
        idx = buf_boot.sample_indices(min(180_000, buf_boot.n), dec_frac=0.72, rng=rng)
        w, sig = solve_cholesky_1070(lib, None, False, buf_boot.bb[idx], buf_boot.mt[idx], buf_boot.y_td[idx])

    buf_fresh = RichReplayBuffer(cap=600_000)
    sync_v13(lib, None, False, w, sig)
    for bi in range(24):
        nw = lib.run_selfplay_batch_rich(
            160, 5, 5, ctypes.c_uint64(28000), 135, ctypes.c_float(0.08), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.08), ctypes.c_float(0.985), ctypes.c_float(0.80), 43500 + bi * 997, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        buf_fresh.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                      rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])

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

    data = {
        "bb_tr": buf_fresh.bb[:n_tr], "mt_tr": buf_fresh.mt[:n_tr],
        "ytd_tr": buf_fresh.y_td[:n_tr], "ytd_va": buf_fresh.y_td[n_tr:n_all],
        "vpv_tr": buf_fresh.v_pv[:n_tr], "vpv_va": buf_fresh.v_pv[n_tr:n_all],
        "vpv_tr_t": torch.from_numpy(buf_fresh.v_pv[:n_tr]),
        "tr_lin": tr_lin, "tr_my": tr_my, "tr_op": tr_op,
        "va_lin": va_lin, "va_my": va_my, "va_op": va_op,
        "ref_lin": ref_lin, "ref_my": ref_my, "ref_op": ref_op,
        "href_tr": torch.from_numpy(buf_fresh.has_ref[:n_tr].astype(np.float32)),
        "rbnd_tr_t": torch.from_numpy(buf_fresh.ref_bnd[:n_tr]),
    }

    arms = [
        ("B0_Std_MSE",          {}),
        ("F_CholOnly_k12_p2",   {"kappa": 12.0, "power": 2.0, "sgd_w": False, "chol_w": True}),
        ("F_SgdOnly_k12_p2",    {"kappa": 12.0, "power": 2.0, "sgd_w": True,  "chol_w": False}),
        ("F_Joint_k12_p2",      {"kappa": 12.0, "power": 2.0, "sgd_w": True,  "chol_w": True}),
        ("F_Joint_k6_p2",       {"kappa": 6.0,  "power": 2.0, "sgd_w": True,  "chol_w": True}),
        ("F_Joint_k25_p2",      {"kappa": 25.0, "power": 2.0, "sgd_w": True,  "chol_w": True}),
        ("F_Joint_k50_p2",      {"kappa": 50.0, "power": 2.0, "sgd_w": True,  "chol_w": True}),
        ("F_AlgSig_k12_p3",     {"kappa": 12.0, "power": 3.0, "sgd_w": True,  "chol_w": True}),
        ("F_Joint_k25_plus_Q1", {"kappa": 25.0, "power": 2.0, "sgd_w": True,  "chol_w": True, "q1": True, "q1_alpha": 0.75}),
        ("F_Rat_plus_FChol",    {"kappa": 25.0, "power": 2.0, "sgd_w": False, "chol_w": True, "rational": True}),
    ]

    ckpts = {}
    print(f"Fresh dataset ready ({n_tr:,} tr / {n_va:,} va). Training 10 arms...", flush=True)
    for name, cfg in arms:
        ckpts[name] = train_fisher_arm(lib, name, cfg, data, seed=4301)

    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")

    print("\n--- 200-Game Paired H2H vs B0_Std_MSE (d=7+q5, 50k nodes) ---", flush=True)
    vs_b0 = {}
    for name, _ in arms[1:]:
        r = h2h_v13(lib, ckpts[name], ckpts["B0_Std_MSE"], fens_bytes, len(fens))
        vs_b0[name] = r
        print(
            f"  {name:22s} vs B0  (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
            f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo "
            f"| z={r['z_score']:+5.2f} | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )

    print("\n--- 200-Game Paired H2H of Top Candidates vs F_Joint_k12_p2 ---", flush=True)
    vs_f12 = {}
    for name in ("F_Joint_k25_p2", "F_Joint_k50_p2", "F_AlgSig_k12_p3", "F_Joint_k25_plus_Q1", "F_Rat_plus_FChol"):
        r = h2h_v13(lib, ckpts[name], ckpts["F_Joint_k12_p2"], fens_bytes, len(fens))
        vs_f12[name] = r
        print(
            f"  {name:22s} vs F12 (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
            f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo "
            f"| z={r['z_score']:+5.2f} | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )

    out = {
        "experiment": "H43_fisher_equation_dissection_and_fusion",
        "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("net", "w", "sig")} for k, v in ckpts.items()},
        "vs_B0": vs_b0,
        "vs_F12": vs_f12,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    out_p = REPO_ROOT / "results" / "exp_h43_fisher_equation_sweep.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H43 results -> {out_p} (total time {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

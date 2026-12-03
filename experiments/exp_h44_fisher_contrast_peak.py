"""
H44: Finding the Peak Single Learning Equation — Fisher-Contrast vs. Rational-Contrast
======================================================================================
Follow-up to H43's two clean discoveries:
  1. Fisher weighting on HalfKP SGD + UNWEIGHTED exact Cholesky (F_SgdOnly_k12_p2: +103.7 Elo,
     z=+4.91) beat F_Joint_k12_p2 (+50.7) by +53 Elo because unweighted Cholesky preserves full
     material dynamic range while HalfKP pours capacity into critical +/-0.2 positions.
  2. Fusing Fisher weighting with Zero-Bias Pairwise Refutation Contrast (Q1) jumped +87 Elo
     over Fisher alone (F_Joint_k25_plus_Q1: +129.0 +/- 47.2 Elo, z=+5.92 vs B0!).

H44 tests the exact clean combinations on an independent seed (4400) in ~4 minutes:
  0. B0_Std_MSE               : Standard unweighted MSE baseline
  1. FC_Sgd_k12_Q1_a075       : Fisher (k=12, p=2) + Q1 (a=0.75) on HalfKP + unweighted Cholesky
  2. FC_Sgd_k25_Q1_a075       : Fisher (k=25, p=2) + Q1 (a=0.75) on HalfKP + unweighted Cholesky
  3. FC_Sgd_k12_Q1_a150       : Fisher (k=12, p=2) + Q1 (a=1.50) on HalfKP + unweighted Cholesky
  4. FC_Joint_k6_Q1_a075      : Gentle Fisher (k=6, p=2) + Q1 on HalfKP + gentle Fisher Cholesky
  5. RatFC_c3_Q1_a075         : Single Rational-Contrast Equation in psi(u)=u/(1+3|u|) + unweighted Cholesky
  6. RatFC_c5_Q1_a100         : Sharper Rational-Contrast Equation in psi(u)=u/(1+5|u|) + unweighted Cholesky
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
from exp_h43_fisher_equation_sweep import make_fisher_weights, solve_cholesky_weighted_1070_linonly


def train_h44_arm(lib, name: str, cfg: dict, data: dict, seed: int = 4401):
    t0 = time.perf_counter()
    bb_tr, mt_tr = data["bb_tr"], data["mt_tr"]
    y_tr, y_va = data["ytd_tr"], data["ytd_va"]
    tr_my, tr_op = data["tr_my"], data["tr_op"]
    va_my, va_op = data["va_my"], data["va_op"]

    mode = cfg["mode"]  # std | fc_sgd | fc_joint | rat_fc
    kappa = cfg.get("kappa", 12.0)
    rat_c = cfg.get("rat_c", 3.0)
    alpha = cfg.get("alpha", 0.75)

    w_fish_np = make_fisher_weights(data["vpv_tr"], kappa, 2.0) if mode in ("fc_sgd", "fc_joint") else None
    w_sgd_t = torch.from_numpy(w_fish_np) if w_fish_np is not None else None
    w_chol_np = w_fish_np if mode == "fc_joint" else None

    if w_chol_np is not None:
        w_lin, _ = solve_cholesky_weighted_1070_linonly(lib, bb_tr, mt_tr, y_tr, sample_w=w_chol_np)
    else:
        w_lin, _ = solve_cholesky_1070(lib, None, False, bb_tr, mt_tr, y_tr)

    with torch.no_grad():
        tr_mu_lin = (data["tr_lin"] @ w_lin[:807].cpu()).clone()
        va_mu_lin = (data["va_lin"] @ w_lin[:807].cpu()).clone()
        r_mu_lin = (data["ref_lin"] @ w_lin[:807].cpu()).clone() if mode != "std" else None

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
    va_w_t = torch.from_numpy(make_fisher_weights(data["vpv_va"], kappa, 2.0)).to(DEVICE)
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

            if mode == "std":
                loss = ((pred - yb) ** 2).mean()
            elif mode in ("fc_sgd", "fc_joint"):
                wb = w_sgd_t[idx].to(device=DEVICE)
                loss_pv = (wb * (pred - yb) ** 2).mean()
                hm = data["href_tr"][idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = data["ref_my"][idx].to(device=DEVICE, dtype=torch.long)
                    rio = data["ref_op"][idx].to(device=DEVICE, dtype=torch.long)
                    rpr, _ = net(rim, rio)
                    pred_ref = r_mu_lin[idx].to(device=DEVICE) + rpr
                    vpvb = data["vpv_tr_t"][idx].to(device=DEVICE)
                    rbnd = data["rbnd_tr_t"][idx].to(device=DEVICE)
                    gap_viol = torch.relu((pred_ref - pred) - (rbnd - vpvb))
                    loss_pair = (wb * hm * (gap_viol ** 2)).sum() / (wb * hm).sum().clamp(min=1.0)
                    loss = loss_pv + alpha * loss_pair
                else:
                    loss = loss_pv
            elif mode == "rat_fc":
                pf = rational_psi(pred, rat_c)
                py = rational_psi(yb, rat_c)
                loss_pv = ((pf - py) ** 2).mean()
                hm = data["href_tr"][idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = data["ref_my"][idx].to(device=DEVICE, dtype=torch.long)
                    rio = data["ref_op"][idx].to(device=DEVICE, dtype=torch.long)
                    rpr, _ = net(rim, rio)
                    pred_ref = r_mu_lin[idx].to(device=DEVICE) + rpr
                    vpvb = data["vpv_tr_t"][idx].to(device=DEVICE)
                    rbnd = data["rbnd_tr_t"][idx].to(device=DEVICE)
                    # Exact zero-bias contrast in rational win-probability space psi(u) = u / (1 + c|u|)
                    gap_viol = torch.relu(
                        (rational_psi(pred_ref, rat_c) - pf)
                        - (rational_psi(rbnd, rat_c) - rational_psi(vpvb, rat_c))
                    )
                    loss_pair = (hm * (gap_viol ** 2)).sum() / hm.sum().clamp(min=1.0)
                    loss = loss_pv + alpha * loss_pair
                else:
                    loss = loss_pv
            else:
                raise ValueError(mode)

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
                pv = va_mu_t[j:j + 16384] + pr
                if mode == "rat_fc":
                    se += float(((rational_psi(pv, rat_c) - rational_psi(va_y_t[j:j + 16384], rat_c)) ** 2).sum().item())
                elif mode in ("fc_sgd", "fc_joint"):
                    se += float((va_w_t[j:j + 16384] * ((pv - va_y_t[j:j + 16384]) ** 2)).sum().item())
                else:
                    se += float(((pv - va_y_t[j:j + 16384]) ** 2).sum().item())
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


def main():
    t_all = time.perf_counter()
    lib = load_cpp_v13_lab(EXP_DIR)
    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    print("=" * 94, flush=True)
    print("H44: Peak Single Equation Showdown — Fisher-Contrast vs. Rational-Contrast (Seed 4400)", flush=True)
    print("=" * 94, flush=True)

    rng = np.random.default_rng(4400)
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
            ctypes.c_float(esc), ctypes.c_float(0.985), ctypes.c_float(tdl), 44000 + rd * 97, max_p,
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
            ctypes.c_float(0.08), ctypes.c_float(0.985), ctypes.c_float(0.80), 44500 + bi * 997, max_p,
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
        ("B0_Std_MSE",         {"mode": "std"}),
        ("FC_Sgd_k12_Q1_a075", {"mode": "fc_sgd",   "kappa": 12.0, "alpha": 0.75}),
        ("FC_Sgd_k25_Q1_a075", {"mode": "fc_sgd",   "kappa": 25.0, "alpha": 0.75}),
        ("FC_Sgd_k12_Q1_a150", {"mode": "fc_sgd",   "kappa": 12.0, "alpha": 1.50}),
        ("FC_Jnt_k6_Q1_a075",  {"mode": "fc_joint", "kappa": 6.0,  "alpha": 0.75}),
        ("RatFC_c3_Q1_a075",   {"mode": "rat_fc",   "rat_c": 3.0,  "alpha": 0.75}),
        ("RatFC_c5_Q1_a100",   {"mode": "rat_fc",   "rat_c": 5.0,  "alpha": 1.00}),
    ]

    ckpts = {}
    print(f"Fresh dataset ready ({n_tr:,} tr / {n_va:,} va). Training 7 arms...", flush=True)
    for name, cfg in arms:
        ckpts[name] = train_h44_arm(lib, name, cfg, data, seed=4401)

    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")

    print("\n--- 200-Game Paired H2H vs B0_Std_MSE (d=7+q5, 50k nodes) ---", flush=True)
    vs_b0 = {}
    best_nm, best_elo = "B0_Std_MSE", -999.0
    for name, _ in arms[1:]:
        r = h2h_v13(lib, ckpts[name], ckpts["B0_Std_MSE"], fens_bytes, len(fens))
        vs_b0[name] = r
        print(
            f"  {name:22s} vs B0 (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
            f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo "
            f"| z={r['z_score']:+5.2f} | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )
        if r["elo_diff"] > best_elo:
            best_elo = r["elo_diff"]; best_nm = name

    # Direct head-to-head between top Fisher-Contrast and top Rational-Contrast!
    print("\n--- Direct H2H: Top Fisher-Contrast vs Top Rational-Contrast (200g) ---", flush=True)
    h2h_top = {}
    for a, b in [("FC_Sgd_k12_Q1_a075", "RatFC_c3_Q1_a075"), ("FC_Sgd_k12_Q1_a150", "RatFC_c3_Q1_a075"), ("FC_Sgd_k12_Q1_a075", "FC_Jnt_k6_Q1_a075")]:
        r = h2h_v13(lib, ckpts[a], ckpts[b], fens_bytes, len(fens))
        h2h_top[f"{a}_vs_{b}"] = r
        print(
            f"  {a:20s} vs {b:20s}: {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
            f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )

    out = {
        "experiment": "H44_fisher_contrast_vs_rational_contrast_peak",
        "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("net", "w", "sig")} for k, v in ckpts.items()},
        "vs_B0": vs_b0,
        "h2h_top": h2h_top,
        "best_arm": best_nm,
        "best_elo_vs_B0": best_elo,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    out_p = REPO_ROOT / "results" / "exp_h44_fisher_contrast_peak.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H44 results -> {out_p} (total time {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

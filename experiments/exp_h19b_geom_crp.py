"""
Follow-Up H19b: Geometry-Only (24-param) & Proper-Bayesian-Prior Multi-Habit CRP
=================================================================================
Diagnosed from H19:
  - Raising PSQT residual prior 6x (10k -> 60k) immediately jumped +133.5 Elo (-168 -> -34.9)!
  - w_global itself uses prior = 0.035 * N / 0.14 = 295,000 on PSQT — 30x stronger than H18!

Tests two razor-clean fixes against 1-Habit V10 (40-game paired H2H, d=6+q6, 180k nds):
  1. Geom24_CRP: Lock ALL 780 PSQT + material weights to w_global; specialize ONLY the 24
     low-dimensional strategic geometry weights per habit (ZERO PSQT overfitting possible!).
  2. ProperPrior_CRP: Exact proportional Bayesian prior (295k PSQT / 420k dp_PSQT / 17k geom24)
     matching w_global's exact shrinkage!
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from chess_v10_train import DEVICE, F_DIM, states12_to_v10_phi
from exp_h15_crp_habits import (
    compute_gram_rhs,
    compute_sensory10,
    load_cpp_v12_crp,
    play_crp_h2h,
    predict_multi_habit,
    sensory_loglik_matrix,
    solve_cholesky_head,
)
from exp_h18_locked_crp import discover_locked_crp_habits, fit_structural_gaussians
from exp_h19_root_locked_crp import play_root_locked_h2h


def fit_clean_residual_habits(lib, bb_tr, mt_tr, y_tr, assign, w_global, K: int,
                              geom_only: bool = True, obs_var: float = 0.14):
    n_tot = len(y_tr)
    inv_v = 1.0 / obs_var
    scale = max(1.0, float(n_tot) * inv_v)
    w_g64 = w_global.to(torch.float64)

    W_list, Sig_list = [], []
    for h in range(K):
        idx = np.where(assign == h)[0]
        if len(idx) < 2048:
            W_list.append(w_global.clone())
            Sig_list.append(torch.eye(F_DIM, device=DEVICE) * 0.01)
            continue

        gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
        rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
        for j in range(0, len(idx), 16384):
            sl = idx[j:j + 16384]
            phi = states12_to_v10_phi(lib, bb_tr[sl], mt_tr[sl]).to(torch.float64)
            yb = torch.from_numpy(y_tr[sl]).to(device=DEVICE, dtype=torch.float64)
            rb = yb - (phi @ w_g64)
            if geom_only:
                phi[:, :780] = 0.0
                phi[:, 807:814] = 0.0
            else:
                phi[:, 768:780] = 0.0
                phi[:, 807:814] = 0.0
            gram += phi.T @ phi
            rhs += phi.T @ rb

        prior64 = torch.full((F_DIM,), 1e9 if geom_only else 0.035 * scale, device=DEVICE, dtype=torch.float64)
        if not geom_only:
            prior64[384:768] = 0.050 * scale
            prior64[768:780] = 1e9
            prior64[807:814] = 1e9
        prior64[780:807] = 0.002 * scale
        prior64[799:803] = 0.010 * scale

        lam64 = torch.diag(prior64) + inv_v * gram
        L = torch.linalg.cholesky(lam64 + 1e-6 * torch.eye(F_DIM, device=DEVICE, dtype=torch.float64))
        sig64 = torch.cholesky_inverse(L)
        dw64 = torch.cholesky_solve((inv_v * rhs).unsqueeze(-1), L).squeeze(-1)
        if geom_only:
            dw64[:780] = 0.0
        else:
            dw64[768:780] = 0.0
            for p in range(6):
                dw64[p * 64:(p + 1) * 64] -= dw64[p * 64:(p + 1) * 64].mean()
                dw64[384 + p * 64:384 + (p + 1) * 64] -= dw64[384 + p * 64:384 + (p + 1) * 64].mean()
        dw64[807:814] = 0.0

        W_list.append((w_g64 + dw64).to(torch.float32))
        Sig_list.append(sig64.to(torch.float32))
    return W_list, Sig_list


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v12_crp(work_dir)
    z = np.load(work_dir / "tmp_h15_d5_dataset.npz")
    bb_tr, mt_tr, y_tr = z["bb_tr"], z["mt_tr"], z["y_tr"]
    bb_va, mt_va, y_va = z["bb_va"], z["mt_va"], z["y_va"]
    s_tr = compute_sensory10(lib, bb_tr, mt_tr)
    s_va = compute_sensory10(lib, bb_va, mt_va)

    print("=== FOLLOW-UP H19b: GEOM24-ONLY & PROPER-PRIOR MULTI-HABIT CRP ===", flush=True)
    gram_g, rhs_g, neff_g = compute_gram_rhs(lib, bb_tr, mt_tr, y_tr)
    w_global, sig_global = solve_cholesky_head(gram_g, rhs_g, neff_g, obs_var=0.14)
    pv_g = np.asarray([max(0.0, float(w_global[768 + p].item())) for p in range(6)], dtype=np.float32)

    s_mu_1, s_inv_1, s_c_1 = fit_structural_gaussians(s_tr, np.zeros(len(y_tr), dtype=np.int32), 1)
    pred_1 = predict_multi_habit(lib, bb_va, mt_va, s_va, [w_global], s_mu_1, s_inv_1, s_c_1, route_mode=0)
    mse_1 = float(np.mean((pred_1 - y_va) ** 2))

    # Reuse the clean K=4 structural CRP sensory partition from H18
    _, _, sm, siv, sc, assign_tr = discover_locked_crp_habits(
        lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target=4, var_floor=0.035, reg_mult=2.5, em_iters=2
    )

    W_geom, S_geom = fit_clean_residual_habits(lib, bb_tr, mt_tr, y_tr, assign_tr, w_global, K=4, geom_only=True)
    W_prop, S_prop = fit_clean_residual_habits(lib, bb_tr, mt_tr, y_tr, assign_tr, w_global, K=4, geom_only=False)

    cfg_1h = ([w_global], [sig_global], s_mu_1, s_inv_1, s_c_1, pv_g, 0, -1)
    out = {"mse_1habit": round(mse_1, 6), "arms": {}}

    for label, Wl, Sl in [("Geom24_K4", W_geom, S_geom), ("ProperPrior_K4", W_prop, S_prop)]:
        ps = predict_multi_habit(lib, bb_va, mt_va, s_va, Wl, sm, siv, sc, route_mode=1)
        ms = float(np.mean((ps - y_va) ** 2))
        gs = (mse_1 - ms) / mse_1 * 100.0
        print(f"  [{label:15s}] Soft Val MSE={ms:.6f} ({gs:+.2f}%)", flush=True)

        # Test BOTH Leaf-Routed Soft AND Root-Locked Soft in 40-game paired H2H vs 1-Habit!
        r_leaf = play_crp_h2h(lib, (Wl, Sl, sm, siv, sc, pv_g, 1, -1), cfg_1h, n_pairs=20, depth=6, qdepth=6, node_limit=180000)
        r_root = play_root_locked_h2h(lib, w_global, sig_global, pv_g, Wl, Sl, sm, siv, sc, soft_blend=True, n_pairs=20, depth=6, node_limit=180000)
        print(f"    Leaf-Routed Soft vs 1H (40g): {r_leaf['wins']:2d}W-{r_leaf['draws']:2d}D-{r_leaf['losses']:2d}L ({r_leaf['score']*100:5.1f}%, {r_leaf['elo_diff']:+5.1f} Elo)", flush=True)
        print(f"    Root-Locked Soft vs 1H (40g): {r_root['wins']:2d}W-{r_root['draws']:2d}D-{r_root['losses']:2d}L ({r_root['score']*100:5.1f}%, {r_root['elo_diff']:+5.1f} Elo)", flush=True)
        out["arms"][label] = {"val_mse": round(ms, 6), "gain_pct": round(gs, 2), "leaf_h2h": r_leaf, "root_h2h": r_root}

    out_p = work_dir / "exp_h19b_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H19b results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""
Spawned Hypothesis H18: Material-Locked Positional-Residual Multi-Habit Bayesian CRP
====================================================================================
Spawned directly from H15's failure diagnosis:
  - H15 achieved a massive +4.76% overall (+9.91% opening, +7.25% queen-mid, +5.45% endgame)
    Unseen Val MSE reduction, YET lost -241 Elo in alpha-beta H2H!
  - Root causes diagnosed from Habit weights:
      1. Routing on material imbalance (s[5], s[6]) starved balanced habits of piece-value
         variance (Habit 0 Q=0.243 vs Habit 4 Q=0.355; Habit 1 Pawn=-0.042 due to phase collinearity!).
      2. Cross-habit piece-value jumps let minimax exploit capture boundaries ("habit teleportation").

H18 Fix (100% Pure RL, ZERO softmax, exact Cholesky):
  1. Route ONLY on slow, symmetric strategic/structural regime features (ZERO material imbalance!):
     mask out s[5] (queen_asym) and s[6] (mat_imbal) -> zero capture-imbalance routing!
  2. LOCK THE GLOBAL MATERIAL ANCHOR (w_global owns material counts [768..779] AND base piece means!):
     Each specialist habit h learns ONLY a zero-mean PSQT positional residual + 24 pure-FIDE
     geometry residual delta_w_h by exact Cholesky on r = y - phi^T w_global, with:
       - delta_w_h[768:780] = 0.0 (EXACT identical piece values across EVERY habit!)
       - mean_sq(delta_psqt[p, :]) = 0.0 (EXACT zero mean shift per piece type -> ZERO material drift!)
       - strong regularization on delta_psqt so habits specialize cleanly on strategy & geometry!
  3. Test K = 2, 4, 6 with BOTH Hard Exact Gaussian Argmax AND Soft Bayesian Posterior P(h|s)
     on the exact same 1.18M train / 108k unseen val dataset, then run 40-game paired H2H vs 1-Habit!
"""

import ctypes
import json
import math
import time
from pathlib import Path

import chess.engine
import numpy as np
import torch

from chess_v10_train import DEVICE, F_DIM, GEOM_NAMES, estimate_sf_elo, find_stockfish, states12_to_v10_phi
from exp_h15_crp_habits import (
    SENS_DIM,
    SENS_NAMES,
    compute_gram_rhs,
    compute_sensory10,
    fit_sensory_gaussians,
    load_cpp_v12_crp,
    play_crp_h2h,
    play_sf_crp,
    predict_multi_habit,
    sensory_loglik_matrix,
    solve_cholesky_head,
    sync_crp_weights,
)

# Structural-only sensory coordinates (EXCLUDE s[5]=queen_asym and s[6]=mat_imbal!)
# Keep: pawn_dens(0), minor_dens(1), rook_dens(2), queen_dens(3), phase_dens(4), castling(7), king_fsep(8), open_files(9)
STRUCT_DIMS = [0, 1, 2, 3, 4, 7, 8, 9]


def fit_structural_gaussians(s_tr: np.ndarray, assign: np.ndarray, K: int, var_floor: float = 0.025):
    """Exact diagonal Gaussian sensory likelihood over structural dims ONLY (imbalance dims zeroed out!)."""
    s_mu, s_inv_var, s_const = fit_sensory_gaussians(s_tr, assign, K, var_floor=var_floor)
    # Zero out inv_var on excluded material-imbalance dims (5, 6) so C++ router ignores them completely!
    for h in range(K):
        idx = (assign == h)
        cnt = int(idx.sum())
        pi_h = max(cnt / max(len(assign), 1), 1e-4)
        var = np.maximum(s_tr[idx].var(axis=0) if cnt >= 10 else s_tr.var(axis=0), var_floor)
        s_inv_var[h, 5] = 0.0
        s_inv_var[h, 6] = 0.0
        s_const[h] = float(math.log(pi_h) - 0.5 * np.sum(np.log(2.0 * math.pi * var[STRUCT_DIMS])))
    return s_mu, s_inv_var, s_const


def solve_positional_residual_habit(lib, bb_h, mt_h, y_h, w_global: torch.Tensor,
                                    obs_var: float = 0.14, reg_mult: float = 2.0):
    """
    Exact Cholesky solve for a MATERIAL-LOCKED positional & geometric residual delta_w_h:
      - Residual target: r = y - phi^T w_global
      - Material diffs [768:780] & OOD [807:814] are strictly LOCKED to 0.0!
      - Per-piece PSQT mean (base [0:384] & dp [384:768]) is centered to EXACTLY 0.0!
      -> Guaranteed ZERO piece-value drift and ZERO cross-habit capture teleportation!
    """
    n = len(y_h)
    inv_v = 1.0 / obs_var
    gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
    w_g64 = w_global.to(torch.float64)

    for j in range(0, n, 16384):
        phi = states12_to_v10_phi(lib, bb_h[j:j + 16384], mt_h[j:j + 16384]).to(torch.float64)
        yb = torch.from_numpy(y_h[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        rb = yb - (phi @ w_g64)
        # Zero out material-diff and OOD columns so residual CANNOT touch material counts!
        phi[:, 768:780] = 0.0
        phi[:, 807:814] = 0.0
        gram += phi.T @ phi
        rhs += phi.T @ rb

    prior64 = torch.full((F_DIM,), 4000.0 * reg_mult, device=DEVICE, dtype=torch.float64)
    prior64[384:768] = 8000.0 * reg_mult   # tight dp PSQT residual (prevents phase collinearity!)
    prior64[768:780] = 1e9                 # LOCKED material diffs!
    prior64[780:807] = 400.0 * reg_mult    # allow clean strategic geometry specialization!
    prior64[807:814] = 1e9                 # LOCKED OOD!

    lam64 = torch.diag(prior64) + inv_v * gram
    eta64 = inv_v * rhs
    L = torch.linalg.cholesky(lam64 + 1e-6 * torch.eye(F_DIM, device=DEVICE, dtype=torch.float64))
    sig64 = torch.cholesky_inverse(L)
    dw64 = torch.cholesky_solve(eta64.unsqueeze(-1), L).squeeze(-1)
    dw64[768:780] = 0.0
    dw64[807:814] = 0.0

    # Enforce exact zero-mean per piece type on PSQT residuals -> ZERO hidden material shift!
    for p in range(6):
        dw64[p * 64:(p + 1) * 64] -= dw64[p * 64:(p + 1) * 64].mean()
        dw64[384 + p * 64:384 + (p + 1) * 64] -= dw64[384 + p * 64:384 + (p + 1) * 64].mean()

    w_h = (w_g64 + dw64).to(torch.float32)
    return w_h, sig64.to(torch.float32), dw64.to(torch.float32)


def discover_locked_crp_habits(lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target: int,
                               var_floor: float = 0.03, reg_mult: float = 2.0, em_iters: int = 3):
    """Joint Bayesian CRP over structural dims ONLY, with material-locked positional residuals!"""
    n = len(y_tr)
    obs_var = 0.14
    W_list = [w_global.clone()]
    Sig_list = [torch.eye(F_DIM, device=DEVICE) * 0.01]
    assign = np.zeros(n, dtype=np.int32)
    s_mu, s_inv, s_c = fit_structural_gaussians(s_tr, assign, 1, var_floor=var_floor)

    rng = np.random.default_rng(18)
    sub_idx = rng.choice(n, size=min(120000, n), replace=False)

    while len(W_list) < K_target:
        K = len(W_list)
        ll_s = sensory_loglik_matrix(s_tr[sub_idx], s_mu, s_inv, s_c)
        pred_sub = predict_multi_habit(lib, bb_tr[sub_idx], mt_tr[sub_idx], s_tr[sub_idx], W_list, s_mu, s_inv, s_c, route_mode=0)
        sq_err = (y_tr[sub_idx] - pred_sub) ** 2
        joint_surprise = -ll_s.max(axis=1) + 0.5 * sq_err / obs_var

        top_k = max(256, int(0.05 * len(sub_idx)))
        top_sel = np.argpartition(joint_surprise, -top_k)[-top_k:]
        anchor = s_tr[sub_idx[top_sel[np.argmax(joint_surprise[top_sel])]]]
        dists = np.sum((s_tr[sub_idx][:, STRUCT_DIMS] - anchor[STRUCT_DIMS]) ** 2, axis=1)
        nbrs = np.argpartition(dists, min(2500, len(sub_idx) - 1))[:2500]

        sub_n = s_tr[sub_idx[nbrs]]
        new_mu = sub_n.mean(axis=0, keepdims=True).astype(np.float32)
        new_var = np.maximum(sub_n.var(axis=0, keepdims=True), var_floor)
        new_inv = (1.0 / new_var).astype(np.float32)
        new_inv[:, 5] = 0.0; new_inv[:, 6] = 0.0
        new_c = np.asarray([math.log(1.0 / (K + 1)) - 0.5 * float(np.sum(np.log(2.0 * math.pi * new_var[0, STRUCT_DIMS])))], dtype=np.float32)

        s_mu = np.vstack([s_mu, new_mu])
        s_inv = np.vstack([s_inv, new_inv])
        s_c = np.concatenate([s_c, new_c])
        W_list.append(w_global.clone())
        Sig_list.append(Sig_list[0].clone())

        assign = np.argmax(sensory_loglik_matrix(s_tr, s_mu, s_inv, s_c), axis=1)
        s_mu, s_inv, s_c = fit_structural_gaussians(s_tr, assign, K + 1, var_floor=var_floor)

    K = len(W_list)
    for it in range(em_iters):
        for h in range(K):
            idx = np.where(assign == h)[0]
            if len(idx) < 2048:
                W_list[h] = w_global.clone()
                continue
            wh, sigh, _ = solve_positional_residual_habit(lib, bb_tr[idx], mt_tr[idx], y_tr[idx], w_global, reg_mult=reg_mult)
            W_list[h] = wh
            Sig_list[h] = sigh
        s_mu, s_inv, s_c = fit_structural_gaussians(s_tr, assign, K, var_floor=var_floor)
        if it < em_iters - 1:
            assign = np.argmax(sensory_loglik_matrix(s_tr, s_mu, s_inv, s_c), axis=1)

    return W_list, Sig_list, s_mu, s_inv, s_c, assign


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v12_crp(work_dir)
    lib.set_rule_variant(0)

    z = np.load(work_dir / "tmp_h15_d5_dataset.npz")
    bb_tr, mt_tr, y_tr = z["bb_tr"], z["mt_tr"], z["y_tr"]
    bb_va, mt_va, y_va = z["bb_va"], z["mt_va"], z["y_va"]
    s_tr = compute_sensory10(lib, bb_tr, mt_tr)
    s_va = compute_sensory10(lib, bb_va, mt_va)

    print(f"=== SPAWNED HYPOTHESIS H18: MATERIAL-LOCKED POSITIONAL-RESIDUAL CRP ({len(y_tr):,} tr / {len(y_va):,} val) ===", flush=True)
    gram_g, rhs_g, neff_g = compute_gram_rhs(lib, bb_tr, mt_tr, y_tr)
    w_global, sig_global = solve_cholesky_head(gram_g, rhs_g, neff_g, obs_var=0.14)
    global_pv6 = np.asarray([max(0.0, float(w_global[768 + p].item())) for p in range(6)], dtype=np.float32)

    s_mu_1, s_inv_1, s_c_1 = fit_structural_gaussians(s_tr, np.zeros(len(y_tr), dtype=np.int32), 1)
    pred_1 = predict_multi_habit(lib, bb_va, mt_va, s_va, [w_global], s_mu_1, s_inv_1, s_c_1, route_mode=0)
    mse_1 = float(np.mean((pred_1 - y_va) ** 2))
    print(f"  1-Habit Global V10 | Unseen Val MSE = {mse_1:.6f} | Global PV = {[round(float(x),4) for x in global_pv6[:5]]}", flush=True)

    sweep = {}
    best_cfg = None
    best_mse = mse_1
    best_K = 1
    for K in (2, 4, 6):
        t0 = time.perf_counter()
        W_list, Sig_list, sm, siv, sc, assign_tr = discover_locked_crp_habits(
            lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target=K, var_floor=0.035, reg_mult=2.5, em_iters=3
        )
        p_h = predict_multi_habit(lib, bb_va, mt_va, s_va, W_list, sm, siv, sc, route_mode=0)
        p_s = predict_multi_habit(lib, bb_va, mt_va, s_va, W_list, sm, siv, sc, route_mode=1)
        mh = float(np.mean((p_h - y_va) ** 2))
        ms = float(np.mean((p_s - y_va) ** 2))
        gh = (mse_1 - mh) / mse_1 * 100.0
        gs = (mse_1 - ms) / mse_1 * 100.0
        print(f"  K={K} ({time.perf_counter()-t0:4.1f}s) | Hard Val MSE={mh:.6f} ({gh:+.2f}%) | Soft Val MSE={ms:.6f} ({gs:+.2f}%)", flush=True)

        profs = []
        for h in range(K):
            wh = W_list[h]
            share = round(float((assign_tr == h).mean() * 100.0), 1)
            pv = [round(float(wh[768 + i].item()), 4) for i in range(5)]
            gmap = {
                "bishop_pair": round(float(wh[783 + 0].item()), 4),
                "eg_pass_r6": round(float(wh[783 + 5].item()), 4),
                "eg_pass_r7": round(float(wh[783 + 6].item()), 4),
                "king_zone_atk": round(float(wh[783 + 21].item()), 4),
                "eg_king_pp": round(float(wh[783 + 22].item()), 4),
            }
            profs.append({
                "habit": h, "share_pct": share,
                "Q": round(float(sm[h, 3]), 2), "ph": round(float(sm[h, 4]), 2),
                "cst": round(float(sm[h, 7]), 2), "open": round(float(sm[h, 9]), 2),
                "PV": pv, "geom": gmap,
            })
        sweep[f"K{K}"] = {"K": K, "mse_hard": round(mh, 6), "gain_hard_pct": round(gh, 2),
                          "mse_soft": round(ms, 6), "gain_soft_pct": round(gs, 2), "habits": profs}
        if min(mh, ms) < best_mse:
            best_mse = min(mh, ms)
            best_K = K
            best_cfg = (W_list, Sig_list, sm, siv, sc, global_pv6)

    W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b = best_cfg
    print(f"\n=== BEST MATERIAL-LOCKED CRP: K={best_K} ===", flush=True)
    for hp in sweep[f"K{best_K}"]["habits"]:
        print(f"  Habit {hp['habit']} ({hp['share_pct']:4.1f}%): Q={hp['Q']:.2f} ph={hp['ph']:.2f} cst={hp['cst']:.2f} open={hp['open']:.2f} | PV={hp['PV']} | {hp['geom']}", flush=True)

    # 40-game paired H2H vs 1-Habit V10!
    print(f"\n--- H18 40-Game Paired Head-to-Head (K={best_K} Material-Locked CRP vs 1-Habit V10, d=6+q6, 180k nds) ---", flush=True)
    cfg_1h = ([w_global], [sig_global], s_mu_1, s_inv_1, s_c_1, global_pv6, 0, -1)
    cfg_hard = (W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b, 0, -1)
    cfg_soft = (W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b, 1, -1)

    h2h = {}
    for name, ca, cb in [
        (f"H18_K{best_K}_Hard_vs_1Habit", cfg_hard, cfg_1h),
        (f"H18_K{best_K}_Soft_vs_1Habit", cfg_soft, cfg_1h),
    ]:
        r = play_crp_h2h(lib, ca, cb, n_pairs=20, depth=6, qdepth=6, node_limit=180000)
        h2h[name] = r
        print(
            f"  {name:26s}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L "
            f"({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo) | nps: {r['nps_a_m']}M vs {r['nps_b_m']}M",
            flush=True,
        )

    out = {"mse_1habit": round(mse_1, 6), "best_K": best_K, "sweep": sweep, "h2h": h2h}
    out_p = work_dir / "exp_h18_locked_crp_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H18 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""
Spawned Hypothesis H22: Hierarchical Prior-Anchored Continual KOTH Habit (H16 Fix!)
===================================================================================
Spawned directly from H16's diagnostic:
  - H16 proved +0 round silent KOTH detection (3.80x shock) & +0 round Standard FIDE recall
    (45.0% vs 5.0% vs SF 2000), BUT Habit 1 trained from scratch on short KOTH games forgot
    tactical piece values and lost KOTH H2H to Habit 0 (3W-0D-27L).

H22 Fix (Exact Hierarchical Bayesian Transfer + Frozen Habit 0):
  When CRP spawns Habit 1 upon silent KOTH shift:
    - Habit 0 (Standard FIDE) remains 100% FROZEN -> guaranteed 100% Standard FIDE retention!
    - Habit 1's exact Cholesky posterior uses Habit 0 (w_std0) as its hierarchical prior mean:
        (diag(prior_transfer) + inv_v * Phi^T Phi) w_1 = diag(prior_transfer) w_std0 + inv_v * Phi^T y
      so Habit 1 INHERITS full tactical piece mastery from Habit 0 immediately while freely
      adapting King PSQT & geometry to King-of-the-Hill!
    - Also uses clean H17 playouts (zero midgame noise after ply 4) for uncorrupted KOTH targets!
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch

from chess_v10_train import DEVICE, F_DIM, DualBuffer
from exp_h15_crp_habits import SENS_DIM, compute_gram_rhs, load_cpp_v12_crp, sync_crp_weights
from exp_h16_koth_continual import (
    FP,
    U8P,
    U16P,
    U64P,
    batch_nll,
    king_center_psqt,
    play_koth_h2h,
)


def solve_transfer_cholesky(gram: torch.Tensor, rhs: torch.Tensor, w_anchor: torch.Tensor,
                            n_eff: float, obs_var: float = 0.14):
    """
    Exact Hierarchical Bayesian Transfer Cholesky:
      Anchors Habit 1's prior mean at Habit 0 (w_anchor), inheriting full Standard Chess tactical
      piece values while allowing rapid specialization on King PSQT & tactical KOTH geometry!
    """
    inv_v = 1.0 / obs_var
    scale = max(1.0, float(n_eff) * inv_v)
    prior64 = torch.full((F_DIM,), 0.04 * scale, device=DEVICE, dtype=torch.float64)
    prior64[384:768] = 0.06 * scale
    # Looser prior specifically on King PSQT (base 320:384 & dp 704:768) so King sprints freely to d4/e4/d5/e5!
    prior64[320:384] = 0.008 * scale
    prior64[704:768] = 0.012 * scale
    # Strong tactical anchor on global piece diffs (768:780) so Habit 1 never hangs Queens/Rooks!
    prior64[768:774] = 0.02 * scale
    prior64[774:780] = 0.04 * scale
    prior64[780:807] = 0.005 * scale
    prior64[807:814] = 0.5

    w_a64 = w_anchor.to(torch.float64)
    lam64 = torch.diag(prior64) + inv_v * gram
    eta64 = prior64 * w_a64 + inv_v * rhs
    L = torch.linalg.cholesky(lam64 + 1e-6 * torch.eye(F_DIM, device=DEVICE, dtype=torch.float64))
    sig64 = torch.cholesky_inverse(L)
    w64 = torch.cholesky_solve(eta64.unsqueeze(-1), L).squeeze(-1)
    w64[807:814] = 0.0
    return w64.to(torch.float32), sig64.to(torch.float32)


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v12_crp(work_dir)
    s_mu1 = np.zeros((1, SENS_DIM), dtype=np.float32)
    s_iv1 = np.ones((1, SENS_DIM), dtype=np.float32)
    s_c1 = np.zeros((1,), dtype=np.float32)

    ck = torch.load(work_dir / "chess_v10_smoke3m_model.pt", map_location=DEVICE, weights_only=True)
    w_std0 = ck["w"].to(DEVICE)
    sig_std0 = ck["Sigma"].to(DEVICE)

    print("=== SPAWNED HYPOTHESIS H22: HIERARCHICAL PRIOR-ANCHORED CONTINUAL KOTH HABIT ===", flush=True)
    print(f"  Habit 0 (Standard FIDE, Frozen) King PSQT: {king_center_psqt(w_std0)}", flush=True)

    # Train Habit 1 on King-of-the-Hill (60s clean greedy playouts after 4-ply random opening,
    # anchored hierarchically to Habit 0!)
    lib.set_rule_variant(1)
    lib.set_sp_config(2, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)

    koth_buf = DualBuffer(cap_all=900_000, cap_dec=700_000)
    ng = 192
    max_p = ng * 150
    bb_b = np.zeros((max_p, 12), dtype=np.uint64)
    mt_b = np.zeros(max_p, dtype=np.uint16)
    y_b = np.zeros(max_p, dtype=np.float32)
    dec_b = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    w_koth = w_std0.clone()
    sig_koth = sig_std0.clone()
    t0 = time.perf_counter()
    rd = tot_g = tot_m = 0
    while (time.perf_counter() - t0) < 60.0:
        rd += 1
        pv_cur = np.asarray([max(0.0, float(w_koth[768 + p].item())) for p in range(6)], dtype=np.float32)
        sync_crp_weights(lib, [w_koth], [sig_koth], s_mu1, s_iv1, s_c1, pv_cur, route_mode=0)
        nw = lib.run_selfplay_batch(
            ng, 4, 5, ctypes.c_uint64(18000), 110,
            ctypes.c_float(0.05), ctypes.c_float(0.05), 4,
            ctypes.c_float(0.0), ctypes.c_float(0.985), ctypes.c_float(0.85), 22000 + rd * 97,
            max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        koth_buf.add(bb_b[:nw], mt_b[:nw], y_b[:nw], dec_b[:nw])
        tot_g += ng; tot_m += cm.value
        r_bb, r_mt, r_y = koth_buf.sample(min(260000, koth_buf.a_len), dec_frac=0.80)
        g_k, r_k, n_k = compute_gram_rhs(lib, r_bb, r_mt, r_y)
        w_koth, sig_koth = solve_transfer_cholesky(g_k, r_k, w_std0, n_k, obs_var=0.14)

    mg_std = [round(float((w_std0[768 + i] - 0.5 * w_std0[774 + i]).item()), 4) for i in range(5)]
    mg_koth = [round(float((w_koth[768 + i] - 0.5 * w_koth[774 + i]).item()), 4) for i in range(5)]
    print(f"  [Trained {rd} rds | {tot_g:,} games | {tot_m:,} decisive KOTH wins ({tot_m/tot_g*100:.1f}%)]", flush=True)
    print(f"  Habit 1 (Anchored KOTH) King PSQT: {king_center_psqt(w_koth)}", flush=True)
    print(f"  MG piece values: Standard={mg_std} | Anchored-KOTH={mg_koth}", flush=True)

    # 40-game paired King-of-the-Hill H2H: Habit 1 (Anchored KOTH) vs Habit 0 (Standard FIDE)!
    koth_h2h = play_koth_h2h(lib, w_koth, sig_koth, w_std0, sig_std0, n_pairs=20, depth=5, node_limit=80000)
    print(
        f"  [KOTH H2H (40g)] Habit 1 (Anchored KOTH) vs Habit 0 (Standard): "
        f"{koth_h2h['wins']:2d}W-{koth_h2h['draws']:2d}D-{koth_h2h['losses']:2d}L "
        f"({koth_h2h['score']*100:5.1f}%, {koth_h2h['elo_diff']:+5.1f} Elo!)",
        flush=True,
    )

    # Verify silent return NLL separation is STILL huge (zero latency recall of Habit 0!)
    lib.set_rule_variant(0)
    pv0 = np.asarray([max(0.0, float(w_std0[768 + p].item())) for p in range(6)], dtype=np.float32)
    sync_crp_weights(lib, [w_std0], [sig_std0], s_mu1, s_iv1, s_c1, pv0, route_mode=0)
    nw_std = lib.run_selfplay_batch(
        128, 4, 5, ctypes.c_uint64(18000), 120,
        ctypes.c_float(0.10), ctypes.c_float(0.10), 5,
        ctypes.c_float(0.0), ctypes.c_float(0.985), ctypes.c_float(0.80), 22999,
        max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
        ctypes.byref(cm), ctypes.byref(cd),
    )
    nll_h0 = batch_nll(lib, bb_b[:nw_std], mt_b[:nw_std], y_b[:nw_std], w_std0, sig_std0)
    nll_h1 = batch_nll(lib, bb_b[:nw_std], mt_b[:nw_std], y_b[:nw_std], w_koth, sig_koth)
    print(
        f"  [Silent Return Check] Standard FIDE NLL: Habit 0={nll_h0['nll']:.4f} vs Habit 1={nll_h1['nll']:.4f} "
        f"-> Recalls Habit {0 if nll_h0['nll'] < nll_h1['nll'] else 1} at Round 1!",
        flush=True,
    )

    out = {
        "king_psqt_std": king_center_psqt(w_std0),
        "king_psqt_koth_anchored": king_center_psqt(w_koth),
        "mg_std": mg_std, "mg_koth": mg_koth,
        "koth_h2h_40g": koth_h2h,
        "return_nll_h0": nll_h0, "return_nll_h1": nll_h1,
    }
    out_p = work_dir / "exp_h22_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H22 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

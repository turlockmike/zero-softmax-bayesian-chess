"""
Spawned Hypothesis H19: Root-Locked Bayesian Responsibility Multi-Habit Search
==============================================================================
Spawned directly from H15 (-241 Elo) -> H18 (-98 Elo, +4.89% unseen Val MSE!):
  Hypothesis: Even with Material-Locked habits (H18), switching habits MID-TREE across
  captures inside negamax/qsearch causes static-eval jumps that corrupt standing-pat,
  futility/RFP margins, and alpha-beta cutoffs!

  Fix (Root-Locked Bayesian Posterior Blending — ZERO mid-tree discontinuity, ZERO leaf cost!):
    At the root of each move, compute exact Gaussian Mixture posterior responsibility
    r_h = P(h | s_root) over the K CRP specialist habits, and form ONE coherent search
    evaluator for that move's entire alpha-beta tree:
        w_eff(root) = sum_h P(h | s_root) * w_h
    (plus also test Hard Root Habit w_{h*(root)} AND test both H18 Material-Locked &
     H15 Unconstrained habits under Root-Locked search!)
"""

import ctypes
import json
import math
import time
from pathlib import Path

import chess
import numpy as np
import torch

from chess_v10_train import DEVICE, F_DIM, OPENING_SUITE
from exp_h15_crp_habits import (
    FP,
    SENS_DIM,
    U64P,
    compute_gram_rhs,
    compute_sensory10,
    discover_crp_habits,
    fit_sensory_gaussians,
    load_cpp_v12_crp,
    sensory_loglik_matrix,
    solve_cholesky_head,
    sync_crp_weights,
)
from exp_h18_locked_crp import discover_locked_crp_habits, fit_structural_gaussians


def play_root_locked_h2h(lib, w_1h, sig_1h, pv_1h,
                         W_list, Sig_list, s_mu, s_inv, s_c,
                         soft_blend: bool = True, n_pairs: int = 20, depth: int = 6, node_limit: int = 180000):
    """40-game paired H2H: Root-Locked K-Habit (Hard or Soft w_eff) vs 1-Habit V10."""
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    lib.set_rule_variant(0)
    s_mu1 = np.zeros((1, SENS_DIM), dtype=np.float32)
    s_iv1 = np.ones((1, SENS_DIM), dtype=np.float32)
    s_c1 = np.zeros((1,), dtype=np.float32)
    W_stack = torch.stack(W_list, dim=0)  # [K, F_DIM]
    S_stack = torch.stack(Sig_list, dim=0)

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for a_white in (True, False):
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 300:
                is_a = (b.turn == chess.WHITE) == a_white
                if is_a:
                    # Compute exact sensory vector s_root at ROOT ONLY!
                    bb1 = np.zeros((1, 12), dtype=np.uint64); mt1 = ctypes.c_uint16()
                    lib.pack_fen_12(b.fen().encode(), 0, bb1.ctypes.data_as(U64P), ctypes.byref(mt1))
                    s_root = compute_sensory10(lib, bb1, np.asarray([mt1.value], dtype=np.uint16))
                    ll = sensory_loglik_matrix(s_root, s_mu, s_inv, s_c)[0]
                    if soft_blend:
                        ex = np.exp(np.clip(ll - ll.max(), -30.0, 0.0))
                        probs = ex / max(ex.sum(), 1e-12)
                        pt = torch.from_numpy(probs.astype(np.float32)).to(DEVICE)
                        w_eff = (pt[:, None] * W_stack).sum(dim=0)
                        s_eff = (pt[:, None, None] * S_stack).sum(dim=0)
                    else:
                        h_star = int(np.argmax(ll))
                        w_eff = W_list[h_star]
                        s_eff = Sig_list[h_star]
                    sync_crp_weights(lib, [w_eff], [s_eff], s_mu1, s_iv1, s_c1, pv_1h, route_mode=0)
                else:
                    sync_crp_weights(lib, [w_1h], [sig_1h], s_mu1, s_iv1, s_c1, pv_1h, route_mode=0)

                h_arr = np.asarray(hashes, dtype=np.uint64)
                lib.search_best_move_smp(
                    b.fen().encode(), depth, 6, ctypes.c_uint64(node_limit), 1,
                    ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
                    h_arr.ctypes.data_as(U64P), len(h_arr),
                    uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
                )
                uci = uci_buf.value.decode()
                mv = chess.Move.from_uci(uci) if uci else next(iter(b.legal_moves))
                if mv not in b.legal_moves:
                    mv = next(iter(b.legal_moves))
                b.push(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))

            res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and a_white) or (res == "0-1" and not a_white):
                wins_a += 1
            else:
                losses_a += 1

    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v12_crp(work_dir)
    z = np.load(work_dir / "tmp_h15_d5_dataset.npz")
    bb_tr, mt_tr, y_tr = z["bb_tr"], z["mt_tr"], z["y_tr"]
    s_tr = compute_sensory10(lib, bb_tr, mt_tr)

    print("=== SPAWNED HYPOTHESIS H19: ROOT-LOCKED MULTI-HABIT BAYESIAN CRP (ZERO MID-TREE SWITCHING!) ===", flush=True)
    gram_g, rhs_g, neff_g = compute_gram_rhs(lib, bb_tr, mt_tr, y_tr)
    w_global, sig_global = solve_cholesky_head(gram_g, rhs_g, neff_g, obs_var=0.14)
    pv_g = np.asarray([max(0.0, float(w_global[768 + p].item())) for p in range(6)], dtype=np.float32)

    # Fit H18 Material-Locked K=4 AND ultra-clean K=2 (Opening/Mid vs Endgame/Queenless!)
    W_k4, S_k4, sm_k4, siv_k4, sc_k4, _ = discover_locked_crp_habits(
        lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target=4, var_floor=0.035, reg_mult=2.5, em_iters=3
    )
    W_k2, S_k2, sm_k2, siv_k2, sc_k2, _ = discover_locked_crp_habits(
        lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target=2, var_floor=0.035, reg_mult=2.5, em_iters=3
    )
    # Also test strong regularization (reg_mult=15.0) K=4 to check if PSQT residual noise caused the gap!
    W_k4_reg, S_k4_reg, sm_k4r, siv_k4r, sc_k4r, _ = discover_locked_crp_habits(
        lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target=4, var_floor=0.035, reg_mult=15.0, em_iters=3
    )

    results = {}
    for label, Wl, Sl, sm, siv, sc, soft in [
        ("RootLocked_K4_Soft", W_k4, S_k4, sm_k4, siv_k4, sc_k4, True),
        ("RootLocked_K4_Hard", W_k4, S_k4, sm_k4, siv_k4, sc_k4, False),
        ("RootLocked_K2_Soft", W_k2, S_k2, sm_k2, siv_k2, sc_k2, True),
        ("RootLocked_K4_HiReg_Soft", W_k4_reg, S_k4_reg, sm_k4r, siv_k4r, sc_k4r, True),
    ]:
        r = play_root_locked_h2h(lib, w_global, sig_global, pv_g, Wl, Sl, sm, siv, sc, soft_blend=soft, n_pairs=20, depth=6, node_limit=180000)
        results[label] = r
        print(f"  [{label:24s}] vs 1-Habit V10 (40g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)", flush=True)

    out_p = work_dir / "exp_h19_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved H19 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

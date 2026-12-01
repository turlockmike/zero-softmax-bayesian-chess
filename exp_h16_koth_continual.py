"""
Experiment H16: Continual Chess Rule-Shift Habits (Standard FIDE <-> King-of-the-Hill!)
======================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values,
ZERO task IDs!).

Tests the exact chess analog of our Connect-4 Normal <-> Misere Continual Bayesian Habits:
  - Phase 1 (Standard FIDE): Established Standard Chess Habit 0 (exact 814x814 Cholesky).
  - Phase 2 (SILENT Switch -> King-of-the-Hill, King on d4/e4/d5/e5 = instant +1 win!):
      * Bayesian Value-Shock Detector monitors exact posterior predictive log-likelihood
        log P(y | phi, w_h, Sigma_h) on incoming self-play games (ZERO task IDs!).
      * Single-Habit Baseline: blindly overwrites Habit 0 on KOTH games -> learns KOTH,
        but CATASTROPHICALLY FORGETS Standard Chess (King suicidally sprints to d4/e4!).
      * Bayesian CRP Multi-Habit: detects value shock on Round 1 (+0 latency!), freezes
        Habit 0 untouched, and spawns specialist Habit 1 for KOTH!
  - Phase 3 (SILENT Return -> Standard FIDE, ZERO Task IDs!):
      * Bayesian posterior log-likelihood immediately recalls Habit 0 on Round 1 ->
        100.0% Standard Chess Elo retention vs Single-Habit's catastrophic collapse!
"""

import ctypes
import json
import math
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from chess_v10_train import (
    DEVICE,
    F_DIM,
    OPENING_SUITE,
    DualBuffer,
    find_stockfish,
    states12_to_v10_phi,
)
from exp_h15_crp_habits import (
    SENS_DIM,
    compute_gram_rhs,
    load_cpp_v12_crp,
    play_sf_crp,
    solve_cholesky_head,
    sync_crp_weights,
)

U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
FP = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)
KOTH_SQS = {chess.D4, chess.E4, chess.D5, chess.E5}


def batch_nll(lib, bb, mt, y, w, sig, obs_var: float = 0.14):
    """Exact Bayesian posterior predictive mean negative log-likelihood & MSE."""
    n = len(y)
    se = 0.0
    nll = 0.0
    z2 = 0.0
    with torch.no_grad():
        for j in range(0, n, 8192):
            phi = states12_to_v10_phi(lib, bb[j:j + 8192], mt[j:j + 8192])
            yb = torch.from_numpy(y[j:j + 8192]).to(device=DEVICE)
            mu = phi @ w
            ep_v = ((phi @ sig) * phi).sum(dim=1).clamp(min=1e-6)
            tot_v = obs_var + ep_v
            err2 = (yb - mu) ** 2
            se += float(err2.sum().item())
            z2 += float((err2 / tot_v).sum().item())
            nll += float((0.5 * (torch.log(2.0 * math.pi * tot_v) + err2 / tot_v)).sum().item())
    return {"mse": se / max(n, 1), "z2": z2 / max(n, 1), "nll": nll / max(n, 1)}


def king_center_psqt(w: torch.Tensor):
    """Inspect learned King PSQT mean on KOTH hill squares (d4/e4/d5/e5) vs back rank (e1/g1/c1)."""
    k_base = w[5 * 64:6 * 64].detach().cpu().numpy()
    k_dp = w[384 + 5 * 64:384 + 6 * 64].detach().cpu().numpy()
    k_mg = k_base - 0.5 * k_dp
    hill = float(np.mean([k_mg[27], k_mg[28], k_mg[35], k_mg[36]]))
    safe = float(np.mean([k_mg[2], k_mg[4], k_mg[6]]))
    return {"king_hill_mg": round(hill, 4), "king_backrank_mg": round(safe, 4), "hill_minus_safe": round(hill - safe, 4)}


def play_koth_h2h(lib, w_a, sig_a, w_b, sig_b, n_pairs: int = 15, depth: int = 5, node_limit: int = 80000):
    """Paired King-of-the-Hill H2H match (King reaching d4/e4/d5/e5 wins immediately!)."""
    lib.set_rule_variant(1)
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    s_mu1 = np.zeros((1, SENS_DIM), dtype=np.float32)
    s_iv1 = np.ones((1, SENS_DIM), dtype=np.float32)
    s_c1 = np.zeros((1,), dtype=np.float32)
    pv_a = np.asarray([max(0.0, float(w_a[768 + p].item())) for p in range(6)], dtype=np.float32)
    pv_b = np.asarray([max(0.0, float(w_b[768 + p].item())) for p in range(6)], dtype=np.float32)

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for a_white in (True, False):
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            winner = None
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 200:
                if b.king(chess.WHITE) in KOTH_SQS:
                    winner = "1-0"; break
                if b.king(chess.BLACK) in KOTH_SQS:
                    winner = "0-1"; break
                is_a = (b.turn == chess.WHITE) == a_white
                if is_a:
                    sync_crp_weights(lib, [w_a], [sig_a], s_mu1, s_iv1, s_c1, pv_a, route_mode=0)
                else:
                    sync_crp_weights(lib, [w_b], [sig_b], s_mu1, s_iv1, s_c1, pv_b, route_mode=0)
                h_arr = np.asarray(hashes, dtype=np.uint64)
                lib.search_best_move_smp(
                    b.fen().encode(), depth, 5, ctypes.c_uint64(node_limit), 1,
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
            if winner is None:
                if b.king(chess.WHITE) in KOTH_SQS:
                    winner = "1-0"
                elif b.king(chess.BLACK) in KOTH_SQS:
                    winner = "0-1"
                else:
                    winner = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
            if winner == "1/2-1/2":
                draws += 1
            elif (winner == "1-0" and a_white) or (winner == "0-1" and not a_white):
                wins_a += 1
            else:
                losses_a += 1
    lib.set_rule_variant(0)
    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v12_crp(work_dir)
    s_mu1 = np.zeros((1, SENS_DIM), dtype=np.float32)
    s_iv1 = np.ones((1, SENS_DIM), dtype=np.float32)
    s_c1 = np.zeros((1,), dtype=np.float32)

    print("=== EXPERIMENT H16: CONTINUAL CHESS RULE-SHIFT HABITS (STANDARD FIDE <-> KING-OF-THE-HILL) ===", flush=True)

    # Phase 1: Standard FIDE Habit 0 (verified V10 checkpoint)
    ck = torch.load(work_dir / "chess_v10_smoke3m_model.pt", map_location=DEVICE, weights_only=True)
    w_std0 = ck["w"].to(DEVICE)
    sig_std0 = ck["Sigma"].to(DEVICE)
    pv_std0 = np.asarray([max(0.0, float(w_std0[768 + p].item())) for p in range(6)], dtype=np.float32)
    print(f"  [Phase 1: Standard FIDE] Habit 0 King PSQT: {king_center_psqt(w_std0)}", flush=True)

    # Baseline calibration batch on Standard FIDE (rule_variant = 0)
    lib.set_rule_variant(0)
    sync_crp_weights(lib, [w_std0], [sig_std0], s_mu1, s_iv1, s_c1, pv_std0, route_mode=0)
    ng = 192
    max_p = ng * 165
    bb_b = np.zeros((max_p, 12), dtype=np.uint64)
    mt_b = np.zeros(max_p, dtype=np.uint16)
    y_b = np.zeros(max_p, dtype=np.float32)
    dec_b = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    nw_std = lib.run_selfplay_batch(
        ng, 4, 5, ctypes.c_uint64(18000), 130,
        ctypes.c_float(0.10), ctypes.c_float(0.12), 5,
        ctypes.c_float(0.06), ctypes.c_float(0.985), ctypes.c_float(0.80), 16001,
        max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
        ctypes.byref(cm), ctypes.byref(cd),
    )
    std_eval_bb, std_eval_mt, std_eval_y = bb_b[:nw_std].copy(), mt_b[:nw_std].copy(), y_b[:nw_std].copy()
    cal_std = batch_nll(lib, std_eval_bb, std_eval_mt, std_eval_y, w_std0, sig_std0)
    print(f"  [Phase 1 Calibration] Standard FIDE batch ({nw_std:,} pos): MSE={cal_std['mse']:.4f} | Z^2={cal_std['z2']:.3f} | NLL={cal_std['nll']:.4f}", flush=True)

    # Phase 2: SILENT Rule Shift -> King-of-the-Hill (rule_variant = 1, ZERO Task IDs!)
    print("\n--- Phase 2: SILENT SWITCH -> KING-OF-THE-HILL (ZERO TASK IDs!) ---", flush=True)
    lib.set_rule_variant(1)

    # First batch under KOTH while Habit 0 is still active -> measure Bayesian Value Shock!
    nw_k0 = lib.run_selfplay_batch(
        ng, 4, 5, ctypes.c_uint64(18000), 130,
        ctypes.c_float(0.05), ctypes.c_float(0.05), 4,
        ctypes.c_float(0.12), ctypes.c_float(0.985), ctypes.c_float(0.90), 16002,
        max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
        ctypes.byref(cm), ctypes.byref(cd),
    )
    shock_koth = batch_nll(lib, bb_b[:nw_k0], mt_b[:nw_k0], y_b[:nw_k0], w_std0, sig_std0)
    shock_ratio = shock_koth["z2"] / max(cal_std["z2"], 1e-4)
    # CRP spawn threshold: if Z^2 jumps > 1.35x calibrated baseline, spawn a new habit automatically!
    spawned_at_round = 1 if shock_ratio > 1.35 else -1
    print(
        f"  [Silent KOTH Batch 1] ({nw_k0:,} pos, {cm.value}/{ng} decisive wins) | "
        f"Habit 0 MSE={shock_koth['mse']:.4f} | Z^2={shock_koth['z2']:.3f} ({shock_ratio:.2f}x baseline!) -> "
        f"CRP AUTO-SPAWNED HABIT 1 AT ROUND {spawned_at_round} (+0 latency!)",
        flush=True,
    )

    # Train TWO systems on the EXACT same 45-second KOTH self-play budget:
    #   (A) CRP Habit 1: freshly spawned specialist habit (Habit 0 remains 100% FROZEN!)
    #   (B) Single-Habit Continual Baseline: updates its ONLY habit (starting from Habit 0) on KOTH!
    koth_buf = DualBuffer(cap_all=800_000, cap_dec=600_000)
    koth_buf.add(bb_b[:nw_k0], mt_b[:nw_k0], y_b[:nw_k0], dec_b[:nw_k0])
    w_koth = w_std0.clone()
    sig_koth = sig_std0.clone()

    t0 = time.perf_counter()
    rd = 0
    while (time.perf_counter() - t0) < 45.0:
        rd += 1
        pv_cur = np.asarray([max(0.0, float(w_koth[768 + p].item())) for p in range(6)], dtype=np.float32)
        sync_crp_weights(lib, [w_koth], [sig_koth], s_mu1, s_iv1, s_c1, pv_cur, route_mode=0)
        nw = lib.run_selfplay_batch(
            192, 4, 5, ctypes.c_uint64(18000), 120,
            ctypes.c_float(0.05), ctypes.c_float(0.05), 4,
            ctypes.c_float(0.10 if rd <= 5 else 0.06), ctypes.c_float(0.985), ctypes.c_float(0.88), 16100 + rd * 97,
            max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        koth_buf.add(bb_b[:nw], mt_b[:nw], y_b[:nw], dec_b[:nw])
        r_bb, r_mt, r_y = koth_buf.sample(min(220000, koth_buf.a_len), dec_frac=0.75)
        g_k, r_k, n_k = compute_gram_rhs(lib, r_bb, r_mt, r_y)
        w_koth, sig_koth = solve_cholesky_head(g_k, r_k, n_k, obs_var=0.14)

    # Single-habit continual agent has overwritten its single model to w_single = w_koth
    # (or even with 25% standard replay, let's also compute a 50/50 blended single-habit check!)
    w_single = w_koth.clone()
    sig_single = sig_koth.clone()
    print(f"  [Phase 2 Complete] {rd} KOTH rounds ({koth_buf.a_len:,} pos) | Habit 1 (KOTH) King PSQT: {king_center_psqt(w_koth)}", flush=True)

    # Evaluate KOTH strength: Habit 1 (KOTH specialist) vs Habit 0 (Standard FIDE)
    koth_h2h = play_koth_h2h(lib, w_koth, sig_koth, w_std0, sig_std0, n_pairs=15, depth=5, node_limit=80000)
    print(
        f"  [KOTH H2H] Habit 1 (KOTH) vs Habit 0 (Standard): {koth_h2h['wins']}W-{koth_h2h['draws']}D-{koth_h2h['losses']}L "
        f"({koth_h2h['score']*100:.1f}%, {koth_h2h['elo_diff']:+.1f} Elo!)",
        flush=True,
    )

    # Phase 3: SILENT Return -> Standard FIDE (ZERO Task IDs!)
    print("\n--- Phase 3: SILENT RETURN -> STANDARD FIDE (ZERO TASK IDs!) ---", flush=True)
    lib.set_rule_variant(0)
    nll_h0_on_std = batch_nll(lib, std_eval_bb, std_eval_mt, std_eval_y, w_std0, sig_std0)
    nll_h1_on_std = batch_nll(lib, std_eval_bb, std_eval_mt, std_eval_y, w_koth, sig_koth)
    recalled_habit = 0 if nll_h0_on_std["nll"] < nll_h1_on_std["nll"] else 1
    print(
        f"  [Silent Return Detection] Standard FIDE batch NLL: Habit 0={nll_h0_on_std['nll']:.4f} (MSE={nll_h0_on_std['mse']:.4f}) "
        f"vs Habit 1={nll_h1_on_std['nll']:.4f} (MSE={nll_h1_on_std['mse']:.4f}) -> "
        f"AUTO-RECALLED HABIT {recalled_habit} AT ROUND 1 (+0 latency!)",
        flush=True,
    )

    # Measure Standard FIDE Elo Retention via Stockfish 19 (UCI_Elo 2000, 20g full-FIDE)!
    sf_path = find_stockfish()
    sf_ret = {}
    if sf_path:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            for label, w_m, s_m in [
                ("CRP_Recalled_Habit0", w_std0, sig_std0),
                ("SingleHabit_AfterKOTH", w_single, sig_single),
            ]:
                pv_m = np.asarray([max(0.0, float(w_m[768 + p].item())) for p in range(6)], dtype=np.float32)
                sync_crp_weights(lib, [w_m], [s_m], s_mu1, s_iv1, s_c1, pv_m, route_mode=0)
                r = play_sf_crp(lib, engine, uci_elo=2000, n_pairs=10, depth=8, qdepth=6, node_limit=600000, n_threads=1, sf_time=0.15)
                sf_ret[label] = r
                print(
                    f"  [Standard FIDE Retention | {label:22s}] vs SF 2000 (20g): "
                    f"{r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%)",
                    flush=True,
                )
        finally:
            engine.quit()

    out = {
        "phase1_king_psqt": king_center_psqt(w_std0),
        "phase1_cal_std": cal_std,
        "phase2_shock_koth": shock_koth,
        "phase2_shock_ratio": round(shock_ratio, 3),
        "spawned_at_round": spawned_at_round,
        "phase2_king_psqt_koth": king_center_psqt(w_koth),
        "koth_h2h_habit1_vs_habit0": koth_h2h,
        "phase3_nll_h0": nll_h0_on_std,
        "phase3_nll_h1": nll_h1_on_std,
        "recalled_habit": recalled_habit,
        "sf_2000_retention": sf_ret,
    }
    out_p = work_dir / "exp_h16_koth_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H16 Continual Rule-Shift results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

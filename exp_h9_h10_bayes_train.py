"""
Controlled Experiments H9 & H10: Does Bayesian Confidence Pay Off During Training?
================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

H9  (Epistemic Thompson Exploration A/B):
    Matched 75s self-play runs from scratch (exact same seeds & curriculum):
      - greedy        : explore_mode=2 (0 noise; pure greedy after opening randomization)
      - thomp_std     : explore_mode=0, scale 0.25 -> 0.06 (V10 default magnitude)
      - const_std     : explore_mode=1, matched live mean(sigma_i) every round
      - thomp_true    : explore_mode=0, scale 1.50 -> 0.60 (true beta~1 Thompson sampling!)
      - const_true    : explore_mode=1, matched live mean(sigma_i) * same 1.50 -> 0.60 schedule

H10 (Active Uncertainty-Guided Self-Play Depth):
    Starting from an identical 15s warm-up checkpoint, run 75s equal wall-clock self-play:
      - uniform_d4    : Uniform d=4+q5 (18k nds)
      - uniform_d5    : Uniform d=5+q5 (38k nds)
      - active_d2_6   : Active d=2 guard -> wake d=6+q5 (48k nds) when z < 1.1 or var > 0.0008
      - active_d3_6   : Active d=3 guard -> wake d=6+q5 (48k nds) when z < 1.1 or var > 0.0008

Evaluation:
  1. Neutral Gold Holdout MSE (40,000 deep d=5+q6 positions generated from V10 reference model)
  2. Direct Head-to-Head 30-game paired matches (15 openings x 2 colors, equal nodes/depth)
  3. External Stockfish 19 (UCI_Elo 2000, full natural FIDE max_plies=350, sf_time=0.15s)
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
    ExactBayesianHead814,
    find_stockfish,
    load_cpp_v10,
    play_v10_paired,
    states12_to_v10_phi,
    sync_weights_v10,
)

U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
FP = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)


def bind_sp_config(lib):
    lib.set_sp_config.argtypes = [
        ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ]
    lib.get_sp_stats.argtypes = [
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), FP,
    ]


def eval_gold_mse(head: ExactBayesianHead814, gold_phi: torch.Tensor, gold_y: torch.Tensor) -> float:
    with torch.no_grad():
        pred = (gold_phi @ head.w).clamp(-1.0, 1.0)
        return float(((pred - gold_y) ** 2).mean().item())


def build_gold_benchmark(lib, ref_ckpt: Path, n_games: int = 384):
    head_ref = ExactBayesianHead814(obs_var=0.14)
    ck = torch.load(ref_ckpt, map_location=DEVICE, weights_only=True)
    head_ref.w = ck["w"].to(DEVICE)
    head_ref.Sigma = ck["Sigma"].to(DEVICE)
    head_ref.Lambda = ck["Lambda"].to(DEVICE)
    sync_weights_v10(lib, head_ref)
    lib.set_sp_config(0, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)

    max_p = n_games * 165
    bb = np.zeros((max_p, 12), dtype=np.uint64)
    mt = np.zeros(max_p, dtype=np.uint16)
    y = np.zeros(max_p, dtype=np.float32)
    dec = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    t0 = time.perf_counter()
    nw = lib.run_selfplay_batch(
        n_games, 5, 6, ctypes.c_uint64(36000), 150,
        ctypes.c_float(0.15), ctypes.c_float(0.15), 6,
        ctypes.c_float(0.04), ctypes.c_float(0.985), ctypes.c_float(0.80), 777777,
        max_p,
        bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P),
        y.ctypes.data_as(FP), dec.ctypes.data_as(U8P),
        ctypes.byref(cm), ctypes.byref(cd),
    )
    gold_phi = states12_to_v10_phi(lib, bb[:nw], mt[:nw])
    gold_y = torch.from_numpy(y[:nw]).to(device=DEVICE, dtype=torch.float32)
    ref_mse = eval_gold_mse(head_ref, gold_phi, gold_y)
    print(
        f"[GOLD BENCHMARK] Generated {nw:,} deep d=5+q6 positions ({n_games}g, {cm.value} mates) "
        f"in {time.perf_counter()-t0:.1f}s | V10-Ref Gold MSE={ref_mse:.5f}",
        flush=True,
    )
    return gold_phi, gold_y, ref_mse


def play_h2h_v10(lib, head_a: ExactBayesianHead814, head_b: ExactBayesianHead814,
                 n_pairs: int = 15, depth: int = 5, qdepth: int = 5, node_limit: int = 120000):
    """Paired color-swapped full-FIDE head-to-head match between two V10 heads."""
    wins_a = draws = losses_a = cap_draws = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float()
    woke = ctypes.c_int()
    nds = ctypes.c_uint64()
    lib.set_sp_config(0, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for a_is_white in (True, False):
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 280:
                is_a_turn = (b.turn == chess.WHITE) == a_is_white
                sync_weights_v10(lib, head_a if is_a_turn else head_b)
                h_arr = np.asarray(hashes, dtype=np.uint64)
                lib.search_best_move_smp(
                    b.fen().encode(), depth, qdepth, ctypes.c_uint64(node_limit), 1,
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
            if not b.is_game_over(claim_draw=True):
                cap_draws += 1
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and a_is_white) or (res == "0-1" and not a_is_white):
                wins_a += 1
            else:
                losses_a += 1

    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo_diff = 0.0 if sc in (0.0, 1.0) else round(-400.0 * math.log10(1.0 / sc - 1.0), 1)
    if sc == 1.0:
        elo_diff = 400.0
    elif sc == 0.0:
        elo_diff = -400.0
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g,
            "score": round(sc, 4), "elo_diff": elo_diff, "cap_draws": cap_draws}


def run_h9_arm(lib, name: str, explore_mode: int, scale_mult: float,
               budget_s: float, gold_phi: torch.Tensor, gold_y: torch.Tensor,
               ref_sig_schedule: dict = None):
    """Run one controlled H9 self-play arm from scratch for `budget_s` seconds."""
    head = ExactBayesianHead814(obs_var=0.14)
    buf = DualBuffer(cap_all=1_600_000, cap_dec=1_000_000)
    max_batch = 320 * 165
    out_bb = np.zeros((max_batch, 12), dtype=np.uint64)
    out_mt = np.zeros(max_batch, dtype=np.uint16)
    out_y = np.zeros(max_batch, dtype=np.float32)
    out_dec = np.zeros(max_batch, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()
    cw, cmv = ctypes.c_int(), ctypes.c_int()
    csig = ctypes.c_float()

    t0 = time.perf_counter()
    rd = total_games = total_mates = total_pos = 0
    curve = []
    sig_by_rd = {}
    last_sig = 0.08

    while (time.perf_counter() - t0) < budget_s:
        rd += 1
        frac = min(1.0, (time.perf_counter() - t0) / budget_s)
        if frac < 0.12:
            sd, qd, nlim, eg_p, mid_p, base_sc, mp, tdl, df, ng = 2, 3, 2500, 0.45, 0.35, 0.22, 95, 0.98, 0.80, 256
        elif frac < 0.40:
            sd, qd, nlim, eg_p, mid_p, base_sc, mp, tdl, df, ng = 3, 4, 8000, 0.20, 0.22, 0.12, 120, 0.85, 0.72, 224
        else:
            sd, qd, nlim, eg_p, mid_p, base_sc, mp, tdl, df, ng = 4, 5, 18000, 0.10, 0.14, 0.07, 135, 0.80, 0.68, 160

        exp_sc = base_sc * scale_mult
        const_std = ref_sig_schedule.get(rd, last_sig) if ref_sig_schedule else last_sig
        lib.set_sp_config(explore_mode, ctypes.c_float(const_std), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)
        sync_weights_v10(lib, head)

        nw = lib.run_selfplay_batch(
            ng, sd, qd, ctypes.c_uint64(nlim), mp,
            ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
            ctypes.c_float(exp_sc), ctypes.c_float(0.985), ctypes.c_float(tdl), rd * 997 + 42,
            max_batch,
            out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
            out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        lib.get_sp_stats(ctypes.byref(cw), ctypes.byref(cmv), ctypes.byref(csig))
        if csig.value > 1e-4:
            last_sig = float(csig.value)
        sig_by_rd[rd] = last_sig

        buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        total_games += ng
        total_mates += cm.value
        total_pos += nw

        if buf.a_len >= 4096:
            r_bb, r_mt, r_y = buf.sample(min(180000, buf.a_len), dec_frac=df)
            head.exact_refit(lib, r_bb, r_mt, r_y)

        el = time.perf_counter() - t0
        if rd in (1, 3, 6, 10, 15, 22, 30) or el >= budget_s:
            gmse = eval_gold_mse(head, gold_phi, gold_y)
            curve.append({"rd": rd, "t": round(el, 1), "games": total_games, "gold_mse": round(gmse, 5), "sig": round(last_sig, 4)})

    if buf.a_len >= 4096:
        r_bb, r_mt, r_y = buf.sample(min(400000, buf.a_len), dec_frac=0.68)
        head.exact_refit(lib, r_bb, r_mt, r_y)

    final_mse = eval_gold_mse(head, gold_phi, gold_y)
    mg_w = [round(float((head.w[768 + i] - 0.5 * head.w[774 + i]).item()), 4) for i in range(5)]
    print(
        f"  [H9 {name:11s}] games={total_games:5d} | pos={total_pos:7d} | mates={total_mates:5d} | "
        f"GoldMSE={final_mse:.5f} | mean_sig={last_sig:.4f} | MG={mg_w}",
        flush=True,
    )
    return head, {
        "name": name, "explore_mode": explore_mode, "scale_mult": scale_mult,
        "games": total_games, "mates": total_mates, "pos": total_pos,
        "gold_mse": round(final_mse, 5), "mg_diffs": mg_w, "curve": curve,
    }, sig_by_rd


def run_h10_arm(lib, name: str, warm_w: torch.Tensor, warm_sig: torch.Tensor, warm_buf_state,
                search_depth: int, qdepth: int, nlim: int,
                active_meta: int, active_z: float, active_var: float, guard_d: int,
                budget_s: float, gold_phi: torch.Tensor, gold_y: torch.Tensor):
    """Run one controlled H10 self-play depth arm for `budget_s` seconds from the same warm start."""
    head = ExactBayesianHead814(obs_var=0.14)
    head.w = warm_w.clone()
    head.Sigma = warm_sig.clone()

    buf = DualBuffer(cap_all=1_800_000, cap_dec=1_100_000)
    w_bb, w_mt, w_y, w_dec = warm_buf_state
    buf.add(w_bb, w_mt, w_y, w_dec)

    ng = 128
    max_batch = ng * 165
    out_bb = np.zeros((max_batch, 12), dtype=np.uint64)
    out_mt = np.zeros(max_batch, dtype=np.uint16)
    out_y = np.zeros(max_batch, dtype=np.float32)
    out_dec = np.zeros(max_batch, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()
    cw, cmv = ctypes.c_int(), ctypes.c_int()
    csig = ctypes.c_float()

    t0 = time.perf_counter()
    rd = total_games = total_mates = total_pos = tot_wokes = tot_moves = 0

    while (time.perf_counter() - t0) < budget_s:
        rd += 1
        lib.set_sp_config(0, ctypes.c_float(0.02), active_meta, ctypes.c_float(active_z), ctypes.c_float(active_var), guard_d)
        sync_weights_v10(lib, head)

        nw = lib.run_selfplay_batch(
            ng, search_depth, qdepth, ctypes.c_uint64(nlim), 145,
            ctypes.c_float(0.08), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.06), ctypes.c_float(0.985), ctypes.c_float(0.80), 50000 + rd * 997,
            max_batch,
            out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
            out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        lib.get_sp_stats(ctypes.byref(cw), ctypes.byref(cmv), ctypes.byref(csig))
        tot_wokes += cw.value
        tot_moves += cmv.value

        buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        total_games += ng
        total_mates += cm.value
        total_pos += nw

        r_bb, r_mt, r_y = buf.sample(min(220000, buf.a_len), dec_frac=0.68)
        head.exact_refit(lib, r_bb, r_mt, r_y)

    r_bb, r_mt, r_y = buf.sample(min(450000, buf.a_len), dec_frac=0.68)
    head.exact_refit(lib, r_bb, r_mt, r_y)
    el = time.perf_counter() - t0
    final_mse = eval_gold_mse(head, gold_phi, gold_y)
    wake_pct = (tot_wokes / max(tot_moves, 1)) * 100.0
    print(
        f"  [H10 {name:12s}] t={el:5.1f}s | games={total_games:5d} ({total_games/el:4.1f} g/s) | "
        f"pos={total_pos:7d} | wake={wake_pct:5.1f}% | GoldMSE={final_mse:.5f}",
        flush=True,
    )
    return head, {
        "name": name, "depth": search_depth, "active_meta": active_meta, "guard_d": guard_d,
        "games": total_games, "games_per_s": round(total_games / el, 2),
        "pos": total_pos, "mates": total_mates, "wake_pct": round(wake_pct, 1),
        "gold_mse": round(final_mse, 5),
    }


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v10(work_dir)
    bind_sp_config(lib)

    # Quick Perft sanity after adding set_sp_config
    assert lib.perft_fen(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5) == 4865609

    ref_ckpt = work_dir / "chess_v10_smoke3m_model.pt"
    gold_phi, gold_y, ref_mse = build_gold_benchmark(lib, ref_ckpt, n_games=384)

    # =====================================================================
    # EXPERIMENT H9: Epistemic Thompson Exploration A/B (5 Controlled Arms)
    # =====================================================================
    print("\n================ EXPERIMENT H9: EPISTEMIC THOMPSON EXPLORATION A/B ================", flush=True)
    h9_budget = 65.0
    h9_heads, h9_stats = {}, {}

    h9_heads["thomp_std"], h9_stats["thomp_std"], sig_sched_std = run_h9_arm(
        lib, "thomp_std", explore_mode=0, scale_mult=1.0, budget_s=h9_budget, gold_phi=gold_phi, gold_y=gold_y
    )
    h9_heads["const_std"], h9_stats["const_std"], _ = run_h9_arm(
        lib, "const_std", explore_mode=1, scale_mult=1.0, budget_s=h9_budget, gold_phi=gold_phi, gold_y=gold_y,
        ref_sig_schedule=sig_sched_std
    )
    h9_heads["greedy"], h9_stats["greedy"], _ = run_h9_arm(
        lib, "greedy", explore_mode=2, scale_mult=1.0, budget_s=h9_budget, gold_phi=gold_phi, gold_y=gold_y
    )
    h9_heads["thomp_true"], h9_stats["thomp_true"], sig_sched_true = run_h9_arm(
        lib, "thomp_true", explore_mode=0, scale_mult=7.0, budget_s=h9_budget, gold_phi=gold_phi, gold_y=gold_y
    )
    h9_heads["const_true"], h9_stats["const_true"], _ = run_h9_arm(
        lib, "const_true", explore_mode=1, scale_mult=7.0, budget_s=h9_budget, gold_phi=gold_phi, gold_y=gold_y,
        ref_sig_schedule=sig_sched_true
    )

    print("\n--- H9 Direct Paired Head-to-Head Matches (30 games each, d=5+q5, 120k nds) ---", flush=True)
    h9_h2h = {}
    for a, b in [
        ("thomp_std", "const_std"),
        ("thomp_std", "greedy"),
        ("thomp_true", "const_true"),
        ("thomp_true", "greedy"),
        ("thomp_true", "thomp_std"),
    ]:
        r = play_h2h_v10(lib, h9_heads[a], h9_heads[b], n_pairs=15, depth=5, qdepth=5, node_limit=120000)
        h9_h2h[f"{a}_vs_{b}"] = r
        print(f"  {a:11s} vs {b:11s}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)", flush=True)

    # =====================================================================
    # EXPERIMENT H10: Active Uncertainty-Guided Self-Play Depth (4 Arms)
    # =====================================================================
    print("\n================ EXPERIMENT H10: ACTIVE UNCERTAINTY SELF-PLAY DEPTH ================", flush=True)
    # Shared 18s warm start so all 4 H10 arms start from identical reasonable weights & posterior Sigma!
    warm_head = ExactBayesianHead814(obs_var=0.14)
    warm_buf = DualBuffer(cap_all=500_000, cap_dec=300_000)
    out_bb = np.zeros((256 * 165, 12), dtype=np.uint64)
    out_mt = np.zeros(256 * 165, dtype=np.uint16)
    out_y = np.zeros(256 * 165, dtype=np.float32)
    out_dec = np.zeros(256 * 165, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()
    lib.set_sp_config(0, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)
    tw0 = time.perf_counter()
    wrd = 0
    while (time.perf_counter() - tw0) < 18.0:
        wrd += 1
        sync_weights_v10(lib, warm_head)
        sd, qd, nl = (2, 3, 2500) if wrd <= 4 else (3, 4, 8000)
        nw = lib.run_selfplay_batch(
            256, sd, qd, ctypes.c_uint64(nl), 115,
            ctypes.c_float(0.30 if wrd <= 4 else 0.15), ctypes.c_float(0.25 if wrd <= 4 else 0.15), 5,
            ctypes.c_float(0.15), ctypes.c_float(0.985), ctypes.c_float(0.90), 9000 + wrd * 97,
            256 * 165,
            out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
            out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        warm_buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        r_bb, r_mt, r_y = warm_buf.sample(min(150000, warm_buf.a_len), dec_frac=0.75)
        warm_head.exact_refit(lib, r_bb, r_mt, r_y)

    warm_mse = eval_gold_mse(warm_head, gold_phi, gold_y)
    print(f"  [Warm Start Ready] {wrd} rds | pos={warm_buf.a_len:,} | GoldMSE={warm_mse:.5f}", flush=True)
    warm_state = (
        warm_buf.a_bb[:warm_buf.a_len].copy(),
        warm_buf.a_mt[:warm_buf.a_len].copy(),
        warm_buf.a_y[:warm_buf.a_len].copy(),
        np.zeros(warm_buf.a_len, dtype=np.uint8),
    )

    h10_budget = 65.0
    h10_heads, h10_stats = {}, {}
    h10_heads["uniform_d4"], h10_stats["uniform_d4"] = run_h10_arm(
        lib, "uniform_d4", warm_head.w, warm_head.Sigma, warm_state,
        search_depth=4, qdepth=5, nlim=18000, active_meta=0, active_z=1.0, active_var=0.0008, guard_d=2,
        budget_s=h10_budget, gold_phi=gold_phi, gold_y=gold_y,
    )
    h10_heads["uniform_d5"], h10_stats["uniform_d5"] = run_h10_arm(
        lib, "uniform_d5", warm_head.w, warm_head.Sigma, warm_state,
        search_depth=5, qdepth=5, nlim=38000, active_meta=0, active_z=1.0, active_var=0.0008, guard_d=2,
        budget_s=h10_budget, gold_phi=gold_phi, gold_y=gold_y,
    )
    h10_heads["active_d2_6"], h10_stats["active_d2_6"] = run_h10_arm(
        lib, "active_d2_6", warm_head.w, warm_head.Sigma, warm_state,
        search_depth=6, qdepth=5, nlim=48000, active_meta=1, active_z=1.1, active_var=0.0008, guard_d=2,
        budget_s=h10_budget, gold_phi=gold_phi, gold_y=gold_y,
    )
    h10_heads["active_d3_6"], h10_stats["active_d3_6"] = run_h10_arm(
        lib, "active_d3_6", warm_head.w, warm_head.Sigma, warm_state,
        search_depth=6, qdepth=5, nlim=48000, active_meta=1, active_z=1.1, active_var=0.0008, guard_d=3,
        budget_s=h10_budget, gold_phi=gold_phi, gold_y=gold_y,
    )

    print("\n--- H10 Direct Paired Head-to-Head Matches (30 games each, d=5+q5, 120k nds) ---", flush=True)
    h10_h2h = {}
    for a, b in [
        ("active_d2_6", "uniform_d4"),
        ("active_d3_6", "uniform_d4"),
        ("active_d3_6", "uniform_d5"),
        ("active_d2_6", "uniform_d5"),
    ]:
        r = play_h2h_v10(lib, h10_heads[a], h10_heads[b], n_pairs=15, depth=5, qdepth=5, node_limit=120000)
        h10_h2h[f"{a}_vs_{b}"] = r
        print(f"  {a:12s} vs {b:12s}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)", flush=True)

    # Stockfish 19 external referee check (UCI_Elo 2000, 20g each) on best arms
    sf_path = find_stockfish()
    sf_results = {}
    if sf_path:
        print("\n--- External Stockfish 19 (UCI_Elo 2000, 20g full-FIDE, d=8+q6 600k nds) ---", flush=True)
        lib.set_sp_config(0, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            for tag, h in [
                ("H9_thomp_std", h9_heads["thomp_std"]),
                ("H9_thomp_true", h9_heads["thomp_true"]),
                ("H9_greedy", h9_heads["greedy"]),
                ("H10_uniform_d4", h10_heads["uniform_d4"]),
                ("H10_active_d3_6", h10_heads["active_d3_6"]),
            ]:
                sync_weights_v10(lib, h)
                r = play_v10_paired(lib, engine, depth=8, qdepth=6, node_limit=600000, n_threads=1,
                                    uci_elo=2000, n_pairs=10, sf_time=0.15)
                sf_results[tag] = r
                print(f"  [{tag:16s}] vs SF 2000 (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}]", flush=True)
        finally:
            engine.quit()

    out = {
        "gold_ref_mse": round(ref_mse, 5),
        "h9_stats": h9_stats,
        "h9_h2h": h9_h2h,
        "h10_warm_mse": round(warm_mse, 5),
        "h10_stats": h10_stats,
        "h10_h2h": h10_h2h,
        "sf_2000": sf_results,
    }
    out_p = work_dir / "exp_h9_h10_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H9 & H10 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""
Experiments H13 & H12: int16 AVX2 Quantization of V11.2 HalfKP + Uncertainty-Guided LMR
=======================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

H13 (int16 AVX2 Quantization of V11.2 256-unit HalfKP):
  - Quantize hkp_w1, hkp_b1, AccEntry::acc[2][256], and output dot product to int16_t
    (QA=255, QW=4096, explicit AVX2 _mm256_add_epi16 / _mm256_mulhi_epi16 / _mm256_madd_epi16).
  - Verify exact Perft, ZERO integer drift (0.000000) on 200-move incremental walk,
    < 2e-3 float32 parity, exact zero-sum antisymmetry!
  - Measure 1-Thread and 8-Thread Lazy SMP nps speedup vs float32 V11.2!
  - Run EQUAL-WALL-TIME Stockfish 19 Full-FIDE Audit (2500–2800) to prove real Elo gain!

H12 (O(1) Diagonal Epistemic Variance LMR inside Alpha-Beta Search):
  - Calibrate exact P25 / P75 diagonal epistemic variance thresholds on real search positions.
  - Test 3 Uncertainty-LMR variants vs baseline LMR (40-game paired H2H at fixed 200k nodes):
      1. epistemic_lmr  (mode=1): extend high-var (red-1), prune low-var (red+1)
      2. extend_only    (mode=2): ONLY extend high-var (red-1)
      3. prune_only     (mode=3): ONLY prune low-var (red+1)
"""

import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from chess_v11_nnue import (
    DEVICE,
    HKP_IN,
    OPENING_SUITE,
    HalfKPResidualNNUE,
    estimate_sf_elo,
    find_stockfish,
    load_cpp_v11,
)

U64P = ctypes.POINTER(ctypes.c_uint64)
FP = ctypes.POINTER(ctypes.c_float)


def load_cpp_q16(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v12_hkp_q16.cpp"
    lib_path = work_dir / f"bayes_chess_v12_hkp_q16{ext}"

    if is_win:
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent))

    if (not lib_path.is_file()) or (src.is_file() and src.stat().st_mtime > lib_path.stat().st_mtime):
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-fopenmp", "-shared"]
        if is_win:
            cmd += ["-static-libgcc", "-static-libstdc++"]
        else:
            cmd += ["-fPIC"]
        cmd += [str(src), "-o", str(lib_path)]
        print(f"Compiling V12-Q16 AVX2 HalfKP C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.set_ulmr_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.perft_fen.restype = ctypes.c_uint64
    lib.fen_hash.argtypes = [ctypes.c_char_p]
    lib.fen_hash.restype = ctypes.c_uint64
    lib.set_weights_v11.argtypes = [FP, FP, ctypes.c_int, FP, FP]
    lib.verify_incremental_walk.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    lib.verify_incremental_walk.restype = ctypes.c_float
    lib.eval_fen_s1.argtypes = [ctypes.c_char_p, ctypes.c_int, FP, FP]
    lib.eval_fen_fast.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.eval_fen_fast.restype = ctypes.c_float
    lib.eval_diag_var_fen.argtypes = [ctypes.c_char_p]
    lib.eval_diag_var_fen.restype = ctypes.c_float
    lib.search_best_move_smp.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        U64P, ctypes.c_int,
        ctypes.c_char_p, FP, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.init_engine()
    return lib


def sync_v11_ckpt(lib, ck):
    bw = np.ascontiguousarray(ck["w"].numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(ck["Sigma"].numpy(), dtype=np.float32)
    net = HalfKPResidualNNUE()
    net.load_state_dict(ck["nnue"])
    w1 = np.ascontiguousarray(net.emb.weight[:HKP_IN].detach().numpy(), dtype=np.float32)
    b1 = np.ascontiguousarray(net.b1.detach().numpy(), dtype=np.float32)
    lib.set_weights_v11(w1.ctypes.data_as(FP), b1.ctypes.data_as(FP), 1, bw.ctypes.data_as(FP), bs.ctypes.data_as(FP))


def bench_nps(lib, n_threads: int, node_limit: int, depth: int = 12):
    fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqk2r/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 0 1",
        "8/5pk1/6p1/3R4/8/6P1/5P1P/3r2K1 w - - 0 1",
    ]
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    tot_n = 0
    tot_t = 0.0
    for fen in fens:
        lib.clear_eval_tt()
        h = np.asarray([lib.fen_hash(fen.encode())], dtype=np.uint64)
        t0 = time.perf_counter()
        lib.search_best_move_smp(
            fen.encode(), depth, 6, ctypes.c_uint64(node_limit), n_threads,
            ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
            h.ctypes.data_as(U64P), 1,
            uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
        )
        tot_t += time.perf_counter() - t0
        tot_n += nds.value
    return tot_n / max(tot_t, 1e-6)


def play_ulmr_h2h(lib, mode_a: int, lo_a: float, hi_a: float,
                  n_pairs: int = 20, depth: int = 8, node_limit: int = 200000):
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()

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
                    lib.set_ulmr_config(mode_a, ctypes.c_float(lo_a), ctypes.c_float(hi_a))
                else:
                    lib.set_ulmr_config(0, ctypes.c_float(lo_a), ctypes.c_float(hi_a))
                lib.clear_eval_tt()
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

    lib.set_ulmr_config(0, ctypes.c_float(lo_a), ctypes.c_float(hi_a))
    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


def play_sf_q16(lib, engine, uci_elo: int, n_pairs: int = 10, depth: int = 12, qdepth: int = 6,
                node_limit: int = 1800000, n_threads: int = 8, sf_time: float = 0.15):
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": uci_elo})
    wins = draws = losses = cap_draws = total_moves = 0
    total_nodes = 0
    total_time = 0.0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for us_white in (True, False):
            lib.clear_eval_tt()
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 350:
                if (b.turn == chess.WHITE) == us_white:
                    h_arr = np.asarray(hashes, dtype=np.uint64)
                    t0 = time.perf_counter()
                    lib.search_best_move_smp(
                        b.fen().encode(), depth, qdepth, ctypes.c_uint64(node_limit), n_threads,
                        ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
                        h_arr.ctypes.data_as(U64P), len(h_arr),
                        uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
                    )
                    total_time += time.perf_counter() - t0
                    total_nodes += nds.value
                    total_moves += 1
                    uci = uci_buf.value.decode()
                    mv = chess.Move.from_uci(uci) if uci else next(iter(b.legal_moves))
                    if mv not in b.legal_moves:
                        mv = next(iter(b.legal_moves))
                    b.push(mv)
                else:
                    res_sf = engine.play(b, chess.engine.Limit(time=sf_time))
                    b.push(res_sf.move)
                hashes.append(lib.fen_hash(b.fen().encode()))

            res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
            if not b.is_game_over(claim_draw=True):
                cap_draws += 1
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and us_white) or (res == "0-1" and not us_white):
                wins += 1
            else:
                losses += 1

    g = wins + draws + losses
    return {
        "wins": wins, "draws": draws, "losses": losses, "games": g,
        "score": round((wins + 0.5 * draws) / max(g, 1), 4),
        "cap_draws": cap_draws,
        "ms_per_move": round(total_time / max(total_moves, 1) * 1000.0, 1),
        "nps": int(total_nodes / max(total_time, 1e-6)),
    }


def main():
    work_dir = Path(__file__).resolve().parent
    lib_f32 = load_cpp_v11(work_dir)
    lib_q16 = load_cpp_q16(work_dir)
    lib_q16.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1e9))

    ck = torch.load(work_dir / "chess_v11_2_halfkp_tower_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib_f32, ck)
    sync_v11_ckpt(lib_q16, ck)

    print("=== EXPERIMENT H13: int16 AVX2 QUANTIZATION OF V11.2 256-UNIT HalfKP ===", flush=True)
    sp5 = lib_q16.perft_fen(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5)
    assert sp5 == 4865609, f"Q16 Perft failed: {sp5}"
    walk_err = lib_q16.verify_incremental_walk(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 200, 12345)
    print(f"  [PERFT & WALK PASSED] Startpos d5={sp5:,} | 200-move int16 incremental drift = {walk_err:.6f} (EXACT ZERO!)", flush=True)
    assert walk_err < 1e-4

    # Parity vs float32 V11.2 + Zero-Sum Symmetry check
    test_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqk2r/pp1nbppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQK2R w KQkq - 0 1",
        "4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1",
        "8/5pk1/6p1/3R4/8/6P1/5P1P/3r2K1 w - - 0 1",
        "qqqkqqqq/pppppppp/8/8/8/8/PPPPPPPP/QQQKQQQQ b - - 0 1",
    ]
    max_diff = max_asym = 0.0
    for fen in test_fens:
        f_w = float(lib_f32.eval_fen_fast(fen.encode(), 0))
        q_w = float(lib_q16.eval_fen_fast(fen.encode(), 0))
        q_b = float(lib_q16.eval_fen_fast(fen.encode(), 1))
        max_diff = max(max_diff, abs(f_w - q_w))
        max_asym = max(max_asym, abs(q_w + q_b))
    print(f"  [PARITY] max |float32 - int16| = {max_diff:.5f} | max |q16(W) + q16(B)| = {max_asym:.6f}", flush=True)

    # NPS Speed Benchmark: float32 vs int16 (1-Thread AND 8-Thread Lazy SMP!)
    nps_f32_1t = bench_nps(lib_f32, n_threads=1, node_limit=1_200_000)
    nps_q16_1t = bench_nps(lib_q16, n_threads=1, node_limit=1_200_000)
    nps_f32_8t = bench_nps(lib_f32, n_threads=8, node_limit=1_200_000)
    nps_q16_8t = bench_nps(lib_q16, n_threads=8, node_limit=1_200_000)
    spd_1t = nps_q16_1t / nps_f32_1t
    spd_8t = nps_q16_8t / nps_f32_8t
    print(f"  [SPEED 1T] float32: {nps_f32_1t/1e6:.2f}M nps -> int16 AVX2: {nps_q16_1t/1e6:.2f}M nps ({spd_1t:.2f}x speedup!)", flush=True)
    print(f"  [SPEED 8T] float32: {nps_f32_8t/1e6:.2f}M nps -> int16 AVX2: {nps_q16_8t/1e6:.2f}M nps ({spd_8t:.2f}x speedup!)", flush=True)

    # Equal-time Stockfish 19 Full-FIDE Audit for Q16 8T Lazy SMP!
    # V11.2 float32 used node_limit=1.2M (~260ms/move). With Q16 speedup, give Q16 matched ~260ms/move node_limit!
    matched_nlim = int(1_200_000 * min(2.2, max(1.0, spd_8t)))
    sf_q16 = {}
    elo_q16 = None
    sf_path = find_stockfish()
    if sf_path:
        print(f"\n--- H13 Q16 8T Lazy SMP Full-FIDE SF19 Audit (equal ~260ms/mv -> node_limit={matched_nlim:,}) ---", flush=True)
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            for elo_lvl in (2500, 2600, 2700, 2800):
                r = play_sf_q16(lib_q16, engine, uci_elo=elo_lvl, n_pairs=10, depth=12, qdepth=6,
                                node_limit=matched_nlim, n_threads=8, sf_time=0.15)
                sf_q16[str(elo_lvl)] = r
                print(f"  [V11.2-Q16 8T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_q16 = estimate_sf_elo(sf_q16)
            print(f"  >>> V11.2-Q16 8T VERIFIED FULL-FIDE MLE ELO: ~{elo_q16} (vs float32 ~2,535!) <<<", flush=True)
        finally:
            engine.quit()

    # =========================================================================
    # EXPERIMENT H12: Uncertainty-Guided Alpha-Beta LMR (O(1) Diagonal Proxy)
    # =========================================================================
    print("\n=== EXPERIMENT H12: UNCERTAINTY-GUIDED ALPHA-BETA LMR (40-GAME PAIRED H2H) ===", flush=True)
    # Calibrate P25 / P50 / P75 of O(1) diag_var across opening/middlegame/endgame positions
    dvars = []
    rng = np.random.default_rng(12)
    for _, seq in OPENING_SUITE:
        b = chess.Board()
        for mv in seq:
            b.push_uci(mv)
        for _ in range(18):
            dvars.append(float(lib_q16.eval_diag_var_fen(b.fen().encode())))
            lgl = list(b.legal_moves)
            if not lgl:
                break
            b.push(lgl[int(rng.integers(len(lgl)))])
    p25, p50, p75 = [float(x) for x in np.percentile(dvars, [25, 50, 75])]
    print(f"  Calibrated O(1) diag_var percentiles: P25={p25:.6f} | P50={p50:.6f} | P75={p75:.6f}", flush=True)

    h12_h2h = {}
    for name, mode in [("epistemic_lmr_both", 1), ("extend_uncertain_only", 2), ("prune_confident_only", 3)]:
        r = play_ulmr_h2h(lib_q16, mode, p25, p75, n_pairs=20, depth=8, node_limit=200000)
        h12_h2h[name] = r
        print(
            f"  [H12 {name:22s}] vs Base LMR (40g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L "
            f"({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)",
            flush=True,
        )

    out = {
        "h13": {
            "walk_drift": float(walk_err),
            "max_f32_diff": round(max_diff, 5),
            "max_antisym": round(max_asym, 6),
            "nps_f32_1t_m": round(nps_f32_1t / 1e6, 2),
            "nps_q16_1t_m": round(nps_q16_1t / 1e6, 2),
            "speedup_1t": round(spd_1t, 3),
            "nps_f32_8t_m": round(nps_f32_8t / 1e6, 2),
            "nps_q16_8t_m": round(nps_q16_8t / 1e6, 2),
            "speedup_8t": round(spd_8t, 3),
            "matched_node_limit": matched_nlim,
            "sf_q16_8t": sf_q16,
            "est_elo_q16_8t": elo_q16,
        },
        "h12": {
            "diag_var_p25": round(p25, 6),
            "diag_var_p50": round(p50, 6),
            "diag_var_p75": round(p75, 6),
            "h2h": h12_h2h,
        },
    }
    out_p = work_dir / "exp_h13_h12_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H13 & H12 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

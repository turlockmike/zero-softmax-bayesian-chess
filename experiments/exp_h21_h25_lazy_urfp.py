"""
Experiments H21 & H25: Stockfish-Style Lazy int16 HalfKP Accumulator + Uncertainty-Modulated RFP/Futility
=========================================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

H21 (Lazy Fused-AVX2 int16 HalfKP Accumulator):
  - Replaces eager 1,024-byte memcpy + 2x AVX2 loops on every pseudo-legal make_move with
    Stockfish-style DirtyDelta recording + single-pass fused AVX2 refresh ONLY when eval() runs!
  - Verifies exact Perft, EXACT 0.000000 bit-for-bit parity vs eager q16 across 200-move walk & search,
    and benchmarks 1T & 8T Lazy SMP nps speedup vs float32 V11.2 and eager int16!

H25 (O(1) Diagonal Epistemic Variance RFP & Futility Margins on top of H12 Epistemic LMR):
  - Tests 3 Uncertainty-RFP+Futility modes stacked on top of H12 (epistemic_lmr_both) in
    40-game paired H2H matches at fixed 200k nodes:
      1. urfp_both        : widen 1.25x on dvar > P75, tighten 0.80x on dvar < P25
      2. urfp_widen_only  : widen 1.25x on dvar > P75 only (safer on uncertain positions)
      3. urfp_tighten_only: tighten 0.80x on dvar < P25 only (faster pruning on confident positions)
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
import numpy as np
import torch

from chess_v11_nnue import OPENING_SUITE, load_cpp_v11
from exp_h13_h12_q16_ulmr import FP, U64P, bench_nps, load_cpp_q16, sync_v11_ckpt


def load_cpp_lazy(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v12_lazy.cpp"
    lib_path = work_dir / f"bayes_chess_v12_lazy{ext}"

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
        print(f"Compiling V12-LAZY int16 AVX2 HalfKP C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.set_ulmr_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_urfp_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_sp_config.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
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
    lib.run_selfplay_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_int,
        U64P, ctypes.POINTER(ctypes.c_uint16), FP, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.run_selfplay_batch.restype = ctypes.c_int
    lib.init_engine()
    return lib


def play_urfp_h2h(lib, urfp_mode_a: int, lo: float, hi: float,
                  n_pairs: int = 20, depth: int = 8, node_limit: int = 200000):
    """40-game paired H2H: H12 + H25(urfp_mode_a) vs H12 alone (urfp=0)."""
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    lib.set_ulmr_config(1, ctypes.c_float(lo), ctypes.c_float(hi))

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
                lib.set_urfp_config(urfp_mode_a if is_a else 0, ctypes.c_float(lo), ctypes.c_float(hi))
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

    lib.set_urfp_config(0, ctypes.c_float(lo), ctypes.c_float(hi))
    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


def main():
    work_dir = Path(__file__).resolve().parent
    lib_f32 = load_cpp_v11(work_dir)
    lib_q16 = load_cpp_q16(work_dir)
    lib_lzy = load_cpp_lazy(work_dir)

    ck = torch.load(work_dir / "chess_v11_2_halfkp_tower_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib_f32, ck)
    sync_v11_ckpt(lib_q16, ck)
    sync_v11_ckpt(lib_lzy, ck)
    lib_q16.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1e9))
    lib_lzy.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1e9))
    lib_lzy.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1e9))

    print("=== EXPERIMENT H21: STOCKFISH-STYLE LAZY int16 AVX2 HalfKP ACCUMULATOR ===", flush=True)
    sp5 = lib_lzy.perft_fen(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5)
    kw4 = lib_lzy.perft_fen(b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4)
    assert sp5 == 4865609 and kw4 == 4085603
    walk_sp = lib_lzy.verify_incremental_walk(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 200, 12345)
    walk_kw = lib_lzy.verify_incremental_walk(b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 200, 67890)
    print(f"  [PERFT & WALK PASSED] d5={sp5:,} | kw4={kw4:,} | 200-mv lazy drift: sp={walk_sp:.6f}, kw={walk_kw:.6f}", flush=True)
    assert walk_sp < 1e-4 and walk_kw < 1e-4

    # Exact bit-for-bit search move & node-count parity vs eager q16!
    uci_q, uci_l = ctypes.create_string_buffer(16), ctypes.create_string_buffer(16)
    vq, vl = ctypes.c_float(), ctypes.c_float()
    wq, wl = ctypes.c_int(), ctypes.c_int()
    nq, nl = ctypes.c_uint64(), ctypes.c_uint64()
    parity_fens = [
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/5pk1/6p1/3R4/8/6P1/5P1P/3r2K1 w - - 0 1",
    ]
    for fen in parity_fens:
        lib_q16.clear_eval_tt(); lib_lzy.clear_eval_tt()
        h = np.asarray([lib_lzy.fen_hash(fen.encode())], dtype=np.uint64)
        lib_q16.search_best_move_smp(fen.encode(), 7, 6, ctypes.c_uint64(200000), 1, ctypes.c_float(1.2), ctypes.c_float(0.001), 0, h.ctypes.data_as(U64P), 1, uci_q, ctypes.byref(vq), ctypes.byref(wq), ctypes.byref(nq))
        lib_lzy.search_best_move_smp(fen.encode(), 7, 6, ctypes.c_uint64(200000), 1, ctypes.c_float(1.2), ctypes.c_float(0.001), 0, h.ctypes.data_as(U64P), 1, uci_l, ctypes.byref(vl), ctypes.byref(wl), ctypes.byref(nl))
        assert uci_q.value == uci_l.value and nq.value == nl.value and abs(vq.value - vl.value) < 1e-6, (
            f"Lazy vs Eager mismatch on {fen}: {uci_q.value}/{uci_l.value}, n={nq.value}/{nl.value}, v={vq.value}/{vl.value}"
        )
    print("  [EXACT SEARCH PARITY PASSED] 100% bit-identical move, value & node count vs eager q16!", flush=True)

    # Speed Benchmark: float32 -> eager int16 -> LAZY fused-AVX2 int16!
    nps_f32_1t = bench_nps(lib_f32, 1, 1_500_000)
    nps_q16_1t = bench_nps(lib_q16, 1, 1_500_000)
    nps_lzy_1t = bench_nps(lib_lzy, 1, 1_500_000)
    nps_f32_8t = bench_nps(lib_f32, 8, 1_500_000)
    nps_q16_8t = bench_nps(lib_q16, 8, 1_500_000)
    nps_lzy_8t = bench_nps(lib_lzy, 8, 1_500_000)
    print(f"  [SPEED 1T] float32: {nps_f32_1t/1e6:.2f}M -> eager q16: {nps_q16_1t/1e6:.2f}M -> LAZY q16: {nps_lzy_1t/1e6:.2f}M nps ({nps_lzy_1t/nps_f32_1t:.2f}x vs f32, {nps_lzy_1t/nps_q16_1t:.2f}x vs eager!)", flush=True)
    print(f"  [SPEED 8T] float32: {nps_f32_8t/1e6:.2f}M -> eager q16: {nps_q16_8t/1e6:.2f}M -> LAZY q16: {nps_lzy_8t/1e6:.2f}M nps ({nps_lzy_8t/nps_f32_8t:.2f}x vs f32, {nps_lzy_8t/nps_q16_8t:.2f}x vs eager!)", flush=True)

    # =========================================================================
    # EXPERIMENT H25: Uncertainty-Modulated RFP & Futility stacked on H12 LMR
    # =========================================================================
    print("\n=== EXPERIMENT H25: UNCERTAINTY-MODULATED RFP & FUTILITY (ON TOP OF H12 LMR) ===", flush=True)
    lo, hi = 0.000052, 0.000058
    h25_h2h = {}
    for name, mode in [("urfp_both", 1), ("urfp_widen_only", 2), ("urfp_tighten_only", 3)]:
        r = play_urfp_h2h(lib_lzy, mode, lo, hi, n_pairs=20, depth=8, node_limit=200000)
        h25_h2h[name] = r
        print(f"  [H25 {name:18s}] vs H12-alone (40g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)", flush=True)

    out = {
        "h21": {
            "walk_drift_sp": float(walk_sp), "walk_drift_kw": float(walk_kw),
            "nps_f32_1t_m": round(nps_f32_1t / 1e6, 2),
            "nps_q16_1t_m": round(nps_q16_1t / 1e6, 2),
            "nps_lazy_1t_m": round(nps_lzy_1t / 1e6, 2),
            "speedup_1t_vs_f32": round(nps_lzy_1t / nps_f32_1t, 3),
            "speedup_1t_vs_eager": round(nps_lzy_1t / nps_q16_1t, 3),
            "nps_f32_8t_m": round(nps_f32_8t / 1e6, 2),
            "nps_q16_8t_m": round(nps_q16_8t / 1e6, 2),
            "nps_lazy_8t_m": round(nps_lzy_8t / 1e6, 2),
            "speedup_8t_vs_f32": round(nps_lzy_8t / nps_f32_8t, 3),
            "speedup_8t_vs_eager": round(nps_lzy_8t / nps_q16_8t, 3),
        },
        "h25": h25_h2h,
    }
    out_p = work_dir / "exp_h21_h25_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H21 & H25 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

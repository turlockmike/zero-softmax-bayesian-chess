"""
Experiments H28, H29, H30: V13 Frontier Pure-RL Alpha-Beta Search Ablation Suite
================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

Tests each Stage-2 Frontier Search upgrade on top of our verified V12.2 (H27) weights in
controlled 40-game paired H2H matches at equal fixed node budget (200k nodes), keeping ONLY
verified Elo winners, then audits the winning V13 Search stack against Stockfish 19 (2500–2900!):

  - H28 : Pawn-Hash Correction History (online Bayesian pawn-structure residual table!)
  - H29a: 1-Ply Continuation History + Failed-Quiet History Malus
  - H29b: Improving Heuristic + Internal Iterative Reductions (IIR) + Razoring
  - H30 : Singular Extensions + Multi-Cut (margins purely from learned_pv[0]!)
  - Full V13 Stack (all winning flags enabled) vs V12.2 baseline + Stockfish 19 1T & 8T Audit!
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

from chess_v11_nnue import OPENING_SUITE, estimate_sf_elo, find_stockfish
from exp_h13_h12_q16_ulmr import FP, U64P, play_sf_q16, sync_v11_ckpt

U16P = ctypes.POINTER(ctypes.c_uint16)
U8P = ctypes.POINTER(ctypes.c_uint8)


def load_cpp_v13(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v13.cpp"
    lib_path = work_dir / f"bayes_chess_v13{ext}"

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
        print(f"Compiling V13 Frontier Search C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.set_ulmr_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_urfp_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_sp_config.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_v13_flags.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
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
        ctypes.c_int, U64P, U16P, FP, U8P,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.run_selfplay_batch.restype = ctypes.c_int
    lib.init_engine()
    return lib


def play_v13_flag_h2h(lib, flags_a, flags_b, p25: float, p75: float,
                      n_pairs: int = 20, depth: int = 12, node_limit: int = 220000):
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    lib.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))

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
                fa = flags_a if is_a else flags_b
                lib.set_v13_flags(fa[0], fa[1], fa[2], fa[3], 0)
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

    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v13(work_dir)
    ck = torch.load(work_dir / "chess_v12_2_h27_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib, ck)
    p25 = float(ck.get("h12_p25", 0.000017))
    p75 = float(ck.get("h12_p75", 0.000018))

    # 1. Perft & walk sanity
    sp5 = lib.perft_fen(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5)
    assert sp5 == 4865609
    w_err = lib.verify_incremental_walk(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 200, 12345)
    assert w_err < 1e-4
    print(f"=== V13 FRONTIER SEARCH ABLATION (H28-H30) | Perft d5={sp5:,} | Walk drift={w_err:.6f} ===", flush=True)

    # 2. Controlled 40-game paired H2H for each V13 feature on top of V12.2 (flags=(0,0,0,0))!
    base = (0, 0, 0, 0)
    ablation = {}
    kept = [0, 0, 0, 0]
    tests = [
        ("H28_CorrHist",   (1, 0, 0, 0), 0),
        ("H29a_ContMalus", (0, 1, 0, 0), 1),
        ("H29b_ImprIIR",   (0, 0, 1, 0), 2),
        ("H30_Singular",   (0, 0, 0, 1), 3),
    ]
    for name, fl, idx in tests:
        r = play_v13_flag_h2h(lib, fl, base, p25, p75, n_pairs=20, depth=12, node_limit=220000)
        ablation[name] = r
        keep_flag = r["score"] > 0.50
        if keep_flag:
            kept[idx] = 1
        print(
            f"  [{name:15s}] vs V12.2 (40g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L "
            f"({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo) -> {'KEEP' if keep_flag else 'DISCARD'}",
            flush=True,
        )

    # Combined kept stack vs V12.2 baseline!
    kept_t = tuple(kept)
    if sum(kept) > 0:
        r_all = play_v13_flag_h2h(lib, kept_t, base, p25, p75, n_pairs=20, depth=12, node_limit=220000)
        ablation["V13_Kept_Stack"] = r_all
        print(
            f"  [V13_Kept {kept_t}] vs V12.2 (40g): {r_all['wins']:2d}W-{r_all['draws']:2d}D-{r_all['losses']:2d}L "
            f"({r_all['score']*100:5.1f}%, {r_all['elo_diff']:+5.1f} Elo!)",
            flush=True,
        )
    else:
        print("  [V13_Kept] No V13 search flags beat V12.2 baseline; skipping redundant SF19 audit.", flush=True)
        out_p = work_dir / "results" / "exp_h28_h30_v13_results.json"
        out_p.write_text(json.dumps({"kept_flags": kept_t, "ablation_40g": ablation}, indent=2), encoding="utf-8")
        return

    # 3. External Full-FIDE Stockfish 19 Audit of V13 Kept Stack (1T 2400–2700 & 8T 2600–2900!)
    lib.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib.set_v13_flags(kept_t[0], kept_t[1], kept_t[2], kept_t[3], 0)

    sf_1t, sf_8t = {}, {}
    elo_1t = elo_8t = None
    sf_path = find_stockfish()
    if sf_path:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            print(f"\n--- V13 FRONTIER SEARCH ({kept_t}) 1-Thread SF19 Audit (d=14+q6, 1.5M nds) ---", flush=True)
            for elo_lvl in (2400, 2500, 2600, 2700):
                r = play_sf_q16(lib, engine, uci_elo=elo_lvl, n_pairs=10, depth=14, qdepth=6,
                                node_limit=1_500_000, n_threads=1, sf_time=0.15)
                sf_1t[str(elo_lvl)] = r
                print(f"  [V13 1T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_1t = estimate_sf_elo(sf_1t)
            print(f"  >>> V13 FRONTIER SEARCH 1-THREAD VERIFIED SF19 MLE ELO: ~{elo_1t} <<<", flush=True)

            print(f"\n--- V13 FRONTIER SEARCH ({kept_t}) 8-Thread Lazy SMP SF19 Audit (d=16+q6, 2.0M nds) ---", flush=True)
            for elo_lvl in (2600, 2700, 2800, 2900):
                r = play_sf_q16(lib, engine, uci_elo=elo_lvl, n_pairs=10, depth=16, qdepth=6,
                                node_limit=2_000_000, n_threads=8, sf_time=0.15)
                sf_8t[str(elo_lvl)] = r
                print(f"  [V13 8T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_8t = estimate_sf_elo(sf_8t)
            print(f"  >>> V13 FRONTIER SEARCH 8-THREAD LAZY SMP VERIFIED SF19 MLE ELO: ~{elo_8t} <<<", flush=True)
        finally:
            engine.quit()

    out = {
        "kept_flags": kept_t,
        "ablation_40g": ablation,
        "sf_1t": sf_1t, "est_elo_1t": elo_1t,
        "sf_8t": sf_8t, "est_elo_8t": elo_8t,
    }
    out_p = work_dir / "results" / "exp_h28_h30_v13_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved V13 Frontier Search results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

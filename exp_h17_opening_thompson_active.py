"""
Spawned Hypothesis H17: Opening-Only Epistemic Thompson + Pure Greedy Playouts + Active d=2->6
==============================================================================================
Spawned directly from H9's failure analysis:
  - H9 showed midgame exploration noise (ply >= 8) corrupts TD-Leaf targets (32% vs 57% mates,
    -160 to -260 Elo vs pure greedy), even though sigma_i-scaled noise beat matched constant noise.
  - H10 showed Bayesian Active Depth (d=2 guard -> wake d=6 on uncertain/close moves) beat
    uniform d=4 (+82.6 Elo) and uniform d=5 (+58.5 Elo) at equal wall-clock time.

H17 combines the two discoveries:
  1. Pure Greedy Playouts (explore_mode=2, ZERO midgame noise) -> baseline winner from H9.
  2. Opening-Only Epistemic Thompson (explore_mode=3: beta*sigma_i ONLY for ply<8, ZERO for ply>=8)
     -> seeks uncertain opening trees while keeping 100% uncorrupted midgame/endgame TD-Leaf targets!
  3. H17-Full: Opening-Only Epistemic Thompson + Active Bayesian Depth (d=2 guard -> wake d=6)!

All 3 arms run for identical 90s wall-clock from scratch, then face off in 40-game paired H2H
AND full-FIDE Stockfish 19 (2000, 2100, 2200)!
"""

import ctypes
import json
import time
from pathlib import Path

import chess.engine
import numpy as np
import torch

from chess_v10_train import (
    DEVICE,
    DualBuffer,
    ExactBayesianHead814,
    estimate_sf_elo,
    find_stockfish,
    load_cpp_v10,
    play_v10_paired,
    sync_weights_v10,
)
from exp_h9_h10_bayes_train import FP, U8P, U16P, U64P, bind_sp_config, play_h2h_v10


def run_h17_arm(lib, name: str, explore_mode: int, use_active_d26: bool, budget_s: float = 90.0):
    head = ExactBayesianHead814(obs_var=0.14)
    buf = DualBuffer(cap_all=1_800_000, cap_dec=1_200_000)
    max_batch = 320 * 165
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
        frac = min(1.0, (time.perf_counter() - t0) / budget_s)
        if frac < 0.10:
            sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, ng, act = 2, 3, 2500, 0.45, 0.35, 0.25, 95, 0.98, 0.80, 256, 0
        elif frac < 0.32:
            sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, ng, act = 3, 4, 8000, 0.20, 0.22, 0.16, 120, 0.85, 0.72, 224, 0
        else:
            if use_active_d26:
                sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, ng, act = 6, 5, 45000, 0.08, 0.12, 0.12, 140, 0.80, 0.68, 128, 1
            else:
                sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, ng, act = 4, 5, 18000, 0.08, 0.12, 0.12, 140, 0.80, 0.68, 160, 0

        lib.set_sp_config(explore_mode, ctypes.c_float(0.02), act, ctypes.c_float(1.1), ctypes.c_float(0.0008), 2)
        sync_weights_v10(lib, head)

        nw = lib.run_selfplay_batch(
            ng, sd, qd, ctypes.c_uint64(nlim), mp,
            ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
            ctypes.c_float(exp_sc), ctypes.c_float(0.985), ctypes.c_float(tdl), 17000 + rd * 997,
            max_batch,
            out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
            out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        lib.get_sp_stats(ctypes.byref(cw), ctypes.byref(cmv), ctypes.byref(csig))
        tot_wokes += cw.value; tot_moves += cmv.value
        buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        total_games += ng; total_mates += cm.value; total_pos += nw

        if buf.a_len >= 4096:
            r_bb, r_mt, r_y = buf.sample(min(200000, buf.a_len), dec_frac=df)
            head.exact_refit(lib, r_bb, r_mt, r_y)

    r_bb, r_mt, r_y = buf.sample(min(450000, buf.a_len), dec_frac=0.68)
    head.exact_refit(lib, r_bb, r_mt, r_y)
    el = time.perf_counter() - t0
    mate_pct = total_mates / max(total_games, 1) * 100.0
    wake_pct = tot_wokes / max(tot_moves, 1) * 100.0
    mg_w = [round(float((head.w[768 + i] - 0.5 * head.w[774 + i]).item()), 4) for i in range(5)]
    print(
        f"  [H17 {name:18s}] t={el:5.1f}s | games={total_games:5d} | mates={total_mates:5d} ({mate_pct:4.1f}%) | "
        f"wake={wake_pct:4.1f}% | MG={mg_w}",
        flush=True,
    )
    return head, {
        "name": name, "games": total_games, "mates": total_mates, "mate_pct": round(mate_pct, 1),
        "pos": total_pos, "wake_pct": round(wake_pct, 1), "mg_diffs": mg_w,
    }


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v10(work_dir)
    bind_sp_config(lib)

    print("=== SPAWNED HYPOTHESIS H17: OPENING-ONLY THOMPSON + GREEDY PLAYOUT + ACTIVE d=2->6 ===", flush=True)
    heads, stats = {}, {}
    heads["greedy_d4"], stats["greedy_d4"] = run_h17_arm(lib, "greedy_d4", explore_mode=2, use_active_d26=False, budget_s=90.0)
    heads["open_thomp_d4"], stats["open_thomp_d4"] = run_h17_arm(lib, "open_thomp_d4", explore_mode=3, use_active_d26=False, budget_s=90.0)
    heads["open_thomp_act26"], stats["open_thomp_act26"] = run_h17_arm(lib, "open_thomp_act26", explore_mode=3, use_active_d26=True, budget_s=90.0)

    print("\n--- H17 40-Game Paired Head-to-Head Matches (d=6+q5, 160k nds) ---", flush=True)
    h2h = {}
    for a, b in [
        ("open_thomp_d4", "greedy_d4"),
        ("open_thomp_act26", "greedy_d4"),
        ("open_thomp_act26", "open_thomp_d4"),
    ]:
        r = play_h2h_v10(lib, heads[a], heads[b], n_pairs=20, depth=6, qdepth=5, node_limit=160000)
        h2h[f"{a}_vs_{b}"] = r
        print(f"  {a:17s} vs {b:17s}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)", flush=True)

    sf_path = find_stockfish()
    sf = {}
    if sf_path:
        print("\n--- H17 External Stockfish 19 Full-FIDE Audit (2000–2200, 1T d=9+q6 900k nds) ---", flush=True)
        lib.set_sp_config(0, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            for name in ("greedy_d4", "open_thomp_d4", "open_thomp_act26"):
                sync_weights_v10(lib, heads[name])
                sf[name] = {}
                for elo_lvl in (2000, 2100, 2200):
                    r = play_v10_paired(lib, engine, depth=9, qdepth=6, node_limit=900000, n_threads=1,
                                        uci_elo=elo_lvl, n_pairs=10, sf_time=0.15)
                    sf[name][str(elo_lvl)] = r
                    print(f"  [{name:17s}] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}]", flush=True)
                sf[name]["mle_elo"] = estimate_sf_elo({k: v for k, v in sf[name].items() if isinstance(v, dict)})
                print(f"  >>> {name} (90s pure RL from scratch!) 1T Full-FIDE MLE Elo: ~{sf[name]['mle_elo']} <<<", flush=True)
        finally:
            engine.quit()

    out = {"stats": stats, "h2h": h2h, "sf_audit": sf}
    out_p = work_dir / "exp_h17_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H17 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

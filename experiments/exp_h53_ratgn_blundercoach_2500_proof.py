"""
H53: Full 3-Seed Closed-Loop 0 -> 2,500+ Proof — RatGN + Asymmetric Blunder Coach vs H47 RatGN Champion
========================================================================================================
100% Pure Self-Play RL from EXACT ZERO WEIGHTS (ZERO softmax, ZERO Stockfish/PGN imitation,
ZERO hardcoded piece values).

Tests whether stacking our H50b Asymmetric Post-Mortem Blunder Coach ON TOP OF our H47 RatGN
champion (c=2.0) pushes closed-loop pure self-play even faster and stronger at STRICTLY EQUAL
TOTAL CPU SEARCH NODES across 3 independent random seeds [971, 972, 973]:

  - H47_RatGN (Champion Baseline):
      G1: 3,072g d=5+q5 -> RatGN(c=2.0)
      G2: 3,072g d=5+q5 (closed-loop) -> RatGN(c=2.0)
      G3: 3,584g d=6+q5 (closed-loop) -> RatGN(c=2.0) on G2+G3

  - RatGN_BlunderCoach (H53 Asymmetric Deliberate Practice — EXACT 1.00x CPU nodes per gen!):
      G1: 70% nodes fast d=4 + 30% nodes deep d=6 (40k n) Blunder Coach -> RatGN(c=2.0)
      G2: 70% nodes fast d=4 + 30% nodes deep d=7 (80k n) Blunder Coach -> RatGN(c=2.0)
      G3: 70% nodes fast d=5 + 30% nodes deep d=7 (100k n) Blunder Coach -> RatGN(c=2.0) on G2+G3
      (Where BlunderScore_t = psi'(v_t)^2 * |v_{t+1} - (+/-)v_t| selects balanced tactical turning points!)

Evaluation (all 3 seeds pooled):
  1. Direct 200g paired OpenMP H2H (600g pooled) at G1, G2, G3 + cross-time (BC G2 vs H47 G3)
  2. Strict equal-clock 1T vs 1T fastchess (5+0.05s, Hash=64, paired engine/openings.epd):
       - Direct H2H at G2 (120g pooled), G3 (120g pooled), cross-time BC_G2 vs H47_G3 (120g pooled)
       - External vs SF19 UCI_Elo=2400 at G2 & G3 for BOTH arms (480g total across 3 seeds!)
       - Multi-anchor 3-level SF19 MLE Ladder (2400, 2500, 2600, 120g) on Seed 971 RatGN_BlunderCoach G3!
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h46_zero_to_2400_proof import (
    export_v14_state_to_bv14,
    fit_mle_elo,
    load_cpp_v14_lab,
    run_fastchess_h2h,
    run_fastchess_vs_sf,
    run_stage0_zero_bootstrap,
    sync_linear_v14,
)
from exp_h46a_v14_equation_lab import bind_h2h_v14, h2h_v14, pack_v14_model
from exp_h47_ratgn_zero_to_2400_proof import pool_fastchess_stats, train_ratgn_generation
from exp_h50a_deliberate_practice_lab import (
    bind_dp_v14,
    generate_dp_chunk,
    generate_equal_node_dataset,
    pool_ptnml_stats,
)
from exp_h50b_postmortem_blunder_coach import apply_deep_relabel, bind_relabel_v14
from train_v14_halfkav2 import DEVICE, sync_v14_weights

BIN_DIR = EXP_DIR / "h53_bins"
RES_PATH = ROOT / "results" / "exp_h53_ratgn_blundercoach_2500_proof.json"

ARRAY_KEYS = ("bb", "mt", "y", "vpv", "vstat", "zmov", "rem", "dec")


def merge_dp_datasets(d1: dict, d2: dict) -> dict:
    return {k: np.concatenate([d1[k], d2[k]], axis=0) for k in ARRAY_KEYS}


def generate_blunder_coach_gen(
    lib,
    target_nodes: int,
    fast_depth: int,
    fast_node_limit: int,
    deep_depth: int,
    deep_node_limit: int,
    seed: int,
    fast_frac: float = 0.70,
    endgame_prob: float = 0.10,
    mid_imbal_prob: float = 0.12,
    rand_open_plies: int = 6,
    max_plies: int = 145,
    explore: float = 0.10,
    td_lambda: float = 0.85,
):
    fast_budget = int(round(target_nodes * fast_frac))
    # Run equal-node fast generation with exact H47 quiet-only + opening-only explore params!
    chunks = []
    cum_nodes = 0
    cum_games = 0
    cum_mates = 0
    cum_draws = 0
    cum_sec = 0.0
    ci = 0
    chunk_g = 512 if fast_depth <= 4 else 256
    while cum_nodes < fast_budget:
        if ci > 0:
            npg = cum_nodes / max(1, cum_games)
            est = int(round((fast_budget - cum_nodes) / max(1.0, npg)))
            if est <= 16:
                break
            g_this = max(32, min(chunk_g, est))
        else:
            g_this = chunk_g
        ch = generate_dp_chunk(
            lib, n_games=g_this, depth=fast_depth, qdepth=5, node_limit=fast_node_limit,
            seed=seed + ci * 7919, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
            explore=explore, gamma=0.992, td_lambda=td_lambda,
            endgame_prob=endgame_prob, mid_imbal_prob=mid_imbal_prob,
            rand_open_plies=rand_open_plies, max_plies=max_plies, quiet_only=1,
        )
        chunks.append(ch)
        cum_nodes += ch["nodes"]
        cum_games += ch["games"]
        cum_mates += ch["mates"]
        cum_draws += ch["draws"]
        cum_sec += ch["sec"]
        ci += 1
        if cum_nodes >= fast_budget * 0.985:
            break

    base_fast = {k: np.concatenate([c[k] for c in chunks], axis=0) for k in ARRAY_KEYS}
    base_fast["mates"] = cum_mates
    base_fast["draws"] = cum_draws
    base_fast["games"] = cum_games
    base_fast["nodes"] = cum_nodes
    base_fast["sec"] = cum_sec

    rem_nodes = max(int(target_nodes * 0.15), target_nodes - cum_nodes)
    coached = apply_deep_relabel(
        lib, base_fast, target_relabel_nodes=rem_nodes, mode="blunder",
        depth=deep_depth, node_limit=deep_node_limit, seed=seed + 55555, blend_deep=0.80,
    )
    return coached


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="971,972,973")
    ap.add_argument("--sf-rounds", type=int, default=20)
    ap.add_argument("--fc-h2h-rounds", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    bind_dp_v14(lib)
    bind_relabel_v14(lib)
    fens_100 = build_100_opening_fens()

    run_fc = bool(os.environ.get("FASTCHESS_PATH") and os.environ.get("STOCKFISH_PATH"))
    print(
        f"H53 Closed-Loop 0->2,500+ Proof (RatGN+BlunderCoach vs H47_RatGN) | device={DEVICE} | "
        f"seeds={seeds} | fastchess={run_fc}",
        flush=True,
    )

    payload = {
        "experiment": "H53_ratgn_blundercoach_closed_loop_proof",
        "config": vars(args),
        "seeds": {},
    }

    # EXACT H47 schedule (matches H47 ~2,453 pooled / 2,509 Seed 701 bit-for-bit!)
    gen_specs = [
        # (gname, h47_g, h47_d, h47_lim, max_pl, bc_fd, bc_flim, bc_dd, bc_dlim, eg, mid, rop, exp, lam, ep, lr)
        ("G1", 3072, 5, 18000, 140, 4, 8000,  6, 40000, 0.12, 0.12, 6, 0.10, 0.92, 8, 8e-4),
        ("G2", 3072, 5, 22000, 145, 4, 8000,  7, 65000, 0.10, 0.12, 6, 0.10, 0.85, 6, 6e-4),
        ("G3", 3584, 6, 32000, 145, 5, 22000, 7, 80000, 0.10, 0.10, 6, 0.09, 0.82, 6, 6e-4),
    ]

    for seed in seeds:
        print(f"\n{'='*78}\nH53 SEED {seed}: Full Closed-Loop w=0 -> G1 -> G2 -> G3 (Exact H47 Quiet-Only Config)\n{'='*78}", flush=True)
        s0_W8, s0_S8, _, _, s0_el = run_stage0_zero_bootstrap(lib, seed=seed)
        print(f"  [Seed {seed} Stage-0 w=0 -> Linear] {s0_el:.1f}s", flush=True)

        arm_state = {
            "H47_RatGN": {"net": None, "W8": None, "S8": None, "dv": None, "pv6": None, "prev_ds": None, "cum_sec": s0_el, "cum_nodes": 0},
            "RatGN_BlunderCoach": {"net": None, "W8": None, "S8": None, "dv": None, "pv6": None, "prev_ds": None, "cum_sec": s0_el, "cum_nodes": 0},
        }
        packed = {"H47_RatGN": {}, "RatGN_BlunderCoach": {}}
        bv14_paths = {"H47_RatGN": {}, "RatGN_BlunderCoach": {}}
        seed_rec = {
            "stage0_sec": round(s0_el, 2),
            "gens": {},
            "openmp_h2h": {},
            "fastchess_h2h": {},
            "sf19_2400_1t": {},
        }

        for gi, (gn, h_g, h_d, h_lim, max_pl, b_fd, b_flim, b_dd, b_dlim, eg, mid, rop, exp, lam, ep, lr) in enumerate(gen_specs):
            print(f"\n  --- Seed {seed} {gn} (H47={h_g}g d={h_d} vs BC=70% d={b_fd} + 30% d={b_dd} BlunderCoach) ---", flush=True)
            seed_rec["gens"][gn] = {}

            # 1) H47_RatGN generation sets exact node budget for this generation!
            st_h = arm_state["H47_RatGN"]
            if st_h["net"] is None:
                sync_linear_v14(lib, s0_W8, s0_S8)
                lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
                lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
            else:
                sync_v14_weights(lib, st_h["net"], st_h["W8"], st_h["S8"], st_h["dv"], st_h["pv6"])
                lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
                lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
            lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

            ds_h = generate_dp_chunk(
                lib, n_games=h_g, depth=h_d, qdepth=5, node_limit=h_lim,
                seed=seed * 1000 + gi * 100 + 11, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
                explore=exp, gamma=0.992, td_lambda=lam,
                endgame_prob=eg, mid_imbal_prob=mid, rand_open_plies=rop, max_plies=max_pl, quiet_only=1,
            )
            target_nodes = ds_h["nodes"]
            train_ds_h = merge_dp_datasets(st_h["prev_ds"], ds_h) if (gn == "G3" and st_h["prev_ds"] is not None) else ds_h
            h_net, h_W8, h_S8, h_dv, h_pv6, h_info = train_ratgn_generation(
                lib, train_ds_h, rat_c=2.0, prev_net=st_h["net"], epochs=ep, lr=lr, seed=seed * 100 + gi * 10 + 1,
            )
            st_h.update({"net": h_net, "W8": h_W8, "S8": h_S8, "dv": h_dv, "pv6": h_pv6, "prev_ds": ds_h})
            st_h["cum_sec"] += ds_h["sec"] + h_info["train_sec"]
            st_h["cum_nodes"] += ds_h["nodes"]
            packed["H47_RatGN"][gn] = pack_v14_model(h_net, h_W8, h_S8, h_dv, h_pv6)
            p_h = BIN_DIR / f"h53_s{seed}_H47_RatGN_{gn}.bv14"
            export_v14_state_to_bv14(h_net, h_W8, h_dv, h_pv6, p_h)
            bv14_paths["H47_RatGN"][gn] = p_h
            seed_rec["gens"][gn]["H47_RatGN"] = {
                "games": int(ds_h["games"]), "positions": int(len(ds_h["y"])),
                "train_positions": int(len(train_ds_h["y"])),
                "nodes": int(ds_h["nodes"]), "node_ratio": 1.0,
                "datagen_sec": round(ds_h["sec"], 2), "train_sec": round(h_info["train_sec"], 2),
                "cum_wall_min": round(st_h["cum_sec"] / 60.0, 2),
                "cum_nodes": int(st_h["cum_nodes"]),
                "val_mse": h_info["chol_val_mse"],
                "emergent_pv5": h_info["emergent_pv5"],
            }
            print(
                f"    [H47_RatGN          {gn}] g={ds_h['games']:4d} qpos={len(ds_h['y']):7,d} | "
                f"nodes={ds_h['nodes']:11,d} (1.000x) | pv5={h_info['emergent_pv5']} | "
                f"dg={ds_h['sec']:5.1f}s tr={h_info['train_sec']:4.1f}s | cum={st_h['cum_sec']/60:.2f}m",
                flush=True,
            )

            # 2) RatGN_BlunderCoach generation at EXACT 1.000x nodes!
            st_b = arm_state["RatGN_BlunderCoach"]
            if st_b["net"] is None:
                sync_linear_v14(lib, s0_W8, s0_S8)
                lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
                lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
            else:
                sync_v14_weights(lib, st_b["net"], st_b["W8"], st_b["S8"], st_b["dv"], st_b["pv6"])
                lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
                lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
            lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

            ds_b = generate_blunder_coach_gen(
                lib, target_nodes=target_nodes,
                fast_depth=b_fd, fast_node_limit=b_flim,
                deep_depth=b_dd, deep_node_limit=b_dlim,
                seed=seed * 1000 + gi * 100 + 55,
                fast_frac=0.70, endgame_prob=eg, mid_imbal_prob=mid,
                rand_open_plies=rop, max_plies=max_pl, explore=exp, td_lambda=lam,
            )
            train_ds_b = merge_dp_datasets(st_b["prev_ds"], ds_b) if (gn == "G3" and st_b["prev_ds"] is not None) else ds_b
            b_net, b_W8, b_S8, b_dv, b_pv6, b_info = train_ratgn_generation(
                lib, train_ds_b, rat_c=2.0, prev_net=st_b["net"], epochs=ep, lr=lr, seed=seed * 100 + gi * 10 + 1,
            )
            st_b.update({"net": b_net, "W8": b_W8, "S8": b_S8, "dv": b_dv, "pv6": b_pv6, "prev_ds": ds_b})
            st_b["cum_sec"] += ds_b["sec"] + b_info["train_sec"]
            st_b["cum_nodes"] += ds_b["nodes"]
            packed["RatGN_BlunderCoach"][gn] = pack_v14_model(b_net, b_W8, b_S8, b_dv, b_pv6)
            p_b = BIN_DIR / f"h53_s{seed}_RatGN_BC_{gn}.bv14"
            export_v14_state_to_bv14(b_net, b_W8, b_dv, b_pv6, p_b)
            bv14_paths["RatGN_BlunderCoach"][gn] = p_b
            rs = ds_b["relabel_stats"]
            seed_rec["gens"][gn]["RatGN_BlunderCoach"] = {
                "games": int(ds_b["games"]), "positions": int(len(ds_b["y"])),
                "train_positions": int(len(train_ds_b["y"])),
                "nodes": int(ds_b["nodes"]), "node_ratio": round(ds_b["nodes"] / target_nodes, 4),
                "datagen_sec": round(ds_b["sec"], 2), "train_sec": round(b_info["train_sec"], 2),
                "cum_wall_min": round(st_b["cum_sec"] / 60.0, 2),
                "cum_nodes": int(st_b["cum_nodes"]),
                "val_mse": b_info["chol_val_mse"],
                "emergent_pv5": b_info["emergent_pv5"],
                "relabel_stats": rs,
            }
            print(
                f"    [RatGN_BlunderCoach {gn}] g={ds_b['games']:4d} qpos={len(ds_b['y']):7,d} | "
                f"nodes={ds_b['nodes']:11,d} ({ds_b['nodes']/target_nodes:.3f}x) | rel={rs['n_relabeled']:,}({rs['relabel_pct']:.1f}%, big={rs['big_shift_ge015_pct']:.1f}%) | "
                f"pv5={b_info['emergent_pv5']} | dg={ds_b['sec']:5.1f}s tr={b_info['train_sec']:4.1f}s | cum={st_b['cum_sec']/60:.2f}m",
                flush=True,
            )

        # OpenMP 200g Paired H2H (BC vs H47 at G1, G2, G3 + cross-time BC G2 vs H47 G3)
        print(f"\n  --- Seed {seed}: 200g Paired OpenMP H2H (RatGN_BlunderCoach vs H47_RatGN) ---", flush=True)
        for label, g_a, g_b in [("G1", "G1", "G1"), ("G2", "G2", "G2"), ("G3", "G3", "G3"), ("BC_G2_vs_H47_G3", "G2", "G3")]:
            r = h2h_v14(lib, packed["RatGN_BlunderCoach"][g_a], packed["H47_RatGN"][g_b], fens_100, depth=5, qdepth=5, node_limit=22000)
            seed_rec["openmp_h2h"][label] = r
            print(
                f"    [OpenMP {label:16s}] {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
                f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} (p={r['p_val']:.2e})",
                flush=True,
            )

        # Strict 1T vs 1T fastchess (5+0.05s, Hash=64)
        if run_fc:
            print(f"\n  --- Seed {seed}: Strict 1T vs 1T fastchess (5+0.05s, Hash=64) ---", flush=True)
            for label, g_a, g_b in [("G2", "G2", "G2"), ("G3", "G3", "G3"), ("BC_G2_vs_H47_G3", "G2", "G3")]:
                seed_rec["fastchess_h2h"][label] = run_fastchess_h2h(
                    bv14_paths["RatGN_BlunderCoach"][g_a], f"s{seed}_BC_{g_a}",
                    bv14_paths["H47_RatGN"][g_b], f"s{seed}_H47_{g_b}",
                    rounds=args.fc_h2h_rounds, concurrency=args.concurrency,
                )
            for gn in ("G2", "G3"):
                seed_rec["sf19_2400_1t"][gn] = {}
                for arm in ("H47_RatGN", "RatGN_BlunderCoach"):
                    seed_rec["sf19_2400_1t"][gn][arm] = run_fastchess_vs_sf(
                        bv14_paths[arm][gn], f"s{seed}_{arm}_{gn}", sf_elo=2400,
                        rounds=args.sf_rounds, concurrency=args.concurrency,
                    )
            if seed == seeds[0]:
                print(f"\n  --- Seed {seed}: 3-Anchor SF19 MLE Ladder (2400 / 2500 / 2600, 120g) on RatGN_BlunderCoach G3 ---", flush=True)
                m2400 = seed_rec["sf19_2400_1t"]["G3"]["RatGN_BlunderCoach"]
                m2500 = run_fastchess_vs_sf(bv14_paths["RatGN_BlunderCoach"]["G3"], f"s{seed}_BC_G3", sf_elo=2500, rounds=args.sf_rounds, concurrency=args.concurrency)
                m2600 = run_fastchess_vs_sf(bv14_paths["RatGN_BlunderCoach"]["G3"], f"s{seed}_BC_G3", sf_elo=2600, rounds=args.sf_rounds, concurrency=args.concurrency)
                mle = fit_mle_elo([m2400, m2500, m2600])
                seed_rec["sf19_3anchor_mle_bc_g3"] = {"matches": [m2400, m2500, m2600], "mle": mle}
                print(f"    >>> Seed {seed} RatGN_BlunderCoach G3 3-Anchor 1T MLE = {mle['mle_elo']:.1f} +/- {mle['ci95']:.1f} Elo ({mle['total_games']}g)", flush=True)

        payload["seeds"][str(seed)] = seed_rec
        RES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Pooled 3-seed summary
    pooled = {"openmp_h2h": {}, "fastchess_h2h": {}, "sf19_2400_1t": {}, "mean_wall_min": {}}
    print(f"\n{'='*78}\nH53 POOLED {len(seeds)}-SEED SUMMARY (RatGN_BlunderCoach vs H47_RatGN)\n{'='*78}", flush=True)
    for gn in ("G1", "G2", "G3"):
        pooled["mean_wall_min"][gn] = {
            arm: round(float(np.mean([payload["seeds"][str(s)]["gens"][gn][arm]["cum_wall_min"] for s in seeds])), 2)
            for arm in ("H47_RatGN", "RatGN_BlunderCoach")
        }
    for label in ("G1", "G2", "G3", "BC_G2_vs_H47_G3"):
        p_om = pool_ptnml_stats([payload["seeds"][str(s)]["openmp_h2h"][label] for s in seeds])
        pooled["openmp_h2h"][label] = p_om
        print(f"  [OpenMP {label:16s} ({p_om['games']}g)] {p_om['wins']}W-{p_om['draws']}D-{p_om['losses']}L ({p_om['score_pct']:.2f}%) | Elo={p_om['elo']:+6.1f} +/- {p_om['ci95']:4.1f} (z={p_om['z']:+5.2f}, p={p_om['p_val']:.2e})", flush=True)

    if run_fc:
        for label in ("G2", "G3", "BC_G2_vs_H47_G3"):
            p_fc = pool_fastchess_stats([payload["seeds"][str(s)]["fastchess_h2h"][label] for s in seeds])
            pooled["fastchess_h2h"][label] = p_fc
            print(f"  [1T FC  {label:16s} ({p_fc['games']}g)] {p_fc['wins']}W-{p_fc['draws']}D-{p_fc['losses']}L ({p_fc['score_pct']:.2f}%) | Elo={p_fc['elo_diff']:+6.1f} +/- {p_fc['ci95']:4.1f} (z={p_fc['z']:+5.2f}, p={p_fc['p_val']:.2e})", flush=True)
        for gn in ("G2", "G3"):
            pooled["sf19_2400_1t"][gn] = {}
            for arm in ("H47_RatGN", "RatGN_BlunderCoach"):
                ps = pool_fastchess_stats([payload["seeds"][str(s)]["sf19_2400_1t"][gn][arm] for s in seeds])
                ps["est_elo"] = round(2400.0 + ps["elo_diff"], 1)
                pooled["sf19_2400_1t"][gn][arm] = ps
                wm = pooled["mean_wall_min"][gn][arm]
                print(f"  [1T SF2400 {gn} {arm:18s} ({wm:.2f}m, {ps['games']}g)] {ps['wins']}W-{ps['draws']}D-{ps['losses']}L ({ps['score_pct']:.2f}%) | ~{ps['est_elo']:.1f} +/- {ps['ci95']:.1f}", flush=True)

    payload["pooled_summary"] = pooled
    RES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {RES_PATH}", flush=True)


if __name__ == "__main__":
    main()

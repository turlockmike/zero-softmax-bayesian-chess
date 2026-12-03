"""
H50b: Asymmetric Machine Deliberate Practice — Fast Diverse Play + Deep Post-Mortem Blunder Coaching
====================================================================================================
H38 and H50a revealed why naive active depth & narrow shallow spawning failed:
  1. Broad state-space coverage (fast diverse games) is vital for 22,528-feature HalfKAv2 NNUE.
  2. Re-playing narrow boards at the SAME shallow depth hits the shallow label noise floor.

Real human deliberate practice combines BOTH halves:
  - Play lots of fast, diverse games (broad coverage), THEN
  - Do a DEEP post-mortem ONLY on the exact Blunder Turning Points where a balanced position
    suddenly swung (BlunderScore_t = psi'(v_t)^2 * |v_{t+1} - (+/-)v_t|), replacing those
    shallow labels with deep d=7 search targets WITHOUT dropping any of the diverse fast games!

5 STRICTLY EQUAL-CPU-NODE Arms (3 seeds [951, 952, 953], V14 HalfKAv2_hm 1024, RatGN c=2.0):
  1. C0_Std_d5      : 100% of CPU nodes playing standard d=5 games (3,072g, H47 baseline)
  2. C1_Fast_d4     : 100% of CPU nodes playing fast d=4 games (pure volume/diversity control!)
  3. C2_Deep_d6     : 100% of CPU nodes playing deep d=6 games (pure depth control!)
  4. A1_BlunderCoach: 70% CPU nodes playing fast d=4 games + 30% CPU nodes deep d=7 (80k-node)
                      post-mortem relabeling on the TOP Blunder Turning Points!
  5. A2_RandDeepCoach: 70% CPU nodes playing fast d=4 games + 30% CPU nodes deep d=7 (80k-node)
                       relabeling on UNIFORMLY RANDOM positions (exact same count as A1!)

All 5 arms start from the identical G1 RatGN net per seed, spend IDENTICAL total CPU search nodes,
train identically with RatGN (c=2.0) + exact Gauss-Newton Cholesky, and play 200g paired OpenMP H2H
(600g pooled across 3 seeds) vs C0_Std_d5 AND vs C1_Fast_d4!
"""

import argparse
import ctypes
import json
import math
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
    load_cpp_v14_lab,
    run_stage0_zero_bootstrap,
    sync_linear_v14,
)
from exp_h46a_v14_equation_lab import (
    bind_h2h_v14,
    h2h_v14,
    pack_v14_model,
)
from exp_h47_ratgn_zero_to_2400_proof import train_ratgn_generation
from exp_h50a_deliberate_practice_lab import (
    bind_dp_v14,
    eval_on_shared_val,
    generate_dp_chunk,
    generate_equal_node_dataset,
    pool_ptnml_stats,
)
from train_v14_halfkav2 import DEVICE, extract_v14_batch, sync_v14_weights

FP = ctypes.POINTER(ctypes.c_float)
U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)

RES_PATH = ROOT / "results" / "exp_h50b_postmortem_blunder_coach.json"


def bind_relabel_v14(lib):
    lib.relabel_positions_deep_v14.argtypes = [
        U64P, U16P, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        FP,
    ]
    lib.relabel_positions_deep_v14.restype = ctypes.c_uint64


def relabel_subset_deep(lib, bb: np.ndarray, mt: np.ndarray, idx: np.ndarray,
                        depth: int = 7, qdepth: int = 5, node_limit: int = 80000, seed: int = 42):
    sub_bb = np.ascontiguousarray(bb[idx], dtype=np.uint64)
    sub_mt = np.ascontiguousarray(mt[idx], dtype=np.uint16)
    out_v = np.zeros(len(idx), dtype=np.float32)
    t0 = time.perf_counter()
    nodes = int(lib.relabel_positions_deep_v14(
        sub_bb.ctypes.data_as(U64P),
        sub_mt.ctypes.data_as(U16P),
        len(idx),
        depth, qdepth, ctypes.c_uint64(node_limit), seed,
        out_v.ctypes.data_as(FP),
    ))
    return out_v, nodes, time.perf_counter() - t0


def compute_blunder_scores(data: dict, rat_c: float = 2.0) -> np.ndarray:
    """
    Score every quiet position t by how sharply the evaluation swung immediately after t
    while t itself was near the decision boundary:
        BlunderScore_t = psi'(v_t)^2 * |v_{t+1} - (+1/-1)*v_t|
    Strictly respects game boundaries via rem_plies[t] > rem_plies[t+1] and mover parity (mt & 1).
    """
    vpv = data["vpv"].astype(np.float64)
    rem = data["rem"].astype(np.int32)
    mover = (data["mt"].astype(np.int32) & 1)
    n = len(vpv)

    sigma_v = max(float(np.sqrt(np.mean(vpv ** 2))), 0.05)
    psi_p2 = (1.0 + (rat_c / sigma_v) * np.abs(vpv)) ** (-4.0)

    swing = np.zeros(n, dtype=np.float64)
    if n > 1:
        same_game = (rem[:-1] > rem[1:]) & ((rem[:-1] - rem[1:]) <= 4)
        same_mover = (mover[:-1] == mover[1:])
        diff = np.where(same_mover, np.abs(vpv[1:] - vpv[:-1]), np.abs(vpv[1:] + vpv[:-1]))
        swing[:-1] = np.where(same_game, diff, 0.0)
    return (psi_p2 * swing).astype(np.float32)


def clone_dataset(ds: dict) -> dict:
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ds.items()}


def apply_deep_relabel(lib, base_ds: dict, target_relabel_nodes: int,
                       mode: str, depth: int, node_limit: int, seed: int,
                       blend_deep: float = 0.80):
    """
    Relabel positions in base_ds up to target_relabel_nodes using d=7 deep search.
      - mode == 'blunder': top BlunderScore positions (ordered highest first)
      - mode == 'random' : uniformly random positions (same node budget!)
    Updates both y_td (blended with deep d=7 value) and vpv (deep d=7 value) on relabeled indices.
    """
    ds = clone_dataset(base_ds)
    n = len(ds["y"])
    rng = np.random.default_rng(seed)

    if mode == "blunder":
        bscore = compute_blunder_scores(ds, rat_c=2.0)
        order = np.argsort(-bscore)
    elif mode == "random":
        order = rng.permutation(n)
    else:
        raise ValueError(mode)

    # Strictly chunk-budgeted relabeling so total nodes hits target_relabel_nodes within ~1-2%!
    sel_chunks = []
    v_chunks = []
    cum_nodes = 0
    cum_sec = 0.0
    pos_ptr = 0
    chunk_idx = 0
    while cum_nodes < target_relabel_nodes and pos_ptr < n:
        if chunk_idx == 0:
            c_n = min(1024, n - pos_ptr)
        else:
            npp = max(1000.0, cum_nodes / max(1, pos_ptr))
            rem = target_relabel_nodes - cum_nodes
            est = int(round(rem / npp))
            if est <= 64:
                break
            c_n = max(128, min(2048, est, n - pos_ptr))
        c_idx = order[pos_ptr:pos_ptr + c_n]
        vc, nc, sc = relabel_subset_deep(
            lib, ds["bb"], ds["mt"], c_idx, depth=depth, qdepth=5, node_limit=node_limit,
            seed=seed + chunk_idx * 97 + 1,
        )
        sel_chunks.append(c_idx)
        v_chunks.append(vc)
        cum_nodes += nc
        cum_sec += sc
        pos_ptr += c_n
        chunk_idx += 1
        if cum_nodes >= target_relabel_nodes * 0.985:
            break

    sel_idx = np.concatenate(sel_chunks)
    v_deep = np.concatenate(v_chunks)
    tot_rel_nodes = cum_nodes
    tot_rel_sec = cum_sec

    # Diagnostic: how much did d=7 actually shift the shallow d=4 eval on selected positions?
    mean_shift = float(np.mean(np.abs(v_deep - ds["vpv"][sel_idx])))
    big_shifts_pct = float(100.0 * np.mean(np.abs(v_deep - ds["vpv"][sel_idx]) >= 0.15))

    # Replace shallow labels with high-precision deep d=7 target (anchored slightly with outcome y_td)
    ds["y"][sel_idx] = np.clip(blend_deep * v_deep + (1.0 - blend_deep) * ds["y"][sel_idx], -1.0, 1.0).astype(np.float32)
    ds["vpv"][sel_idx] = v_deep.astype(np.float32)
    ds["nodes"] = int(ds["nodes"] + tot_rel_nodes)
    ds["sec"] = float(ds["sec"] + tot_rel_sec)
    ds["relabel_stats"] = {
        "n_relabeled": int(len(sel_idx)),
        "relabel_pct": round(100.0 * len(sel_idx) / max(1, n), 2),
        "relabel_nodes": int(tot_rel_nodes),
        "relabel_sec": round(tot_rel_sec, 2),
        "mean_abs_shift": round(mean_shift, 4),
        "big_shift_ge015_pct": round(big_shifts_pct, 2),
    }
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="951,952,953")
    ap.add_argument("--g1-games", type=int, default=2560)
    ap.add_argument("--g2-d5-games", type=int, default=3072)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--fast-node-frac", type=float, default=0.70)
    ap.add_argument("--deep-depth", type=int, default=7)
    ap.add_argument("--deep-node-limit", type=int, default=80000)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    bind_dp_v14(lib)
    bind_relabel_v14(lib)
    fens_100 = build_100_opening_fens()

    print(
        f"H50b Asymmetric Post-Mortem Blunder Coach | device={DEVICE} | seeds={seeds} | "
        f"G2_budget={args.g2_d5_games}g(d=5) | fast_frac={args.fast_node_frac} | deep=d{args.deep_depth}({args.deep_node_limit}n)",
        flush=True,
    )

    arm_names = ["C0_Std_d5", "C1_Fast_d4", "C2_Deep_d6", "A1_BlunderCoach", "A2_RandDeepCoach"]
    all_out = {"experiment": "H50b_postmortem_blunder_coach", "config": vars(args), "seeds": {}}

    for seed in seeds:
        print(f"\n{'='*76}\nH50b SEED {seed}: Shared Stage-0 -> G1 ({args.g1_games}g) -> G1 RatGN(c=2.0)\n{'='*76}", flush=True)
        s0_W8, s0_S8, _, _, s0_el = run_stage0_zero_bootstrap(lib, seed=seed)
        sync_linear_v14(lib, s0_W8, s0_S8)
        lib.set_sp_config(0, 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 1)
        g1_data = generate_dp_chunk(
            lib, n_games=args.g1_games, depth=5, qdepth=5, node_limit=22000,
            seed=seed * 100 + 11, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
            explore=0.055, gamma=0.992, td_lambda=0.92,
            endgame_prob=0.12, mid_imbal_prob=0.12, rand_open_plies=4,
        )
        print(f"  [Seed {seed} G1 Datagen] {len(g1_data['y']):,} quiet pos | s0={s0_el:.1f}s g1={g1_data['sec']:.1f}s", flush=True)

        g1_net, g1_W8, g1_S8, g1_dv, g1_pv6, g1_info = train_ratgn_generation(
            lib, g1_data, rat_c=2.0, prev_net=None, epochs=args.epochs, lr=9e-4, seed=seed * 100 + 21,
        )
        print(f"  [Seed {seed} G1 RatGN] val_mse={g1_info['chol_val_mse']:.6f} | train={g1_info['train_sec']:.1f}s", flush=True)

        # Sync G1 RatGN net into C++ engine
        sync_v14_weights(lib, g1_net, g1_W8, g1_S8, g1_dv, g1_pv6)
        lib.set_sp_config(0, 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 1)

        # 1. C0_Std_d5 sets exact CPU search-node budget
        c0_data = generate_dp_chunk(
            lib, n_games=args.g2_d5_games, depth=5, qdepth=5, node_limit=22000,
            seed=seed * 1000 + 100, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
        )
        target_nodes = c0_data["nodes"]
        print(
            f"  [Seed {seed} C0_Std_d5       ] games={c0_data['games']:5d} | pos={len(c0_data['y']):7,d} | "
            f"nodes={c0_data['nodes']:11,d} (1.000x) | {c0_data['sec']:.1f}s",
            flush=True,
        )

        # Sign/perspective sanity check on relabel_positions_deep_v14 (d=5 vs vpv on 512 positions!)
        if seed == seeds[0]:
            chk_idx = np.arange(min(512, len(c0_data["y"])))
            v_chk, _, _ = relabel_subset_deep(lib, c0_data["bb"], c0_data["mt"], chk_idx, depth=5, qdepth=5, node_limit=22000, seed=1)
            corr = float(np.corrcoef(v_chk, c0_data["vpv"][chk_idx])[0, 1])
            print(f"  [Sanity Check] relabel_positions_deep_v14(d=5) vs vpv corr = {corr:+.4f} (expect > +0.85)", flush=True)
            assert corr > 0.80, f"Perspective/sign mismatch in relabel_positions_deep_v14! corr={corr}"

        # Shared deep-labeled d=7 unseen validation set (2,048 quiet positions from independent d=5 games!)
        val_raw = generate_dp_chunk(
            lib, n_games=256, depth=5, qdepth=5, node_limit=22000,
            seed=seed * 1000 + 999, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
        )
        val_rng = np.random.default_rng(seed + 4242)
        v_sub = val_rng.choice(len(val_raw["y"]), size=min(4096, len(val_raw["y"])), replace=False)
        v_deep_gt, _, v_dt = relabel_subset_deep(lib, val_raw["bb"], val_raw["mt"], v_sub, depth=7, qdepth=5, node_limit=80000, seed=seed + 77)
        va_my, va_op, va_bk, va_ex10, va_tot7 = extract_v14_batch(lib, val_raw["bb"][v_sub], val_raw["mt"][v_sub])
        y_va_t = torch.from_numpy(v_deep_gt).to(DEVICE)
        crit_mask = torch.from_numpy(np.abs(v_deep_gt) < 0.15).to(DEVICE)
        shared_d7_val = (va_my, va_op, va_bk, va_ex10, va_tot7, y_va_t, crit_mask)
        print(f"  [Seed {seed} Shared d=7 Val] {len(v_sub):,} unseen pos relabeled at d=7 in {v_dt:.1f}s", flush=True)

        # 2. C1_Fast_d4 (100% of CPU nodes at d=4)
        c1_data = generate_equal_node_dataset(
            lib, target_nodes=target_nodes, depth=4, qdepth=5, node_limit=8000,
            base_seed=seed * 1000 + 200, spawn_bb=None, spawn_mt=None, spawn_prob=0.0, chunk_games=512,
        )
        print(
            f"  [Seed {seed} C1_Fast_d4      ] games={c1_data['games']:5d} | pos={len(c1_data['y']):7,d} | "
            f"nodes={c1_data['nodes']:11,d} ({c1_data['nodes']/target_nodes:.3f}x) | {c1_data['sec']:.1f}s",
            flush=True,
        )

        # 3. C2_Deep_d6 (100% of CPU nodes at d=6)
        c2_data = generate_equal_node_dataset(
            lib, target_nodes=target_nodes, depth=6, qdepth=5, node_limit=60000,
            base_seed=seed * 1000 + 300, spawn_bb=None, spawn_mt=None, spawn_prob=0.0, chunk_games=128,
        )
        print(
            f"  [Seed {seed} C2_Deep_d6      ] games={c2_data['games']:5d} | pos={len(c2_data['y']):7,d} | "
            f"nodes={c2_data['nodes']:11,d} ({c2_data['nodes']/target_nodes:.3f}x) | {c2_data['sec']:.1f}s",
            flush=True,
        )

        # 4 & 5. Shared 70%-node Fast d=4 base -> 30%-node Deep d=7 Post-Mortem Coaching (Blunder vs Random!)
        fast_budget = int(round(target_nodes * args.fast_node_frac))
        base_fast = generate_equal_node_dataset(
            lib, target_nodes=fast_budget, depth=4, qdepth=5, node_limit=8000,
            base_seed=seed * 1000 + 400, spawn_bb=None, spawn_mt=None, spawn_prob=0.0, chunk_games=512,
        )
        rem_nodes = max(int(target_nodes * 0.15), target_nodes - base_fast["nodes"])

        a1_data = apply_deep_relabel(
            lib, base_fast, target_relabel_nodes=rem_nodes, mode="blunder",
            depth=args.deep_depth, node_limit=args.deep_node_limit, seed=seed * 1000 + 501,
        )
        rs1 = a1_data["relabel_stats"]
        print(
            f"  [Seed {seed} A1_BlunderCoach ] games={a1_data['games']:5d} | pos={len(a1_data['y']):7,d} | "
            f"nodes={a1_data['nodes']:11,d} ({a1_data['nodes']/target_nodes:.3f}x) | "
            f"rel={rs1['n_relabeled']:,}({rs1['relabel_pct']:.1f}%) shift={rs1['mean_abs_shift']:.4f} big={rs1['big_shift_ge015_pct']:.1f}% | {a1_data['sec']:.1f}s",
            flush=True,
        )

        a2_data = apply_deep_relabel(
            lib, base_fast, target_relabel_nodes=rem_nodes, mode="random",
            depth=args.deep_depth, node_limit=args.deep_node_limit, seed=seed * 1000 + 601,
        )
        rs2 = a2_data["relabel_stats"]
        print(
            f"  [Seed {seed} A2_RandDeepCoach] games={a2_data['games']:5d} | pos={len(a2_data['y']):7,d} | "
            f"nodes={a2_data['nodes']:11,d} ({a2_data['nodes']/target_nodes:.3f}x) | "
            f"rel={rs2['n_relabeled']:,}({rs2['relabel_pct']:.1f}%) shift={rs2['mean_abs_shift']:.4f} big={rs2['big_shift_ge015_pct']:.1f}% | {a2_data['sec']:.1f}s",
            flush=True,
        )

        arm_datasets = {
            "C0_Std_d5": c0_data,
            "C1_Fast_d4": c1_data,
            "C2_Deep_d6": c2_data,
            "A1_BlunderCoach": a1_data,
            "A2_RandDeepCoach": a2_data,
        }

        models = {}
        seed_rec = {"target_nodes": int(target_nodes), "arms": {}, "h2h_vs_C0": {}, "h2h_vs_C1": {}}
        print(f"  --- Seed {seed}: Training 5 Equal-Node Arms (RatGN c=2.0, {args.epochs} ep) ---", flush=True)
        for nm in arm_names:
            ds = arm_datasets[nm]
            tr_net, tr_W8, tr_S8, tr_dv, tr_pv6, tr_info = train_ratgn_generation(
                lib, ds, rat_c=2.0, prev_net=g1_net, epochs=args.epochs, lr=8e-4, seed=seed * 100 + 55,
            )
            d7_mse, d7_crit = eval_on_shared_val(tr_net, tr_W8, shared_d7_val)
            models[nm] = pack_v14_model(tr_net, tr_W8, tr_S8, tr_dv, tr_pv6)
            seed_rec["arms"][nm] = {
                "games": int(ds["games"]),
                "positions": int(len(ds["y"])),
                "nodes": int(ds["nodes"]),
                "node_ratio": round(ds["nodes"] / target_nodes, 4),
                "datagen_sec": round(ds["sec"], 2),
                "train_sec": round(tr_info["train_sec"], 2),
                "d7_val_mse": round(d7_mse, 6),
                "d7_val_mse_crit": round(d7_crit, 6),
                "relabel_stats": ds.get("relabel_stats"),
            }
            print(
                f"  [Train {nm:16s}] pos={len(ds['y']):7,d} | d7_val={d7_mse:.6f} (crit={d7_crit:.6f}) | {tr_info['train_sec']:.1f}s",
                flush=True,
            )

        print(f"  --- Seed {seed}: 200g Paired H2H vs C0_Std_d5 (d=5+q5, 22k nds) ---", flush=True)
        for nm in arm_names[1:]:
            r = h2h_v14(lib, models[nm], models["C0_Std_d5"], fens_100, depth=5, qdepth=5, node_limit=22000)
            seed_rec["h2h_vs_C0"][nm] = r
            print(
                f"  {nm:16s} vs C0_Std_d5 : {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
                f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} (p={r['p_val']:.2e})",
                flush=True,
            )

        print(f"  --- Seed {seed}: 200g Paired H2H vs C1_Fast_d4 (d=5+q5, 22k nds) ---", flush=True)
        for nm in ["C2_Deep_d6", "A1_BlunderCoach", "A2_RandDeepCoach"]:
            r = h2h_v14(lib, models[nm], models["C1_Fast_d4"], fens_100, depth=5, qdepth=5, node_limit=22000)
            seed_rec["h2h_vs_C1"][nm] = r
            print(
                f"  {nm:16s} vs C1_Fast_d4: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
                f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} (p={r['p_val']:.2e})",
                flush=True,
            )

        # Direct H2H: A1_BlunderCoach vs A2_RandDeepCoach!
        r_ab = h2h_v14(lib, models["A1_BlunderCoach"], models["A2_RandDeepCoach"], fens_100, depth=5, qdepth=5, node_limit=22000)
        seed_rec["h2h_A1_vs_A2"] = r_ab
        print(
            f"  A1_BlunderCoach  vs A2_Rand   : {r_ab['wins']:3d}W-{r_ab['draws']:2d}D-{r_ab['losses']:3d}L "
            f"({r_ab['score_pct']:5.2f}%) | Elo={r_ab['elo']:+6.1f} +/- {r_ab['ci95']:4.1f} | z={r_ab['z']:+5.2f} (p={r_ab['p_val']:.2e})",
            flush=True,
        )

        all_out["seeds"][str(seed)] = seed_rec
        RES_PATH.write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    pooled = {}
    print(f"\n{'='*76}\nH50b POOLED {len(seeds)}-SEED SUMMARY ({200*len(seeds)}g paired H2H per matchup)\n{'='*76}", flush=True)
    for nm in arm_names:
        rows = [all_out["seeds"][str(s)]["arms"][nm] for s in seeds]
        entry = {
            "mean_games": round(float(np.mean([r["games"] for r in rows])), 1),
            "mean_positions": round(float(np.mean([r["positions"] for r in rows])), 1),
            "mean_node_ratio": round(float(np.mean([r["node_ratio"] for r in rows])), 4),
            "mean_d7_val_mse": round(float(np.mean([r["d7_val_mse"] for r in rows])), 6),
            "mean_d7_val_mse_crit": round(float(np.mean([r["d7_val_mse_crit"] for r in rows])), 6),
        }
        if nm != "C0_Std_d5":
            entry["pooled_vs_C0"] = pool_ptnml_stats([all_out["seeds"][str(s)]["h2h_vs_C0"][nm] for s in seeds])
        if nm in ("C2_Deep_d6", "A1_BlunderCoach", "A2_RandDeepCoach"):
            entry["pooled_vs_C1"] = pool_ptnml_stats([all_out["seeds"][str(s)]["h2h_vs_C1"][nm] for s in seeds])
        pooled[nm] = entry
        sc0 = f" | vs d5: {entry['pooled_vs_C0']['elo']:+5.1f}+/-{entry['pooled_vs_C0']['ci95']:4.1f}(z={entry['pooled_vs_C0']['z']:+5.2f})" if "pooled_vs_C0" in entry else ""
        sc1 = f" | vs d4: {entry['pooled_vs_C1']['elo']:+5.1f}+/-{entry['pooled_vs_C1']['ci95']:4.1f}(z={entry['pooled_vs_C1']['z']:+5.2f})" if "pooled_vs_C1" in entry else ""
        print(
            f"  {nm:16s} | g={entry['mean_games']:6.1f} pos={entry['mean_positions']:8.0f} nr={entry['mean_node_ratio']:.3f} | "
            f"d7val={entry['mean_d7_val_mse']:.6f}(crit={entry['mean_d7_val_mse_crit']:.6f}){sc0}{sc1}",
            flush=True,
        )
    pooled["A1_vs_A2"] = pool_ptnml_stats([all_out["seeds"][str(s)]["h2h_A1_vs_A2"] for s in seeds])
    print(
        f"  Direct A1_BlunderCoach vs A2_RandDeepCoach: "
        f"{pooled['A1_vs_A2']['elo']:+5.1f} +/- {pooled['A1_vs_A2']['ci95']:4.1f} "
        f"(z={pooled['A1_vs_A2']['z']:+5.2f}, p={pooled['A1_vs_A2']['p_val']:.2e})",
        flush=True,
    )
    all_out["pooled_summary"] = pooled
    RES_PATH.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {RES_PATH}", flush=True)


if __name__ == "__main__":
    main()

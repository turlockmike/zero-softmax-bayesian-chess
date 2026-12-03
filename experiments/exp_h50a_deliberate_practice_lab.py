"""
H50a: Machine Deliberate Practice — Equal-Compute Turning-Point Spawning Shootout on Chess RL
=============================================================================================
Tests whether Active Deliberate Practice (spawning 50% of self-play games directly from
bookmarked high-information turning points + 50% normal Move-1 games to prevent forgetting)
beats standard 100% Move-1 self-play on top of RatGN (c=2.0) at STRICTLY EQUAL TOTAL SEARCH NODES.

5 Equal-Node Arms (3 independent seeds [901, 902, 903], V14 HalfKAv2_hm 1024):
  1. C0_Move1     : 100% normal Move-1 self-play (H47 RatGN champion baseline)
  2. C1_RandMid   : 50% Move-1 + 50% spawned from uniformly random quiet G1 positions (rem_plies >= 12)
  3. A1_MarginOnly: 50% Move-1 + 50% spawned from top-15% psi'(v)^2 (knife-edge ~0.00 positions only)
  4. A2_BayesDP   : 50% Move-1 + 50% spawned from top-15% psi'(v)^2 * (phi^T Lambda_psi^-1 phi)
                    (Exact Decision-Weighted Bayesian Information Gain!)
  5. A3_SurpriseDP: 50% Move-1 + 50% spawned from top-15% psi'(v)^2 * |v_search - v_static|
                    (Decision-Weighted Tactical Turning Points!)

Each seed:
  - Shared Stage-0 (w=0 -> linear) -> Shared G1 (2,560g) -> Shared G1 RatGN(c=2.0) net + exact S8^-1
  - Measure exact total search nodes spent by C0_Move1 for 3,072 games (~230k quiet pos)
  - Every other arm runs in deterministic 256-game chunks until cum_nodes >= C0_target_nodes
  - Train every arm with identical RatGN (c=2.0) + exact Gauss-Newton Cholesky on its equal-node G2 data
  - Evaluate all arms via:
      (a) Shared unseen Move-1 validation MSE (full & critical |v| < 0.15)
      (b) 200-game paired OpenMP H2H vs C0_Move1 and vs C1_RandMid (600g pooled across 3 seeds)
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
    generate_rich_v14,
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
from train_v14_halfkav2 import (
    DEVICE,
    F_DIM,
    N_BUCKETS,
    extract_v14_batch,
    sync_v14_weights,
)

FP = ctypes.POINTER(ctypes.c_float)
U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
I16P = ctypes.POINTER(ctypes.c_int16)
U8P = ctypes.POINTER(ctypes.c_uint8)
IP = ctypes.POINTER(ctypes.c_int)

RES_PATH = ROOT / "results" / "exp_h50a_deliberate_practice_lab.json"


def bind_dp_v14(lib):
    lib.run_selfplay_batch_rich_dp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        U64P, U16P, ctypes.c_int,
        ctypes.c_float, ctypes.c_int, ctypes.c_float,
        ctypes.c_int,
        U64P, U16P, FP, FP, FP, FP, I16P, U8P,
        U64P, U16P, FP, FP, U8P,
        IP, IP,
    ]
    lib.run_selfplay_batch_rich_dp.restype = ctypes.c_int


def generate_dp_chunk(
    lib,
    n_games: int,
    depth: int,
    qdepth: int,
    node_limit: int,
    seed: int,
    spawn_bb: np.ndarray | None,
    spawn_mt: np.ndarray | None,
    spawn_prob: float,
    spawn_explore_plies: int = 2,
    spawn_explore_mult: float = 1.6,
    explore: float = 0.045,
    gamma: float = 0.992,
    td_lambda: float = 0.85,
    endgame_prob: float = 0.0,
    mid_imbal_prob: float = 0.0,
    rand_open_plies: int = 4,
    max_plies: int = 145,
    quiet_only: int = 1,
):
    lib.set_v13_flags(0, 0, 1, 0, int(quiet_only))
    max_pos = n_games * (max_plies + 10)
    bb = np.zeros((max_pos, 12), dtype=np.uint64)
    mt = np.zeros(max_pos, dtype=np.uint16)
    y = np.zeros(max_pos, dtype=np.float32)
    vpv = np.zeros(max_pos, dtype=np.float32)
    vstat = np.zeros(max_pos, dtype=np.float32)
    zmov = np.zeros(max_pos, dtype=np.float32)
    rem = np.zeros(max_pos, dtype=np.int16)
    dec = np.zeros(max_pos, dtype=np.uint8)
    rbb = np.zeros((max_pos, 12), dtype=np.uint64)
    rmt = np.zeros(max_pos, dtype=np.uint16)
    rbnd = np.zeros(max_pos, dtype=np.float32)
    rstat = np.zeros(max_pos, dtype=np.float32)
    hasr = np.zeros(max_pos, dtype=np.uint8)
    om, od = ctypes.c_int(), ctypes.c_int()

    if spawn_bb is not None and len(spawn_bb) > 0 and spawn_prob > 0.0:
        s_bb = np.ascontiguousarray(spawn_bb, dtype=np.uint64)
        s_mt = np.ascontiguousarray(spawn_mt, dtype=np.uint16)
        s_bb_p = s_bb.ctypes.data_as(U64P)
        s_mt_p = s_mt.ctypes.data_as(U16P)
        n_pool = len(s_bb)
    else:
        s_bb_p = ctypes.cast(0, U64P)
        s_mt_p = ctypes.cast(0, U16P)
        n_pool = 0

    t0 = time.perf_counter()
    n = lib.run_selfplay_batch_rich_dp(
        n_games, depth, qdepth, ctypes.c_uint64(node_limit), int(max_plies),
        ctypes.c_float(endgame_prob), ctypes.c_float(mid_imbal_prob), rand_open_plies,
        ctypes.c_float(explore), ctypes.c_float(gamma), ctypes.c_float(td_lambda), seed,
        s_bb_p, s_mt_p, n_pool,
        ctypes.c_float(spawn_prob), int(spawn_explore_plies), ctypes.c_float(spawn_explore_mult),
        max_pos,
        bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), y.ctypes.data_as(FP),
        vpv.ctypes.data_as(FP), vstat.ctypes.data_as(FP), zmov.ctypes.data_as(FP),
        rem.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
        rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP),
        rstat.ctypes.data_as(FP), hasr.ctypes.data_as(U8P),
        ctypes.byref(om), ctypes.byref(od),
    )
    dt = time.perf_counter() - t0
    nodes = int(lib.get_sp_nodes())
    return {
        "bb": bb[:n], "mt": mt[:n], "y": y[:n],
        "vpv": vpv[:n], "vstat": vstat[:n], "zmov": zmov[:n],
        "rem": rem[:n], "dec": dec[:n],
        "mates": om.value, "draws": od.value,
        "games": n_games, "nodes": nodes, "sec": dt,
    }


def generate_equal_node_dataset(
    lib,
    target_nodes: int,
    depth: int,
    qdepth: int,
    node_limit: int,
    base_seed: int,
    spawn_bb: np.ndarray | None,
    spawn_mt: np.ndarray | None,
    spawn_prob: float,
    chunk_games: int = 256,
    spawn_explore_plies: int = 2,
    spawn_explore_mult: float = 1.6,
):
    """Generate chunks until cumulative search nodes reaches target_nodes (within ~1-3%)."""
    chunks = []
    cum_nodes = 0
    cum_games = 0
    cum_mates = 0
    cum_draws = 0
    cum_sec = 0.0
    ci = 0
    while cum_nodes < target_nodes:
        # Estimate remaining games for the last partial chunk to hit target_nodes closely
        if ci > 0:
            nodes_per_game = cum_nodes / max(1, cum_games)
            rem_nodes = target_nodes - cum_nodes
            est_g = int(round(rem_nodes / max(1.0, nodes_per_game)))
            if est_g <= 16:
                break
            g_this = max(32, min(chunk_games, est_g))
        else:
            g_this = chunk_games
        ch = generate_dp_chunk(
            lib, g_this, depth, qdepth, node_limit,
            seed=base_seed + ci * 7919,
            spawn_bb=spawn_bb, spawn_mt=spawn_mt, spawn_prob=spawn_prob,
            spawn_explore_plies=spawn_explore_plies,
            spawn_explore_mult=spawn_explore_mult,
        )
        chunks.append(ch)
        cum_nodes += ch["nodes"]
        cum_games += ch["games"]
        cum_mates += ch["mates"]
        cum_draws += ch["draws"]
        cum_sec += ch["sec"]
        ci += 1
        if cum_nodes >= target_nodes * 0.985:
            break

    out = {}
    for k in ["bb", "mt", "y", "vpv", "vstat", "zmov", "rem", "dec"]:
        out[k] = np.concatenate([c[k] for c in chunks], axis=0)
    out["mates"] = cum_mates
    out["draws"] = cum_draws
    out["games"] = cum_games
    out["nodes"] = cum_nodes
    out["sec"] = cum_sec
    return out


@torch.no_grad()
def score_g1_positions(net, S8: torch.Tensor, lib, data: dict, rat_c: float = 2.0):
    """Compute exact Bayesian epistemic variance, decision sensitivity psi'(v)^2, and search surprise."""
    net.eval()
    n = len(data["y"])
    tr_my, tr_op, tr_bk, tr_ex10, tr_tot7 = extract_v14_batch(lib, data["bb"], data["mt"])
    S8_f = S8.to(device=DEVICE, dtype=torch.float32)
    ep_var = np.zeros(n, dtype=np.float32)
    for j in range(0, n, 16384):
        im = tr_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = tr_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        ex = tr_ex10[j:j + 16384].to(device=DEVICE)
        t7 = tr_tot7[j:j + 16384].to(device=DEVICE)
        bk = tr_bk[j:j + 16384].to(device=DEVICE)
        z = net.encode_z(im, io)
        phi = torch.cat([z, ex, t7], dim=1)
        vc = torch.zeros(len(im), device=DEVICE, dtype=torch.float32)
        for b_id in range(N_BUCKETS):
            m = (bk == b_id)
            if not m.any():
                continue
            pb = phi[m]
            vc[m] = ((pb @ S8_f[b_id]) * pb).sum(dim=1).clamp_min(0.0)
        ep_var[j:j + len(im)] = vc.cpu().numpy()

    vpv = data["vpv"].astype(np.float64)
    vstat = data["vstat"].astype(np.float64)
    sigma_v = max(float(np.sqrt(np.mean(vpv ** 2))), 0.05)
    psi_p2 = ((1.0 + (rat_c / sigma_v) * np.abs(vpv)) ** (-4.0)).astype(np.float32)
    surprise = np.abs(vpv - vstat).astype(np.float32)
    return {
        "ep_var": ep_var,
        "psi_p2": psi_p2,
        "bayes_dp": psi_p2 * ep_var,
        "surprise_dp": psi_p2 * surprise,
    }


@torch.no_grad()
def eval_on_shared_val(net, W8: torch.Tensor, val_pack):
    net.eval()
    va_my, va_op, va_bk, va_ex10, va_tot7, y_va_t, crit_mask = val_pack
    W8_f = W8.to(device=DEVICE, dtype=torch.float32)
    preds = []
    for j in range(0, len(y_va_t), 16384):
        im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        ex = va_ex10[j:j + 16384].to(device=DEVICE)
        t7 = va_tot7[j:j + 16384].to(device=DEVICE)
        bk = va_bk[j:j + 16384].to(device=DEVICE)
        phi = torch.cat([net.encode_z(im, io), ex, t7], dim=1)
        preds.append((phi * W8_f[bk]).sum(dim=1))
    pred = torch.cat(preds, dim=0)
    err2 = (pred - y_va_t) ** 2
    return float(err2.mean().item()), float(err2[crit_mask].mean().item())


def pool_ptnml_stats(match_list: list[dict]) -> dict:
    w = sum(m["wins"] for m in match_list)
    d = sum(m["draws"] for m in match_list)
    l = sum(m["losses"] for m in match_list)
    cd = sum(m["cap_draws"] for m in match_list)
    pt = [sum(m["ptnml"][k] for m in match_list) for k in range(5)]
    n = w + d + l
    sc = (w + 0.5 * d) / max(1, n)
    n_pairs = sum(pt)
    ps = [0.0, 0.25, 0.5, 0.75, 1.0]
    mu_p = sum(pt[k] * ps[k] for k in range(5)) / max(1, n_pairs)
    var_p = sum(pt[k] * ((ps[k] - mu_p) ** 2) for k in range(5)) / max(1, n_pairs - 1)
    se = math.sqrt(var_p / max(1, n_pairs))
    z = (sc - 0.5) / max(1e-9, se)
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    elo = -400.0 * math.log10(max(1e-4, (1.0 - sc) / max(1e-4, sc)))
    lo = max(1e-4, min(1.0 - 1e-4, sc - 1.96 * se))
    hi = max(1e-4, min(1.0 - 1e-4, sc + 1.96 * se))
    ci95 = 0.5 * (-400.0 * math.log10((1.0 - hi) / hi) - (-400.0 * math.log10((1.0 - lo) / lo)))
    return {
        "games": n, "wins": w, "draws": d, "losses": l, "cap_draws": cd,
        "score_pct": round(sc * 100.0, 2),
        "elo": round(elo, 1), "ci95": round(ci95, 1),
        "z": round(z, 2), "p_val": float(f"{p_val:.3e}"),
        "ptnml": pt,
        "per_seed_elos": [m["elo"] for m in match_list],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="901,902,903")
    ap.add_argument("--g1-games", type=int, default=2560)
    ap.add_argument("--g2-games", type=int, default=3072)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--spawn-prob", type=float, default=0.50)
    ap.add_argument("--top-frac", type=float, default=0.15)
    ap.add_argument("--min-rem-plies", type=int, default=12)
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    bind_dp_v14(lib)
    fens_100 = build_100_opening_fens()

    print(
        f"H50a Machine Deliberate Practice Shootout | device={DEVICE} | seeds={seeds} | "
        f"G1={args.g1_games}g G2={args.g2_games}g-node-budget | spawn_prob={args.spawn_prob} top_frac={args.top_frac}",
        flush=True,
    )

    arm_names = ["C0_Move1", "C1_RandMid", "A1_MarginOnly", "A2_BayesDP", "A3_SurpriseDP"]
    all_out = {
        "experiment": "H50a_deliberate_practice_equal_nodes",
        "config": vars(args),
        "seeds": {},
    }

    for seed in seeds:
        print(f"\n{'='*76}\nH50a SEED {seed}: Shared Stage-0 -> G1 ({args.g1_games}g) -> G1 RatGN(c=2.0)\n{'='*76}", flush=True)
        # Stage 0 -> Shared G1 -> Shared G1 RatGN net
        s0_W8, s0_S8, _, _, s0_el = run_stage0_zero_bootstrap(lib, seed=seed)
        sync_linear_v14(lib, s0_W8, s0_S8)
        lib.set_sp_config(0, 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 1)
        g1_data = generate_dp_chunk(
            lib, n_games=args.g1_games, depth=5, qdepth=5, node_limit=22000,
            seed=seed * 100 + 11, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
            explore=0.055, gamma=0.992, td_lambda=0.92,
            endgame_prob=0.12, mid_imbal_prob=0.12, rand_open_plies=4,
        )
        print(f"  [Seed {seed} G1 Datagen] {len(g1_data['y']):,} quiet pos from {args.g1_games}g | s0={s0_el:.1f}s g1={g1_data['sec']:.1f}s", flush=True)

        g1_net, g1_W8, g1_S8, g1_dv, g1_pv6, g1_info = train_ratgn_generation(
            lib, g1_data, rat_c=2.0, prev_net=None, epochs=args.epochs, lr=9e-4, seed=seed * 100 + 21,
        )
        print(f"  [Seed {seed} G1 RatGN] val_mse={g1_info['chol_val_mse']:.6f} | train={g1_info['train_sec']:.1f}s", flush=True)

        # Score G1 quiet positions to construct deliberate-practice spawn pools
        t_sc = time.perf_counter()
        scores = score_g1_positions(g1_net, g1_S8, lib, g1_data, rat_c=2.0)
        elig = np.where(g1_data["rem"] >= args.min_rem_plies)[0]
        k_top = max(2048, int(len(elig) * args.top_frac))

        def pick_pool(score_arr: np.ndarray | None):
            if score_arr is None:
                idx = elig
            else:
                sub = score_arr[elig]
                top_local = np.argpartition(sub, -k_top)[-k_top:]
                idx = elig[top_local]
            return g1_data["bb"][idx], g1_data["mt"][idx], {
                "pool_n": int(len(idx)),
                "mean_abs_vpv": round(float(np.mean(np.abs(g1_data["vpv"][idx]))), 4),
                "mean_ep_var": round(float(np.mean(scores["ep_var"][idx])), 5),
                "mean_surprise": round(float(np.mean(np.abs(g1_data["vpv"][idx] - g1_data["vstat"][idx]))), 4),
                "mean_rem_plies": round(float(np.mean(g1_data["rem"][idx])), 1),
            }

        pools = {
            "C0_Move1": (None, None, {"pool_n": 0}),
            "C1_RandMid": pick_pool(None),
            "A1_MarginOnly": pick_pool(scores["psi_p2"]),
            "A2_BayesDP": pick_pool(scores["bayes_dp"]),
            "A3_SurpriseDP": pick_pool(scores["surprise_dp"]),
        }
        print(f"  [Seed {seed} Pool Selection] {time.perf_counter()-t_sc:.2f}s | elig={len(elig):,} | k_top={k_top:,}", flush=True)
        for nm in ["C1_RandMid", "A1_MarginOnly", "A2_BayesDP", "A3_SurpriseDP"]:
            ps = pools[nm][2]
            print(
                f"    Pool {nm:13s}: n={ps['pool_n']:6d} | mean|v|={ps['mean_abs_vpv']:.4f} | "
                f"ep_var={ps['mean_ep_var']:.5f} | surp={ps['mean_surprise']:.4f} | rem={ps['mean_rem_plies']:.1f}",
                flush=True,
            )

        # Sync G1 RatGN net into C++ engine for all G2 arms
        sync_v14_weights(lib, g1_net, g1_W8, g1_S8, g1_dv, g1_pv6)
        lib.set_sp_config(0, 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 1)

        # Generate C0_Move1 baseline first to set the EXACT node budget
        c0_data = generate_dp_chunk(
            lib, n_games=args.g2_games, depth=5, qdepth=5, node_limit=22000,
            seed=seed * 1000 + 100, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
        )
        target_nodes = c0_data["nodes"]
        print(
            f"  [Seed {seed} G2 C0_Move1     ] games={c0_data['games']:4d} | pos={len(c0_data['y']):7,d} | "
            f"nodes={c0_data['nodes']:11,d} | mates={100*c0_data['mates']/max(1,c0_data['games']):5.1f}% | {c0_data['sec']:.1f}s",
            flush=True,
        )

        # Hold out a clean shared Move-1 validation set from a separate C0 probe batch
        val_raw = generate_dp_chunk(
            lib, n_games=384, depth=5, qdepth=5, node_limit=22000,
            seed=seed * 1000 + 999, spawn_bb=None, spawn_mt=None, spawn_prob=0.0,
        )
        va_my, va_op, va_bk, va_ex10, va_tot7 = extract_v14_batch(lib, val_raw["bb"], val_raw["mt"])
        y_va_t = torch.from_numpy(val_raw["y"]).to(DEVICE)
        crit_mask = torch.from_numpy(np.abs(val_raw["vpv"]) < 0.15).to(DEVICE)
        shared_val = (va_my, va_op, va_bk, va_ex10, va_tot7, y_va_t, crit_mask)

        arm_datasets = {"C0_Move1": c0_data}
        for ai, nm in enumerate(arm_names[1:], start=1):
            s_bb, s_mt, _ = pools[nm]
            ds = generate_equal_node_dataset(
                lib, target_nodes=target_nodes, depth=5, qdepth=5, node_limit=22000,
                base_seed=seed * 1000 + 100 + ai * 17,
                spawn_bb=s_bb, spawn_mt=s_mt, spawn_prob=args.spawn_prob,
                chunk_games=256, spawn_explore_plies=2, spawn_explore_mult=1.6,
            )
            arm_datasets[nm] = ds
            print(
                f"  [Seed {seed} G2 {nm:13s}] games={ds['games']:4d} | pos={len(ds['y']):7,d} | "
                f"nodes={ds['nodes']:11,d} ({ds['nodes']/target_nodes:.3f}x) | "
                f"mates={100*ds['mates']/max(1,ds['games']):5.1f}% | {ds['sec']:.1f}s",
                flush=True,
            )

        # Train every arm identically with RatGN (c=2.0) warm-started from identical g1_net
        models = {}
        seed_rec = {"target_nodes": int(target_nodes), "arms": {}, "h2h_vs_C0": {}, "h2h_vs_C1": {}}
        print(f"  --- Seed {seed}: Training 5 Equal-Node Arms (RatGN c=2.0, {args.epochs} ep) ---", flush=True)
        for nm in arm_names:
            ds = arm_datasets[nm]
            tr_net, tr_W8, tr_S8, tr_dv, tr_pv6, tr_info = train_ratgn_generation(
                lib, ds, rat_c=2.0, prev_net=g1_net, epochs=args.epochs, lr=8e-4, seed=seed * 100 + 55,
            )
            sh_mse, sh_crit = eval_on_shared_val(tr_net, tr_W8, shared_val)
            models[nm] = pack_v14_model(tr_net, tr_W8, tr_S8, tr_dv, tr_pv6)
            seed_rec["arms"][nm] = {
                "games": int(ds["games"]),
                "positions": int(len(ds["y"])),
                "nodes": int(ds["nodes"]),
                "node_ratio": round(ds["nodes"] / target_nodes, 4),
                "mates_pct": round(100.0 * ds["mates"] / max(1, ds["games"]), 2),
                "datagen_sec": round(ds["sec"], 2),
                "train_sec": round(tr_info["train_sec"], 2),
                "mean_abs_vpv_data": round(float(np.mean(np.abs(ds["vpv"]))), 4),
                "shared_val_mse": round(sh_mse, 6),
                "shared_val_mse_crit": round(sh_crit, 6),
                "pool_stats": pools[nm][2],
            }
            print(
                f"  [Train {nm:13s}] pos={len(ds['y']):7,d} | mean|v|={seed_rec['arms'][nm]['mean_abs_vpv_data']:.4f} | "
                f"shared_val={sh_mse:.6f} (crit={sh_crit:.6f}) | {tr_info['train_sec']:.1f}s",
                flush=True,
            )

        print(f"  --- Seed {seed}: 200g Paired H2H vs C0_Move1 (d=5+q5, 22k nds) ---", flush=True)
        for nm in arm_names[1:]:
            r = h2h_v14(lib, models[nm], models["C0_Move1"], fens_100, depth=5, qdepth=5, node_limit=22000)
            seed_rec["h2h_vs_C0"][nm] = r
            print(
                f"  {nm:13s} vs C0_Move1  : {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
                f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} (p={r['p_val']:.2e})",
                flush=True,
            )

        print(f"  --- Seed {seed}: 200g Paired H2H vs C1_RandMid (d=5+q5, 22k nds) ---", flush=True)
        for nm in arm_names[2:]:
            r = h2h_v14(lib, models[nm], models["C1_RandMid"], fens_100, depth=5, qdepth=5, node_limit=22000)
            seed_rec["h2h_vs_C1"][nm] = r
            print(
                f"  {nm:13s} vs C1_RandMid: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
                f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} (p={r['p_val']:.2e})",
                flush=True,
            )

        all_out["seeds"][str(seed)] = seed_rec
        RES_PATH.write_text(json.dumps(all_out, indent=2), encoding="utf-8")

    # Pooled 3-seed summary
    pooled = {}
    print(f"\n{'='*76}\nH50a POOLED {len(seeds)}-SEED SUMMARY ({200*len(seeds)}g paired H2H per matchup)\n{'='*76}", flush=True)
    for nm in arm_names:
        arm_rows = [all_out["seeds"][str(s)]["arms"][nm] for s in seeds]
        entry = {
            "mean_games": round(float(np.mean([r["games"] for r in arm_rows])), 1),
            "mean_positions": round(float(np.mean([r["positions"] for r in arm_rows])), 1),
            "mean_node_ratio": round(float(np.mean([r["node_ratio"] for r in arm_rows])), 4),
            "mean_datagen_sec": round(float(np.mean([r["datagen_sec"] for r in arm_rows])), 1),
            "mean_shared_val_mse": round(float(np.mean([r["shared_val_mse"] for r in arm_rows])), 6),
            "mean_shared_val_mse_crit": round(float(np.mean([r["shared_val_mse_crit"] for r in arm_rows])), 6),
        }
        if nm != "C0_Move1":
            entry["pooled_vs_C0"] = pool_ptnml_stats([all_out["seeds"][str(s)]["h2h_vs_C0"][nm] for s in seeds])
        if nm not in ("C0_Move1", "C1_RandMid"):
            entry["pooled_vs_C1"] = pool_ptnml_stats([all_out["seeds"][str(s)]["h2h_vs_C1"][nm] for s in seeds])
        pooled[nm] = entry
        s_c0 = f" | vs C0: {entry['pooled_vs_C0']['elo']:+5.1f} +/- {entry['pooled_vs_C0']['ci95']:4.1f} (z={entry['pooled_vs_C0']['z']:+5.2f}, p={entry['pooled_vs_C0']['p_val']:.2e})" if "pooled_vs_C0" in entry else ""
        s_c1 = f" | vs C1: {entry['pooled_vs_C1']['elo']:+5.1f} +/- {entry['pooled_vs_C1']['ci95']:4.1f} (z={entry['pooled_vs_C1']['z']:+5.2f})" if "pooled_vs_C1" in entry else ""
        print(
            f"  {nm:13s} | g={entry['mean_games']:6.1f} pos={entry['mean_positions']:8.0f} nr={entry['mean_node_ratio']:.3f} | "
            f"val={entry['mean_shared_val_mse']:.6f} (crit={entry['mean_shared_val_mse_crit']:.6f}){s_c0}{s_c1}",
            flush=True,
        )

    all_out["pooled_summary"] = pooled
    RES_PATH.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {RES_PATH}", flush=True)


if __name__ == "__main__":
    main()

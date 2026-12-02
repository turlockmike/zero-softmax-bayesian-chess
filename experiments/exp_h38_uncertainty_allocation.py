"""
H38: Multi-Seed Equal-Compute Controlled Study of Uncertainty-Guided Self-Play Allocation
=========================================================================================
Rigorous scientific test of the strongest candidate claim for Bayesian uncertainty in pure
self-play chess RL:

  Question: Under STRICTLY EQUAL TOTAL SEARCH NODES (not just wall-clock!) and a TRUE
  N-independent constant Bayesian prior Lambda_0 (fixing V10's N-scaled prior bug so Sigma
  is a true conjugate posterior), does Bayesian uncertainty-guided depth allocation
  (`UncWake`, d=2->6) beat:
    1. `RandWake`   — KataGo-style playout cap randomization (random d=2->6 wake matching
                      UncWake's exact empirical wake rate schedule!)
    2. `MarginWake` — Non-Bayesian move-margin wake (q1 - q2 < delta, NO Sigma^2, matching
                      UncWake's exact empirical wake rate!)
    3. `FixedDepth` — Uniform fixed depth d=4 search (no shallow/deep switching)

Design:
  - 5 independent seeds: [101, 202, 303, 404, 505]
  - Shared per-seed warmup (d=2 + d=3 from zero weights, ~100k positions) cloned identically
    into all 4 arms for clean paired variance reduction.
  - Strictly equal allocation budget: 2.0e9 (2.0 billion) total search nodes per arm.
  - High-N evaluation: 100 diverse opening FENs x 2 colors = 200 paired H2H games per matchup
    per seed at d=6+q5 (80k nodes), aggregating to 1,000 paired games (500 pairs) per
    matchup (6,000 games total) with exact Pentanomial [LL, LD, WL/DD, WD, WW] 95% Elo CIs
    and two-sided p-values.
"""

import ctypes
import json
import math
import sys
import time
from pathlib import Path

import chess
import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v10_train import (
    DualBuffer,
    ExactBayesianHead814,
    load_cpp_v10,
    sync_weights_v10,
    verify_v10_parity,
)

U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
FP = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)
IP = ctypes.POINTER(ctypes.c_int)

SEEDS = [101, 202, 303, 404, 505]
NODE_BUDGET = 2_000_000_000  # 2.0B exact search nodes per arm in the allocation phase
H2H_DEPTH = 6
H2H_QDEPTH = 5
H2H_NODE_LIMIT = 80_000
H2H_MAX_PLIES = 260


def bind_h38_cpp(lib):
    lib.set_sp_config.argtypes = [
        ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
    ]
    lib.get_sp_stats.argtypes = [IP, IP, FP]
    lib.get_sp_nodes.argtypes = []
    lib.get_sp_nodes.restype = ctypes.c_uint64
    lib.play_h2h_v10_batch.argtypes = [
        FP, FP, FP, FP, ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        IP, IP, IP, IP, IP,
    ]


def build_100_opening_fens() -> list[str]:
    """Load all 55 openings from engine/openings.epd + 45 deterministic diverse 4-ply openings."""
    fens = []
    seen = set()
    epd_path = REPO_ROOT / "engine" / "openings.epd"
    for line in epd_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        parts = s.split()
        fen = s if len(parts) >= 6 else (s + " 0 1")
        key = " ".join(fen.split()[:4])
        if key not in seen:
            seen.add(key)
            fens.append(fen)

    # Deterministically expand to 100 distinct balanced 4-ply openings
    rng = np.random.default_rng(38038)
    first_moves = ["e2e4", "d2d4", "c2c4", "g1f3", "b1c3", "f2f4", "g2g3", "b2b3"]
    attempts = 0
    while len(fens) < 100 and attempts < 5000:
        attempts += 1
        b = chess.Board()
        m0 = chess.Move.from_uci(first_moves[attempts % len(first_moves)])
        b.push(m0)
        ok = True
        for _ in range(3):
            legal = [m for m in b.legal_moves if not b.is_capture(m) and not b.gives_check(m)]
            if not legal:
                ok = False
                break
            b.push(legal[int(rng.integers(0, len(legal)))])
        if not ok:
            continue
        fen = b.fen()
        key = " ".join(fen.split()[:4])
        if key not in seen:
            seen.add(key)
            fens.append(fen)

    assert len(fens) == 100, f"Expected 100 openings, got {len(fens)}"
    return fens


def clone_head(src: ExactBayesianHead814) -> ExactBayesianHead814:
    dst = ExactBayesianHead814(obs_var=src.obs_var, constant_prior=src.constant_prior)
    dst.Lambda = src.Lambda.clone()
    dst.Sigma = src.Sigma.clone()
    dst.w = src.w.clone()
    return dst


def clone_buffer(src: DualBuffer) -> DualBuffer:
    dst = DualBuffer(cap_all=src.cap_all, cap_dec=src.cap_dec)
    dst.a_len = src.a_len
    dst.a_ptr = src.a_ptr
    dst.d_len = src.d_len
    dst.d_ptr = src.d_ptr
    dst.a_bb[:src.a_len] = src.a_bb[:src.a_len]
    dst.a_mt[:src.a_len] = src.a_mt[:src.a_len]
    dst.a_y[:src.a_len] = src.a_y[:src.a_len]
    dst.d_bb[:src.d_len] = src.d_bb[:src.d_len]
    dst.d_mt[:src.d_len] = src.d_mt[:src.d_len]
    dst.d_y[:src.d_len] = src.d_y[:src.d_len]
    return dst


def run_warmup(lib, seed: int):
    """Shared zero-to-warmup bootstrap for seed `seed` using true constant Bayesian prior."""
    head = ExactBayesianHead814(obs_var=0.14, constant_prior=True)
    buf = DualBuffer(cap_all=1_800_000, cap_dec=1_200_000)
    max_batch = 320 * 165
    out_bb = np.zeros((max_batch, 12), dtype=np.uint64)
    out_mt = np.zeros(max_batch, dtype=np.uint16)
    out_y = np.zeros(max_batch, dtype=np.float32)
    out_dec = np.zeros(max_batch, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    np.random.seed(seed)
    torch.manual_seed(seed)

    schedule = [
        (256, 2, 3, 2500, 0.45, 0.30, 95, 0.98, 0.80),
        (256, 2, 3, 2500, 0.40, 0.25, 100, 0.95, 0.78),
        (224, 3, 4, 8000, 0.22, 0.22, 120, 0.85, 0.74),
        (224, 3, 4, 8000, 0.18, 0.20, 120, 0.85, 0.72),
        (224, 3, 4, 8000, 0.15, 0.18, 125, 0.85, 0.72),
    ]
    warm_nodes = 0
    for rd, (ng, sd, qd, nlim, eg_p, mid_p, mp, tdl, df) in enumerate(schedule, 1):
        lib.set_sp_config(3, ctypes.c_float(0.02), 0, ctypes.c_float(1.1), ctypes.c_float(0.0008), 2)
        sync_weights_v10(lib, head)
        nw = lib.run_selfplay_batch(
            ng, sd, qd, ctypes.c_uint64(nlim), mp,
            ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
            ctypes.c_float(0.18), ctypes.c_float(0.985), ctypes.c_float(tdl),
            seed * 1000 + rd, max_batch,
            out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
            out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        warm_nodes += int(lib.get_sp_nodes())
        buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        r_bb, r_mt, r_y = buf.sample(min(200_000, buf.a_len), dec_frac=df)
        head.exact_refit(lib, r_bb, r_mt, r_y)

    return head, buf, warm_nodes


def run_allocation_arm(
    lib,
    arm_name: str,
    seed: int,
    base_head: ExactBayesianHead814,
    base_buf: DualBuffer,
    node_budget: int,
    target_wake_curve: list[tuple[float, float]] | None = None,
):
    """Run one allocation arm for STRICTLY equal total search nodes."""
    head = clone_head(base_head)
    buf = clone_buffer(base_buf)
    np.random.seed(seed + 777)
    torch.manual_seed(seed + 777)

    max_batch = 320 * 165
    out_bb = np.zeros((max_batch, 12), dtype=np.uint64)
    out_mt = np.zeros(max_batch, dtype=np.uint16)
    out_y = np.zeros(max_batch, dtype=np.float32)
    out_dec = np.zeros(max_batch, dtype=np.uint8)
    cm, cd, cw, cmv = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    csig = ctypes.c_float()

    def interp_target_wake(frac: float) -> float:
        if not target_wake_curve:
            return 0.70
        for f, w in target_wake_curve:
            if frac <= f:
                return w
        return target_wake_curve[-1][1]

    t0 = time.perf_counter()
    cum_nodes = 0
    total_games = 0
    total_mates = 0
    total_pos = 0
    tot_wokes = 0
    tot_moves = 0
    rd = 0
    wake_curve = []
    margin_delta = 0.012  # adaptive threshold for MarginWake to match UncWake's wake rate

    while cum_nodes < node_budget:
        rd += 1
        frac = min(1.0, cum_nodes / float(node_budget))

        if arm_name == "UncWake":
            active_meta, sd, qd, nlim, base_ng = 1, 6, 5, 45_000, 96
            act_z, act_var = 0.65, 0.0006
        elif arm_name == "RandWake":
            active_meta, sd, qd, nlim, base_ng = 2, 6, 5, 45_000, 96
            act_z, act_var = interp_target_wake(frac), 0.0006
        elif arm_name == "MarginWake":
            active_meta, sd, qd, nlim, base_ng = 3, 6, 5, 45_000, 96
            act_z, act_var = margin_delta, 0.0006
        elif arm_name == "FixedDepth":
            active_meta, sd, qd, nlim, base_ng = 0, 4, 5, 18_000, 144
            act_z, act_var = 1.0, 0.001
        else:
            raise ValueError(arm_name)

        # Estimate remaining games for final batch so cum_nodes lands within ~1-2% of node_budget
        ng = base_ng
        if total_games > 0:
            nds_per_game = cum_nodes / float(total_games)
            rem_games = int(round((node_budget - cum_nodes) / max(1.0, nds_per_game)))
            if rem_games < ng:
                ng = max(16, rem_games)

        lib.set_sp_config(3, ctypes.c_float(0.02), active_meta, ctypes.c_float(act_z), ctypes.c_float(act_var), 2)
        sync_weights_v10(lib, head)

        nw = lib.run_selfplay_batch(
            ng, sd, qd, ctypes.c_uint64(nlim), 140,
            ctypes.c_float(0.08), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.12), ctypes.c_float(0.985), ctypes.c_float(0.80),
            seed * 10000 + rd * 997, max_batch,
            out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
            out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        lib.get_sp_stats(ctypes.byref(cw), ctypes.byref(cmv), ctypes.byref(csig))
        b_nodes = int(lib.get_sp_nodes())
        cum_nodes += b_nodes
        total_games += ng
        total_mates += cm.value
        total_pos += nw
        tot_wokes += cw.value
        tot_moves += cmv.value

        b_wake = cw.value / max(1, cmv.value)
        wake_curve.append((min(1.0, cum_nodes / float(node_budget)), b_wake))

        if arm_name == "MarginWake":
            tgt = interp_target_wake(frac)
            # If waking too often (b_wake > tgt), decrease margin_delta; if too rarely, increase margin_delta
            margin_delta = float(np.clip(margin_delta * math.exp(1.2 * (tgt - b_wake)), 0.0005, 0.25))

        buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        r_bb, r_mt, r_y = buf.sample(min(200_000, buf.a_len), dec_frac=0.68)
        head.exact_refit(lib, r_bb, r_mt, r_y)

    # Final full refit on 450k positions (identical across all 4 arms)
    r_bb, r_mt, r_y = buf.sample(min(450_000, buf.a_len), dec_frac=0.68)
    head.exact_refit(lib, r_bb, r_mt, r_y)

    el = time.perf_counter() - t0
    mate_pct = total_mates / max(1, total_games) * 100.0
    wake_pct = tot_wokes / max(1, tot_moves) * 100.0
    mg_w = [round(float((head.w[768 + i] - 0.5 * head.w[774 + i]).item()), 4) for i in range(5)]
    print(
        f"    [{arm_name:10s}] nodes={cum_nodes/1e9:.3f}B | t={el:5.1f}s | rounds={rd:2d} | "
        f"games={total_games:4d} | mates={mate_pct:4.1f}% | wake={wake_pct:5.1f}% | MG={mg_w}",
        flush=True,
    )
    meta = {
        "arm": arm_name,
        "nodes": cum_nodes,
        "wall_s": round(el, 2),
        "rounds": rd,
        "games": total_games,
        "mates": total_mates,
        "mate_pct": round(mate_pct, 2),
        "pos": total_pos,
        "wake_pct": round(wake_pct, 2),
        "mean_sig_end": round(float(csig.value), 5),
        "mg_diffs": mg_w,
    }
    return head, meta, wake_curve


def eval_pair_cpp(lib, headA: ExactBayesianHead814, headB: ExactBayesianHead814, fens_bytes: bytes, n_fens: int):
    wA = np.ascontiguousarray(headA.w.detach().cpu().numpy(), dtype=np.float32)
    sA = np.ascontiguousarray(headA.Sigma.detach().cpu().numpy(), dtype=np.float32)
    wB = np.ascontiguousarray(headB.w.detach().cpu().numpy(), dtype=np.float32)
    sB = np.ascontiguousarray(headB.Sigma.detach().cpu().numpy(), dtype=np.float32)
    ow, od, ol, ocap = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    optn = (ctypes.c_int * 5)()
    lib.play_h2h_v10_batch(
        wA.ctypes.data_as(FP), sA.ctypes.data_as(FP),
        wB.ctypes.data_as(FP), sB.ctypes.data_as(FP),
        fens_bytes, n_fens, H2H_DEPTH, H2H_QDEPTH, ctypes.c_uint64(H2H_NODE_LIMIT), H2H_MAX_PLIES,
        ctypes.byref(ow), ctypes.byref(od), ctypes.byref(ol), ctypes.byref(ocap), optn,
    )
    w, d, l, cap_d = ow.value, od.value, ol.value, ocap.value
    ptnml = [int(optn[i]) for i in range(5)]
    return {"wins": w, "draws": d, "losses": l, "cap_draws": cap_d, "ptnml": ptnml}


def pentanomial_stats(ptnml: list[int]):
    """Exact paired Pentanomial score, Elo diff, 95% Elo CI, z-score, and two-sided p-value."""
    n_pairs = sum(ptnml)
    if n_pairs == 0:
        return {}
    # Pair scores in [0, 1]: 0.0 (LL), 0.25 (LD), 0.5 (WL/DD), 0.75 (WD), 1.0 (WW)
    vals = [0.0, 0.25, 0.5, 0.75, 1.0]
    mu = sum(v * c for v, c in zip(vals, ptnml)) / n_pairs
    var = sum(c * (v - mu) ** 2 for v, c in zip(vals, ptnml)) / max(1, n_pairs - 1)
    se = math.sqrt(var / n_pairs)

    def score_to_elo(s: float) -> float:
        s_cl = max(1e-4, min(1.0 - 1e-4, s))
        return -400.0 * math.log10(1.0 / s_cl - 1.0)

    elo = score_to_elo(mu)
    elo_lo = score_to_elo(mu - 1.96 * se)
    elo_hi = score_to_elo(mu + 1.96 * se)
    z = (mu - 0.5) / max(1e-9, se)
    p_two = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "n_pairs": n_pairs,
        "n_games": 2 * n_pairs,
        "score_pct": round(mu * 100.0, 2),
        "se_pct": round(se * 100.0, 2),
        "elo_diff": round(elo, 1),
        "elo_ci95_lo": round(elo_lo, 1),
        "elo_ci95_hi": round(elo_hi, 1),
        "elo_err95": round(0.5 * (elo_hi - elo_lo), 1),
        "z_score": round(z, 2),
        "p_value_two_sided": round(p_two, 5),
        "ptnml": ptnml,
    }


def main():
    t_all = time.perf_counter()
    lib = load_cpp_v10(EXP_DIR)
    bind_h38_cpp(lib)

    # Verify bit-exact parity before starting
    test_head = ExactBayesianHead814(obs_var=0.14, constant_prior=True)
    verify_v10_parity(lib, test_head)

    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")

    arms = ["UncWake", "MarginWake", "RandWake", "FixedDepth"]
    matchups = [
        ("UncWake", "RandWake"),
        ("UncWake", "MarginWake"),
        ("UncWake", "FixedDepth"),
        ("MarginWake", "RandWake"),
        ("MarginWake", "FixedDepth"),
        ("RandWake", "FixedDepth"),
    ]

    print("=" * 88, flush=True)
    print(f"H38: 5-Seed Equal-Compute Allocation Study ({NODE_BUDGET/1e9:.1f}B nodes/arm, {len(fens)*2}g/matchup/seed)", flush=True)
    print(f"     Constant Bayesian Prior Lambda_0=True | Arms: {arms}", flush=True)
    print("=" * 88, flush=True)

    per_seed = {}
    agg_matchups = {f"{a}_vs_{b}": {"wins": 0, "draws": 0, "losses": 0, "cap_draws": 0, "ptnml": [0, 0, 0, 0, 0], "seed_scores": []} for a, b in matchups}
    agg_arms = {arm: [] for arm in arms}

    for si, seed in enumerate(SEEDS, 1):
        t_seed = time.perf_counter()
        print(f"\n--- Seed {si}/{len(SEEDS)} (seed={seed}) ---", flush=True)
        base_head, base_buf, warm_nodes = run_warmup(lib, seed)
        print(f"  Warmup done (nodes={warm_nodes/1e6:.1f}M, pos={base_buf.a_len})", flush=True)

        heads = {}
        arm_meta = {}
        # Run UncWake first so RandWake & MarginWake match its exact empirical wake-rate curve!
        heads["UncWake"], arm_meta["UncWake"], unc_curve = run_allocation_arm(
            lib, "UncWake", seed, base_head, base_buf, NODE_BUDGET, None
        )
        for arm in ("MarginWake", "RandWake", "FixedDepth"):
            heads[arm], arm_meta[arm], _ = run_allocation_arm(
                lib, arm, seed, base_head, base_buf, NODE_BUDGET, unc_curve
            )
        for arm in arms:
            agg_arms[arm].append(arm_meta[arm])

        # High-N paired H2H for all 6 pairwise matchups (200 games each = 1,200 games/seed)
        seed_h2h = {}
        for a, b in matchups:
            key = f"{a}_vs_{b}"
            r = eval_pair_cpp(lib, heads[a], heads[b], fens_bytes, len(fens))
            st = pentanomial_stats(r["ptnml"])
            seed_h2h[key] = {**r, **st}
            agg_matchups[key]["wins"] += r["wins"]
            agg_matchups[key]["draws"] += r["draws"]
            agg_matchups[key]["losses"] += r["losses"]
            agg_matchups[key]["cap_draws"] += r["cap_draws"]
            for k in range(5):
                agg_matchups[key]["ptnml"][k] += r["ptnml"][k]
            agg_matchups[key]["seed_scores"].append(st["score_pct"])
            print(
                f"    H2H {a:10s} vs {b:10s} (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
                f"({st['score_pct']:5.2f}%, {st['elo_diff']:+5.1f} +/- {st['elo_err95']:4.1f} Elo, p={st['p_value_two_sided']:.4f})",
                flush=True,
            )

        per_seed[str(seed)] = {"warmup_nodes": warm_nodes, "arms": arm_meta, "h2h": seed_h2h}
        print(f"  Seed {seed} finished in {time.perf_counter() - t_seed:.1f}s", flush=True)

    # Aggregate 5-seed summary (1,000 paired games per matchup!)
    print("\n" + "=" * 88, flush=True)
    print("H38 AGGREGATE 5-SEED SUMMARY (1,000 paired games / 500 pairs per matchup, d=6+q5 80k)", flush=True)
    print("=" * 88, flush=True)

    arm_summary = {}
    for arm in arms:
        rows = agg_arms[arm]
        arm_summary[arm] = {
            "mean_nodes_B": round(float(np.mean([r["nodes"] for r in rows])) / 1e9, 4),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 2),
            "mean_games": round(float(np.mean([r["games"] for r in rows])), 1),
            "mean_pos": round(float(np.mean([r["pos"] for r in rows])), 1),
            "mean_mate_pct": round(float(np.mean([r["mate_pct"] for r in rows])), 2),
            "mean_wake_pct": round(float(np.mean([r["wake_pct"] for r in rows])), 2),
        }
        s = arm_summary[arm]
        print(
            f"  ARM {arm:10s}: nodes={s['mean_nodes_B']:.3f}B | t={s['mean_wall_s']:5.1f}s | "
            f"games={s['mean_games']:6.1f} | mates={s['mean_mate_pct']:4.1f}% | wake={s['mean_wake_pct']:5.1f}%",
            flush=True,
        )

    final_matchups = {}
    print("-" * 88, flush=True)
    for a, b in matchups:
        key = f"{a}_vs_{b}"
        m = agg_matchups[key]
        st = pentanomial_stats(m["ptnml"])
        final_matchups[key] = {
            "wins": m["wins"], "draws": m["draws"], "losses": m["losses"], "cap_draws": m["cap_draws"],
            "seed_scores_pct": m["seed_scores"],
            **st,
        }
        print(
            f"  {a:10s} vs {b:10s} ({st['n_games']}g): {m['wins']:3d}W-{m['draws']:3d}D-{m['losses']:3d}L "
            f"| {st['score_pct']:5.2f}% | {st['elo_diff']:+6.1f} +/- {st['elo_err95']:4.1f} Elo "
            f"| z={st['z_score']:+5.2f} | p={st['p_value_two_sided']:.5f} | seeds={m['seed_scores']}",
            flush=True,
        )

    out = {
        "experiment": "H38_multi_seed_equal_compute_uncertainty_allocation",
        "config": {
            "seeds": SEEDS,
            "node_budget_per_arm": NODE_BUDGET,
            "constant_prior": True,
            "h2h_depth": H2H_DEPTH,
            "h2h_qdepth": H2H_QDEPTH,
            "h2h_node_limit": H2H_NODE_LIMIT,
            "n_openings": len(fens),
            "games_per_matchup_per_seed": len(fens) * 2,
            "total_games_per_matchup": len(fens) * 2 * len(SEEDS),
            "total_wall_s": round(time.perf_counter() - t_all, 1),
        },
        "arm_summary": arm_summary,
        "aggregate_matchups": final_matchups,
        "per_seed": per_seed,
        "opening_fens": fens,
    }
    out_path = REPO_ROOT / "results" / "exp_h38_uncertainty_allocation.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H38 results -> {out_path} (total time {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

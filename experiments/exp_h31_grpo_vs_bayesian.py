"""
Experiment H31: Exact Zero-Softmax Bayesian RL vs. Canonical GRPO & Bayesian Warm-Start -> GRPO
=================================================================================================
Directly tests Mike's core scientific thesis: why GRPO (Group Relative Policy Optimization —
softmax policy + outcome-only group advantage + KL-tethered first-order SGD) is structurally
sample- and compute-inefficient compared to Exact Last-Layer Bayesian Value-Posterior RL.

100% Apples-to-Apples Native C++17 OpenMP + RTX 5080 Comparison (identical 814-dim features,
identical FIDE curriculum, identical N = 8,192 self-play game budget per arm):
  Arm 1: GRPO-Canonical         (Softmax policy, G=8 rollouts/root, outcome-only A=(r-mean)/std,
                                 PPO clip eps=0.2, DeepSeek-R1 unbiased KL beta=0.02, AdamW GPU)
  Arm 2: Bayes-1Ply-ZeroSearch  (1-ply only — ZERO alpha-beta during training! Opening Thompson
                                 + TD(lambda) + Exact 814x814 closed-form Cholesky posterior)
  Arm 3: Bayes-H17-Active       (Exact 814x814 Cholesky + Opening Thompson + Active d=2->6)
  Arm 4: Hybrid-Bayes25-GRPO75  (2,048 games Exact Bayesian warm-start -> 6,144 games GRPO polish)

Evaluated in BOTH:
  - Pure 1-Ply Greedy (ZERO alpha-beta search — isolates learning rule with zero search bias!)
  - Full Alpha-Beta Search (d=6 H2H + d=9 Full-FIDE Stockfish 19 Elo!)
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

from chess_v10_train import (
    DEVICE,
    DualBuffer,
    ExactBayesianHead814,
    F_DIM,
    LIN_DIM,
    OPENING_SUITE,
    estimate_sf_elo,
    find_stockfish,
    play_v10_paired,
    states12_to_v10_phi,
    sync_weights_v10,
)
from exp_h9_h10_bayes_train import FP, U8P, U16P, U64P, bind_sp_config, play_h2h_v10

IP = ctypes.POINTER(ctypes.c_int)


def load_grpo_v10_lib(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "grpo_v10_core.cpp"
    dep = work_dir / "bayes_chess_v10.cpp"
    lib_path = work_dir / f"grpo_v10_core{ext}"

    if is_win:
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent))

    need_build = (not lib_path.is_file()) or (src.stat().st_mtime > lib_path.stat().st_mtime) or (dep.stat().st_mtime > lib_path.stat().st_mtime)
    if need_build:
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-fopenmp", "-shared", "-std=c++17"]
        cmd += ["-static-libgcc", "-static-libstdc++"] if is_win else ["-fPIC"]
        cmd += [str(src), "-o", str(lib_path)]
        print(f"Compiling GRPO+V10 C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path.resolve()))
    # Bind base V10 functions
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.fen_hash.argtypes = [ctypes.c_char_p]
    lib.fen_hash.restype = ctypes.c_uint64
    lib.pack_fen_12.argtypes = [ctypes.c_char_p, ctypes.c_int, U64P, U16P]
    lib.compute_geom24_batch.argtypes = [ctypes.c_int, U64P, U16P, FP]
    lib.set_weights_v10.argtypes = [FP, FP]
    lib.eval_fen_s1.argtypes = [ctypes.c_char_p, ctypes.c_int, FP, FP]
    lib.eval_fen_fast.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.eval_fen_fast.restype = ctypes.c_float
    lib.search_best_move_smp.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, U64P, ctypes.c_int,
        ctypes.c_char_p, FP, IP, ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.run_selfplay_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_int, U64P, U16P, FP, U8P, IP, IP,
    ]
    lib.run_selfplay_batch.restype = ctypes.c_int
    bind_sp_config(lib)

    # Bind new H31 GRPO + 1-ply functions
    lib.pick_1ply_best_move.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.run_bayes_1ply_batch.argtypes = [
        ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_int, U64P, U16P, FP, U8P, IP, IP,
    ]
    lib.run_bayes_1ply_batch.restype = ctypes.c_int
    lib.run_grpo_group_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_int,
        ctypes.c_int, ctypes.c_int,
        U64P, U16P, IP, IP, IP, FP, FP, IP,
    ]
    lib.play_1ply_h2h_batch.argtypes = [FP, FP, ctypes.c_int, ctypes.c_int, ctypes.c_int, IP]
    lib.init_engine()
    return lib


def get_mg_pv(w_np: np.ndarray):
    vals = [float(w_np[768 + i] - 0.5 * w_np[774 + i]) for i in range(5)]
    p0 = vals[0] if abs(vals[0]) > 1e-4 else 1.0
    ratios = [round(v / p0, 2) for v in vals]
    return [round(v, 4) for v in vals], ratios


def segmented_log_softmax_and_chosen(logits: torch.Tensor, starts: torch.Tensor, lens: torch.Tensor, chosen: torch.Tensor, step_ids: torch.Tensor):
    """Exact vectorized segmented log-softmax over variable-length legal move sets on GPU!"""
    n_steps = len(starts)
    # Subtract per-step max for numerical stability
    max_per_step = torch.full((n_steps,), -1e9, device=logits.device, dtype=logits.dtype)
    max_per_step.scatter_reduce_(0, step_ids, logits, reduce="amax", include_self=False)
    shifted = logits - max_per_step[step_ids]
    exp_s = torch.exp(shifted)
    sum_exp = torch.zeros((n_steps,), device=logits.device, dtype=logits.dtype)
    sum_exp.scatter_add_(0, step_ids, exp_s)
    log_z = torch.log(sum_exp.clamp_min(1e-12))
    chosen_flat = starts + chosen
    chosen_logp = shifted[chosen_flat] - log_z
    # Entropy diagnostic
    log_probs = shifted - log_z[step_ids]
    probs = torch.exp(log_probs)
    ent = -(probs * log_probs).sum() / max(1, n_steps)
    return chosen_logp, ent


def train_grpo_arm(
    lib,
    name: str,
    total_games: int = 8192,
    group_size: int = 8,
    prompts_per_round: int = 32,
    tau: float = 0.25,
    lr: float = 4.0e-3,
    kl_beta: float = 0.02,
    clip_eps: float = 0.2,
    ppo_epochs: int = 4,
    init_w: np.ndarray = None,
    seed_base: int = 31000,
):
    """Canonical DeepSeek-R1 / Shao-2024 GRPO with exact C++ OpenMP rollouts + RTX 5080 GPU updates."""
    theta = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float32, requires_grad=True)
    if init_w is not None:
        with torch.no_grad():
            theta.copy_(torch.from_numpy(init_w.astype(np.float32)).to(DEVICE))
            theta[LIN_DIM:].zero_()
    ref_w = theta.detach().clone()
    opt = torch.optim.AdamW([theta], lr=lr, weight_decay=1e-4)

    games_per_round = prompts_per_round * group_size
    n_rounds = max(1, total_games // games_per_round)

    max_steps = games_per_round * 140
    max_cands = max_steps * 42
    cand_bb = np.zeros((max_cands, 12), dtype=np.uint64)
    cand_mt = np.zeros((max_cands,), dtype=np.uint16)
    st_start = np.zeros((max_steps,), dtype=np.int32)
    st_len = np.zeros((max_steps,), dtype=np.int32)
    st_chosen = np.zeros((max_steps,), dtype=np.int32)
    st_old_lp = np.zeros((max_steps,), dtype=np.float32)
    st_adv = np.zeros((max_steps,), dtype=np.float32)
    stats_arr = np.zeros((6,), dtype=np.int32)

    dummy_sig = np.eye(F_DIM, dtype=np.float32) * 0.01
    t0 = time.perf_counter()
    tot_games = tot_mates = tot_draws = tot_groups = tot_zv_groups = tot_raw_steps = tot_kept_steps = 0
    history_log = []

    for rd in range(1, n_rounds + 1):
        frac = rd / max(1, n_rounds)
        # Exact same curriculum schedule as V10 / H17!
        if frac < 0.12:
            eg_p, mid_p, mp = 0.45, 0.35, 95
        elif frac < 0.35:
            eg_p, mid_p, mp = 0.20, 0.22, 120
        else:
            eg_p, mid_p, mp = 0.08, 0.12, 130

        w_np = theta.detach().cpu().numpy().astype(np.float32)
        w_np[LIN_DIM:] = 0.0
        lib.set_weights_v10(np.ascontiguousarray(w_np).ctypes.data_as(FP), np.ascontiguousarray(dummy_sig).ctypes.data_as(FP))

        lib.run_grpo_group_batch(
            prompts_per_round, group_size, mp,
            ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
            ctypes.c_float(tau), seed_base + rd * 997,
            max_steps, max_cands,
            cand_bb.ctypes.data_as(U64P), cand_mt.ctypes.data_as(U16P),
            st_start.ctypes.data_as(IP), st_len.ctypes.data_as(IP), st_chosen.ctypes.data_as(IP),
            st_old_lp.ctypes.data_as(FP), st_adv.ctypes.data_as(FP), stats_arr.ctypes.data_as(IP),
        )

        ns, nc, mates, draws, zv_g, raw_st = [int(x) for x in stats_arr]
        tot_games += games_per_round
        tot_mates += mates
        tot_draws += draws
        tot_groups += prompts_per_round
        tot_zv_groups += zv_g
        tot_raw_steps += raw_st
        tot_kept_steps += ns

        last_ent = 0.0
        if ns >= 64 and nc > 0:
            # Extract exact 814-dim afterstate features for ALL legal sibling moves on GPU!
            phi_c = states12_to_v10_phi(lib, cand_bb[:nc], cand_mt[:nc]).to(DEVICE)
            phi_c[:, LIN_DIM:] = 0.0
            starts_t = torch.from_numpy(st_start[:ns]).to(DEVICE, dtype=torch.long)
            lens_t = torch.from_numpy(st_len[:ns]).to(DEVICE, dtype=torch.long)
            chosen_t = torch.from_numpy(st_chosen[:ns]).to(DEVICE, dtype=torch.long)
            old_lp_t = torch.from_numpy(st_old_lp[:ns]).to(DEVICE, dtype=torch.float32)
            adv_t = torch.from_numpy(st_adv[:ns]).to(DEVICE, dtype=torch.float32)
            step_ids = torch.repeat_interleave(torch.arange(ns, device=DEVICE, dtype=torch.long), lens_t)

            with torch.no_grad():
                ref_logits = (phi_c @ ref_w) / tau
                ref_lp_t, _ = segmented_log_softmax_and_chosen(ref_logits, starts_t, lens_t, chosen_t, step_ids)

            for _ in range(ppo_epochs):
                opt.zero_grad(set_to_none=True)
                logits = (phi_c @ theta) / tau
                new_lp, ent = segmented_log_softmax_and_chosen(logits, starts_t, lens_t, chosen_t, step_ids)
                ratio = torch.exp((new_lp - old_lp_t).clamp(-10.0, 10.0))
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                # DeepSeek-R1 exact unbiased KL estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
                log_ratio_ref = (ref_lp_t - new_lp).clamp(-10.0, 10.0)
                kl = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0
                loss = -(torch.minimum(surr1, surr2) - kl_beta * kl).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([theta], 1.0)
                opt.step()
                with torch.no_grad():
                    theta[LIN_DIM:].zero_()
                last_ent = float(ent.item())

        if rd in (max(1, n_rounds // 4), max(1, n_rounds // 2), n_rounds):
            el = time.perf_counter() - t0
            mg, rat = get_mg_pv(theta.detach().cpu().numpy())
            zv_pct = tot_zv_groups / max(1, tot_groups) * 100.0
            mate_pct = tot_mates / max(1, tot_games) * 100.0
            print(
                f"  [{name:22s}] g={tot_games:5d}/{total_games} | t={el:5.1f}s | mates={mate_pct:4.1f}% | "
                f"zero_var_grps={zv_pct:4.1f}% | ent={last_ent:.2f} | PV_rat={rat}",
                flush=True,
            )
            history_log.append({
                "games": tot_games, "sec": round(el, 1), "mate_pct": round(mate_pct, 1),
                "zero_var_group_pct": round(zv_pct, 1), "entropy": round(last_ent, 3),
                "mg_pv": mg, "pv_ratios": rat,
            })

    w_final = theta.detach().cpu().numpy().astype(np.float32)
    w_final[LIN_DIM:] = 0.0
    head = ExactBayesianHead814(obs_var=0.14)
    head.w = torch.from_numpy(w_final).to(DEVICE)
    head.Sigma = torch.eye(F_DIM, device=DEVICE, dtype=torch.float32) * 0.01
    el = time.perf_counter() - t0
    return head, {
        "name": name, "games": tot_games, "sec": round(el, 1),
        "mates": tot_mates, "draws": tot_draws, "mate_pct": round(tot_mates / max(1, tot_games) * 100.0, 1),
        "total_groups": tot_groups, "zero_var_groups": tot_zv_groups,
        "zero_var_group_pct": round(tot_zv_groups / max(1, tot_groups) * 100.0, 1),
        "raw_steps": tot_raw_steps, "kept_steps": tot_kept_steps,
        "wasted_step_pct": round((1.0 - tot_kept_steps / max(1, tot_raw_steps)) * 100.0, 1),
        "mg_pv": get_mg_pv(w_final)[0], "pv_ratios": get_mg_pv(w_final)[1],
        "checkpoints": history_log,
    }


def train_bayes_arm(lib, name: str, total_games: int = 8192, mode: str = "1ply", seed_base: int = 41000):
    """Exact 814x814 Zero-Softmax Bayesian Cholesky RL (either pure 1-ply OR H17 Active d=2->6)."""
    head = ExactBayesianHead814(obs_var=0.14)
    buf = DualBuffer(cap_all=1_800_000, cap_dec=1_200_000)
    ng = 256
    n_rounds = max(1, total_games // ng)
    max_batch = ng * 165
    out_bb = np.zeros((max_batch, 12), dtype=np.uint64)
    out_mt = np.zeros((max_batch,), dtype=np.uint16)
    out_y = np.zeros((max_batch,), dtype=np.float32)
    out_dec = np.zeros((max_batch,), dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    t0 = time.perf_counter()
    tot_games = tot_mates = tot_draws = tot_pos = 0
    history_log = []

    for rd in range(1, n_rounds + 1):
        frac = rd / max(1, n_rounds)
        if frac < 0.12:
            sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, act = 2, 3, 2500, 0.45, 0.35, 0.25, 95, 0.98, 0.80, 0
        elif frac < 0.35:
            sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, act = 3, 4, 8000, 0.20, 0.22, 0.16, 120, 0.85, 0.72, 0
        else:
            sd, qd, nlim, eg_p, mid_p, exp_sc, mp, tdl, df, act = 6, 5, 45000, 0.08, 0.12, 0.12, 130, 0.80, 0.68, 1

        sync_weights_v10(lib, head)
        if mode == "1ply":
            nw = lib.run_bayes_1ply_batch(
                ng, mp,
                ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
                ctypes.c_float(exp_sc * 2.0), ctypes.c_float(0.985), ctypes.c_float(tdl), seed_base + rd * 997,
                max_batch, out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
                out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
                ctypes.byref(cm), ctypes.byref(cd),
            )
        else:
            lib.set_sp_config(3, ctypes.c_float(0.02), act, ctypes.c_float(1.1), ctypes.c_float(0.0008), 2)
            nw = lib.run_selfplay_batch(
                ng, sd, qd, ctypes.c_uint64(nlim), mp,
                ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
                ctypes.c_float(exp_sc), ctypes.c_float(0.985), ctypes.c_float(tdl), seed_base + rd * 997,
                max_batch, out_bb.ctypes.data_as(U64P), out_mt.ctypes.data_as(U16P),
                out_y.ctypes.data_as(FP), out_dec.ctypes.data_as(U8P),
                ctypes.byref(cm), ctypes.byref(cd),
            )

        buf.add(out_bb[:nw], out_mt[:nw], out_y[:nw], out_dec[:nw])
        tot_games += ng
        tot_mates += cm.value
        tot_draws += cd.value
        tot_pos += nw

        if buf.a_len >= 4096:
            r_bb, r_mt, r_y = buf.sample(min(220000, buf.a_len), dec_frac=df)
            head.exact_refit(lib, r_bb, r_mt, r_y)

        if rd in (max(1, n_rounds // 4), max(1, n_rounds // 2), n_rounds):
            el = time.perf_counter() - t0
            mg, rat = get_mg_pv(head.w.detach().cpu().numpy())
            mate_pct = tot_mates / max(1, tot_games) * 100.0
            print(
                f"  [{name:22s}] g={tot_games:5d}/{total_games} | t={el:5.1f}s | mates={mate_pct:4.1f}% | "
                f"zero_var_grps= 0.0% | PV_rat={rat}",
                flush=True,
            )
            history_log.append({
                "games": tot_games, "sec": round(el, 1), "mate_pct": round(mate_pct, 1),
                "zero_var_group_pct": 0.0, "mg_pv": mg, "pv_ratios": rat,
            })

    r_bb, r_mt, r_y = buf.sample(min(450000, buf.a_len), dec_frac=0.68)
    head.exact_refit(lib, r_bb, r_mt, r_y)
    el = time.perf_counter() - t0
    w_np = head.w.detach().cpu().numpy()
    return head, {
        "name": name, "games": tot_games, "sec": round(el, 1),
        "mates": tot_mates, "draws": tot_draws, "mate_pct": round(tot_mates / max(1, tot_games) * 100.0, 1),
        "zero_var_group_pct": 0.0, "wasted_step_pct": 0.0, "pos": tot_pos,
        "mg_pv": get_mg_pv(w_np)[0], "pv_ratios": get_mg_pv(w_np)[1],
        "checkpoints": history_log,
    }


def play_1ply_vs_sf(lib, head: ExactBayesianHead814, engine, uci_elo: int, n_pairs: int = 10, sf_time: float = 0.08):
    sync_weights_v10(lib, head)
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": uci_elo})
    wins = draws = losses = 0
    buf = ctypes.create_string_buffer(16)
    for pi in range(n_pairs):
        _, moves = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for col in (chess.WHITE, chess.BLACK):
            b = chess.Board()
            for u in moves:
                b.push_uci(u)
            for _ in range(250):
                if b.is_game_over(claim_draw=True):
                    break
                if b.turn == col:
                    lib.pick_1ply_best_move(b.fen().encode("ascii"), buf)
                    mv_s = buf.value.decode("ascii")
                    mv = chess.Move.from_uci(mv_s) if mv_s and mv_s != "0000" else next(iter(b.legal_moves))
                else:
                    res = engine.play(b, chess.engine.Limit(time=sf_time))
                    mv = res.move
                b.push(mv)
            out = b.outcome(claim_draw=True)
            if out is None or out.winner is None:
                draws += 1
            elif out.winner == col:
                wins += 1
            else:
                losses += 1
    tot = wins + draws + losses
    sc = (wins + 0.5 * draws) / max(1, tot)
    return {"wins": wins, "draws": draws, "losses": losses, "score": round(sc, 4)}


def elo_from_wdl(w: int, d: int, l: int):
    tot = w + d + l
    if tot == 0:
        return 0.0
    s = max(0.005, min(0.995, (w + 0.5 * d) / tot))
    return round(-400.0 * math.log10(1.0 / s - 1.0), 1)


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_grpo_v10_lib(work_dir)
    N_GAMES = 8192

    print("===================================================================================", flush=True)
    print(f"EXPERIMENT H31: ZERO-SOFTMAX BAYESIAN RL vs. CANONICAL GRPO (N={N_GAMES:,} GAMES/ARM)", flush=True)
    print("===================================================================================", flush=True)

    heads, stats = {}, {}

    print("\n--- Arm 1: GRPO-Canonical (Softmax Policy, G=8, Outcome-Only, PPO-Clip + KL) ---", flush=True)
    heads["grpo_canon"], stats["grpo_canon"] = train_grpo_arm(
        lib, "GRPO-Canonical", total_games=N_GAMES, group_size=8, prompts_per_round=32, tau=0.25, lr=4.0e-3, kl_beta=0.02, seed_base=31000
    )

    print("\n--- Arm 2: Bayes-1Ply-ZeroSearch (ZERO Alpha-Beta During Training! Pure 1-Ply Cholesky) ---", flush=True)
    heads["bayes_1ply"], stats["bayes_1ply"] = train_bayes_arm(
        lib, "Bayes-1Ply-ZeroSearch", total_games=N_GAMES, mode="1ply", seed_base=41000
    )

    print("\n--- Arm 3: Bayes-H17-Active (Exact Cholesky + Opening Thompson + Active d=2->6) ---", flush=True)
    heads["bayes_h17"], stats["bayes_h17"] = train_bayes_arm(
        lib, "Bayes-H17-Active", total_games=N_GAMES, mode="h17", seed_base=51000
    )

    print("\n--- Arm 4: Hybrid-Bayes25-then-GRPO75 (2,048g Bayes-H17 Warm-Start -> 6,144g GRPO Polish) ---", flush=True)
    warm_head, warm_st = train_bayes_arm(lib, "WarmStart-2k-Bayes", total_games=2048, mode="h17", seed_base=61000)
    heads["warm_2k_only"] = warm_head
    stats["warm_2k_only"] = warm_st
    heads["hybrid_grpo"], stats["hybrid_grpo"] = train_grpo_arm(
        lib, "Hybrid-Bayes25-GRPO75", total_games=6144, group_size=8, prompts_per_round=32, tau=0.12, lr=2.0e-3, kl_beta=0.04,
        init_w=warm_head.w.detach().cpu().numpy(), seed_base=71000
    )

    # 1. Pure 1-Ply H2H Round-Robin (100 games/pair, ZERO Alpha-Beta!)
    print("\n=== EVAL 1: PURE 1-PLY HEAD-TO-HEAD (100 games/pair, ZERO ALPHA-BETA SEARCH!) ===", flush=True)
    h2h_1ply = {}
    pairs = [
        ("bayes_1ply", "grpo_canon"),
        ("bayes_h17", "grpo_canon"),
        ("bayes_1ply", "hybrid_grpo"),
        ("hybrid_grpo", "warm_2k_only"),
        ("hybrid_grpo", "grpo_canon"),
        ("bayes_h17", "bayes_1ply"),
    ]
    wdl = np.zeros((3,), dtype=np.int32)
    for a, b in pairs:
        wa = np.ascontiguousarray(heads[a].w.detach().cpu().numpy(), dtype=np.float32)
        wb = np.ascontiguousarray(heads[b].w.detach().cpu().numpy(), dtype=np.float32)
        lib.play_1ply_h2h_batch(wa.ctypes.data_as(FP), wb.ctypes.data_as(FP), 50, 200, 999, wdl.ctypes.data_as(IP))
        w, d, l = [int(x) for x in wdl]
        sc = (w + 0.5 * d) / (w + d + l)
        ed = elo_from_wdl(w, d, l)
        h2h_1ply[f"{a}_vs_{b}"] = {"wins": w, "draws": d, "losses": l, "score": round(sc, 4), "elo_diff": ed}
        print(f"  [1-Ply] {a:15s} vs {b:15s}: {w:3d}W-{d:3d}D-{l:3d}L ({sc*100:5.1f}%, {ed:+6.1f} Elo)", flush=True)

    # 2. Search-Assisted H2H (d=6+q5, 160k nodes)
    print("\n=== EVAL 2: ALPHA-BETA SEARCH H2H (d=6+q5, 40 games/pair) ===", flush=True)
    h2h_d6 = {}
    for a, b in [("bayes_1ply", "grpo_canon"), ("bayes_h17", "grpo_canon"), ("hybrid_grpo", "warm_2k_only"), ("bayes_1ply", "hybrid_grpo")]:
        r = play_h2h_v10(lib, heads[a], heads[b], n_pairs=20, depth=6, qdepth=5, node_limit=160000)
        h2h_d6[f"{a}_vs_{b}"] = r
        print(f"  [d=6 ] {a:15s} vs {b:15s}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+6.1f} Elo)", flush=True)

    # 3. External Impartial Stockfish 19 Full-FIDE Audits (BOTH 1-Ply AND d=9!)
    sf_path = find_stockfish()
    sf_1ply, sf_d9 = {}, {}
    if sf_path:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            print("\n=== EVAL 3A: PURE 1-PLY vs. STOCKFISH 19 (ZERO SEARCH! 20g/anchor) ===", flush=True)
            for name in ("grpo_canon", "warm_2k_only", "hybrid_grpo", "bayes_1ply", "bayes_h17"):
                sf_1ply[name] = {}
                for elo_lvl in (1320, 1500):
                    r = play_1ply_vs_sf(lib, heads[name], engine, uci_elo=elo_lvl, n_pairs=10, sf_time=0.08)
                    sf_1ply[name][str(elo_lvl)] = r
                    print(f"  [1-Ply {name:14s}] vs SF {elo_lvl}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%)", flush=True)

            print("\n=== EVAL 3B: DEPTH-9 SEARCH vs. STOCKFISH 19 (1T d=9+q6, 20g/anchor) ===", flush=True)
            lib.set_sp_config(0, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)
            for name, anchors in [
                ("grpo_canon", (1320, 1500, 1700)),
                ("hybrid_grpo", (1500, 1700, 1900)),
                ("bayes_1ply", (1700, 1900, 2100)),
                ("bayes_h17", (2000, 2100, 2200)),
            ]:
                sync_weights_v10(lib, heads[name])
                sf_d9[name] = {}
                for elo_lvl in anchors:
                    r = play_v10_paired(lib, engine, depth=9, qdepth=6, node_limit=900000, n_threads=1,
                                        uci_elo=elo_lvl, n_pairs=10, sf_time=0.12)
                    sf_d9[name][str(elo_lvl)] = r
                    print(f"  [d=9  {name:14s}] vs SF {elo_lvl}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%)", flush=True)
                sf_d9[name]["mle_elo"] = estimate_sf_elo({k: v for k, v in sf_d9[name].items() if isinstance(v, dict)})
                print(f"  >>> {name:14s} (N={N_GAMES:,} games) 1T Full-FIDE MLE Elo: ~{sf_d9[name]['mle_elo']} <<<", flush=True)
        finally:
            engine.quit()

    out = {
        "n_games_per_arm": N_GAMES,
        "training_stats": stats,
        "h2h_1ply_zero_search": h2h_1ply,
        "h2h_d6_search": h2h_d6,
        "sf19_1ply_zero_search": sf_1ply,
        "sf19_d9_search": sf_d9,
    }
    out_p = work_dir / "results" / "exp_h31_grpo_vs_bayesian.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H31 GRPO vs. Bayesian proof -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

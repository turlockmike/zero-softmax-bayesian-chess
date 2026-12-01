"""
Experiment H15: Multi-Habit Bayesian CRP Chess Specialists (Zero Forced Sharing!)
=================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

Tests Mike's core hypothesis:
  Instead of forcing ONE evaluator (and one linear mg/eg phase scalar) to compromise across
  radically different chess regimes (openings, sharp queen middlegames, queenless endgames,
  low-piece endgames, asymmetric material battles), let Joint Bayesian CRP + Sleep Consolidation
  automatically discover K specialist habits — each with its own exact 814x814 Cholesky posterior
  (w_m, Sigma_m) anchored hierarchically to w_global — routed in ~15 ns via exact color-symmetric
  sensory Gaussian likelihood P(s | m) with AVX2 parallel PSQT accumulators!

Also directly tests Hard Exact Gaussian Argmax vs Soft Bayesian Posterior Blending P(h | s)
(exact Gaussian Mixture Bayes' rule — zero softmax!) in both unseen val MSE and 40-game paired H2H!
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
    F_DIM,
    GEOM_DIM,
    GEOM_NAMES,
    OPENING_SUITE,
    ExactBayesianHead814,
    estimate_sf_elo,
    find_stockfish,
    states12_to_v10_phi,
)

MAX_HABITS = 8
SENS_DIM = 10
SENS_NAMES = [
    "pawn_dens", "minor_dens", "rook_dens", "queen_dens", "phase_dens",
    "queen_asym", "mat_imbal", "castling", "king_fsep", "open_files",
]

U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
FP = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)


def load_cpp_v12_crp(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v12_crp.cpp"
    lib_path = work_dir / f"bayes_chess_v12_crp{ext}"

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
        print(f"Compiling V12-CRP C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.set_rule_variant.argtypes = [ctypes.c_int]
    lib.perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.perft_fen.restype = ctypes.c_uint64
    lib.fen_hash.argtypes = [ctypes.c_char_p]
    lib.fen_hash.restype = ctypes.c_uint64
    lib.pack_fen_12.argtypes = [ctypes.c_char_p, ctypes.c_int, U64P, U16P]
    lib.compute_geom24_batch.argtypes = [ctypes.c_int, U64P, U16P, FP]
    lib.compute_sensory10_batch.argtypes = [ctypes.c_int, U64P, U16P, FP]
    lib.set_weights_crp.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        FP, FP, FP, FP, FP, FP,
    ]
    lib.route_fen_habit.argtypes = [ctypes.c_char_p]
    lib.route_fen_habit.restype = ctypes.c_int
    lib.eval_fen_s1.argtypes = [ctypes.c_char_p, ctypes.c_int, FP, FP]
    lib.eval_fen_fast.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.eval_fen_fast.restype = ctypes.c_float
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


def compute_sensory10(lib, bb12: np.ndarray, meta: np.ndarray) -> np.ndarray:
    n = len(meta)
    out = np.empty((n, SENS_DIM), dtype=np.float32)
    lib.compute_sensory10_batch(
        n,
        np.ascontiguousarray(bb12, dtype="<u8").ctypes.data_as(U64P),
        np.ascontiguousarray(meta, dtype=np.uint16).ctypes.data_as(U16P),
        out.ctypes.data_as(FP),
    )
    return out


def compute_gram_rhs(lib, bb12: np.ndarray, meta: np.ndarray, y: np.ndarray, weights: np.ndarray = None):
    n = len(y)
    gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
    w_sum = 0.0
    for j in range(0, n, 16384):
        phi = states12_to_v10_phi(lib, bb12[j:j + 16384], meta[j:j + 16384]).to(torch.float64)
        yb = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        if weights is not None:
            wb = torch.from_numpy(weights[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
            gram += (phi * wb.unsqueeze(1)).T @ phi
            rhs += phi.T @ (yb * wb)
            w_sum += float(wb.sum().item())
        else:
            gram += phi.T @ phi
            rhs += phi.T @ yb
            w_sum += len(yb)
    return gram, rhs, w_sum


def solve_cholesky_head(gram: torch.Tensor, rhs: torch.Tensor, n_eff: float,
                        obs_var: float = 0.14, w_prior_mean: torch.Tensor = None,
                        prior_mult: float = 1.0):
    """Exact 814x814 Cholesky Posterior with optional Hierarchical Prior Mean w_global!"""
    inv_v = 1.0 / obs_var
    scale = max(1.0, float(n_eff) * inv_v)
    prior64 = torch.full((F_DIM,), 0.035 * scale, device=DEVICE, dtype=torch.float64)
    prior64[384:768] = 0.050 * scale
    prior64[768:774] = 1.0
    prior64[774:780] = 0.030 * scale
    prior64[780:807] = 0.002 * scale
    prior64[799:803] = 0.010 * scale
    prior64[807:814] = 0.5

    if w_prior_mean is not None:
        # Hierarchical shrinkage toward w_global: strong enough to stop rare-square overfitting,
        # gentle enough that specialist habits with >=30k pos learn true regime-specific weights!
        h_prior = torch.full((F_DIM,), 800.0 * prior_mult, device=DEVICE, dtype=torch.float64)
        h_prior[384:768] = 1200.0 * prior_mult
        h_prior[768:780] = 60.0 * prior_mult
        h_prior[780:807] = 120.0 * prior_mult
        h_prior[807:814] = 0.5
        prior64 = h_prior
        eta64 = prior64 * w_prior_mean.to(torch.float64) + inv_v * rhs
    else:
        eta64 = inv_v * rhs

    lam64 = torch.diag(prior64) + inv_v * gram
    eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
    sig64 = torch.cholesky_inverse(L)
    w64 = torch.cholesky_solve(eta64.unsqueeze(-1), L).squeeze(-1)
    w64[807:814] = 0.0
    return w64.to(torch.float32), sig64.to(torch.float32)


def fit_sensory_gaussians(s_tr: np.ndarray, assign: np.ndarray, K: int, var_floor: float = 0.012):
    """Exact empirical-Bayes diagonal Gaussian sensory likelihood P(s | h) for each habit."""
    s_mu = np.zeros((K, SENS_DIM), dtype=np.float32)
    s_inv_var = np.ones((K, SENS_DIM), dtype=np.float32)
    s_const = np.zeros((K,), dtype=np.float32)
    n_tot = max(len(assign), 1)
    for h in range(K):
        idx = (assign == h)
        cnt = int(idx.sum())
        if cnt < 10:
            s_mu[h] = s_tr.mean(axis=0)
            var = np.maximum(s_tr.var(axis=0), var_floor)
            pi_h = 1e-4
        else:
            sub = s_tr[idx]
            s_mu[h] = sub.mean(axis=0)
            var = np.maximum(sub.var(axis=0), var_floor)
            pi_h = cnt / n_tot
        s_inv_var[h] = (1.0 / var).astype(np.float32)
        s_const[h] = float(math.log(max(pi_h, 1e-6)) - 0.5 * np.sum(np.log(2.0 * math.pi * var)))
    return s_mu, s_inv_var, s_const


def sensory_loglik_matrix(s: np.ndarray, s_mu: np.ndarray, s_inv_var: np.ndarray, s_const: np.ndarray) -> np.ndarray:
    """Returns [N, K] exact Gaussian log joint P(s, h) = log pi_h + log N(s; mu_h, var_h)."""
    K = s_mu.shape[0]
    ll = np.empty((len(s), K), dtype=np.float32)
    for h in range(K):
        diff = s - s_mu[h]
        ll[:, h] = s_const[h] - 0.5 * np.sum(diff * diff * s_inv_var[h], axis=1)
    return ll


def predict_multi_habit(lib, bb12: np.ndarray, meta: np.ndarray, s: np.ndarray,
                        W_list: list, s_mu: np.ndarray, s_inv_var: np.ndarray, s_const: np.ndarray,
                        route_mode: int = 0) -> np.ndarray:
    """Exact multi-habit prediction (Hard Gaussian Argmax or Soft Bayesian Posterior P(h|s))."""
    n = len(meta)
    K = len(W_list)
    W_mat = torch.stack(W_list, dim=1)  # [F_DIM, K]
    ll = sensory_loglik_matrix(s, s_mu, s_inv_var, s_const)
    if route_mode == 0:
        h_idx = np.argmax(ll, axis=1)
        probs = np.zeros((n, K), dtype=np.float32)
        probs[np.arange(n), h_idx] = 1.0
    else:
        ll_shift = ll - ll.max(axis=1, keepdims=True)
        ex = np.exp(np.clip(ll_shift, -30.0, 0.0))
        probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)

    preds = np.empty((n,), dtype=np.float32)
    for j in range(0, n, 16384):
        phi = states12_to_v10_phi(lib, bb12[j:j + 16384], meta[j:j + 16384])
        all_mu = phi @ W_mat  # [B, K]
        pb = torch.from_numpy(probs[j:j + 16384]).to(device=DEVICE)
        preds[j:j + 16384] = (all_mu * pb).sum(dim=1).cpu().numpy()
    return preds


def discover_crp_habits(lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target: int,
                        var_floor: float = 0.015, prior_mult: float = 1.0, em_iters: int = 4,
                        value_weight: float = 1.0):
    """
    Joint Bayesian CRP Habit Discovery:
      Starts with K=1 (global), iteratively spawns a new habit centered on the highest
      joint-surprise cluster (-log P(s | m) - value_weight * log P(y | phi, m)),
      then runs Joint EM assignment + Exact Hierarchical Cholesky refit!
    """
    n = len(y_tr)
    obs_var = 0.14
    W_list = [w_global.clone()]
    Sig_list = [torch.eye(F_DIM, device=DEVICE) * 0.01]
    assign = np.zeros(n, dtype=np.int32)
    s_mu, s_inv_var, s_const = fit_sensory_gaussians(s_tr, assign, 1, var_floor=var_floor)

    # Precompute current residuals on a 120k subsample for lightning-fast surprise spawning
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(n, size=min(120000, n), replace=False)

    while len(W_list) < K_target:
        K = len(W_list)
        # Score joint negative log-likelihood on subsample to pick the highest-surprise seed!
        ll_s = sensory_loglik_matrix(s_tr[sub_idx], s_mu, s_inv_var, s_const)
        # Value log-likelihood for current best habit
        pred_sub = predict_multi_habit(lib, bb_tr[sub_idx], mt_tr[sub_idx], s_tr[sub_idx], W_list, s_mu, s_inv_var, s_const, route_mode=0)
        sq_err = (y_tr[sub_idx] - pred_sub) ** 2
        best_ll_s = ll_s.max(axis=1)
        joint_surprise = -best_ll_s + value_weight * (0.5 * sq_err / obs_var)

        # Pick top-5% most surprised positions and take their sensory centroid as the new habit seed!
        top_k = max(256, int(0.05 * len(sub_idx)))
        top_sel = np.argpartition(joint_surprise, -top_k)[-top_k:]
        # Use farthest-point / highest-surprise core centroid
        seed_s = s_tr[sub_idx[top_sel]]
        # Take the point with highest surprise and average its 256 nearest sensory neighbors
        anchor = seed_s[np.argmax(joint_surprise[top_sel])]
        dists = np.sum((s_tr[sub_idx] - anchor) ** 2, axis=1)
        nbrs = np.argpartition(dists, min(2000, len(sub_idx) - 1))[:2000]

        new_mu = s_tr[sub_idx[nbrs]].mean(axis=0, keepdims=True)
        new_var = np.maximum(s_tr[sub_idx[nbrs]].var(axis=0, keepdims=True), var_floor)
        new_inv = (1.0 / new_var).astype(np.float32)
        new_c = np.asarray([math.log(1.0 / (K + 1)) - 0.5 * float(np.sum(np.log(2.0 * math.pi * new_var)))], dtype=np.float32)

        s_mu = np.vstack([s_mu, new_mu.astype(np.float32)])
        s_inv_var = np.vstack([s_inv_var, new_inv])
        s_const = np.concatenate([s_const, new_c])
        W_list.append(w_global.clone())
        Sig_list.append(Sig_list[0].clone())

        # Quick sensory assignment + exact Cholesky refit for the newly spawned K habits
        ll_all = sensory_loglik_matrix(s_tr, s_mu, s_inv_var, s_const)
        assign = np.argmax(ll_all, axis=1)
        s_mu, s_inv_var, s_const = fit_sensory_gaussians(s_tr, assign, K + 1, var_floor=var_floor)

    # Joint Bayesian EM iterations: assign by log P(s|h) + value_weight * log P(y|phi,h), refit both!
    K = len(W_list)
    for it in range(em_iters):
        # 1. Exact Hierarchical Cholesky fit for each habit h
        for h in range(K):
            idx = np.where(assign == h)[0]
            if len(idx) < 512:
                W_list[h] = w_global.clone()
                continue
            gram_h, rhs_h, neff_h = compute_gram_rhs(lib, bb_tr[idx], mt_tr[idx], y_tr[idx])
            wh, sigh = solve_cholesky_head(gram_h, rhs_h, neff_h, obs_var=obs_var,
                                           w_prior_mean=w_global, prior_mult=prior_mult)
            W_list[h] = wh
            Sig_list[h] = sigh

        # 2. Refit sensory Gaussians P(s | h)
        s_mu, s_inv_var, s_const = fit_sensory_gaussians(s_tr, assign, K, var_floor=var_floor)

        if it < em_iters - 1:
            # 3. Joint Bayesian E-step (sensory + value surprise!)
            ll_joint = sensory_loglik_matrix(s_tr, s_mu, s_inv_var, s_const)
            if value_weight > 0.0:
                W_mat = torch.stack(W_list, dim=1)
                for j in range(0, n, 16384):
                    phi = states12_to_v10_phi(lib, bb_tr[j:j + 16384], mt_tr[j:j + 16384])
                    yb = torch.from_numpy(y_tr[j:j + 16384]).to(device=DEVICE).unsqueeze(1)
                    sq = ((phi @ W_mat) - yb) ** 2
                    ll_joint[j:j + 16384] -= (value_weight * 0.5 / obs_var) * sq.cpu().numpy()
            assign = np.argmax(ll_joint, axis=1)

    # Final refit of pure-sensory-routed weights so inference routing matches training distribution 100%!
    ll_pure_s = sensory_loglik_matrix(s_tr, s_mu, s_inv_var, s_const)
    assign_s = np.argmax(ll_pure_s, axis=1)
    s_mu, s_inv_var, s_const = fit_sensory_gaussians(s_tr, assign_s, K, var_floor=var_floor)
    for h in range(K):
        idx = np.where(assign_s == h)[0]
        if len(idx) < 512:
            W_list[h] = w_global.clone()
            continue
        gram_h, rhs_h, neff_h = compute_gram_rhs(lib, bb_tr[idx], mt_tr[idx], y_tr[idx])
        wh, sigh = solve_cholesky_head(gram_h, rhs_h, neff_h, obs_var=obs_var,
                                       w_prior_mean=w_global, prior_mult=prior_mult)
        W_list[h] = wh
        Sig_list[h] = sigh

    return W_list, Sig_list, s_mu, s_inv_var, s_const, assign_s


def sync_crp_weights(lib, W_list, Sig_list, s_mu, s_inv_var, s_const, global_pv6,
                     route_mode: int = 0, forced_habit: int = -1):
    K = len(W_list)
    bw = np.ascontiguousarray(np.stack([w.detach().cpu().numpy() for w in W_list], axis=0), dtype=np.float32)
    bs = np.ascontiguousarray(np.stack([s.detach().cpu().numpy() for s in Sig_list], axis=0), dtype=np.float32)
    sm = np.ascontiguousarray(s_mu, dtype=np.float32)
    siv = np.ascontiguousarray(s_inv_var, dtype=np.float32)
    sc = np.ascontiguousarray(s_const, dtype=np.float32)
    gpv = np.ascontiguousarray(global_pv6, dtype=np.float32)
    lib.set_weights_crp(
        K, route_mode, forced_habit,
        bw.ctypes.data_as(FP), bs.ctypes.data_as(FP),
        sm.ctypes.data_as(FP), siv.ctypes.data_as(FP), sc.ctypes.data_as(FP),
        gpv.ctypes.data_as(FP),
    )


def play_crp_h2h(lib, cfg_a, cfg_b, n_pairs: int = 20, depth: int = 6, qdepth: int = 6, node_limit: int = 180000):
    wins_a = draws = losses_a = cap_draws = 0
    nodes_a = nodes_b = 0
    time_a = time_b = 0.0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float()
    woke = ctypes.c_int()
    nds = ctypes.c_uint64()
    lib.set_rule_variant(0)

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for a_is_white in (True, False):
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 300:
                is_a = (b.turn == chess.WHITE) == a_is_white
                sync_crp_weights(lib, *(cfg_a if is_a else cfg_b))
                h_arr = np.asarray(hashes, dtype=np.uint64)
                t0 = time.perf_counter()
                lib.search_best_move_smp(
                    b.fen().encode(), depth, qdepth, ctypes.c_uint64(node_limit), 1,
                    ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
                    h_arr.ctypes.data_as(U64P), len(h_arr),
                    uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
                )
                dt = time.perf_counter() - t0
                if is_a:
                    nodes_a += nds.value; time_a += dt
                else:
                    nodes_b += nds.value; time_b += dt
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
    elo_diff = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {
        "wins": wins_a, "draws": draws, "losses": losses_a, "games": g,
        "score": round(sc, 4), "elo_diff": elo_diff, "cap_draws": cap_draws,
        "nps_a_m": round(nodes_a / max(time_a, 1e-6) / 1e6, 2),
        "nps_b_m": round(nodes_b / max(time_b, 1e-6) / 1e6, 2),
    }


def play_sf_crp(lib, engine, uci_elo: int, n_pairs: int = 10, depth: int = 9, qdepth: int = 6,
                node_limit: int = 900000, n_threads: int = 1, sf_time: float = 0.15):
    engine.configure({"UCI_LimitStrength": True, "UCI_Elo": uci_elo})
    wins = draws = losses = cap_draws = total_moves = 0
    total_nodes = 0
    total_time = 0.0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float()
    woke = ctypes.c_int()
    nds = ctypes.c_uint64()
    lib.set_rule_variant(0)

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
    lib = load_cpp_v12_crp(work_dir)
    lib.set_rule_variant(0)

    # 1. Perft verification on V12-CRP engine
    tp = time.perf_counter()
    sp5 = lib.perft_fen(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5)
    kw4 = lib.perft_fen(b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4)
    ps = time.perf_counter() - tp
    assert sp5 == 4865609 and kw4 == 4085603, f"V12-CRP Perft failed: {sp5}, {kw4}"
    print(f"[PERFT PASSED] V12-CRP AVX2 Multi-Habit Core: Startpos d5={sp5:,} | Kiwipete d4={kw4:,} in {ps:.3f}s ({(sp5+kw4)/ps/1e6:.1f}M nps)!", flush=True)

    # 2. Load V10 anchor and generate (or reuse cached) leak-free 12,000-game deep d=5+q6 dataset!
    v10_ck = torch.load(work_dir / "chess_v10_smoke3m_model.pt", map_location=DEVICE, weights_only=True)
    w_seed = v10_ck["w"].to(DEVICE)
    sig_seed = v10_ck["Sigma"].to(DEVICE)
    global_pv6 = np.asarray([max(0.0, float(w_seed[768 + p].item())) for p in range(6)], dtype=np.float32)

    cache_path = work_dir / "tmp_h15_d5_dataset.npz"
    if cache_path.is_file():
        print(f"Loading cached leak-free dataset: {cache_path}", flush=True)
        z = np.load(cache_path)
        bb_tr, mt_tr, y_tr = z["bb_tr"], z["mt_tr"], z["y_tr"]
        bb_va, mt_va, y_va = z["bb_va"], z["mt_va"], z["y_va"]
    else:
        sync_crp_weights(
            lib, [w_seed], [sig_seed],
            np.zeros((1, SENS_DIM), dtype=np.float32),
            np.ones((1, SENS_DIM), dtype=np.float32),
            np.zeros((1,), dtype=np.float32),
            global_pv6, route_mode=0,
        )
        n_batches = 24
        games_per_b = 512  # 12,288 deep d=5+q6 games (~1.1M positions!)
        max_p = games_per_b * 165
        bb_buf = np.zeros((max_p, 12), dtype=np.uint64)
        mt_buf = np.zeros(max_p, dtype=np.uint16)
        y_buf = np.zeros(max_p, dtype=np.float32)
        dec_buf = np.zeros(max_p, dtype=np.uint8)
        cm, cd = ctypes.c_int(), ctypes.c_int()

        tr_bb, tr_mt, tr_y = [], [], []
        va_bb, va_mt, va_y = [], [], []
        tg0 = time.perf_counter()
        tot_m = tot_g = 0
        for bi in range(n_batches):
            nw = lib.run_selfplay_batch(
                games_per_b, 5, 6, ctypes.c_uint64(36000), 150,
                ctypes.c_float(0.16), ctypes.c_float(0.14), 6,
                ctypes.c_float(0.05), ctypes.c_float(0.985), ctypes.c_float(0.80), 81500 + bi * 997,
                max_p,
                bb_buf.ctypes.data_as(U64P), mt_buf.ctypes.data_as(U16P),
                y_buf.ctypes.data_as(FP), dec_buf.ctypes.data_as(U8P),
                ctypes.byref(cm), ctypes.byref(cd),
            )
            tot_g += games_per_b; tot_m += cm.value
            # Strict BY-BATCH/BY-GAME 90/10 split (batches 22..23 held out 100% unseen!)
            if bi < n_batches - 2:
                tr_bb.append(bb_buf[:nw].copy()); tr_mt.append(mt_buf[:nw].copy()); tr_y.append(y_buf[:nw].copy())
            else:
                va_bb.append(bb_buf[:nw].copy()); va_mt.append(mt_buf[:nw].copy()); va_y.append(y_buf[:nw].copy())
        bb_tr = np.concatenate(tr_bb); mt_tr = np.concatenate(tr_mt); y_tr = np.concatenate(tr_y)
        bb_va = np.concatenate(va_bb); mt_va = np.concatenate(va_mt); y_va = np.concatenate(va_y)
        print(
            f"[DATASET] Generated {tot_g:,} deep d=5+q6 games ({tot_m:,} mates) in {time.perf_counter()-tg0:.1f}s | "
            f"Train={len(y_tr):,} | Unseen Val={len(y_va):,}",
            flush=True,
        )
        np.savez(cache_path, bb_tr=bb_tr, mt_tr=mt_tr, y_tr=y_tr, bb_va=bb_va, mt_va=mt_va, y_va=y_va)

    s_tr = compute_sensory10(lib, bb_tr, mt_tr)
    s_va = compute_sensory10(lib, bb_va, mt_va)

    # 3. Fit exact 1-Habit V10 Global Cholesky on Train split
    print("\n--- Step 1: 1-Habit Global V10 Exact Cholesky Baseline ---", flush=True)
    gram_g, rhs_g, neff_g = compute_gram_rhs(lib, bb_tr, mt_tr, y_tr)
    w_global, sig_global = solve_cholesky_head(gram_g, rhs_g, neff_g, obs_var=0.14)
    global_pv6 = np.asarray([max(0.0, float(w_global[768 + p].item())) for p in range(6)], dtype=np.float32)

    s_mu_1, s_inv_1, s_c_1 = fit_sensory_gaussians(s_tr, np.zeros(len(y_tr), dtype=np.int32), 1)
    pred_1 = predict_multi_habit(lib, bb_va, mt_va, s_va, [w_global], s_mu_1, s_inv_1, s_c_1, route_mode=0)
    mse_1 = float(np.mean((pred_1 - y_va) ** 2))
    print(f"  1-Habit Global V10 | Unseen Val MSE = {mse_1:.6f}", flush=True)

    # Regime slices on unseen validation set
    slices = {
        "Opening/Castled (castle>0)": s_va[:, 7] > 0.0,
        "Queen-Mid (Q>=2, ph>=0.5)": (s_va[:, 3] >= 0.99) & (s_va[:, 4] >= 0.5),
        "Queenless (Q==0)": s_va[:, 3] < 0.01,
        "Endgame (ph<=0.35)": s_va[:, 4] <= 0.35,
        "Imbalanced (Q_asym|imbal)": (s_va[:, 5] >= 0.5) | (s_va[:, 6] >= 0.5),
    }

    # 4. Sweep K = 2, 4, 6, 8 Specialist Habits via Joint Bayesian CRP (Hard & Soft Routing!)
    print("\n--- Step 2: Joint Bayesian CRP Habit Discovery (K = 2, 4, 6, 8) ---", flush=True)
    sweep_results = {}
    best_cfg = None
    best_val_mse = mse_1
    best_meta = None

    for K in (2, 4, 6, 8):
        t_k = time.perf_counter()
        W_list, Sig_list, s_mu, s_inv, s_c, assign_tr = discover_crp_habits(
            lib, bb_tr, mt_tr, y_tr, s_tr, w_global, K_target=K,
            var_floor=0.018, prior_mult=0.6, em_iters=4, value_weight=0.8,
        )
        p_hard = predict_multi_habit(lib, bb_va, mt_va, s_va, W_list, s_mu, s_inv, s_c, route_mode=0)
        p_soft = predict_multi_habit(lib, bb_va, mt_va, s_va, W_list, s_mu, s_inv, s_c, route_mode=1)
        mse_hard = float(np.mean((p_hard - y_va) ** 2))
        mse_soft = float(np.mean((p_soft - y_va) ** 2))
        gain_h = (mse_1 - mse_hard) / mse_1 * 100.0
        gain_s = (mse_1 - mse_soft) / mse_1 * 100.0

        print(
            f"  K={K} ({time.perf_counter()-t_k:4.1f}s) | Hard Val MSE={mse_hard:.6f} ({gain_h:+.2f}%) | "
            f"Soft Val MSE={mse_soft:.6f} ({gain_s:+.2f}%)",
            flush=True,
        )

        # Stratified slice breakdown
        slice_gains = {}
        for sname, mask in slices.items():
            if mask.sum() < 200:
                continue
            m1 = float(np.mean((pred_1[mask] - y_va[mask]) ** 2))
            mh = float(np.mean((p_hard[mask] - y_va[mask]) ** 2))
            ms = float(np.mean((p_soft[mask] - y_va[mask]) ** 2))
            slice_gains[sname] = {
                "n": int(mask.sum()),
                "base": round(m1, 6),
                "hard_gain_pct": round((m1 - mh) / m1 * 100.0, 2),
                "soft_gain_pct": round((m1 - ms) / m1 * 100.0, 2),
            }

        habit_profiles = []
        for h in range(K):
            cnt = int((assign_tr == h).sum())
            wh = W_list[h]
            pv = [round(float(wh[768 + i].item()), 4) for i in range(5)]
            top_g = {
                "bishop_pair": round(float(wh[783 + 0].item()), 4),
                "eg_pass_r6": round(float(wh[783 + 5].item()), 4),
                "eg_pass_r7": round(float(wh[783 + 6].item()), 4),
                "king_zone_atk": round(float(wh[783 + 21].item()), 4),
                "eg_king_pp": round(float(wh[783 + 22].item()), 4),
            }
            prof = {
                "habit": h,
                "share_pct": round(cnt / len(y_tr) * 100.0, 1),
                "s_mean": {SENS_NAMES[d]: round(float(s_mu[h, d]), 2) for d in (0, 3, 4, 5, 6, 7, 9)},
                "base_pv_PNBRQ": pv,
                "key_geom": top_g,
            }
            habit_profiles.append(prof)

        sweep_results[f"K{K}"] = {
            "K": K,
            "mse_hard": round(mse_hard, 6), "gain_hard_pct": round(gain_h, 2),
            "mse_soft": round(mse_soft, 6), "gain_soft_pct": round(gain_s, 2),
            "slices": slice_gains,
            "habits": habit_profiles,
        }

        if min(mse_hard, mse_soft) < best_val_mse:
            best_val_mse = min(mse_hard, mse_soft)
            best_cfg = (W_list, Sig_list, s_mu, s_inv, s_c, global_pv6)
            best_meta = (K, mse_hard, mse_soft, habit_profiles, slice_gains)

    K_best, mh_b, ms_b, hprofs_b, sgains_b = best_meta
    print(f"\n=== BEST CRP MULTI-HABIT: K={K_best} (Hard: {(mse_1-mh_b)/mse_1*100:+.2f}%, Soft: {(mse_1-ms_b)/mse_1*100:+.2f}%) ===", flush=True)
    for hp in hprofs_b:
        print(
            f"  Habit {hp['habit']} ({hp['share_pct']:4.1f}%): Q={hp['s_mean']['queen_dens']:.2f} "
            f"ph={hp['s_mean']['phase_dens']:.2f} imbal={hp['s_mean']['mat_imbal']:.2f} "
            f"cst={hp['s_mean']['castling']:.2f} | PV={hp['base_pv_PNBRQ']} | {hp['key_geom']}",
            flush=True,
        )
    print("  Regime-Stratified Unseen Val MSE Gains:", flush=True)
    for sn, sd in sgains_b.items():
        print(f"    {sn:28s} (n={sd['n']:6d}): Hard {sd['hard_gain_pct']:+5.2f}% | Soft {sd['soft_gain_pct']:+5.2f}%", flush=True)

    # 5. Verify EXACT C++/PyTorch Parity & Zero-Sum Antisymmetry for both Hard and Soft routing!
    W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b = best_cfg
    test_fens = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1",
        "8/5pk1/6p1/3R4/8/6P1/5P1P/3r2K1 w - - 0 1",
    ]
    for rmode, rname in ((0, "Hard"), (1, "Soft")):
        sync_crp_weights(lib, W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b, route_mode=rmode)
        max_err = max_asym = 0.0
        for fen in test_fens:
            bb1 = np.zeros((1, 12), dtype=np.uint64); mt1 = ctypes.c_uint16()
            lib.pack_fen_12(fen.encode(), 0, bb1.ctypes.data_as(U64P), ctypes.byref(mt1))
            s1 = compute_sensory10(lib, bb1, np.asarray([mt1.value], dtype=np.uint16))
            py_mu = float(predict_multi_habit(lib, bb1, np.asarray([mt1.value], dtype=np.uint16), s1, W_b, sm_b, siv_b, sc_b, route_mode=rmode)[0])
            c_fast_w = float(lib.eval_fen_fast(fen.encode(), 0))
            c_fast_b = float(lib.eval_fen_fast(fen.encode(), 1))
            max_err = max(max_err, abs(py_mu - c_fast_w))
            max_asym = max(max_asym, abs(c_fast_w + c_fast_b))
        print(f"  [PARITY PASSED] {rname} Routing: max |Py - C++| = {max_err:.2e} | max |eval(W)+eval(B)| = {max_asym:.2e}", flush=True)
        assert max_err < 1e-3 and max_asym < 1e-4

    # 6. Direct 40-Game Paired Head-to-Head Matches (Equal Node Budget, d=6+q6, 180k nds)!
    print(f"\n--- Step 3: 40-Game Paired Head-to-Head (K={K_best} CRP vs 1-Habit V10, d=6+q6, 180k nds) ---", flush=True)
    cfg_1h = ([w_global], [sig_global], s_mu_1, s_inv_1, s_c_1, global_pv6, 0, -1)
    cfg_kh_hard = (W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b, 0, -1)
    cfg_kh_soft = (W_b, Sig_b, sm_b, siv_b, sc_b, gpv_b, 1, -1)

    h2h = {}
    for name, ca, cb in [
        (f"K{K_best}_Hard_vs_1Habit", cfg_kh_hard, cfg_1h),
        (f"K{K_best}_Soft_vs_1Habit", cfg_kh_soft, cfg_1h),
        (f"K{K_best}_Soft_vs_Hard", cfg_kh_soft, cfg_kh_hard),
    ]:
        r = play_crp_h2h(lib, ca, cb, n_pairs=20, depth=6, qdepth=6, node_limit=180000)
        h2h[name] = r
        print(
            f"  {name:22s}: {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L "
            f"({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo) | nps: {r['nps_a_m']}M vs {r['nps_b_m']}M",
            flush=True,
        )

    # 7. External Stockfish 19 Full-FIDE Audit on Winner vs 1-Habit!
    sf_path = find_stockfish()
    sf_audit = {}
    if sf_path:
        win_rmode = 1 if h2h[f"K{K_best}_Soft_vs_1Habit"]["score"] >= h2h[f"K{K_best}_Hard_vs_1Habit"]["score"] else 0
        win_name = f"K{K_best}_{'Soft' if win_rmode == 1 else 'Hard'}"
        print(f"\n--- Step 4: External Stockfish 19 Audit ({win_name} vs 1-Habit, 1T d=9+q6 900k nds) ---", flush=True)
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            for label, cfg in [("1Habit", cfg_1h), (win_name, cfg_kh_soft if win_rmode == 1 else cfg_kh_hard)]:
                sync_crp_weights(lib, *cfg)
                sf_audit[label] = {}
                for elo_lvl in (2000, 2100, 2200, 2300):
                    r = play_sf_crp(lib, engine, uci_elo=elo_lvl, n_pairs=10, depth=9, qdepth=6, node_limit=900000, n_threads=1, sf_time=0.15)
                    sf_audit[label][str(elo_lvl)] = r
                    print(f"  [{label:8s}] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
                sf_audit[label]["mle_elo"] = estimate_sf_elo({k: v for k, v in sf_audit[label].items() if isinstance(v, dict)})
                print(f"  >>> {label} 1T Full-FIDE MLE Elo: ~{sf_audit[label]['mle_elo']} <<<", flush=True)
        finally:
            engine.quit()

    # Save best CRP model checkpoint for H16 / V12 synthesis
    torch.save({
        "version": "12_crp",
        "K": K_best,
        "W_list": [w.cpu() for w in W_b],
        "Sig_list": [s.cpu() for s in Sig_b],
        "s_mu": sm_b, "s_inv_var": siv_b, "s_const": sc_b, "global_pv6": gpv_b,
        "w_global": w_global.cpu(), "sig_global": sig_global.cpu(),
    }, work_dir / "chess_v12_crp_h15_model.pt")

    out = {
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "mse_1habit": round(mse_1, 6),
        "sweep": sweep_results,
        "best_K": K_best,
        "h2h": h2h,
        "sf_audit": sf_audit,
    }
    out_p = work_dir / "exp_h15_crp_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H15 CRP Multi-Habit results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

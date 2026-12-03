"""
H46: Multi-Seed End-to-End 0 -> 2,400+ (1T vs 1T fastchess, 5+0.05s) Proof on V14/V17
======================================================================================
100% Pure Self-Play RL from EXACT ZERO WEIGHTS (ZERO softmax, ZERO Stockfish/PGN imitation,
ZERO hardcoded piece values, ZERO handcrafted geom24 features):

Compares ONLY the single learning equation on HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Mul
+ 8 exact 529x529 Cholesky Bayesian output heads), exported to .bv14 and evaluated in
bayes_chess_v17_w1024.exe under strict equal-clock 1T vs 1T fastchess (5+0.05s, Hash=64):

  1. B0_Std_MSE (Standard RL Baseline):
       L_MSE(theta) = (1/N) sum_i (f_theta(s_i^+) - y_i)^2
       + exact unweighted 8-bucket Cholesky posterior.

  2. RatFC_UnitCurv (Single Learning Equation — Scale-Invariant Rational-Contrast):
       L_RatFC(theta) = (1 / (g_bar * N)) sum_i [
           (psi(f_theta(s_i^+)) - psi(y_i))^2
           + alpha * I_ref,i * [ (psi(f_theta(s_i^ref)) - psi(f_theta(s_i^+)))
                               - (psi(u_i^ref) - psi(v_i)) ]_+^2
       ]
       where psi(u) = u / (1 + c * |u| / sigma_v), c = 1.2, alpha = 0.75,
             sigma_v = max(RMS(v_pv), 0.05),
             g_bar = E[ psi'(v_i)^2 ] = E[ (1 + c * |v_i| / sigma_v)^-4 ],
       + exact unweighted 8-bucket Cholesky posterior.

Every seed begins from W8 = 0, has_hkp = 0, learned_pv = 0.01 (pure zero knowledge):
  - Stage 0 (~15s, shared per seed): linear checkmate discovery (w=0 -> d=2+q0 -> d=3+q3)
  - G1 (~1.0 min): 3,072 d=5+q5 quiet games (shared Stage-0 data -> controlled equal-data test)
  - G2 (~3.1 min): 3,072 d=5+q5 quiet games (closed-loop: each arm uses its own G1 NNUE!)
  - G3 (~6.2 min): 3,584 d=6+q5 quiet games (closed-loop: each arm uses its own G2 NNUE!)
  - G4 (~9.8 min): 4,096 d=6+q5 quiet games (closed-loop: each arm uses its own G3 NNUE!)
"""

import argparse
import ctypes
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from train_v14_halfkav2 import (
    DEVICE,
    F_DIM,
    HKP_H1,
    HKP_IN,
    HKP_PAIR,
    N_BUCKETS,
    HalfKAv2PairwiseNNUE,
    extract_v14_batch,
    measure_marginal_emergent_pv,
    solve_8bucket_cholesky,
    sync_v14_weights,
)

FP = ctypes.POINTER(ctypes.c_float)
U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
I16P = ctypes.POINTER(ctypes.c_int16)
U8P = ctypes.POINTER(ctypes.c_uint8)
I32P = ctypes.POINTER(ctypes.c_int32)

QA = 255.0
QW = 4096.0

ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
BIN_DIR = EXP_DIR / "h46_bins"
RES_PATH = ROOT / "results" / "exp_h46_zero_to_2400_proof.json"

FC = os.environ.get("FASTCHESS_PATH") or shutil.which("fastchess") or "fastchess"
SF19 = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or "stockfish"
V17_EXE = str(ROOT / "bayes_chess_v17_w1024.exe")


def load_cpp_v14_lab():
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = EXP_DIR / "bayes_chess_v14_lab.cpp"
    lib_path = EXP_DIR / f"bayes_chess_v14_lab{ext}"
    if is_win:
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent))
    if (not lib_path.is_file()) or (src.is_file() and src.stat().st_mtime > lib_path.stat().st_mtime):
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-fopenmp", "-shared"]
        cmd += ["-static-libgcc", "-static-libstdc++"] if is_win else ["-fPIC"]
        cmd += [str(src), "-o", str(lib_path)]
        print(f"Compiling V14 lab C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.set_ulmr_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_urfp_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_sp_config.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_v13_flags.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.extract_hkp_idx_batch.argtypes = [ctypes.c_int, U64P, U16P, I32P, I32P]
    lib.set_weights_v14.argtypes = [FP, FP, ctypes.c_int, FP, FP, FP, FP]
    lib.eval_fen_fast.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.eval_fen_fast.restype = ctypes.c_float
    lib.get_sp_nodes.argtypes = []
    lib.get_sp_nodes.restype = ctypes.c_uint64
    lib.run_selfplay_batch_rich.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_int,
        U64P, U16P, FP, FP, FP, FP, I16P, U8P,
        U64P, U16P, FP, FP, U8P,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.run_selfplay_batch_rich.restype = ctypes.c_int
    lib.init_engine()
    return lib


def clamp_i16(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), -32768, 32767).astype(np.int16)


def export_v14_state_to_bv14(net: HalfKAv2PairwiseNNUE, W8: torch.Tensor, dvar_psqt: np.ndarray,
                             pv6: np.ndarray, out_path: Path, p25: float = 0.000017, p75: float = 0.000018):
    w1_f = net.folded_w1_numpy()
    b1_f = net.b1.detach().cpu().numpy().astype(np.float32)
    W8_np = W8.detach().cpu().numpy().astype(np.float32)

    w1_q = clamp_i16(w1_f * QA)
    b1_q = clamp_i16(b1_f * QA)
    wout_q = clamp_i16(np.clip(0.5 * W8_np[:, :HKP_PAIR] * QW, -2048.0, 2048.0))

    psqt_base = np.zeros((6, 64, N_BUCKETS), dtype=np.float32)
    for bk in range(N_BUCKETS):
        for p in range(6):
            psqt_base[p, :, bk] = W8_np[bk, HKP_PAIR + p]
    flag_w = np.ascontiguousarray(W8_np[:, HKP_PAIR + 6:HKP_PAIR + 10], dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BV14NNUE")
        f.write(struct.pack("<4I", HKP_IN, HKP_H1, N_BUCKETS, F_DIM))
        f.write(np.ascontiguousarray(w1_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(b1_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(wout_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(psqt_base, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(flag_w, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(dvar_psqt, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(pv6, dtype="<f4").tobytes())
        f.write(struct.pack("<2f", p25, p75))


def generate_rich_v14(lib, n_games: int, depth: int, qdepth: int, node_limit: int, max_plies: int,
                      endgame_prob: float, mid_imbal_prob: float, rand_open: int,
                      explore_scale: float, quiet_only: int, seed: int,
                      gamma: float = 0.992, td_lambda: float = 0.85, batch_size: int = 512):
    lib.set_v13_flags(0, 0, 1, 0, quiet_only)
    n_batches = (n_games + batch_size - 1) // batch_size
    parts = {k: [] for k in ("bb", "mt", "y", "vpv", "vst", "rbb", "rmt", "rbnd", "rst", "href")}
    tot_m = tot_d = tot_nodes = 0
    t0 = time.perf_counter()

    for bi in range(n_batches):
        ng = min(batch_size, n_games - bi * batch_size)
        mp = ng * (max_plies + 10)
        bb = np.zeros((mp, 12), dtype=np.uint64)
        mt = np.zeros(mp, dtype=np.uint16)
        ytd = np.zeros(mp, dtype=np.float32)
        vpv = np.zeros(mp, dtype=np.float32)
        vst = np.zeros(mp, dtype=np.float32)
        zm = np.zeros(mp, dtype=np.float32)
        rem = np.zeros(mp, dtype=np.int16)
        dec = np.zeros(mp, dtype=np.uint8)
        rbb = np.zeros((mp, 12), dtype=np.uint64)
        rmt = np.zeros(mp, dtype=np.uint16)
        rbnd = np.zeros(mp, dtype=np.float32)
        rst = np.zeros(mp, dtype=np.float32)
        href = np.zeros(mp, dtype=np.uint8)
        cm, cd = ctypes.c_int(), ctypes.c_int()

        nw = lib.run_selfplay_batch_rich(
            ng, depth, qdepth, ctypes.c_uint64(node_limit), max_plies,
            ctypes.c_float(endgame_prob), ctypes.c_float(mid_imbal_prob), rand_open,
            ctypes.c_float(explore_scale), ctypes.c_float(gamma), ctypes.c_float(td_lambda),
            int(seed + bi * 1009),
            mp,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP),
            rem.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP),
            rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_m += cm.value
        tot_d += cd.value
        tot_nodes += int(lib.get_sp_nodes())
        parts["bb"].append(bb[:nw].copy())
        parts["mt"].append(mt[:nw].copy())
        parts["y"].append(ytd[:nw].copy())
        parts["vpv"].append(vpv[:nw].copy())
        parts["vst"].append(vst[:nw].copy())
        parts["rbb"].append(rbb[:nw].copy())
        parts["rmt"].append(rmt[:nw].copy())
        parts["rbnd"].append(rbnd[:nw].copy())
        parts["rst"].append(rst[:nw].copy())
        parts["href"].append(href[:nw].copy())

    el = time.perf_counter() - t0
    data = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    stats = {
        "n_games": n_games,
        "n_pos": int(len(data["y"])),
        "mates": tot_m,
        "draws": tot_d,
        "mate_rate": round(tot_m / max(1, n_games), 4),
        "ref_rate": round(float(data["href"].mean()), 4),
        "nodes": tot_nodes,
        "elapsed_sec": round(el, 2),
        "games_per_sec": round(n_games / max(1e-6, el), 2),
    }
    return data, stats


def sync_linear_v14(lib, W8: torch.Tensor, S8: torch.Tensor):
    bw = np.ascontiguousarray(W8.detach().cpu().numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(S8.detach().cpu().numpy(), dtype=np.float32)
    dv = np.zeros((6, 64), dtype=np.float32)
    for p in range(6):
        dv[p, :] = float(np.mean([bs[bk, HKP_PAIR + p, HKP_PAIR + p] for bk in range(N_BUCKETS)]))
    pv = np.zeros(6, dtype=np.float32)
    for p in range(5):
        pv[p] = max(0.01, float(np.mean(bw[:, HKP_PAIR + p])))
    lib.set_weights_v14(None, None, 0, bw.ctypes.data_as(FP), bs.ctypes.data_as(FP),
                        dv.ctypes.data_as(FP), pv.ctypes.data_as(FP))
    return dv, pv


@torch.no_grad()
def solve_linear_8bucket(lib, bb: np.ndarray, mt: np.ndarray, y: np.ndarray, obs_var: float = 0.14):
    _, _, tr_bk, tr_ex10, tr_tot7 = extract_v14_batch(lib, bb, mt)
    inv_v = 1.0 / obs_var
    D_LIN = 10
    D_TOT = 17
    grams = [torch.zeros((D_TOT, D_TOT), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    rhss = [torch.zeros((D_LIN,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    for j in range(0, len(y), 32768):
        ex = tr_ex10[j:j + 32768].to(device=DEVICE, dtype=torch.float64)
        t7 = tr_tot7[j:j + 32768].to(device=DEVICE, dtype=torch.float64)
        bk = tr_bk[j:j + 32768].to(device=DEVICE)
        yb = torch.from_numpy(y[j:j + 32768]).to(device=DEVICE, dtype=torch.float64)
        phi = torch.cat([ex, t7], dim=1)
        for b in range(N_BUCKETS):
            m = (bk == b)
            if m.any():
                pb = phi[m]
                grams[b] += pb.T @ pb
                rhss[b] += pb[:, :D_LIN].T @ yb[m]

    g_tot = sum(g[:D_LIN, :D_LIN] for g in grams)
    r_tot = sum(rhss)
    p_glob = torch.tensor([1.0] * 6 + [10.0] * 4, device=DEVICE, dtype=torch.float64)
    eye_l = torch.eye(D_LIN, device=DEVICE, dtype=torch.float64)
    eye_t = torch.eye(D_TOT, device=DEVICE, dtype=torch.float64)
    Lg = torch.linalg.cholesky(torch.diag(p_glob) + inv_v * g_tot + 1e-6 * eye_l)
    w_glob = torch.cholesky_solve((inv_v * r_tot).unsqueeze(-1), Lg).squeeze(-1)

    W8 = torch.zeros((N_BUCKETS, F_DIM), device=DEVICE, dtype=torch.float32)
    S8 = torch.zeros((N_BUCKETS, F_DIM, F_DIM), device=DEVICE, dtype=torch.float32)
    for b in range(N_BUCKETS):
        pb_l = torch.tensor([50.0] * 6 + [30.0] * 4, device=DEVICE, dtype=torch.float64)
        lam = torch.diag(pb_l) + inv_v * grams[b][:D_LIN, :D_LIN]
        eta = pb_l * w_glob + inv_v * rhss[b]
        Lb = torch.linalg.cholesky(lam + 1e-6 * eye_l)
        W8[b, HKP_PAIR:HKP_PAIR + 10] = torch.cholesky_solve(eta.unsqueeze(-1), Lb).squeeze(-1).to(torch.float32)

        pb_t = torch.tensor([50.0] * 6 + [30.0] * 4 + [0.5] * 7, device=DEVICE, dtype=torch.float64)
        Lt = torch.linalg.cholesky(torch.diag(pb_t) + inv_v * grams[b] + 1e-6 * eye_t)
        sig_sub = torch.cholesky_inverse(Lt).to(torch.float32)
        S8[b, HKP_PAIR:, HKP_PAIR:] = sig_sub
        S8[b, :HKP_PAIR, :HKP_PAIR] = torch.eye(HKP_PAIR, device=DEVICE, dtype=torch.float32) * 1e-4
    return W8, S8


def run_stage0_zero_bootstrap(lib, seed: int):
    """Pure zero-knowledge Stage 0: W8 = 0, has_hkp = 0 -> linear checkmate discovery (~7s)."""
    t0 = time.perf_counter()
    W0 = torch.zeros((N_BUCKETS, F_DIM), dtype=torch.float32)
    S0 = torch.zeros((N_BUCKETS, F_DIM, F_DIM), dtype=torch.float32)
    for b in range(N_BUCKETS):
        S0[b] = torch.eye(F_DIM, dtype=torch.float32)
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    d0a, s0a = generate_rich_v14(
        lib, 2048, 3, 0, 3000, 90, 0.60, 0.15, 4, 0.18, 0, seed * 10000 + 101,
        gamma=0.992, td_lambda=1.00,
    )
    W8, S8 = solve_linear_8bucket(lib, d0a["bb"], d0a["mt"], d0a["y"])
    _, pv0a = sync_linear_v14(lib, W8, S8)

    d0b, s0b = generate_rich_v14(
        lib, 2048, 4, 3, 8000, 110, 0.25, 0.15, 5, 0.12, 0, seed * 10000 + 202,
        gamma=0.992, td_lambda=0.96,
    )
    W8, S8 = solve_linear_8bucket(lib, d0b["bb"], d0b["mt"], d0b["y"])
    dv, pv0b = sync_linear_v14(lib, W8, S8)

    el = time.perf_counter() - t0
    print(
        f"  [Seed {seed} Stage-0 w=0 -> Linear] {el:.1f}s | S0a mates={s0a['mates']} S0b mates={s0b['mates']} | "
        f"Emergent PV5={pv0b[:5].round(4)}",
        flush=True,
    )
    return W8, S8, dv, pv0b, el


def encode_z_with_mask(net: HalfKAv2PairwiseNNUE, idx_my: torch.Tensor, idx_op: torch.Tensor,
                       drop_mask: torch.Tensor | None = None) -> torch.Tensor:
    hm = net.emb(idx_my) + net.b1
    ho = net.emb(idx_op) + net.b1
    if net.use_factorizer:
        hm = hm + net.emb_shared(net._shared_idx(idx_my)) + net.emb_rank(net._rank_idx(idx_my))
        ho = ho + net.emb_shared(net._shared_idx(idx_op)) + net.emb_rank(net._rank_idx(idx_op))
    am = torch.clamp(hm, 0.0, 1.0)
    ao = torch.clamp(ho, 0.0, 1.0)
    z = 0.5 * (am[:, :HKP_PAIR] * am[:, HKP_PAIR:] - ao[:, :HKP_PAIR] * ao[:, HKP_PAIR:])
    if drop_mask is not None:
        return z * drop_mask
    return z


def forward_with_mask(net: HalfKAv2PairwiseNNUE, idx_my: torch.Tensor, idx_op: torch.Tensor,
                      bk: torch.Tensor, ex10: torch.Tensor, drop_mask: torch.Tensor | None = None):
    z = encode_z_with_mask(net, idx_my, idx_op, drop_mask)
    feat = torch.cat([z, ex10], dim=1)
    return (feat * net.out_w[bk]).sum(dim=1)


def train_v14_generation(
    lib,
    data: dict,
    method: str,
    prev_net: HalfKAv2PairwiseNNUE | None,
    epochs: int,
    lr: float,
    emb_wd: float,
    drop_p: float,
    seed: int,
    rat_c: float = 1.2,
    alpha_ref: float = 0.75,
):
    """Train one V14 HalfKAv2_hm 1024 generation under B0_Std_MSE or RatFC_UnitCurv + exact 8-bucket Cholesky."""
    t0 = time.perf_counter()
    n_all = len(data["y"])
    n_val = max(4096, int(0.10 * n_all))
    n_tr = n_all - n_val

    # Extract HalfKAv2_hm sparse indices for played positions
    tr_my, tr_op, tr_bk, tr_ex10, tr_tot7 = extract_v14_batch(lib, data["bb"][:n_tr], data["mt"][:n_tr])
    va_my, va_op, va_bk, va_ex10, va_tot7 = extract_v14_batch(lib, data["bb"][n_tr:], data["mt"][n_tr:])

    y_tr = data["y"][:n_tr]
    y_va = data["y"][n_tr:]
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va).to(DEVICE)

    # Extract refuted-rival sparse indices ONLY for RatFC_UnitCurv (included in wall-clock!)
    use_ratfc = (method == "RatFC_UnitCurv")
    if use_ratfc:
        rtr_my, rtr_op, rtr_bk, rtr_ex10, _ = extract_v14_batch(lib, data["rbb"][:n_tr], data["rmt"][:n_tr])
        rva_my, rva_op, rva_bk, rva_ex10, _ = extract_v14_batch(lib, data["rbb"][n_tr:], data["rmt"][n_tr:])
        vpv_tr = torch.from_numpy(data["vpv"][:n_tr])
        vpv_va = torch.from_numpy(data["vpv"][n_tr:]).to(DEVICE)
        rbnd_tr = torch.from_numpy(data["rbnd"][:n_tr])
        rbnd_va = torch.from_numpy(data["rbnd"][n_tr:]).to(DEVICE)
        href_tr = torch.from_numpy(data["href"][:n_tr].astype(np.float32))
        href_va = torch.from_numpy(data["href"][n_tr:].astype(np.float32)).to(DEVICE)

        sigma_v = max(float(np.sqrt(np.mean(data["vpv"][:n_tr] ** 2))), 0.05)
        scale_c = rat_c / sigma_v
        g_bar = float(np.mean((1.0 + scale_c * np.abs(data["vpv"][:n_tr])) ** (-4.0)))
    else:
        sigma_v = scale_c = g_bar = 1.0

    def psi(u: torch.Tensor) -> torch.Tensor:
        return u / (1.0 + scale_c * torch.abs(u))

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True, drop_p=drop_p).to(DEVICE)
    if prev_net is not None:
        net.load_state_dict({k: v.detach().clone() for k, v in prev_net.state_dict().items()})

    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": lr, "weight_decay": emb_wd},
        {"params": [net.emb_rank.weight], "lr": lr * 1.2, "weight_decay": emb_wd * 0.4},
        {"params": [net.emb_shared.weight], "lr": lr * 1.5, "weight_decay": 5.0e-3},
        {"params": [net.b1, net.out_w], "lr": lr * 1.5, "weight_decay": 2.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    best_val = 1e18
    best_state = None
    bs = 4096
    keep_p = 1.0 - drop_p
    inv_keep = 1.0 / keep_p if keep_p > 0 else 1.0

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, bs):
            idx = perm[j:j + bs]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            bk = tr_bk[idx].to(device=DEVICE)
            ex = tr_ex10[idx].to(device=DEVICE)
            yb = y_tr_t[idx].to(device=DEVICE)

            if drop_p > 0.0:
                dmask = (torch.rand((len(idx), HKP_PAIR), device=DEVICE) < keep_p).to(torch.float32) * inv_keep
            else:
                dmask = None

            pred = forward_with_mask(net, im, io, bk, ex, dmask)
            if not use_ratfc:
                loss = ((pred - yb) ** 2).mean()
            else:
                psi_f = psi(pred)
                psi_y = psi(yb)
                loss_val = ((psi_f - psi_y) ** 2).mean()
                hrb = href_tr[idx].to(device=DEVICE)
                m = (hrb > 0.5)
                if m.any():
                    idx_m = idx[m.cpu()]
                    rim = rtr_my[idx_m].to(device=DEVICE, dtype=torch.long)
                    rio = rtr_op[idx_m].to(device=DEVICE, dtype=torch.long)
                    rbk = rtr_bk[idx_m].to(device=DEVICE)
                    rex = rtr_ex10[idx_m].to(device=DEVICE)
                    dm_m = dmask[m] if dmask is not None else None
                    pred_ref = forward_with_mask(net, rim, rio, rbk, rex, dm_m)
                    vpv_m = vpv_tr[idx_m].to(device=DEVICE)
                    uref_m = torch.minimum(rbnd_tr[idx_m].to(device=DEVICE), vpv_m)
                    hinge = torch.clamp((psi(pred_ref) - psi_f[m]) - (psi(uref_m) - psi(vpv_m)), min=0.0)
                    loss_ref = (hinge ** 2).sum() / float(len(idx))
                else:
                    loss_ref = 0.0
                loss = (loss_val + alpha_ref * loss_ref) / g_bar

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
                net.emb_rank.weight[8 * 11 * 64].zero_()
                net.emb_shared.weight[11 * 64].zero_()
        sched.step()

        # Unseen validation
        net.eval()
        val_sum = 0.0
        with torch.no_grad():
            for j in range(0, n_val, 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                bk = va_bk[j:j + 16384].to(device=DEVICE)
                ex = va_ex10[j:j + 16384].to(device=DEVICE)
                yb = y_va_t[j:j + 16384]
                pred = forward_with_mask(net, im, io, bk, ex, None)
                if not use_ratfc:
                    val_sum += float(((pred - yb) ** 2).sum().item())
                else:
                    psi_f = psi(pred)
                    val_sum += float((((psi_f - psi(yb)) ** 2).sum().item()) / g_bar)
                    hrb = href_va[j:j + 16384]
                    m = (hrb > 0.5)
                    if m.any():
                        mc = m.cpu()
                        rim = rva_my[j:j + 16384][mc].to(device=DEVICE, dtype=torch.long)
                        rio = rva_op[j:j + 16384][mc].to(device=DEVICE, dtype=torch.long)
                        rbk = rva_bk[j:j + 16384][mc].to(device=DEVICE)
                        rex = rva_ex10[j:j + 16384][mc].to(device=DEVICE)
                        pred_ref = forward_with_mask(net, rim, rio, rbk, rex, None)
                        vpv_m = vpv_va[j:j + 16384][m]
                        uref_m = torch.minimum(rbnd_va[j:j + 16384][m], vpv_m)
                        hinge = torch.clamp((psi(pred_ref) - psi_f[m]) - (psi(uref_m) - psi(vpv_m)), min=0.0)
                        val_sum += float((alpha_ref * (hinge ** 2).sum().item()) / g_bar)
        v_obj = val_sum / n_val
        if v_obj < best_val:
            best_val = v_obj
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # Exact unweighted 8-bucket Cholesky posterior with unseen-val constant prior selection
    best_chol_mse = 1e18
    W8 = S8 = best_prior = None
    for pr in (2000.0, 8000.0, 25000.0, 80000.0):
        W8_c, S8_c, _ = solve_8bucket_cholesky(net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr, hkp_prior=pr)
        se_c = 0.0
        with torch.no_grad():
            for j in range(0, n_val, 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                bk = va_bk[j:j + 16384].to(device=DEVICE)
                ex = va_ex10[j:j + 16384].to(device=DEVICE)
                t7 = va_tot7[j:j + 16384].to(device=DEVICE)
                z = net.encode_z(im, io)
                phi = torch.cat([z, ex, t7], dim=1)
                pred = (phi * W8_c[bk]).sum(dim=1)
                se_c += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
        cmse = se_c / n_val
        if cmse < best_chol_mse:
            best_chol_mse = cmse
            W8 = W8_c
            S8 = S8_c
            best_prior = pr

    # Derive H12 diagonal epistemic variance & purely emergent piece values directly from V14!
    bs_np = S8.detach().cpu().numpy()
    dvar_psqt = np.zeros((6, 64), dtype=np.float32)
    for p in range(6):
        dvar_psqt[p, :] = float(np.mean([bs_np[bk, HKP_PAIR + p, HKP_PAIR + p] for bk in range(N_BUCKETS)]))

    pv_tmp = np.array([0.04, 0.12, 0.14, 0.21, 0.37, 0.0], dtype=np.float32)
    sync_v14_weights(lib, net, W8, S8, dvar_psqt, pv_tmp)
    pv6 = measure_marginal_emergent_pv(lib)
    sync_v14_weights(lib, net, W8, S8, dvar_psqt, pv6)

    el = time.perf_counter() - t0
    w_norm = float(net.out_w[:, :HKP_PAIR].norm().item())
    chol_norm = float(W8[:, :HKP_PAIR].norm().item())
    info = {
        "train_sec": round(el, 2),
        "n_tr": n_tr,
        "n_val": n_val,
        "best_val_obj": round(best_val, 6),
        "chol_val_mse": round(best_chol_mse, 6),
        "best_prior": best_prior,
        "sigma_v": round(sigma_v, 4),
        "g_bar": round(g_bar, 4),
        "sgd_w_norm": round(w_norm, 3),
        "chol_w_norm": round(chol_norm, 3),
        "emergent_pv5": [round(float(x), 4) for x in pv6[:5]],
    }
    return net, W8, S8, dvar_psqt, pv6, info


def parse_fastchess_output(out: str) -> dict:
    gs = re.findall(
        r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)",
        out,
    )
    els = re.findall(r"(?<!n)Elo:\s*([-\d.]+)\s*\+/-\s*([\d.]+)", out)
    lss = re.findall(r"LOS:\s*([\d.]+)", out)
    pts = re.findall(r"Ptnml\(0-2\):\s*(\[[^\]]+\])", out)
    if not gs:
        raise RuntimeError(f"fastchess produced no summary:\n{out[-1500:]}")
    g = gs[-1]
    e = els[-1] if els else ("0", "0")
    return {
        "games": int(g[0]),
        "wins": int(g[1]),
        "losses": int(g[2]),
        "draws": int(g[3]),
        "points": float(g[4]),
        "score_pct": float(g[5]),
        "elo_diff": float(e[0]),
        "elo_err95": float(e[1]),
        "los_pct": float(lss[-1]) if lss else 0.0,
        "ptnml": pts[-1] if pts else "?",
    }


def run_fastchess_vs_sf(net_path: Path, name: str, sf_elo: int, rounds: int = 20, concurrency: int = 4):
    pgn = ROOT / f"h46_tmp_{name}_vs_sf{sf_elo}.pgn"
    if pgn.exists():
        pgn.unlink()
    cmd = [
        FC,
        "-engine", f"cmd={V17_EXE}", f"name={name}",
        f"option.EvalFile={net_path}", "option.Threads=1", "option.Hash=64",
        "-engine", f"cmd={SF19}", f"name=SF19_{sf_elo}",
        "option.UCI_LimitStrength=true", f"option.UCI_Elo={sf_elo}",
        "option.Threads=1", "option.Hash=64",
        "-each", "tc=5+0.05",
        "-rounds", str(rounds), "-repeat",
        "-openings", "file=engine/openings.epd", "format=epd", "order=sequential",
        "-concurrency", str(concurrency),
        "-pgnout", f"file={pgn.name}",
        "-recover",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    el = time.perf_counter() - t0
    if pgn.exists():
        pgn.unlink()
    res = parse_fastchess_output(proc.stdout + "\n" + proc.stderr)
    res["sf_uci_elo"] = sf_elo
    res["est_elo"] = round(sf_elo + res["elo_diff"], 1)
    res["elapsed_sec"] = round(el, 1)
    print(
        f"    [1T vs SF19 {sf_elo}] {name:24s} ({res['games']}g): "
        f"{res['wins']:2d}W-{res['draws']:2d}D-{res['losses']:2d}L ({res['score_pct']:5.2f}%) | "
        f"Elo={res['elo_diff']:+6.1f} +/- {res['elo_err95']:4.1f} (~{res['est_elo']:.0f}) | LOS={res['los_pct']:5.1f}% | {el:.0f}s",
        flush=True,
    )
    return res


def run_fastchess_h2h(net_a: Path, name_a: str, net_b: Path, name_b: str, rounds: int = 30, concurrency: int = 4):
    pgn = ROOT / f"h46_tmp_{name_a}_vs_{name_b}.pgn"
    if pgn.exists():
        pgn.unlink()
    cmd = [
        FC,
        "-engine", f"cmd={V17_EXE}", f"name={name_a}",
        f"option.EvalFile={net_a}", "option.Threads=1", "option.Hash=64",
        "-engine", f"cmd={V17_EXE}", f"name={name_b}",
        f"option.EvalFile={net_b}", "option.Threads=1", "option.Hash=64",
        "-each", "tc=5+0.05",
        "-rounds", str(rounds), "-repeat",
        "-openings", "file=engine/openings.epd", "format=epd", "order=sequential",
        "-concurrency", str(concurrency),
        "-pgnout", f"file={pgn.name}",
        "-recover",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    el = time.perf_counter() - t0
    if pgn.exists():
        pgn.unlink()
    res = parse_fastchess_output(proc.stdout + "\n" + proc.stderr)
    res["engine_a"] = name_a
    res["engine_b"] = name_b
    res["elapsed_sec"] = round(el, 1)
    print(
        f"    [1T H2H] {name_a} vs {name_b} ({res['games']}g): "
        f"{res['wins']:2d}W-{res['draws']:2d}D-{res['losses']:2d}L ({res['score_pct']:5.2f}%) | "
        f"Elo={res['elo_diff']:+6.1f} +/- {res['elo_err95']:4.1f} | LOS={res['los_pct']:5.1f}% | Ptnml={res['ptnml']} | {el:.0f}s",
        flush=True,
    )
    return res


def fit_mle_elo(matches: list[dict]) -> dict:
    ln10_400 = math.log(10.0) / 400.0

    def ll(elo: float) -> float:
        s = 0.0
        for m in matches:
            p = 1.0 / (1.0 + 10.0 ** ((m["sf_uci_elo"] - elo) / 400.0))
            p = max(1e-9, min(1.0 - 1e-9, p))
            s += m["points"] * math.log(p) + (m["games"] - m["points"]) * math.log(1.0 - p)
        return s

    best_elo = 2200.0
    best_ll = -1e18
    for e_int in range(14000, 30001):
        e = e_int / 10.0
        v = ll(e)
        if v > best_ll:
            best_ll = v
            best_elo = e

    info = 0.0
    for m in matches:
        p = 1.0 / (1.0 + 10.0 ** ((m["sf_uci_elo"] - best_elo) / 400.0))
        info += m["games"] * p * (1.0 - p) * (ln10_400 ** 2)
    se = (1.0 / math.sqrt(info)) if info > 0 else 999.0
    return {"mle_elo": round(best_elo, 1), "ci95": round(1.96 * se, 1), "total_games": sum(m["games"] for m in matches)}


def merge_rich_window(prev_data: dict, new_data: dict) -> dict:
    """Concatenate previous NNUE gen + newest gen, placing newest gen last so tail 10% val is strictly newest unseen games."""
    return {k: np.concatenate([prev_data[k], new_data[k]], axis=0) for k in new_data.keys()}


def run_seed(lib, seed: int, n_gens: int, eval_sf_rounds: int, eval_h2h_rounds: int, concurrency: int,
             payload: dict | None = None, out_path: Path | None = None):
    print(f"\n=========================================================================", flush=True)
    print(f"  H46 SEED {seed}: PURE 0 -> 2,400+ RACE (V14 HalfKAv2_hm 1024 -> V17)", flush=True)
    print(f"=========================================================================", flush=True)

    # Stage 0: shared pure-zero linear checkmate bootstrap
    W0, S0, dv0, pv0, t_s0 = run_stage0_zero_bootstrap(lib, seed)

    # Generation schedule: (name, n_games, depth, qdepth, node_limit, max_plies, eg_p, mid_p, rand_open, explore, td_lam, epochs, lr)
    schedule = [
        ("G1", 3072, 5, 5, 18000, 140, 0.12, 0.12, 6, 0.10, 0.92, 8, 8e-4),
        ("G2", 3072, 5, 5, 22000, 145, 0.10, 0.12, 6, 0.10, 0.85, 6, 6e-4),
        ("G3", 3584, 6, 5, 32000, 145, 0.10, 0.10, 6, 0.09, 0.82, 6, 6e-4),
        ("G4", 4096, 6, 5, 36000, 145, 0.10, 0.10, 6, 0.08, 0.80, 6, 5e-4),
    ][:n_gens]

    # Shared G1 dataset from Stage-0 linear engine (strictly equal data at G1!)
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    g1_cfg = schedule[0]
    g1_data, g1_dg_stats = generate_rich_v14(
        lib, g1_cfg[1], g1_cfg[2], g1_cfg[3], g1_cfg[4], g1_cfg[5],
        g1_cfg[6], g1_cfg[7], g1_cfg[8], g1_cfg[9], 1, seed * 10000 + 1000,
        gamma=0.992, td_lambda=g1_cfg[10],
    )
    print(
        f"  [Seed {seed} Shared G1 Datagen (from linear Stage-0)] {g1_dg_stats['n_games']}g -> "
        f"{g1_dg_stats['n_pos']:,} quiet pos ({g1_dg_stats['mates']} mates, ref={g1_dg_stats['ref_rate']*100:.1f}%, "
        f"std_y={g1_data['y'].std():.3f}) in {g1_dg_stats['elapsed_sec']}s ({g1_dg_stats['games_per_sec']:.1f} g/s)",
        flush=True,
    )

    arm_results = {}
    arm_bins = {}

    for method in ("B0_Std_MSE", "RatFC_UnitCurv"):
        print(f"\n  --- Training Arm: {method} (Seed {seed}) ---", flush=True)
        cum_sec = t_s0
        cum_pos = 0
        cum_nodes = 0
        prev_net = None
        prev_W8 = prev_S8 = prev_dv = prev_pv = None
        prev_nnue_data = None
        gens_log = {}
        arm_bins[method] = {}

        for gi, (gname, ng, dp, qd, nlim, mplies, egp, midp, rop, exsc, td_lam, eps, lr) in enumerate(schedule):
            if gi == 0:
                new_data = g1_data
                dg_stats = dict(g1_dg_stats)
                train_data = new_data
                cum_sec += dg_stats["elapsed_sec"]
                cum_pos += dg_stats["n_pos"]
                cum_nodes += dg_stats["nodes"]
            else:
                # Closed-loop: generate fresh self-play data with THIS arm's own previous NNUE!
                sync_v14_weights(lib, prev_net, prev_W8, prev_S8, prev_dv, prev_pv)
                lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
                lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
                lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
                new_data, dg_stats = generate_rich_v14(
                    lib, ng, dp, qd, nlim, mplies, egp, midp, rop, exsc, 1,
                    seed * 10000 + (gi + 1) * 1000 + (0 if method == "B0_Std_MSE" else 500),
                    gamma=0.992, td_lambda=td_lam,
                )
                cum_sec += dg_stats["elapsed_sec"]
                cum_pos += dg_stats["n_pos"]
                cum_nodes += dg_stats["nodes"]
                # G2 drops Stage-0 completely; G3 & G4 pool previous NNUE gen + newest gen (2-gen sliding window)
                if prev_nnue_data is not None:
                    train_data = merge_rich_window(prev_nnue_data, new_data)
                else:
                    train_data = new_data
                prev_nnue_data = new_data

            net, W8, S8, dv, pv6, tr_info = train_v14_generation(
                lib, train_data, method, prev_net, epochs=eps, lr=lr, emb_wd=8e-2, drop_p=0.18,
                seed=seed * 100 + gi * 10 + (1 if method == "B0_Std_MSE" else 2),
            )
            cum_sec += tr_info["train_sec"]

            bv_path = BIN_DIR / f"s{seed}_{method}_{gname}.bv14"
            t_exp = time.perf_counter()
            export_v14_state_to_bv14(net, W8, dv, pv6, bv_path)
            cum_sec += (time.perf_counter() - t_exp)

            prev_net, prev_W8, prev_S8, prev_dv, prev_pv = net, W8, S8, dv, pv6
            arm_bins[method][gname] = bv_path

            gens_log[gname] = {
                "datagen": dg_stats,
                "train": tr_info,
                "cum_wall_sec": round(cum_sec, 2),
                "cum_wall_min": round(cum_sec / 60.0, 2),
                "cum_pos": cum_pos,
                "cum_nodes": cum_nodes,
                "bv14": str(bv_path.name),
            }
            print(
                f"    [{method:14s} {gname}] wall={cum_sec/60:.2f}m ({cum_sec:.1f}s) | "
                f"dg={dg_stats['elapsed_sec']:.1f}s ({dg_stats['n_pos']:,} pos, ref={dg_stats['ref_rate']*100:.0f}%) | "
                f"tr={tr_info['train_sec']:.1f}s (pool={tr_info['n_tr']+tr_info['n_val']:,}) | "
                f"chol_mse={tr_info['chol_val_mse']:.5f} (pr={tr_info['best_prior']:.0f}) | "
                f"w_norm={tr_info['chol_w_norm']:.2f} | PV5={tr_info['emergent_pv5']}",
                flush=True,
            )

        arm_results[method] = gens_log

    eval_log = {"sf19_2400": {}, "h2h_same_gen": {}, "h2h_cross_time": {}}
    seed_rec = {
        "seed": seed,
        "stage0_sec": round(t_s0, 2),
        "stage0_pv5": [round(float(x), 4) for x in pv0[:5]],
        "arms": arm_results,
        "eval": eval_log,
    }
    def flush_save():
        if payload is not None and out_path is not None:
            payload["seeds"][str(seed)] = seed_rec
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    flush_save()

    # Strict Equal-Clock 1T vs 1T fastchess Evaluation (5+0.05s, Hash=64)
    print(f"\n  === Seed {seed} Strict 1T vs 1T fastchess Evaluation (5+0.05s, Hash=64) ===", flush=True)

    # 1. Every checkpoint vs SF19 UCI_Elo=2400
    for gname, *_ in schedule:
        eval_log["sf19_2400"][gname] = {}
        for method in ("B0_Std_MSE", "RatFC_UnitCurv"):
            eval_log["sf19_2400"][gname][method] = run_fastchess_vs_sf(
                arm_bins[method][gname], f"s{seed}_{method}_{gname}", 2400,
                rounds=eval_sf_rounds, concurrency=concurrency,
            )
            flush_save()

    # 2. Direct 1T vs 1T H2H: RatFC_UnitCurv vs B0_Std_MSE at every generation
    for gname, *_ in schedule:
        eval_log["h2h_same_gen"][gname] = run_fastchess_h2h(
            arm_bins["RatFC_UnitCurv"][gname], f"s{seed}_RatFC_{gname}",
            arm_bins["B0_Std_MSE"][gname], f"s{seed}_B0_{gname}",
            rounds=eval_h2h_rounds, concurrency=concurrency,
        )
        flush_save()

    # 3. Cross-time 1T vs 1T H2H: earlier RatFC vs later B0!
    gnames = [x[0] for x in schedule]
    for i in range(len(gnames) - 1):
        ga, gb = gnames[i], gnames[i + 1]
        key = f"RatFC_{ga}_vs_B0_{gb}"
        eval_log["h2h_cross_time"][key] = run_fastchess_h2h(
            arm_bins["RatFC_UnitCurv"][ga], f"s{seed}_RatFC_{ga}",
            arm_bins["B0_Std_MSE"][gb], f"s{seed}_B0_{gb}",
            rounds=eval_h2h_rounds, concurrency=concurrency,
        )
        flush_save()

    return seed_rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="601", help="Comma-separated seeds, e.g. 601 or 601,602,603")
    ap.add_argument("--gens", type=int, default=4, help="Number of generations (1..4)")
    ap.add_argument("--sf-rounds", type=int, default=20, help="Paired rounds vs SF19 2400 (20 = 40g)")
    ap.add_argument("--h2h-rounds", type=int, default=30, help="Paired H2H rounds (30 = 60g)")
    ap.add_argument("--concurrency", type=int, default=4, help="fastchess concurrency")
    ap.add_argument("--out", type=str, default=str(RES_PATH))
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    lib = load_cpp_v14_lab()

    out_path = Path(args.out)
    if out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment": "H46_ZeroTo2400_V14_HalfKAv2_1024",
            "equation": {
                "name": "Scale-Invariant Unit-Curvature Rational-Contrast (RatFC_UnitCurv)",
                "psi": "u / (1 + 1.2 * |u| / sigma_v)",
                "g_bar": "E[(1 + 1.2 * |v_pv| / sigma_v)^-4]",
                "alpha_ref": 0.75,
                "cholesky": "exact unweighted 8-bucket 522x522 mean + 529x529 OOD covariance",
            },
            "eval_protocol": "strict 1T vs 1T fastchess, tc=5+0.05, Hash=64, engine/openings.epd paired, bayes_chess_v17_w1024.exe",
            "seeds": {},
        }

    for sd in seeds:
        res = run_seed(lib, sd, args.gens, args.sf_rounds, args.h2h_rounds, args.concurrency,
                       payload=payload, out_path=out_path)
        payload["seeds"][str(sd)] = res
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\n  [Saved progress -> {out_path}]", flush=True)


if __name__ == "__main__":
    main()

"""
V15-Net Frontier Deep Multi-Layer Zero-Softmax Bayesian NNUE Trainer
====================================================================
100% Pure Self-Play RL:
  - ZERO softmax anywhere (Pairwise Mul + Dual CReLU/SCReLU + Exact Closed-Form Bayesian Cholesky)
  - ZERO Stockfish / human PGN imitation
  - ZERO hardcoded piece values (emergent PV measured purely from trained model marginal deltas!)

Architecture (Stockfish SFNNv9-grade depth & speed, 100% Pure Bayesian Zero-Softmax):
  - Input  : HalfKAv2_hm (32 mirrored king buckets x 11 piece planes incl. enemy King x 64 = 22,528)
             evaluated strictly from (STM, NSTM) perspectives -> EXACT bit-for-bit color symmetry!
  - L1 (FT): 22,528 -> 1,024 (int16 AVX2 lazy incremental) + 3-Level Zero-Cost Factorizer
             + Direct King-Relative PSQT Skip (22,528 -> 8 material buckets, folded into int16/float!)
             -> Pairwise Mul per perspective: p_stm[512] (uint8), p_nstm[512] (uint8) -> concat 1,024
  - L2     : 1,024 -> 16 per material bucket (AVX2 int8 _mm256_maddubs_epi16, ~80 ns!)
             Dual activation: c2 = clip(u2[:15],0,1), s2 = c2^2 (SCReLU), h2_skip = u2[15]
  - L3     : 30 -> 32 per material bucket (SCReLU, ~15 ns!)
  - Head   : Exact Closed-Form 8-Bucket 57x57 Bayesian Cholesky Posterior over
             phi = [h3(32), c2(15), h2_skip(1), psqt_diff(1), diff6_stm(6), castle2_stm(2)]
             plus exact diagonal epistemic variance table for H12 O(1) Epistemic LMR!
"""

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

import chess
import numpy as np
import torch
import torch.nn as nn

from chess_v11_nnue import DEVICE
from train_v14_halfkav2 import HKP_H1, HKP_IN, HKP_PAIR, N_BUCKETS, extract_v14_batch, load_cpp_v14

L2_OUT = 16       # 15 nonlinear (CReLU + SCReLU -> 30) + 1 linear skip
L3_IN = 30
L3_OUT = 32
PHI_DIM = L3_OUT + 15 + 1 + 1 + 6 + 2  # 57 exact Bayesian Cholesky output features!
QA = 255
QW2 = 128


class V15DeepBayesianNNUE(nn.Module):
    def __init__(self, use_factorizer: bool = True, drop_p: float = 0.08, h1: int = HKP_H1, l2_out: int = L2_OUT):
        super().__init__()
        self.use_factorizer = use_factorizer
        self.h1 = h1
        self.pair = h1 // 2
        self.l2_out = l2_out
        self.l2_nl = l2_out - 1
        self.l3_in = 2 * self.l2_nl
        self.phi_dim = L3_OUT + self.l2_nl + 1 + 1 + 6 + 2

        # L1 Feature Transformer + 3-Level Factorizer (Zero runtime cost when folded!)
        self.emb = nn.EmbeddingBag(HKP_IN + 1, self.h1, mode="sum", padding_idx=HKP_IN)
        self.emb_rank = nn.EmbeddingBag(8 * 11 * 64 + 1, self.h1, mode="sum", padding_idx=8 * 11 * 64)
        self.emb_shared = nn.EmbeddingBag(11 * 64 + 1, self.h1, mode="sum", padding_idx=11 * 64)
        self.b1 = nn.Parameter(torch.full((self.h1,), 0.15))

        # Direct King-Relative PSQT Skip (3-Level Factorizer, folded into 22,528 x 8!)
        self.psqt = nn.EmbeddingBag(HKP_IN + 1, N_BUCKETS, mode="sum", padding_idx=HKP_IN)
        self.psqt_rank = nn.EmbeddingBag(8 * 11 * 64 + 1, N_BUCKETS, mode="sum", padding_idx=8 * 11 * 64)
        self.psqt_shared = nn.EmbeddingBag(11 * 64 + 1, N_BUCKETS, mode="sum", padding_idx=11 * 64)

        # Bucketed L2 (h1 -> l2_out) and L3 (l3_in -> 32)
        self.w2 = nn.Parameter(torch.empty(N_BUCKETS, self.l2_out, 2 * self.pair))
        self.b2 = nn.Parameter(torch.zeros(N_BUCKETS, self.l2_out))
        self.w3 = nn.Parameter(torch.empty(N_BUCKETS, L3_OUT, self.l3_in))
        self.b3 = nn.Parameter(torch.zeros(N_BUCKETS, L3_OUT))

        # Bucketed Linear Head (replaced by Exact Closed-Form Bayesian Cholesky after SGD!)
        self.out_w = nn.Parameter(torch.zeros(N_BUCKETS, self.phi_dim))
        self.out_b = nn.Parameter(torch.zeros(N_BUCKETS))
        self.drop = nn.Dropout(drop_p)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.emb.weight, std=0.010)
        nn.init.normal_(self.emb_rank.weight, std=0.015)
        nn.init.normal_(self.emb_shared.weight, std=0.025)
        nn.init.zeros_(self.psqt.weight)
        nn.init.zeros_(self.psqt_rank.weight)
        nn.init.normal_(self.psqt_shared.weight, std=0.005)
        nn.init.kaiming_uniform_(self.w2, a=math.sqrt(5))
        with torch.no_grad():
            self.w2.mul_(0.5)
        nn.init.kaiming_uniform_(self.w3, a=math.sqrt(5))
        with torch.no_grad():
            self.w3.mul_(0.6)
            self.b2.fill_(0.10)
            self.b3.fill_(0.05)
            self.out_w[:, L3_OUT + self.l2_nl].fill_(0.5)   # h2_skip anchor
            self.out_w[:, L3_OUT + self.l2_nl + 1].fill_(1.0)   # psqt_diff anchor
            self.emb.weight[HKP_IN].zero_()
            self.emb_rank.weight[8 * 11 * 64].zero_()
            self.emb_shared.weight[11 * 64].zero_()
            self.psqt.weight[HKP_IN].zero_()
            self.psqt_rank.weight[8 * 11 * 64].zero_()
            self.psqt_shared.weight[11 * 64].zero_()

    @staticmethod
    def _shared_idx(idx: torch.Tensor) -> torch.Tensor:
        return torch.where(idx < HKP_IN, idx % (11 * 64), torch.full_like(idx, 11 * 64))

    @staticmethod
    def _rank_idx(idx: torch.Tensor) -> torch.Tensor:
        ps = idx % (11 * 64)
        kb_rank = (idx // (11 * 64)) >> 2
        return torch.where(idx < HKP_IN, kb_rank * (11 * 64) + ps, torch.full_like(idx, 8 * 11 * 64))

    def clamp_for_quantization_(self):
        """Keep weights inside exact int16 / int8 AVX2 quantization ranges without hurting accuracy."""
        with torch.no_grad():
            self.w2.clamp_(-0.99, 0.99)
            self.emb.weight[HKP_IN].zero_()
            self.emb_rank.weight[8 * 11 * 64].zero_()
            self.emb_shared.weight[11 * 64].zero_()
            self.psqt.weight[HKP_IN].zero_()
            self.psqt_rank.weight[8 * 11 * 64].zero_()
            self.psqt_shared.weight[11 * 64].zero_()

    def encode_phi(self, idx_stm: torch.Tensor, idx_nstm: torch.Tensor, bk: torch.Tensor, extra8: torch.Tensor):
        """
        Compute exact 57-dim deep feature vector phi strictly from STM perspective.
        extra8: [diff6_stm (6), ck_diff_stm (1), cq_diff_stm (1)]
        """
        hs = self.emb(idx_stm) + self.b1
        hn = self.emb(idx_nstm) + self.b1
        ps_s = self.psqt(idx_stm)
        ps_n = self.psqt(idx_nstm)
        if self.use_factorizer:
            sh_s = self._shared_idx(idx_stm)
            sh_n = self._shared_idx(idx_nstm)
            rk_s = self._rank_idx(idx_stm)
            rk_n = self._rank_idx(idx_nstm)
            hs = hs + self.emb_shared(sh_s) + self.emb_rank(rk_s)
            hn = hn + self.emb_shared(sh_n) + self.emb_rank(rk_n)
            ps_s = ps_s + self.psqt_shared(sh_s) + self.psqt_rank(rk_s)
            ps_n = ps_n + self.psqt_shared(sh_n) + self.psqt_rank(rk_n)

        # Pairwise Mul per perspective (exact Stockfish SFNNv9 style, ZERO softmax!)
        as_ = torch.clamp(hs, 0.0, 1.0)
        an_ = torch.clamp(hn, 0.0, 1.0)
        p_stm = as_[:, :self.pair] * as_[:, self.pair:]
        p_nstm = an_[:, :self.pair] * an_[:, self.pair:]
        x2 = torch.cat([p_stm, p_nstm], dim=1)  # [B, 1024]
        if self.training:
            x2 = self.drop(x2)

        # Direct King-Relative PSQT diff selected by bucket bk
        b_idx = torch.arange(bk.shape[0], device=bk.device)
        psqt_diff = 0.5 * (ps_s[b_idx, bk] - ps_n[b_idx, bk]).unsqueeze(1)  # [B, 1]

        # Bucketed L2 (1024 -> 16)
        w2_b = self.w2[bk]  # [B, 16, 1024]
        b2_b = self.b2[bk]  # [B, 16]
        u2 = torch.bmm(w2_b, x2.unsqueeze(2)).squeeze(2) + b2_b  # [B, 16]

        c2 = torch.clamp(u2[:, :self.l2_nl], 0.0, 1.0)
        s2 = c2 * c2
        h2_skip = u2[:, self.l2_nl:self.l2_out]
        x3 = torch.cat([c2, s2], dim=1)

        # Bucketed L3 (30 -> 32, SCReLU)
        w3_b = self.w3[bk]  # [B, 32, 30]
        b3_b = self.b3[bk]  # [B, 32]
        u3 = torch.bmm(w3_b, x3.unsqueeze(2)).squeeze(2) + b3_b  # [B, 32]
        c3 = torch.clamp(u3, 0.0, 1.0)
        h3 = c3 * c3

        phi = torch.cat([h3, c2, h2_skip, psqt_diff, extra8], dim=1)  # [B, 57]
        return phi

    def forward(self, idx_stm: torch.Tensor, idx_nstm: torch.Tensor, bk: torch.Tensor, extra8: torch.Tensor):
        phi = self.encode_phi(idx_stm, idx_nstm, bk, extra8)
        pred = (phi * self.out_w[bk]).sum(dim=1) + self.out_b[bk]
        return pred, phi

    @torch.no_grad()
    def folded_weights_numpy(self):
        w1 = self.emb.weight[:HKP_IN].detach().clone()
        ps = self.psqt.weight[:HKP_IN].detach().clone()
        if self.use_factorizer:
            ws = self.emb_shared.weight[:11 * 64].detach()
            wr = self.emb_rank.weight[:8 * 11 * 64].detach().view(8, 1, 11 * 64, self.h1)
            w1 = (w1.view(8, 4, 11 * 64, self.h1) + wr + ws.view(1, 1, 11 * 64, self.h1)).reshape(HKP_IN, self.h1)

            ps_s = self.psqt_shared.weight[:11 * 64].detach()
            ps_r = self.psqt_rank.weight[:8 * 11 * 64].detach().view(8, 1, 11 * 64, N_BUCKETS)
            ps = (ps.view(8, 4, 11 * 64, N_BUCKETS) + ps_r + ps_s.view(1, 1, 11 * 64, N_BUCKETS)).reshape(HKP_IN, N_BUCKETS)
        return (
            np.ascontiguousarray(w1.cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.b1.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(ps.cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.w2.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.b2.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.w3.detach().cpu().numpy(), dtype=np.float32),
            np.ascontiguousarray(self.b3.detach().cpu().numpy(), dtype=np.float32),
        )


def load_v14_shards_as_stm(lib_v14, shard_paths, max_pos=0):
    """
    Load V14 Gen-1/Gen-2 .npz shards and orient EVERY position cleanly to STM perspective!
    In V14 shards, (meta & 64) != 0 means packed persp == nstm (just moved), so STM = opp and y_stm = -y.
    """
    bbs, mts, ys = [], [], []
    for p in shard_paths:
        d = np.load(p)
        if "bb" in d:
            bbs.append(d["bb"]); mts.append(d["mt"]); ys.append(d["y"])
        else:
            bbs.append(d["bb_tr"]); mts.append(d["mt_tr"]); ys.append(d["y_tr"])
    bb = np.concatenate(bbs, axis=0)
    mt = np.concatenate(mts, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    if max_pos > 0 and len(y) > max_pos:
        bb, mt, y = bb[:max_pos], mt[:max_pos], y[:max_pos]

    n = len(y)
    idx_stm = torch.empty((n, 32), dtype=torch.int32)
    idx_nstm = torch.empty((n, 32), dtype=torch.int32)
    bk_all = torch.empty((n,), dtype=torch.int64)
    ex8_all = torch.empty((n, 8), dtype=torch.float32)
    y_stm = np.empty((n,), dtype=np.float32)

    chunk = 500_000
    for j in range(0, n, chunk):
        e = min(n, j + chunk)
        c_my, c_op, c_bk, c_ex10, _ = extract_v14_batch(lib_v14, bb[j:e], mt[j:e])
        # (mt & 64) != 0 => persp is NSTM, so swap (my, op) and negate diff6, ck, cq, y!
        is_nstm = torch.from_numpy(((mt[j:e] & 64) != 0))
        sgn = torch.where(is_nstm, -1.0, 1.0).unsqueeze(1)
        idx_stm[j:e] = torch.where(is_nstm.unsqueeze(1), c_op, c_my)
        idx_nstm[j:e] = torch.where(is_nstm.unsqueeze(1), c_my, c_op)
        bk_all[j:e] = c_bk
        # extra10 is [diff6 (0:6), ck (6), cq (7), chk (8), tempo (9)] -> take [0:8] and sign-flip for STM!
        ex8_all[j:e] = c_ex10[:, :8] * sgn
        y_stm[j:e] = y[j:e] * np.where((mt[j:e] & 64) != 0, -1.0, 1.0).astype(np.float32)

    return idx_stm, idx_nstm, bk_all, ex8_all, y_stm


def load_v15_bin_loader(work_dir: Path):
    import platform
    import shutil
    import subprocess
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "engine" / "v15_bin_loader.cpp"
    if not src.is_file():
        src = work_dir / "v15_bin_loader.cpp"
    lib_path = work_dir / f"v15_bin_loader{ext}"
    if is_win:
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent))
    if (not lib_path.is_file()) or (src.is_file() and src.stat().st_mtime > lib_path.stat().st_mtime):
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared"]
        cmd += ["-static-libgcc", "-static-libstdc++"] if is_win else ["-fPIC"]
        cmd += [str(src), "-o", str(lib_path)]
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(lib_path.resolve()))
    lib.extract_v15_samples.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_float, ctypes.c_float,
        ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int16),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    return lib


def fit_auto_wdl_k(bin_paths, max_shards: int = 4) -> float:
    """100% Pure-RL FIDE Calibration: find k > 0 minimizing E[(sc/(k+|sc|) - wdl)^2] directly from self-play data."""
    dt = np.dtype([('pcs', '32u1'), ('stm', 'u1'), ('castle', 'u1'), ('sc', '<i2'), ('wdl', 'i1'), ('ply', 'u1'), ('flags', '<u2')])
    chunks = []
    for p in list(bin_paths)[:max_shards]:
        arr = np.fromfile(p, dtype=dt)
        if len(arr) > 0:
            chunks.append(arr)
    if not chunks:
        return 400.0
    all_s = np.concatenate(chunks)
    sc = all_s['sc'].astype(np.float64)
    abs_sc = np.abs(sc)
    wdl = all_s['wdl'].astype(np.float64)
    best_k, best_mse = 400.0, 1e9
    for k in range(60, 1001, 10):
        pred = sc / (float(k) + abs_sc)
        mse = float(np.mean((pred - wdl) ** 2))
        if mse < best_mse:
            best_mse, best_k = mse, float(k)
    return best_k


def fit_quantile_k(bin_paths, max_shards: int = 4, target_ratio: float = 2.68) -> float:
    """Pure-RL Quantile Scale Matching: set k = max(240, p99(|sc|) / 2.68) so p99 maps to y~0.73 without vanishing gradients."""
    dt = np.dtype([('pcs', '32u1'), ('stm', 'u1'), ('castle', 'u1'), ('sc', '<i2'), ('wdl', 'i1'), ('ply', 'u1'), ('flags', '<u2')])
    chunks = []
    for p in list(bin_paths)[:max_shards]:
        arr = np.fromfile(p, dtype=dt)
        if len(arr) > 0:
            chunks.append(np.abs(arr['sc'].astype(np.float64)))
    if not chunks:
        return 350.0
    p99 = float(np.percentile(np.concatenate(chunks), 99))
    return float(max(240.0, min(600.0, round(p99 / target_ratio / 5.0) * 5.0)))


def load_v15_bin_shards(work_dir: Path, bin_paths, w_score: float = 0.55, cp_k: float = 400.0, max_pos: int = 0):
    """Load ultra-compact Gen-3/Gen-4 C++ bitpacked .bin shards (40 bytes/pos) into int16 via OpenMP C++ extractor!"""
    lib = load_v15_bin_loader(work_dir)
    raw_chunks = []
    tot = 0
    for p in bin_paths:
        arr = np.fromfile(p, dtype=np.uint8)
        n_s = len(arr) // 40
        if n_s == 0:
            continue
        arr = arr[:n_s * 40].reshape(n_s, 40)
        if max_pos > 0 and tot + n_s > max_pos:
            arr = arr[:max_pos - tot]
            n_s = len(arr)
        raw_chunks.append(arr)
        tot += n_s
        if max_pos > 0 and tot >= max_pos:
            break
    raw = np.ascontiguousarray(np.concatenate(raw_chunks, axis=0))
    n = len(raw)
    idx_stm = np.empty((n, 32), dtype=np.int16)
    idx_nstm = np.empty((n, 32), dtype=np.int16)
    bk = np.empty((n,), dtype=np.int64)
    ex8 = np.empty((n, 8), dtype=np.float32)
    y = np.empty((n,), dtype=np.float32)
    lib.extract_v15_samples(
        n, raw.ctypes.data, ctypes.c_float(w_score), ctypes.c_float(cp_k),
        idx_stm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        idx_nstm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        bk.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ex8.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return torch.from_numpy(idx_stm), torch.from_numpy(idx_nstm), torch.from_numpy(bk), torch.from_numpy(ex8), y


@torch.no_grad()
def solve_8bucket_cholesky_v15(
    net: V15DeepBayesianNNUE,
    tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr,
    va_stm, va_nstm, va_bk, va_ex8, y_va_t,
    priors=(1.0, 10.0, 50.0, 200.0, 1000.0, 5000.0),
    obs_var: float = 0.14,
):
    """
    Exact 8-Bucket Closed-Form (PHI_DIM+1)x(PHI_DIM+1) Cholesky Bayesian Posterior!
    Solves [phi(57), 1.0(bias)] -> exact posterior mean W8_out [8, 58] and covariance Sigma8 [8, 58, 58].
    """
    net.eval()
    D = net.phi_dim + 1  # +1 for learned per-bucket STM tempo/bias intercept!
    inv_v = 1.0 / obs_var
    n = len(y_tr)
    grams = [torch.zeros((D, D), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    rhss = [torch.zeros((D,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    counts = [0] * N_BUCKETS

    for j in range(0, n, 16384):
        e = min(n, j + 16384)
        phi = net.encode_phi(
            tr_stm[j:e].to(DEVICE, dtype=torch.long),
            tr_nstm[j:e].to(DEVICE, dtype=torch.long),
            tr_bk[j:e].to(DEVICE),
            tr_ex8[j:e].to(DEVICE),
        )
        ones = torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)
        ph = torch.cat([phi, ones], dim=1).to(torch.float64)
        bk = tr_bk[j:e].to(DEVICE)
        yb = torch.from_numpy(y_tr[j:e]).to(device=DEVICE, dtype=torch.float64)
        for b in range(N_BUCKETS):
            m = (bk == b)
            cnt = int(m.sum().item())
            if cnt > 0:
                pb = ph[m]
                grams[b] += pb.T @ pb
                rhss[b] += pb.T @ yb[m]
                counts[b] += cnt

    # Pre-encode validation set once
    va_phis = []
    for j in range(0, len(y_va_t), 16384):
        e = min(len(y_va_t), j + 16384)
        phi = net.encode_phi(
            va_stm[j:e].to(DEVICE, dtype=torch.long),
            va_nstm[j:e].to(DEVICE, dtype=torch.long),
            va_bk[j:e].to(DEVICE),
            va_ex8[j:e].to(DEVICE),
        )
        ones = torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)
        va_phis.append(torch.cat([phi, ones], dim=1))
    va_phi_all = torch.cat(va_phis, dim=0)
    va_bk_gpu = va_bk.to(DEVICE)

    g_tot = sum(grams)
    r_tot = sum(rhss)
    eye = torch.eye(D, device=DEVICE, dtype=torch.float64)

    best_mse = 1e9
    best_p = priors[0]
    best_W, best_S = None, None
    for prior in priors:
        p_vec = torch.full((D,), prior, device=DEVICE, dtype=torch.float64)
        p_vec[-1] = 1.0  # light prior on STM tempo bias
        Lg = torch.linalg.cholesky(torch.diag(p_vec) + inv_v * g_tot + 1e-6 * eye)
        w_glob = torch.cholesky_solve((inv_v * r_tot).unsqueeze(-1), Lg).squeeze(-1)

        W8 = torch.zeros((N_BUCKETS, D), device=DEVICE, dtype=torch.float32)
        S8 = torch.zeros((N_BUCKETS, D, D), device=DEVICE, dtype=torch.float32)
        for b in range(N_BUCKETS):
            pb_vec = p_vec * 0.25
            A = torch.diag(pb_vec) + inv_v * grams[b] + 1e-6 * eye
            rhs = pb_vec * w_glob + inv_v * rhss[b]
            Lb = torch.linalg.cholesky(A)
            wb = torch.cholesky_solve(rhs.unsqueeze(-1), Lb).squeeze(-1)
            Sb = torch.cholesky_inverse(Lb)
            W8[b] = wb.to(torch.float32)
            S8[b] = Sb.to(torch.float32)

        preds = (va_phi_all * W8[va_bk_gpu]).sum(dim=1)
        mse = float(((preds - y_va_t) ** 2).mean().item())
        print(f"    [Cholesky Sweep] prior={prior:7.1f} -> Val MSE={mse:.6f}", flush=True)
        if mse < best_mse:
            best_mse = mse
            best_p = prior
            best_W = W8.cpu()
            best_S = S8.cpu()

    return best_W, best_S, best_p, best_mse, counts


@torch.no_grad()
def solve_8bucket_laplace_cholesky_v15(
    net: V15DeepBayesianNNUE,
    tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr,
    va_stm, va_nstm, va_bk, va_ex8, y_va_t,
    priors=(10.0, 100.0, 500.0, 2000.0, 10000.0, 50000.0),
    n_iters: int = 4,
):
    """
    Exact 8-Bucket 58x58 Bayesian Laplace / Gauss-Newton Cholesky Posterior for Linear-CP NNUE!
    Optimizes exact zero-softmax rational WDL posterior:
        sigma(z) = z / (1 + |z|),   sigma'(z) = 1 / (1 + |z|)^2
        H_b = sum_{i in b} sigma'(z_i)^2 phi_i phi_i^T + lambda I
    Returns exact posterior mean W8 [8, 58] and Laplace covariance Sigma8 [8, 58, 58].
    """
    net.eval()
    D = net.phi_dim + 1
    n = len(y_tr)
    eye = torch.eye(D, device=DEVICE, dtype=torch.float64)

    # Pre-encode validation set once
    va_phis = []
    for j in range(0, len(y_va_t), 16384):
        e = min(len(y_va_t), j + 16384)
        phi = net.encode_phi(
            va_stm[j:e].to(DEVICE, dtype=torch.long),
            va_nstm[j:e].to(DEVICE, dtype=torch.long),
            va_bk[j:e].to(DEVICE),
            va_ex8[j:e].to(DEVICE),
        )
        ones = torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)
        va_phis.append(torch.cat([phi, ones], dim=1))
    va_phi_all = torch.cat(va_phis, dim=0)
    va_bk_gpu = va_bk.to(DEVICE)

    def eval_w8_mse(W8_f32):
        z = (va_phi_all * W8_f32[va_bk_gpu]).sum(dim=1)
        sig = z / (1.0 + z.abs())
        return float(((sig - y_va_t) ** 2).mean().item())

    # Initialize from trained SGD linear head
    W_init = torch.zeros((N_BUCKETS, D), device=DEVICE, dtype=torch.float64)
    W_init[:, :net.phi_dim] = net.out_w.detach().to(torch.float64)
    W_init[:, net.phi_dim] = net.out_b.detach().to(torch.float64)
    init_mse = eval_w8_mse(W_init.to(torch.float32))
    print(f"    [Laplace Cholesky] Init SGD head Val Rational-WDL MSE = {init_mse:.6f}", flush=True)

    W_cur = W_init.clone()
    counts = [0] * N_BUCKETS
    best_W = W_cur.to(torch.float32).cpu()
    best_S = torch.eye(D, dtype=torch.float32).unsqueeze(0).repeat(N_BUCKETS, 1, 1)
    best_mse = init_mse
    best_p = priors[0]

    # Run Gauss-Newton Cholesky IRLS iterations
    for it in range(1, n_iters + 1):
        Hs = [torch.zeros((D, D), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
        gs = [torch.zeros((D,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
        if it == 1:
            counts = [0] * N_BUCKETS
        for j in range(0, n, 16384):
            e = min(n, j + 16384)
            phi = net.encode_phi(
                tr_stm[j:e].to(DEVICE, dtype=torch.long),
                tr_nstm[j:e].to(DEVICE, dtype=torch.long),
                tr_bk[j:e].to(DEVICE),
                tr_ex8[j:e].to(DEVICE),
            )
            ones = torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)
            ph = torch.cat([phi, ones], dim=1).to(torch.float64)
            bk = tr_bk[j:e].to(DEVICE)
            yb = torch.from_numpy(y_tr[j:e]).to(device=DEVICE, dtype=torch.float64)
            z = (ph * W_cur[bk]).sum(dim=1)
            denom = 1.0 + z.abs()
            sig = z / denom
            gp = 1.0 / (denom * denom)
            res = yb - sig
            for b in range(N_BUCKETS):
                m = (bk == b)
                cnt = int(m.sum().item())
                if cnt > 0:
                    pb = ph[m]
                    gpb = gp[m]
                    pw = pb * gpb.unsqueeze(1)
                    Hs[b] += pw.T @ pw
                    gs[b] += pw.T @ res[m]
                    if it == 1:
                        counts[b] += cnt

        # Sweep Bayesian prior & damped Newton step to guarantee monotonic improvement
        it_best_mse = 1e9
        it_best_W = None
        it_best_S = None
        it_best_p = priors[0]
        w_glob = W_cur.mean(dim=0)
        for prior in priors:
            p_vec = torch.full((D,), prior, device=DEVICE, dtype=torch.float64)
            p_vec[-1] = 0.5
            W_cand = W_cur.clone()
            S_cand = torch.zeros((N_BUCKETS, D, D), device=DEVICE, dtype=torch.float32)
            for b in range(N_BUCKETS):
                A = Hs[b] + torch.diag(p_vec) + 1e-6 * eye
                rhs = gs[b] - p_vec * (W_cur[b] - w_glob)
                Lb = torch.linalg.cholesky(A)
                dw = torch.cholesky_solve(rhs.unsqueeze(-1), Lb).squeeze(-1)
                W_cand[b] = W_cur[b] + dw
                S_cand[b] = torch.cholesky_inverse(Lb).to(torch.float32)
            for step in (1.0, 0.5, 0.25):
                Wt = W_cur + step * (W_cand - W_cur)
                mse = eval_w8_mse(Wt.to(torch.float32))
                if mse < it_best_mse:
                    it_best_mse = mse
                    it_best_W = Wt
                    it_best_S = S_cand
                    it_best_p = prior
        print(f"    [Laplace Cholesky Iter {it}/{n_iters}] best_prior={it_best_p:6.1f} -> Val MSE={it_best_mse:.6f}", flush=True)
        if it_best_mse < best_mse:
            best_mse = it_best_mse
            best_W = it_best_W.to(torch.float32).cpu()
            best_S = it_best_S.cpu()
            best_p = it_best_p
            W_cur = it_best_W
        else:
            break

    return best_W, best_S, best_p, best_mse, counts


@torch.no_grad()
def measure_marginal_emergent_pv_v15(lib_v14, net: V15DeepBayesianNNUE, W8: torch.Tensor):
    """
    100% Pure-RL Emergent Piece Values: measure average marginal eval delta when removing
    1 P/N/B/R/Q from balanced middlegame boards. ZERO hardcoded piece values!
    """
    net.eval()
    W8_g = W8.to(DEVICE)
    base_fens = [
        "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 0 10",
        "r2q1rk1/1pp2ppp/p1np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
        "r1b2rk1/pp1nqppp/2p1pn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQ1RK1 w - - 0 9",
        "r2q1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 w - - 0 8",
        "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 0 7",
    ]

    def eval_fens(fens):
        n = len(fens)
        bb = np.zeros((n, 12), dtype=np.uint64)
        mt = np.zeros((n,), dtype=np.uint16)
        for i, f in enumerate(fens):
            lib_v14.pack_fen_12(
                f.encode("ascii"), 0,
                bb[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                ctypes.byref(ctypes.c_uint16.from_buffer(mt, i * 2)),
            )
        c_my, c_op, c_bk, c_ex10, _ = extract_v14_batch(lib_v14, bb, mt)
        # pack_fen_12 with persp=0 on white-to-move boards => my == stm, op == nstm!
        phi = net.encode_phi(
            c_my.to(DEVICE, dtype=torch.long),
            c_op.to(DEVICE, dtype=torch.long),
            c_bk.to(DEVICE),
            c_ex10[:, :8].to(DEVICE),
        )
        ones = torch.ones((n, 1), device=DEVICE, dtype=phi.dtype)
        ph = torch.cat([phi, ones], dim=1)
        return (ph * W8_g[c_bk.to(DEVICE)]).sum(dim=1).cpu().numpy()

    base_vals = eval_fens(base_fens)
    pv = np.zeros(6, dtype=np.float32)
    pt_map = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    for p_idx, ch_pt in enumerate(pt_map):
        deltas = []
        for bi, fen in enumerate(base_fens):
            bd = chess.Board(fen)
            # Remove 1 white piece -> delta = base - minus_w; remove 1 black piece -> delta = minus_b - base
            for col in (chess.WHITE, chess.BLACK):
                sqs = list(bd.pieces(ch_pt, col))
                if not sqs:
                    continue
                mod_fens = []
                for sq in sqs:
                    b2 = bd.copy()
                    b2.remove_piece_at(sq)
                    mod_fens.append(b2.fen())
                mvals = eval_fens(mod_fens)
                for mv in mvals:
                    deltas.append((base_vals[bi] - mv) if col == chess.WHITE else (mv - base_vals[bi]))
        pv[p_idx] = float(max(0.02, np.mean(deltas)))
    pv[5] = 10.0
    return pv


def export_bv15(net: V15DeepBayesianNNUE, W8: torch.Tensor, learned_pv6: np.ndarray, out_path: Path):
    """
    Export compact BV15NNUE binary weights for standalone C++ AVX2 V15 UCI engine!
    Quantization:
      - w1_q   : int16 [HKP_IN, 1024] (scale QA=255)
      - b1_q   : int16 [1024]         (scale QA=255)
      - psqt   : float32 [HKP_IN, 8]  (king-relative PSQT skip)
      - w2_q   : int8  [8, 16, 1024]  (scale QW2=64, AVX2 _mm256_maddubs_epi16!)
      - b2     : float32 [8, 16]
      - w3     : float32 [8, 32, 30]
      - b3     : float32 [8, 32]
      - w_out  : float32 [8, 58]      (Exact Closed-Form Bayesian Cholesky Posterior!)
      - pv6    : float32 [6]          (Exact Marginal Emergent Piece Values!)
    """
    w1, b1, psqt, w2, b2, w3, b3 = net.folded_weights_numpy()
    w1_q = np.clip(np.rint(w1 * QA), -32000, 32000).astype(np.int16)
    b1_q = np.clip(np.rint(b1 * QA), -32000, 32000).astype(np.int16)
    w2_q = np.clip(np.rint(w2 * QW2), -127, 127).astype(np.int8)
    w_out = np.ascontiguousarray(W8.cpu().numpy(), dtype=np.float32)
    pv6 = np.ascontiguousarray(learned_pv6, dtype=np.float32)

    with open(out_path, "wb") as f:
        f.write(b"BV15NNUE")
        f.write(struct.pack("<6I", HKP_IN, net.h1, N_BUCKETS, net.l2_out, L3_OUT, net.phi_dim + 1))
        f.write(w1_q.tobytes())
        f.write(b1_q.tobytes())
        f.write(psqt.tobytes())
        f.write(w2_q.tobytes())
        f.write(b2.tobytes())
        f.write(w3.tobytes())
        f.write(b3.tobytes())
        f.write(w_out.tobytes())
        f.write(pv6.tobytes())
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {out_path} ({mb:.2f} MB) | max|w2|={np.max(np.abs(w2)):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    repo_root = str(ROOT)
    ap.add_argument("--work-dir", type=str, default=repo_root)
    ap.add_argument("--shards-dir", type=str, default=str(Path(repo_root) / "v14_gen2_shards"))
    ap.add_argument("--gen1-npz", type=str, default=str(Path(repo_root) / "v14_gm_dataset.npz"))
    ap.add_argument("--bin-dir", type=str, default="")
    ap.add_argument("--extra-bin-dir", type=str, default="")
    ap.add_argument("--extra-bin-dir-2", type=str, default="")
    ap.add_argument("--h1", type=int, default=HKP_H1)
    ap.add_argument("--l2-out", type=int, default=L2_OUT)
    ap.add_argument("--w-score", type=float, default=0.55)
    ap.add_argument("--cp-k", type=float, default=400.0)
    ap.add_argument("--init-pt", type=str, default="")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--drop", type=float, default=0.22)
    ap.add_argument("--emb-wd", type=float, default=0.04)
    ap.add_argument("--pure-mse", action="store_true")
    ap.add_argument("--linear-cp", action="store_true", help="Output unbounded linear CP (z); apply zero-softmax rational squash z/(1+|z|) ONLY in loss + Laplace Cholesky!")
    ap.add_argument("--auto-wdl-k", action="store_true", help="Auto-calibrate per-directory rational cp_k against FIDE WDL outcomes (prevents multi-gen squash contraction!)")
    ap.add_argument("--quantile-k", action="store_true", help="Quantile scale-matching k=max(240, p99/2.68) per directory (prevents both squash collapse and vanishing gradients!)")
    ap.add_argument("--relabel-bin", type=str, default="", help="Optional Deliberate-Practice deep-solved blindspot .bin shard to mix into training")
    ap.add_argument("--relabel-rep", type=int, default=4, help="Upweight factor (repetitions) for --relabel-bin blindspot shard")
    ap.add_argument("--relabel-w-score", type=float, default=0.90, help="Search-score weight for deep-relabeled blindspots (default 0.90)")
    ap.add_argument("--max-main-shards", type=int, default=0, help="Optional cap on number of main training shards")
    ap.add_argument("--out-pt", type=str, default=str(Path(repo_root) / "chess_v15_deep_model.pt"))
    ap.add_argument("--out-bv15", type=str, default=str(Path(repo_root) / "v15_1.bv15"))
    ap.add_argument("--out-json", type=str, default=str(Path(repo_root) / "results/chess_v15_deep_net.json"))
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    exp_dir = work_dir / "experiments" if (work_dir / "experiments" / "bayes_chess_v14_halfkav2.cpp").is_file() else work_dir
    lib_v14 = load_cpp_v14(exp_dir)

    t0 = time.perf_counter()
    if args.bin_dir and Path(args.bin_dir).is_dir():
        main_bins = sorted(p for p in Path(args.bin_dir).glob("*.bin") if p.stat().st_size >= 20_000_000)
        extra_bins = []
        if args.extra_bin_dir and Path(args.extra_bin_dir).is_dir():
            extra_bins = sorted(p for p in Path(args.extra_bin_dir).glob("*.bin") if p.stat().st_size >= 20_000_000)
        extra_bins2 = []
        if args.extra_bin_dir_2 and Path(args.extra_bin_dir_2).is_dir():
            extra_bins2 = sorted(p for p in Path(args.extra_bin_dir_2).glob("*.bin") if p.stat().st_size >= 20_000_000)
        tot_bins = len(main_bins) + len(extra_bins) + len(extra_bins2)
        print(f"=== V15-NET DEEP ZERO-SOFTMAX BAYESIAN NNUE TRAINER | h1={args.h1} l2={args.l2_out} | {tot_bins} complete .bin shards | device={DEVICE} ===", flush=True)
        val_bins = [main_bins[-1]]
        tr_main = main_bins[:-1] if len(main_bins) > 1 else main_bins
        if args.max_main_shards > 0 and len(tr_main) > args.max_main_shards:
            tr_main = tr_main[:args.max_main_shards]
        if args.quantile_k:
            k_main = fit_quantile_k(main_bins)
            k_extra = fit_quantile_k(extra_bins) if extra_bins else args.cp_k
            k_extra2 = fit_quantile_k(extra_bins2) if extra_bins2 else args.cp_k
        elif args.auto_wdl_k:
            k_main = fit_auto_wdl_k(main_bins)
            k_extra = fit_auto_wdl_k(extra_bins) if extra_bins else args.cp_k
            k_extra2 = fit_auto_wdl_k(extra_bins2) if extra_bins2 else args.cp_k
        else:
            k_main = args.cp_k
            k_extra = args.cp_k
            k_extra2 = args.cp_k
        print(f"Train .bin shards: {len(tr_main)} main (cp_k={k_main:.0f}) + {len(extra_bins)} extra1 (cp_k={k_extra:.0f}) + {len(extra_bins2)} extra2 (cp_k={k_extra2:.0f}) | Unseen Val: {[p.name for p in val_bins]}", flush=True)
        tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr = load_v15_bin_shards(work_dir, tr_main, w_score=args.w_score, cp_k=k_main)
        if extra_bins:
            e_stm, e_nstm, e_bk, e_ex8, y_e = load_v15_bin_shards(work_dir, extra_bins, w_score=args.w_score, cp_k=k_extra)
            tr_stm = torch.cat([tr_stm, e_stm], dim=0)
            tr_nstm = torch.cat([tr_nstm, e_nstm], dim=0)
            tr_bk = torch.cat([tr_bk, e_bk], dim=0)
            tr_ex8 = torch.cat([tr_ex8, e_ex8], dim=0)
            y_tr = np.concatenate([y_tr, y_e], axis=0)
        if extra_bins2:
            e2_stm, e2_nstm, e2_bk, e2_ex8, y_e2 = load_v15_bin_shards(work_dir, extra_bins2, w_score=args.w_score, cp_k=k_extra2)
            tr_stm = torch.cat([tr_stm, e2_stm], dim=0)
            tr_nstm = torch.cat([tr_nstm, e2_nstm], dim=0)
            tr_bk = torch.cat([tr_bk, e2_bk], dim=0)
            tr_ex8 = torch.cat([tr_ex8, e2_ex8], dim=0)
            y_tr = np.concatenate([y_tr, y_e2], axis=0)
        if args.relabel_bin and Path(args.relabel_bin).is_file():
            rb_path = [Path(args.relabel_bin)]
            # Always match the population scale k_main so extreme-surprise blindspots aren't rescaled differently!
            k_rb = k_main
            r_stm, r_nstm, r_bk, r_ex8, y_r = load_v15_bin_shards(work_dir, rb_path, w_score=args.relabel_w_score, cp_k=k_rb)
            rep = max(1, int(args.relabel_rep))
            print(f"  [Deliberate Practice] Mixing {len(y_r):,} deep-solved blindspots x{rep} (cp_k={k_rb:.0f}, w_score={args.relabel_w_score:.2f})!", flush=True)
            tr_stm = torch.cat([tr_stm] + [r_stm] * rep, dim=0)
            tr_nstm = torch.cat([tr_nstm] + [r_nstm] * rep, dim=0)
            tr_bk = torch.cat([tr_bk] + [r_bk] * rep, dim=0)
            tr_ex8 = torch.cat([tr_ex8] + [r_ex8] * rep, dim=0)
            y_tr = np.concatenate([y_tr] + [y_r] * rep, axis=0)
        if len(main_bins) == 1 and not extra_bins:
            n_v = min(300_000, len(y_tr) // 10)
            va_stm, va_nstm, va_bk, va_ex8, y_va = tr_stm[-n_v:], tr_nstm[-n_v:], tr_bk[-n_v:], tr_ex8[-n_v:], y_tr[-n_v:]
            tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr = tr_stm[:-n_v], tr_nstm[:-n_v], tr_bk[:-n_v], tr_ex8[:-n_v], y_tr[:-n_v]
        else:
            va_stm, va_nstm, va_bk, va_ex8, y_va = load_v15_bin_shards(work_dir, val_bins, w_score=args.w_score, cp_k=k_main)
    else:
        shard_paths = sorted(Path(args.shards_dir).glob("*.npz"))
        val_paths = [shard_paths[-1]]
        tr_paths = list(shard_paths[:-1])
        if args.gen1_npz and Path(args.gen1_npz).is_file():
            tr_paths.append(Path(args.gen1_npz))
        print(f"=== V15-NET DEEP ZERO-SOFTMAX BAYESIAN NNUE TRAINER | {len(tr_paths)} tr + {len(val_paths)} va .npz | device={DEVICE} ===", flush=True)
        print(f"Train shards: {len(tr_paths)} | Unseen Val shard: {[p.name for p in val_paths]}", flush=True)
        tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr = load_v14_shards_as_stm(lib_v14, tr_paths)
        va_stm, va_nstm, va_bk, va_ex8, y_va = load_v14_shards_as_stm(lib_v14, val_paths)
    print(f"Loaded {len(y_tr):,} train / {len(y_va):,} unseen val STM positions in {time.perf_counter()-t0:.1f}s", flush=True)

    net = V15DeepBayesianNNUE(use_factorizer=True, drop_p=args.drop, h1=args.h1, l2_out=args.l2_out).to(DEVICE)
    if args.init_pt and Path(args.init_pt).is_file():
        ck_init = torch.load(args.init_pt, map_location="cpu", weights_only=True)
        net.load_state_dict(ck_init["nnue"], strict=False)
        print(f"Warm-started V15-Net from {args.init_pt}!", flush=True)
    opt = torch.optim.AdamW(
        [
            {"params": [net.emb.weight], "lr": args.lr, "weight_decay": args.emb_wd},
            {"params": [net.emb_rank.weight], "lr": args.lr * 1.2, "weight_decay": args.emb_wd * 0.35},
            {"params": [net.emb_shared.weight, net.b1], "lr": args.lr * 1.5, "weight_decay": 4.0e-3},
            {"params": [net.psqt.weight], "lr": args.lr * 1.2, "weight_decay": args.emb_wd * 0.5},
            {"params": [net.psqt_rank.weight], "lr": args.lr * 1.4, "weight_decay": args.emb_wd * 0.2},
            {"params": [net.psqt_shared.weight], "lr": args.lr * 1.6, "weight_decay": 2.0e-3},
            {"params": [net.w2, net.b2, net.w3, net.b3, net.out_w, net.out_b], "lr": args.lr * 1.2, "weight_decay": 3.0e-3},
        ]
    )
    n_tr = len(y_tr)
    bs = args.batch_size
    steps_per_ep = (n_tr + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_ep, eta_min=args.lr * 0.03)

    y_va_t = torch.from_numpy(y_va).to(DEVICE)
    best_sgd_mse = 1e9
    best_state = None
    nu = 6.0  # H20 Student-t heavy-tail robustness (ZERO softmax!)

    t_tr0 = time.perf_counter()
    def eval_val():
        net.eval()
        va_preds = []
        with torch.no_grad():
            for j in range(0, len(y_va), 16384):
                e = min(len(y_va), j + 16384)
                p, _ = net(
                    va_stm[j:e].to(DEVICE, dtype=torch.long),
                    va_nstm[j:e].to(DEVICE, dtype=torch.long),
                    va_bk[j:e].to(DEVICE),
                    va_ex8[j:e].to(DEVICE),
                )
                va_preds.append(p)
        va_pred = torch.cat(va_preds, dim=0)
        if args.linear_cp:
            va_pred = va_pred / (1.0 + va_pred.abs())
        return float(((va_pred - y_va_t) ** 2).mean().item())

    half_step = max(1, steps_per_ep // 2)
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        tot_loss = 0.0
        n_steps = 0
        for j in range(0, n_tr, bs):
            idx = perm[j:j + bs]
            im = tr_stm[idx].to(DEVICE, dtype=torch.long, non_blocking=True)
            io = tr_nstm[idx].to(DEVICE, dtype=torch.long, non_blocking=True)
            bk = tr_bk[idx].to(DEVICE, non_blocking=True)
            ex = tr_ex8[idx].to(DEVICE, non_blocking=True)
            yb = torch.from_numpy(y_tr[idx.numpy()]).to(DEVICE, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred, _ = net(im, io, bk, ex)
                if args.linear_cp:
                    pf = pred.float()
                    pred_wdl = pf / (1.0 + pf.abs())
                else:
                    pred_wdl = pred.float()
                diff2 = (pred_wdl - yb) ** 2
                if args.pure_mse or args.linear_cp:
                    loss = diff2.mean()
                else:
                    loss = (0.5 * (nu + 1.0) * torch.log1p(diff2 / (nu * 0.04)) * 0.04 + 0.5 * diff2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            net.clamp_for_quantization_()
            sched.step()
            tot_loss += float(loss.item())
            n_steps += 1
            if n_steps == half_step and n_tr >= 15_000_000:
                vm_h = eval_val()
                net.train()
                mk = ""
                if vm_h < best_sgd_mse:
                    best_sgd_mse = vm_h
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    mk = " *BEST*"
                print(f"  [Ep {ep-0.5:4.1f}/{args.epochs}] tr_loss={tot_loss/n_steps:.6f} | unseen_val_mse={vm_h:.6f} | {time.perf_counter()-t_tr0:.1f}s{mk}", flush=True)

        va_mse = eval_val()
        el = time.perf_counter() - t_tr0
        mark = ""
        if va_mse < best_sgd_mse:
            best_sgd_mse = va_mse
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            mark = " *BEST*"
        print(f"  [Ep {ep:4.1f}/{args.epochs}] tr_loss={tot_loss/n_steps:.6f} | unseen_val_mse={va_mse:.6f} | {el:.1f}s{mark}", flush=True)

    net.load_state_dict(best_state)
    net.to(DEVICE).eval()

    if args.linear_cp:
        print("\nSolving Exact 8-Bucket 58x58 Bayesian Laplace Gauss-Newton Cholesky Posterior (Linear-CP)...", flush=True)
        W8, S8, best_p, chol_mse, counts = solve_8bucket_laplace_cholesky_v15(
            net, tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr,
            va_stm, va_nstm, va_bk, va_ex8, y_va_t,
        )
    else:
        print("\nSolving Exact 8-Bucket 58x58 Closed-Form Bayesian Cholesky Posterior...", flush=True)
        W8, S8, best_p, chol_mse, counts = solve_8bucket_cholesky_v15(
            net, tr_stm, tr_nstm, tr_bk, tr_ex8, y_tr,
            va_stm, va_nstm, va_bk, va_ex8, y_va_t,
        )
    print(f"EXACT BAYESIAN CHOLESKY VAL MSE = {chol_mse:.6f} (SGD={best_sgd_mse:.6f}, prior={best_p})", flush=True)
    print(f"Bucket counts: {counts}", flush=True)

    # Measure exact marginal emergent PV (ZERO hardcoded piece values!)
    pv6 = measure_marginal_emergent_pv_v15(lib_v14, net, W8)
    ratios = [round(float(pv6[i] / pv6[0]), 2) for i in range(5)]
    print(f"Exact Marginal Emergent PV: {[round(float(x), 4) for x in pv6[:5]]} | ratios={ratios}", flush=True)

    # Verify exact color symmetry on asymmetric positions!
    with torch.no_grad():
        test_fens = [
            ("r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/2KR1B1R w - - 0 10",
             "2kr1b1r/pppq2pp/2n1bp2/3np3/8/2NP1NP1/PP2PPBP/R1BQ1RK1 b - - 0 10"),
        ]
        bb_t = np.zeros((2, 12), dtype=np.uint64)
        mt_t = np.zeros((2,), dtype=np.uint16)
        for i, (fw, fb) in enumerate(test_fens):
            lib_v14.pack_fen_12(fw.encode(), 0, bb_t[0].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.byref(ctypes.c_uint16.from_buffer(mt_t, 0)))
            lib_v14.pack_fen_12(fb.encode(), 1, bb_t[1].ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.byref(ctypes.c_uint16.from_buffer(mt_t, 2)))
        cm, co, cb, cex, _ = extract_v14_batch(lib_v14, bb_t, mt_t)
        ph = net.encode_phi(cm.to(DEVICE, dtype=torch.long), co.to(DEVICE, dtype=torch.long), cb.to(DEVICE), cex[:, :8].to(DEVICE))
        ph = torch.cat([ph, torch.ones((2, 1), device=DEVICE)], dim=1)
        ev = (ph * W8.to(DEVICE)[cb.to(DEVICE)]).sum(dim=1).cpu().numpy()
        sym_err = float(abs(ev[0] - ev[1]))
        print(f"Color Symmetry Check: W_stm={ev[0]:+.6f} vs flipped B_stm={ev[1]:+.6f} | err={sym_err:.8f}", flush=True)

    Path(args.out_pt).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "V15DeepBayesianNNUE",
        "nnue": net.state_dict(),
        "W8": W8,
        "S8": S8,
        "learned_pv6": torch.from_numpy(pv6),
        "best_prior": best_p,
        "sgd_val_mse": best_sgd_mse,
        "chol_val_mse": chol_mse,
        "train_pos": int(len(y_tr)),
        "val_pos": int(len(y_va)),
    }, args.out_pt)
    export_bv15(net, W8, pv6, Path(args.out_bv15))

    res = {
        "arch": "V15-Net (HalfKAv2_hm 22528->1024(STM+NSTM)->L2(16)->L3(32)->8x58 Exact Bayesian Cholesky + King-Rel PSQT)",
        "train_pos": int(len(y_tr)),
        "val_pos": int(len(y_va)),
        "sgd_val_mse": best_sgd_mse,
        "chol_val_mse": chol_mse,
        "best_prior": best_p,
        "emergent_pv5": [round(float(x), 4) for x in pv6[:5]],
        "emergent_ratios": ratios,
        "color_sym_err": sym_err,
        "train_sec": round(time.perf_counter() - t_tr0, 1),
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2))
    print(f"Saved {args.out_pt}, {args.out_bv15}, and {args.out_json}!", flush=True)


if __name__ == "__main__":
    main()

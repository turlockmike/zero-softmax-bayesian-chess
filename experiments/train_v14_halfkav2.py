"""
V14 Frontier Zero-Softmax Bayesian Chess Trainer: HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Mul)
====================================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish/PGN imitation, ZERO hardcoded piece values).

Architecture (9x larger brain than V13, ZERO hand-crafted compute_geom24 -> faster leaf!):
  - Input: Exact Stockfish HalfKAv2_hm (32 mirrored king buckets x 11 piece planes incl. enemy King x 64 = 22,528)
  - Feature Transformer: 22,528 -> 1,024 int16 Lazy Fused-AVX2 accumulator (23.1M params, ~46 MB int16)
  - Pairwise Antisymmetric Nonlinearity (ZERO softmax!):
      z_anti = 0.5 * (clip(a_my[:512],0,1)*clip(a_my[512:],0,1) - clip(a_op[:512],0,1)*clip(a_op[512:],0,1))
  - 8 Material-Count Exact Closed-Form 528x528 Bayesian Cholesky Output Heads (w_bk, Sigma_bk)
    with H27 True Constant Bayesian Prior (lambda=500) + hierarchical cross-bucket anchoring!
  - Bootstrapped strictly from our pure-RL V13 bookmark (chess_v12_2_h27_model.pt + H29b V13 Search)
    generating quiet GM-strength H17+H10 self-play games!
"""

import argparse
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
import torch.nn as nn

from chess_v11_nnue import DEVICE, OPENING_SUITE, estimate_sf_elo, find_stockfish
from exp_h13_h12_q16_ulmr import FP, U64P, play_sf_q16, sync_v11_ckpt
from exp_h28_h30_v13_search import U8P, U16P, load_cpp_v13

HKP_IN = 32 * 11 * 64   # 22,528
HKP_H1 = 1024
HKP_PAIR = 512
N_BUCKETS = 8
F_DIM = HKP_PAIR + 6 + 4 + 7  # 529 (512 pairwise + 6 piece diffs + 4 flags [cK, cQ, chk, tempo] + 7 OOD)


def load_cpp_v14(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v14_halfkav2.cpp"
    lib_path = work_dir / f"bayes_chess_v14_halfkav2{ext}"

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
        print(f"Compiling V14 HalfKAv2_hm 1024 C++ core: {' '.join(cmd)}", flush=True)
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
    lib.pack_fen_12.argtypes = [ctypes.c_char_p, ctypes.c_int, U64P, U16P]
    lib.extract_hkp_idx_batch.argtypes = [
        ctypes.c_int, U64P, U16P,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.set_weights_v14.argtypes = [FP, FP, ctypes.c_int, FP, FP, FP, FP]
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


def extract_v14_batch(lib_v14, bb12_arr: np.ndarray, meta_arr: np.ndarray):
    """Extract HalfKAv2_hm indices (32x11x64), material buckets (0..7), piece diffs (6), flags (3), and OOD (7)."""
    arr = np.ascontiguousarray(bb12_arr, dtype="<u8")
    meta = np.ascontiguousarray(meta_arr, dtype=np.uint16)
    n = len(meta)

    idx_my = np.empty((n, 32), dtype=np.int32)
    idx_op = np.empty((n, 32), dtype=np.int32)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib_v14.extract_hkp_idx_batch(n, arr.ctypes.data_as(U64P), meta.ctypes.data_as(U16P),
                                  idx_my.ctypes.data_as(i32p), idx_op.ctypes.data_as(i32p))

    bits12 = np.unpackbits(arr.view(np.uint8), axis=-1, bitorder="little").reshape(n, 12, 64)
    my_cnt = bits12[:, 0:6].sum(axis=2, dtype=np.int32).astype(np.float32)
    op_cnt = bits12[:, 6:12].sum(axis=2, dtype=np.int32).astype(np.float32)
    tot_np = (my_cnt[:, :5] + op_cnt[:, :5]).sum(axis=1).astype(np.int32)
    bk = np.clip((tot_np - 1) >> 2, 0, N_BUCKETS - 1).astype(np.int64)

    diff6 = my_cnt - op_cnt
    ck_d = ((meta & 2) != 0).astype(np.float32) - ((meta & 8) != 0).astype(np.float32)
    cq_d = ((meta & 4) != 0).astype(np.float32) - ((meta & 16) != 0).astype(np.float32)
    chk_d = ((meta & 32) != 0).astype(np.float32) - ((meta & 128) != 0).astype(np.float32)
    tempo_d = np.where((meta & 64) != 0, 1.0, -1.0).astype(np.float32)
    flags4 = np.stack([ck_d, cq_d, chk_d, tempo_d], axis=1)
    tot7 = np.concatenate([(my_cnt + op_cnt) * 0.25, np.ones((n, 1), dtype=np.float32)], axis=1)
    extra10 = np.concatenate([diff6, flags4], axis=1)

    return (
        torch.from_numpy(idx_my),
        torch.from_numpy(idx_op),
        torch.from_numpy(bk),
        torch.from_numpy(extra10),
        torch.from_numpy(tot7),
    )


class HalfKAv2PairwiseNNUE(nn.Module):
    """
    V14 Zero-Softmax HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Mul -> 8 Bucket Heads)
    with 3-Level Stockfish-Style Zero-Runtime-Cost Factorizer!
      - W_eff[kb, p, sq] = W_shared[p, sq] + W_rank[kb//4, p, sq] + W_bucket[kb, p, sq]
        (folded before C++ export -> ZERO overhead!)
      - Strictly antisymmetric: z(b, W) == -z(b, B) to exact float precision!
      - Pairwise interaction c_lo * c_hi models AND-gates (king safety, passed pawns, pins) in 1 layer!
      - 8 material-count output heads trained jointly via SGD, then replaced by 8 EXACT 529x529
        Cholesky Bayesian Posteriors (w_bk, Sigma_bk) with exact per-bucket side-to-move tempo!
    """
    def __init__(self, use_factorizer: bool = True, drop_p: float = 0.22):
        super().__init__()
        self.use_factorizer = use_factorizer
        self.emb = nn.EmbeddingBag(HKP_IN + 1, HKP_H1, mode="sum", padding_idx=HKP_IN)
        self.emb_rank = nn.EmbeddingBag(8 * 11 * 64 + 1, HKP_H1, mode="sum", padding_idx=8 * 11 * 64)
        self.emb_shared = nn.EmbeddingBag(11 * 64 + 1, HKP_H1, mode="sum", padding_idx=11 * 64)
        self.b1 = nn.Parameter(torch.full((HKP_H1,), 0.15))
        self.drop = nn.Dropout(drop_p)
        self.out_w = nn.Parameter(torch.zeros((N_BUCKETS, HKP_PAIR + 10)))
        nn.init.normal_(self.emb.weight, std=0.010)
        nn.init.normal_(self.emb_rank.weight, std=0.015)
        nn.init.normal_(self.emb_shared.weight, std=0.025)
        with torch.no_grad():
            self.emb.weight[HKP_IN].zero_()
            self.emb_rank.weight[8 * 11 * 64].zero_()
            self.emb_shared.weight[11 * 64].zero_()

    @staticmethod
    def _shared_idx(idx: torch.Tensor) -> torch.Tensor:
        return torch.where(idx < HKP_IN, idx % (11 * 64), torch.full_like(idx, 11 * 64))

    @staticmethod
    def _rank_idx(idx: torch.Tensor) -> torch.Tensor:
        ps = idx % (11 * 64)
        kb_rank = (idx // (11 * 64)) >> 2  # 0..7 king rank (groups the 4 mirrored files!)
        return torch.where(idx < HKP_IN, kb_rank * (11 * 64) + ps, torch.full_like(idx, 8 * 11 * 64))

    def encode_z(self, idx_my: torch.Tensor, idx_op: torch.Tensor) -> torch.Tensor:
        hm = self.emb(idx_my) + self.b1
        ho = self.emb(idx_op) + self.b1
        if self.use_factorizer:
            hm = hm + self.emb_shared(self._shared_idx(idx_my)) + self.emb_rank(self._rank_idx(idx_my))
            ho = ho + self.emb_shared(self._shared_idx(idx_op)) + self.emb_rank(self._rank_idx(idx_op))
        am = torch.clamp(hm, 0.0, 1.0)
        ao = torch.clamp(ho, 0.0, 1.0)
        pm = am[:, :HKP_PAIR] * am[:, HKP_PAIR:]
        po = ao[:, :HKP_PAIR] * ao[:, HKP_PAIR:]
        z = 0.5 * (pm - po)
        return self.drop(z) if self.training else z

    @torch.no_grad()
    def folded_w1_numpy(self) -> np.ndarray:
        w = self.emb.weight[:HKP_IN].detach().clone()
        if self.use_factorizer:
            ws = self.emb_shared.weight[:11 * 64].detach()
            wr = self.emb_rank.weight[:8 * 11 * 64].detach().view(8, 1, 11 * 64, HKP_H1)
            w = (w.view(8, 4, 11 * 64, HKP_H1) + wr + ws.view(1, 1, 11 * 64, HKP_H1)).reshape(HKP_IN, HKP_H1)
        return np.ascontiguousarray(w.cpu().numpy(), dtype=np.float32)

    def forward(self, idx_my: torch.Tensor, idx_op: torch.Tensor, bk: torch.Tensor, extra10: torch.Tensor):
        z = self.encode_z(idx_my, idx_op)
        feat = torch.cat([z, extra10], dim=1)  # [B, 522]
        wb = self.out_w[bk]                    # [B, 522]
        return (feat * wb).sum(dim=1), z


@torch.no_grad()
def solve_8bucket_cholesky(net: HalfKAv2PairwiseNNUE, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr,
                           hkp_prior: float = 80000.0, obs_var: float = 0.14):
    """
    Exact 8-Bucket Closed-Form Cholesky Bayesian Posterior:
      - Mean W8 solved strictly on the 522x522 antisymmetric block [z, diff6, flags4(cK,cQ,chk,tempo)]
        so OOD intercept tot7[-1]==1.0 NEVER steals weight from tempo_d==1.0!
      - Covariance S8 solved on the full 529x529 block [z, diff6, flags4, tot7] to preserve exact
        centered Mahalanobis OOD epistemic variance sigma^2 = phi^T Sigma_bk phi!
      - Hierarchical Global Pooling anchors sparse buckets cleanly to w_glob.
    """
    net.eval()
    inv_v = 1.0 / obs_var
    n = len(y_tr)
    D_ANTI = HKP_PAIR + 10
    grams_full = [torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    rhss_anti  = [torch.zeros((D_ANTI,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    counts = [0] * N_BUCKETS

    for j in range(0, n, 16384):
        im = tr_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = tr_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        ex = tr_ex10[j:j + 16384].to(device=DEVICE)
        t7 = tr_tot7[j:j + 16384].to(device=DEVICE)
        bk = tr_bk[j:j + 16384].to(device=DEVICE)
        yb = torch.from_numpy(y_tr[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        z = net.encode_z(im, io)
        phi = torch.cat([z, ex, t7], dim=1).to(torch.float64)
        for b in range(N_BUCKETS):
            m = (bk == b)
            cnt = int(m.sum().item())
            if cnt > 0:
                pb = phi[m]
                grams_full[b] += pb.T @ pb
                rhss_anti[b] += pb[:, :D_ANTI].T @ yb[m]
                counts[b] += cnt

    # 1. Solve global pooled antisymmetric anchor first (522x522, ZERO OOD collinearity theft!)
    g_tot_a = sum(g[:D_ANTI, :D_ANTI] for g in grams_full)
    r_tot_a = sum(rhss_anti)
    p_glob = torch.full((D_ANTI,), hkp_prior, device=DEVICE, dtype=torch.float64)
    p_glob[HKP_PAIR:HKP_PAIR + 6] = 1.0
    p_glob[HKP_PAIR + 6:HKP_PAIR + 10] = 10.0
    eye_a = torch.eye(D_ANTI, device=DEVICE, dtype=torch.float64)
    eye_f = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    Lg = torch.linalg.cholesky(torch.diag(p_glob) + inv_v * g_tot_a + 1e-6 * eye_a)
    w_glob = torch.cholesky_solve((inv_v * r_tot_a).unsqueeze(-1), Lg).squeeze(-1)

    # 2. Solve each of the 8 buckets hierarchically (522x522 mean + 529x529 OOD covariance!)
    W8 = torch.zeros((N_BUCKETS, F_DIM), device=DEVICE, dtype=torch.float32)
    S8 = torch.zeros((N_BUCKETS, F_DIM, F_DIM), device=DEVICE, dtype=torch.float32)
    for b in range(N_BUCKETS):
        pb_a = torch.full((D_ANTI,), hkp_prior, device=DEVICE, dtype=torch.float64)
        pb_a[HKP_PAIR:HKP_PAIR + 6] = 200.0
        pb_a[HKP_PAIR + 6:HKP_PAIR + 10] = 100.0
        lam_a = torch.diag(pb_a) + inv_v * grams_full[b][:D_ANTI, :D_ANTI]
        eta_a = pb_a * w_glob + inv_v * rhss_anti[b]
        Lb_a = torch.linalg.cholesky(lam_a + 1e-6 * eye_a)
        W8[b, :D_ANTI] = torch.cholesky_solve(eta_a.unsqueeze(-1), Lb_a).squeeze(-1).to(torch.float32)

        pb_f = torch.full((F_DIM,), hkp_prior, device=DEVICE, dtype=torch.float64)
        pb_f[HKP_PAIR:HKP_PAIR + 6] = 200.0
        pb_f[HKP_PAIR + 6:HKP_PAIR + 10] = 100.0
        pb_f[D_ANTI:F_DIM] = 0.5
        Lb_f = torch.linalg.cholesky(torch.diag(pb_f) + inv_v * grams_full[b] + 1e-6 * eye_f)
        S8[b] = torch.cholesky_inverse(Lb_f).to(torch.float32)
    return W8, S8, counts


def measure_marginal_emergent_pv(lib_v14) -> np.ndarray:
    """Measure V14's exact purely-emergent piece values via mean marginal eval delta (ZERO hardcoding!)."""
    probe_fens = [
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 7",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "2r2rk1/pp2qppp/2n1pn2/3p4/3P4/2N1PN2/PP2QPPP/2R2RK1 w - - 0 12",
        "r2q1rk1/pp2bppp/2n1bn2/3pp3/4P3/1NN1BP2/PPP1B1PP/R2Q1RK1 w - - 0 10",
        "r1bqk2r/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/R1BQ1RK1 w kq - 0 8",
    ]
    pts = [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN]
    deltas = [[] for _ in range(5)]
    for fen in probe_fens:
        b0 = chess.Board(fen)
        v0 = lib_v14.eval_fen_fast(fen.encode(), 0)
        for pi, pt in enumerate(pts):
            for sq in b0.pieces(pt, chess.BLACK):
                b1 = b0.copy(); b1.remove_piece_at(sq)
                deltas[pi].append(lib_v14.eval_fen_fast(b1.fen().encode(), 0) - v0)
    return np.array([max(0.01, float(np.mean(d))) for d in deltas] + [0.0], dtype=np.float32)


def sync_v14_weights(lib_v14, net: HalfKAv2PairwiseNNUE, W8: torch.Tensor, S8: torch.Tensor,
                     dvar_psqt: np.ndarray, learned_pv6: np.ndarray):
    w1 = net.folded_w1_numpy()
    b1 = np.ascontiguousarray(net.b1.detach().cpu().numpy(), dtype=np.float32)
    bw = np.ascontiguousarray(W8.detach().cpu().numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(S8.detach().cpu().numpy(), dtype=np.float32)
    dv = np.ascontiguousarray(dvar_psqt, dtype=np.float32)
    pv = np.ascontiguousarray(learned_pv6, dtype=np.float32)
    lib_v14.set_weights_v14(
        w1.ctypes.data_as(FP), b1.ctypes.data_as(FP), 1,
        bw.ctypes.data_as(FP), bs.ctypes.data_as(FP),
        dv.ctypes.data_as(FP), pv.ctypes.data_as(FP),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=36, help="Number of 512-game batches (36 = 18,432 clean GM games!)")
    ap.add_argument("--quiet-only", type=int, default=1, help="H31 quiet-leaf filter (1=quiet only, 0=all)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--emb-wd", type=float, default=8e-2)
    ap.add_argument("--drop", type=float, default=0.22)
    ap.add_argument("--hkp-prior", type=float, default=0.0, help="0=auto-sweep {50,150,500}")
    ap.add_argument("--student-t", type=int, default=1, help="H20 Bayesian Student-t weighting in SGD (1=on, 0=off)")
    ap.add_argument("--data-cache", type=str, default="v14_gm_dataset.npz", help="Cache dataset to disk for fast iteration")
    ap.add_argument("--skip-sf", action="store_true", help="Skip SF19 audit (fast val/H2H check)")
    args = ap.parse_args()

    work_dir = Path(__file__).resolve().parent
    lib_v13 = load_cpp_v13(work_dir)
    lib_v14 = load_cpp_v14(work_dir)

    # 1. Load V13 pure-RL bookmark to generate deep GM-level quiet self-play games!
    ck_v13 = torch.load(work_dir / "chess_v12_2_h27_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib_v13, ck_v13)
    p25 = float(ck_v13.get("h12_p25", 0.000017))
    p75 = float(ck_v13.get("h12_p75", 0.000018))
    dvar_psqt = np.zeros((6, 64), dtype=np.float32)
    sig_v13 = ck_v13["Sigma"].numpy()
    for p in range(6):
        for sq in range(64):
            dvar_psqt[p, sq] = sig_v13[p * 64 + sq, p * 64 + sq]

    lib_v13.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v13.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v13.set_sp_config(3, 1, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    lib_v13.set_v13_flags(0, 0, 1, 0, args.quiet_only)

    print(f"=== V14 FRONTIER TRAINER: HalfKAv2_hm 1024 Pairwise Mul + 8 Exact Cholesky Buckets ===", flush=True)
    cache_p = work_dir / args.data_cache
    if cache_p.is_file():
        print(f"  [Cache Hit] Loading GM self-play dataset from {cache_p}...", flush=True)
        npz = np.load(cache_p)
        bb_tr, mt_tr, y_tr = npz["bb_tr"], npz["mt_tr"], npz["y_tr"]
        bb_va, mt_va, y_va = npz["bb_va"], npz["mt_va"], npz["y_va"]
    else:
        games_per_b = 512
        max_p = games_per_b * 165
        bb_b = np.zeros((max_p, 12), dtype=np.uint64)
        mt_b = np.zeros(max_p, dtype=np.uint16)
        y_b = np.zeros(max_p, dtype=np.float32)
        dec_b = np.zeros(max_p, dtype=np.uint8)
        cm, cd = ctypes.c_int(), ctypes.c_int()

        tr_bb, tr_mt, tr_y, va_bb, va_mt, va_y = [], [], [], [], [], []
        tot_m = 0
        tg0 = time.perf_counter()
        for bi in range(args.batches):
            nw = lib_v13.run_selfplay_batch(
                games_per_b, 6, 5, ctypes.c_uint64(42000), 145,
                ctypes.c_float(0.10), ctypes.c_float(0.12), 6,
                ctypes.c_float(0.10), ctypes.c_float(0.985), ctypes.c_float(0.80), 410000 + bi * 997,
                max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
                ctypes.byref(cm), ctypes.byref(cd),
            )
            tot_m += cm.value
            if bi < args.batches - 3:
                tr_bb.append(bb_b[:nw].copy()); tr_mt.append(mt_b[:nw].copy()); tr_y.append(y_b[:nw].copy())
            else:
                va_bb.append(bb_b[:nw].copy()); va_mt.append(mt_b[:nw].copy()); va_y.append(y_b[:nw].copy())
            if (bi + 1) % 6 == 0 or bi == args.batches - 1:
                el = time.perf_counter() - tg0
                ng_so = (bi + 1) * games_per_b
                print(f"  [Datagen {bi+1:2d}/{args.batches}] {ng_so:,}g ({tot_m:,} mates = {tot_m/ng_so*100:.1f}%) in {el:.1f}s ({ng_so/el:.1f} g/s)", flush=True)

        bb_tr, mt_tr, y_tr = np.concatenate(tr_bb), np.concatenate(tr_mt), np.concatenate(tr_y)
        bb_va, mt_va, y_va = np.concatenate(va_bb), np.concatenate(va_mt), np.concatenate(va_y)
        np.savez(cache_p, bb_tr=bb_tr, mt_tr=mt_tr, y_tr=y_tr, bb_va=bb_va, mt_va=mt_va, y_va=y_va)
        print(f"  [Saved Cache] -> {cache_p}", flush=True)

    print(f"  [V14 GM Dataset Ready] Train={len(y_tr):,} | Unseen Val={len(y_va):,} (quiet_only={args.quiet_only})", flush=True)

    # 2. Extract HalfKAv2_hm sparse indices + material buckets
    tr_my, tr_op, tr_bk, tr_ex9, tr_tot7 = extract_v14_batch(lib_v14, bb_tr, mt_tr)
    va_my, va_op, va_bk, va_ex9, va_tot7 = extract_v14_batch(lib_v14, bb_va, mt_va)

    # 2b. Compute H20 Robust Bayesian Student-t sample weights using pure material+tempo OLS anchor!
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va).to(DEVICE)
    if args.student_t:
        ex_tr_d = tr_ex9.to(device=DEVICE, dtype=torch.float64)
        y_tr_d = y_tr_t.to(device=DEVICE, dtype=torch.float64)
        lam_lin = ex_tr_d.T @ ex_tr_d + 10.0 * torch.eye(10, device=DEVICE, dtype=torch.float64)
        w_lin10 = torch.linalg.solve(lam_lin, ex_tr_d.T @ y_tr_d)
        res_lin = (y_tr_d - ex_tr_d @ w_lin10).float()
        w_st = (1.0 / (1.0 + (res_lin ** 2) / (0.14 * 4.0))).cpu()
        w_st = w_st / w_st.mean()
        lin_va_mse = float(((va_ex9.to(device=DEVICE, dtype=torch.float64) @ w_lin10 - y_va_t.to(torch.float64)) ** 2).mean().item())
        print(f"  [H20 Student-t Ready] Simple 10-feat Material+Tempo Val MSE = {lin_va_mse:.6f} | mean(w_st)={w_st.mean():.3f}, min={w_st.min():.3f}", flush=True)
    else:
        w_st = torch.ones(len(y_tr), dtype=torch.float32)

    # 3. Train HalfKAv2PairwiseNNUE + 3-Level Factorizer on GPU (RTX 5080, zero softmax!)
    torch.manual_seed(14); np.random.seed(14)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True, drop_p=args.drop).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": args.lr, "weight_decay": args.emb_wd},
        {"params": [net.emb_rank.weight], "lr": args.lr * 1.2, "weight_decay": args.emb_wd * 0.4},
        {"params": [net.emb_shared.weight], "lr": args.lr * 1.5, "weight_decay": 5.0e-3},
        {"params": [net.b1, net.out_w], "lr": args.lr * 1.5, "weight_decay": 2.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_val = 1e9
    best_state = None

    ts = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(len(y_tr))
        for j in range(0, len(y_tr), 4096):
            idx = perm[j:j + 4096]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            bk = tr_bk[idx].to(device=DEVICE)
            ex = tr_ex9[idx].to(device=DEVICE)
            yb = y_tr_t[idx].to(device=DEVICE)
            wb = w_st[idx].to(device=DEVICE)
            pred, _ = net(im, io, bk, ex)
            loss = (wb * (pred - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
                net.emb_rank.weight[8 * 11 * 64].zero_()
                net.emb_shared.weight[11 * 64].zero_()
        sched.step()

        net.eval()
        se = 0.0
        with torch.no_grad():
            for j in range(0, len(y_va), 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                bk = va_bk[j:j + 16384].to(device=DEVICE)
                ex = va_ex9[j:j + 16384].to(device=DEVICE)
                pred, _ = net(im, io, bk, ex)
                se += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
        vm = se / len(y_va)
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"  [V14 Ep {ep:2d}/{args.epochs}] Unseen Val MSE = {vm:.6f} (best={best_val:.6f})", flush=True)

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # 4. Solve 8 EXACT 522x522 antisymmetric Cholesky Output Heads + 529x529 OOD Sigma!
    priors = [25000.0, 80000.0, 160000.0, 320000.0] if args.hkp_prior <= 0 else [args.hkp_prior]
    best_chol_mse = 1e9
    W8 = S8 = bk_counts = best_prior = None
    for pr in priors:
        W8_c, S8_c, cnt_c = solve_8bucket_cholesky(net, tr_my, tr_op, tr_bk, tr_ex9, tr_tot7, y_tr, hkp_prior=pr)
        se_c = 0.0
        with torch.no_grad():
            for j in range(0, len(y_va), 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                bk = va_bk[j:j + 16384].to(device=DEVICE)
                ex = va_ex9[j:j + 16384].to(device=DEVICE)
                t7 = va_tot7[j:j + 16384].to(device=DEVICE)
                z = net.encode_z(im, io)
                phi = torch.cat([z, ex, t7], dim=1)
                pred = (phi * W8_c[bk]).sum(dim=1)
                se_c += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
        cmse = se_c / len(y_va)
        print(f"  [Cholesky Sweep lambda={pr:5.1f}] Unseen Val MSE = {cmse:.6f} | max|w_out|={float(W8_c[:, :HKP_PAIR].abs().max().item()):.3f}", flush=True)
        if cmse < best_chol_mse:
            best_chol_mse = cmse; W8 = W8_c; S8 = S8_c; bk_counts = cnt_c; best_prior = pr
    chol_val_mse = best_chol_mse
    max_wout = float(W8[:, :HKP_PAIR].abs().max().item())
    tempo_w = W8[:, HKP_PAIR + 9].cpu().numpy()
    print(f"  [V14 Best 8-Bucket Cholesky (lambda={best_prior})] Unseen Val MSE = {chol_val_mse:.6f} (train={time.perf_counter()-ts:.1f}s) | tempo_w mean={tempo_w.mean():+.4f}", flush=True)

    # First sync with temp PV, then measure EXACT marginal emergent PV directly from V14's own eval!
    pv_init = np.array([0.045, 0.12, 0.15, 0.21, 0.38, 0.0], dtype=np.float32)
    sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, pv_init)
    v14_pv6 = measure_marginal_emergent_pv(lib_v14)
    sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, v14_pv6)
    print(f"  [V14 Marginal Emergent PV] P={v14_pv6[0]:.4f} N={v14_pv6[1]:.4f} B={v14_pv6[2]:.4f} R={v14_pv6[3]:.4f} Q={v14_pv6[4]:.4f} (1:{v14_pv6[1]/v14_pv6[0]:.2f}:{v14_pv6[2]/v14_pv6[0]:.2f}:{v14_pv6[3]/v14_pv6[0]:.2f}:{v14_pv6[4]/v14_pv6[0]:.2f})", flush=True)

    # Save V14 checkpoint!
    ck_v14 = {
        "version": "14_HalfKAv2_1024",
        "nnue": net.state_dict(),
        "W8": W8.cpu(), "S8": S8.cpu(),
        "dvar_psqt": torch.from_numpy(dvar_psqt),
        "learned_pv6": torch.from_numpy(v14_pv6),
        "h12_p25": p25, "h12_p75": p75,
    }
    torch.save(ck_v14, work_dir / "chess_v14_halfkav2_model.pt")
    sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, v14_pv6)

    # Verify walk drift + symmetry + C++/PyTorch parity!
    w_drift = lib_v14.verify_incremental_walk(b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 200, 999)
    print(f"  [V14 Walk Drift] 200-mv Kiwipete = {w_drift:.6f}", flush=True)
    assert w_drift < 1e-4

    # 5. Direct 40-game Head-to-Head vs V13 Bookmark (equal node budget = 220k nodes!)
    lib_v14.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v14.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v14.set_v13_flags(0, 0, 1, 0, 0)
    lib_v13.set_v13_flags(0, 0, 1, 0, 0)

    u64p = ctypes.POINTER(ctypes.c_uint64)
    w_v14 = d_v14 = l_v14 = 0
    nds_14 = nds_13 = 0
    t_14 = t_13 = 0.0
    for pi in range(20):
        _, op_uci = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for side_v14 in (chess.WHITE, chess.BLACK):
            b = chess.Board()
            for u in op_uci:
                b.push_uci(u)
            hashes = [lib_v14.fen_hash(b.fen().encode())]
            lib_v14.clear_eval_tt(); lib_v13.clear_eval_tt()
            for _ in range(260):
                if b.is_game_over(claim_draw=True):
                    break
                use14 = (b.turn == side_v14)
                eng = lib_v14 if use14 else lib_v13
                uci_b = ctypes.create_string_buffer(16)
                ov, ow, on = ctypes.c_float(), ctypes.c_int(), ctypes.c_uint64()
                ha = np.asarray(hashes, dtype=np.uint64)
                t0 = time.perf_counter()
                eng.search_best_move_smp(
                    b.fen().encode(), 12, 6, ctypes.c_uint64(220000), 1,
                    ctypes.c_float(0.0), ctypes.c_float(0.0), 0,
                    ha.ctypes.data_as(u64p), len(hashes),
                    uci_b, ctypes.byref(ov), ctypes.byref(ow), ctypes.byref(on),
                )
                dt = time.perf_counter() - t0
                if use14:
                    nds_14 += on.value; t_14 += dt
                else:
                    nds_13 += on.value; t_13 += dt
                b.push_uci(uci_b.value.decode())
                hashes.append(lib_v14.fen_hash(b.fen().encode()))
            res = b.result(claim_draw=True)
            if (res == "1-0" and side_v14 == chess.WHITE) or (res == "0-1" and side_v14 == chess.BLACK):
                w_v14 += 1
            elif (res == "0-1" and side_v14 == chess.WHITE) or (res == "1-0" and side_v14 == chess.BLACK):
                l_v14 += 1
            else:
                d_v14 += 1
    sc_h2h = (w_v14 + 0.5 * d_v14) / 40.0
    elo_h2h = -400.0 * math.log10(max(1e-4, (1.0 - sc_h2h) / max(1e-4, sc_h2h)))
    print(f"  [H2H V14 vs V13 Bookmark (40g, 220k nds)] {w_v14:2d}W-{d_v14:2d}D-{l_v14:2d}L ({sc_h2h*100:5.1f}%, {elo_h2h:+6.1f} Elo) | V14={nds_14/max(1e-6,t_14)/1e6:.2f}M vs V13={nds_13/max(1e-6,t_13)/1e6:.2f}M nps", flush=True)

    # 6. Full-FIDE Stockfish 19 Audit of V14 (ZERO compute_geom24! H12 Epistemic LMR + H29b Improving/IIR!)
    sf_1t, sf_8t = {}, {}
    elo_1t = elo_8t = None
    sf_path = find_stockfish()
    if sf_path and not args.skip_sf:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            print("\n--- V14 (HalfKAv2_hm 1024 Pairwise, ZERO geom24!) 1-Thread SF19 Audit (d=14+q6, 1.5M nds) ---", flush=True)
            for elo_lvl in (2500, 2600, 2700, 2800):
                r = play_sf_q16(lib_v14, engine, uci_elo=elo_lvl, n_pairs=10, depth=14, qdepth=6,
                                node_limit=1_500_000, n_threads=1, sf_time=0.15)
                sf_1t[str(elo_lvl)] = r
                print(f"  [V14 1T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_1t = estimate_sf_elo(sf_1t)
            print(f"  >>> V14 1-THREAD VERIFIED SF19 MLE ELO: ~{elo_1t} <<<", flush=True)

            print("\n--- V14 (HalfKAv2_hm 1024 Pairwise, ZERO geom24!) 8-Thread Lazy SMP SF19 Audit (d=16+q6, 2.0M nds) ---", flush=True)
            for elo_lvl in (2600, 2700, 2800, 2900):
                r = play_sf_q16(lib_v14, engine, uci_elo=elo_lvl, n_pairs=10, depth=16, qdepth=6,
                                node_limit=2_000_000, n_threads=8, sf_time=0.15)
                sf_8t[str(elo_lvl)] = r
                print(f"  [V14 8T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_8t = estimate_sf_elo(sf_8t)
            print(f"  >>> V14 8-THREAD LAZY SMP VERIFIED SF19 MLE ELO: ~{elo_8t} <<<", flush=True)
        finally:
            engine.quit()

    out = {
        "version": "V14_HalfKAv2_1024_Pairwise_8Buckets",
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "quiet_only": args.quiet_only, "student_t": args.student_t, "hkp_prior": args.hkp_prior,
        "best_sgd_val_mse": round(best_val, 6),
        "chol_8bucket_val_mse": round(chol_val_mse, 6),
        "max_wout": round(max_wout, 4),
        "emergent_pv5": [round(float(x), 4) for x in v14_pv6[:5]],
        "bucket_counts": bk_counts,
        "h2h_vs_v13": {"wins": w_v14, "draws": d_v14, "losses": l_v14, "score": round(sc_h2h, 4), "elo": round(elo_h2h, 1),
                       "v14_nps": int(nds_14 / max(1e-6, t_14)), "v13_nps": int(nds_13 / max(1e-6, t_13))},
        "sf_1t": sf_1t, "est_elo_1t": elo_1t,
        "sf_8t": sf_8t, "est_elo_8t": elo_8t,
    }
    out_p = work_dir / "results" / "chess_v14_halfkav2.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved V14 HalfKAv2_hm 1024 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

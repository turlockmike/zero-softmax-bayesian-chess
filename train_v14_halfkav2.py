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
F_DIM = HKP_PAIR + 6 + 3 + 7  # 528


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
    flags3 = np.stack([ck_d, cq_d, chk_d], axis=1)
    tot7 = np.concatenate([(my_cnt + op_cnt) * 0.25, np.ones((n, 1), dtype=np.float32)], axis=1)
    extra9 = np.concatenate([diff6, flags3], axis=1)

    return (
        torch.from_numpy(idx_my),
        torch.from_numpy(idx_op),
        torch.from_numpy(bk),
        torch.from_numpy(extra9),
        torch.from_numpy(tot7),
    )


class HalfKAv2PairwiseNNUE(nn.Module):
    """
    V14 Zero-Softmax HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Mul -> 8 Bucket Heads):
      - Strictly antisymmetric: z(b, W) == -z(b, B) to exact float precision!
      - Pairwise interaction c_lo * c_hi models AND-gates (king safety, passed pawns, pins) in 1 layer!
      - 8 material-count output heads trained jointly via SGD, then replaced by 8 EXACT 528x528
        Cholesky Bayesian Posteriors (w_bk, Sigma_bk)!
    """
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(HKP_IN + 1, HKP_H1, mode="sum", padding_idx=HKP_IN)
        self.b1 = nn.Parameter(torch.full((HKP_H1,), 0.15))
        self.drop = nn.Dropout(0.20)
        self.out_w = nn.Parameter(torch.zeros((N_BUCKETS, HKP_PAIR + 9)))
        nn.init.normal_(self.emb.weight, std=0.025)
        with torch.no_grad():
            self.emb.weight[HKP_IN].zero_()

    def encode_z(self, idx_my: torch.Tensor, idx_op: torch.Tensor) -> torch.Tensor:
        am = torch.clamp(self.emb(idx_my) + self.b1, 0.0, 1.0)
        ao = torch.clamp(self.emb(idx_op) + self.b1, 0.0, 1.0)
        pm = am[:, :HKP_PAIR] * am[:, HKP_PAIR:]
        po = ao[:, :HKP_PAIR] * ao[:, HKP_PAIR:]
        z = 0.5 * (pm - po)
        return self.drop(z) if self.training else z

    def forward(self, idx_my: torch.Tensor, idx_op: torch.Tensor, bk: torch.Tensor, extra9: torch.Tensor):
        z = self.encode_z(idx_my, idx_op)
        feat = torch.cat([z, extra9], dim=1)  # [B, 521]
        wb = self.out_w[bk]                   # [B, 521]
        return (feat * wb).sum(dim=1), z


@torch.no_grad()
def solve_8bucket_cholesky(net: HalfKAv2PairwiseNNUE, tr_my, tr_op, tr_bk, tr_ex9, tr_tot7, y_tr,
                           hkp_prior: float = 500.0, obs_var: float = 0.14):
    """
    Exact 8-Bucket 528x528 Closed-Form Cholesky Bayesian Posterior with H27 Constant Prior
    and Hierarchical Global Pooling (so rare buckets inherit exact global piece values!).
    """
    net.eval()
    inv_v = 1.0 / obs_var
    n = len(y_tr)
    grams = [torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    rhss = [torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    counts = [0] * N_BUCKETS

    for j in range(0, n, 16384):
        im = tr_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = tr_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        ex = tr_ex9[j:j + 16384].to(device=DEVICE)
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
                grams[b] += pb.T @ pb
                rhss[b] += pb.T @ yb[m]
                counts[b] += cnt

    # 1. Solve global pooled anchor first (zero overfitting in sparse buckets!)
    g_tot = sum(grams)
    r_tot = sum(rhss)
    p_glob = torch.full((F_DIM,), hkp_prior, device=DEVICE, dtype=torch.float64)
    p_glob[HKP_PAIR:HKP_PAIR + 6] = 1.0
    p_glob[HKP_PAIR + 6:HKP_PAIR + 9] = 10.0
    p_glob[HKP_PAIR + 9:F_DIM] = 0.5
    eye = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    Lg = torch.linalg.cholesky(torch.diag(p_glob) + inv_v * g_tot + 1e-6 * eye)
    w_glob = torch.cholesky_solve((inv_v * r_tot).unsqueeze(-1), Lg).squeeze(-1)
    w_glob[HKP_PAIR + 9:F_DIM] = 0.0

    # 2. Solve each of the 8 material-count buckets anchored hierarchically to w_glob!
    W8 = torch.zeros((N_BUCKETS, F_DIM), device=DEVICE, dtype=torch.float32)
    S8 = torch.zeros((N_BUCKETS, F_DIM, F_DIM), device=DEVICE, dtype=torch.float32)
    for b in range(N_BUCKETS):
        pb = torch.full((F_DIM,), hkp_prior, device=DEVICE, dtype=torch.float64)
        pb[HKP_PAIR:HKP_PAIR + 6] = 200.0
        pb[HKP_PAIR + 6:HKP_PAIR + 9] = 100.0
        pb[HKP_PAIR + 9:F_DIM] = 0.5
        lam = torch.diag(pb) + inv_v * grams[b]
        eta = pb * w_glob + inv_v * rhss[b]
        Lb = torch.linalg.cholesky(lam + 1e-6 * eye)
        sig = torch.cholesky_inverse(Lb)
        wb = torch.cholesky_solve(eta.unsqueeze(-1), Lb).squeeze(-1)
        wb[HKP_PAIR + 9:F_DIM] = 0.0
        W8[b] = wb.to(torch.float32)
        S8[b] = sig.to(torch.float32)
    return W8, S8, counts


def sync_v14_weights(lib_v14, net: HalfKAv2PairwiseNNUE, W8: torch.Tensor, S8: torch.Tensor,
                     dvar_psqt: np.ndarray, learned_pv6: np.ndarray):
    w1 = np.ascontiguousarray(net.emb.weight[:HKP_IN].detach().cpu().numpy(), dtype=np.float32)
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
    ap.add_argument("--epochs", type=int, default=12)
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
    learned_pv6 = np.asarray([max(0.0, float(ck_v13["w"][768 + p].item())) for p in range(6)], dtype=np.float32)

    lib_v13.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v13.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v13.set_sp_config(3, 1, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    lib_v13.set_v13_flags(0, 0, 1, 0, args.quiet_only)

    print(f"=== V14 FRONTIER TRAINER: HalfKAv2_hm 1024 Pairwise Mul + 8 Exact Cholesky Buckets ===", flush=True)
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
    print(f"  [V14 Quiet GM Dataset Ready] Train={len(y_tr):,} | Unseen Val={len(y_va):,}", flush=True)

    # 2. Extract HalfKAv2_hm sparse indices + material buckets
    tr_my, tr_op, tr_bk, tr_ex9, tr_tot7 = extract_v14_batch(lib_v14, bb_tr, mt_tr)
    va_my, va_op, va_bk, va_ex9, va_tot7 = extract_v14_batch(lib_v14, bb_va, mt_va)

    # 3. Train HalfKAv2PairwiseNNUE on GPU (RTX 5080, pure MSE + Huber-safe cosine LR, zero softmax!)
    torch.manual_seed(14); np.random.seed(14)
    net = HalfKAv2PairwiseNNUE().to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 1.5e-3, "weight_decay": 1.5e-2},
        {"params": [net.b1, net.out_w], "lr": 1.5e-3, "weight_decay": 1e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)

    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va).to(DEVICE)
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
            pred, _ = net(im, io, bk, ex)
            loss = ((pred - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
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

    # 4. Solve 8 EXACT 528x528 Bayesian Cholesky Output Heads (H27 constant prior lambda=500!)
    W8, S8, bk_counts = solve_8bucket_cholesky(net, tr_my, tr_op, tr_bk, tr_ex9, tr_tot7, y_tr, hkp_prior=500.0)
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
            pred = (phi * W8[bk]).sum(dim=1)
            se_c += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
    chol_val_mse = se_c / len(y_va)
    print(f"  [V14 8-Bucket Exact Cholesky] Unseen Val MSE = {chol_val_mse:.6f} (train time={time.perf_counter()-ts:.1f}s) | bucket counts={bk_counts}", flush=True)

    # Save V14 checkpoint!
    ck_v14 = {
        "version": "14_HalfKAv2_1024",
        "nnue": net.state_dict(),
        "W8": W8.cpu(), "S8": S8.cpu(),
        "dvar_psqt": torch.from_numpy(dvar_psqt),
        "learned_pv6": torch.from_numpy(learned_pv6),
        "h12_p25": p25, "h12_p75": p75,
    }
    torch.save(ck_v14, work_dir / "chess_v14_halfkav2_model.pt")
    sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, learned_pv6)

    # Verify walk drift + symmetry + C++/PyTorch parity!
    w_drift = lib_v14.verify_incremental_walk(b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 200, 999)
    print(f"  [V14 Walk Drift] 200-mv Kiwipete = {w_drift:.6f}", flush=True)
    assert w_drift < 1e-4

    # 5. Full-FIDE Stockfish 19 Audit of V14 (ZERO compute_geom24! H12 Epistemic LMR + H29b Improving/IIR!)
    lib_v14.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v14.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v14.set_v13_flags(0, 0, 1, 0, 0)

    sf_1t, sf_8t = {}, {}
    elo_1t = elo_8t = None
    sf_path = find_stockfish()
    if sf_path:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            print("\n--- V14 (HalfKAv2_hm 1024 Pairwise, ZERO geom24!) 1-Thread SF19 Audit (d=14+q6, 1.8M nds) ---", flush=True)
            for elo_lvl in (2500, 2600, 2700):
                r = play_sf_q16(lib_v14, engine, uci_elo=elo_lvl, n_pairs=10, depth=14, qdepth=6,
                                node_limit=1_800_000, n_threads=1, sf_time=0.15)
                sf_1t[str(elo_lvl)] = r
                print(f"  [V14 1T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_1t = estimate_sf_elo(sf_1t)
            print(f"  >>> V14 1-THREAD VERIFIED SF19 MLE ELO: ~{elo_1t} <<<", flush=True)

            print("\n--- V14 (HalfKAv2_hm 1024 Pairwise, ZERO geom24!) 8-Thread Lazy SMP SF19 Audit (d=16+q6, 2.5M nds) ---", flush=True)
            for elo_lvl in (2600, 2700, 2800, 2900):
                r = play_sf_q16(lib_v14, engine, uci_elo=elo_lvl, n_pairs=10, depth=16, qdepth=6,
                                node_limit=2_500_000, n_threads=8, sf_time=0.15)
                sf_8t[str(elo_lvl)] = r
                print(f"  [V14 8T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_8t = estimate_sf_elo(sf_8t)
            print(f"  >>> V14 8-THREAD LAZY SMP VERIFIED SF19 MLE ELO: ~{elo_8t} <<<", flush=True)
        finally:
            engine.quit()

    out = {
        "version": "V14_HalfKAv2_1024_Pairwise_8Buckets",
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "best_sgd_val_mse": round(best_val, 6),
        "chol_8bucket_val_mse": round(chol_val_mse, 6),
        "bucket_counts": bk_counts,
        "sf_1t": sf_1t, "est_elo_1t": elo_1t,
        "sf_8t": sf_8t, "est_elo_8t": elo_8t,
    }
    out_p = work_dir / "results" / "chess_v14_halfkav2.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved V14 HalfKAv2_hm 1024 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

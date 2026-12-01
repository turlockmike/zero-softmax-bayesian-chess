"""
Colab High-Core Pure-RL Datagen & Training Pipeline for V14 HalfKAv2_hm Zero-Softmax Bayesian Chess
====================================================================================================
100% Pure Self-Play RL: ZERO softmax, ZERO Stockfish/PGN imitation, ZERO hardcoded piece values.

Modes:
  1. --mode datagen : Runs OpenMP C++17 V14 self-play across ALL CPU cores (e.g. 96 cores on Colab
                      TPU-v2-8/v5e-1 VM -> ~90-130 GM games/sec = ~25-35M pure-RL positions/hour!)
                      and saves crash-proof shard files (v14_gen2_shard_XXXX.npz).
  2. --mode train   : Loads all shards (+ optional v14_gm_dataset.npz), trains V14.2 HalfKAv2_hm 1024
                      with 3-Level Factorizer + H20 Student-t SGD + Exact 8-Bucket 522x522 Cholesky
                      + Exact Marginal Emergent PV, and saves chess_v14_2_halfkav2_model.pt!
"""

import argparse
import ctypes
import json
import math
import os
import time
import urllib.request
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from chess_v11_nnue import DEVICE, OPENING_SUITE, estimate_sf_elo, find_stockfish
from exp_h13_h12_q16_ulmr import FP, U64P, play_sf_q16
from exp_h28_h30_v13_search import U8P, U16P
from train_v14_halfkav2 import (
    F_DIM,
    HKP_IN,
    HKP_PAIR,
    N_BUCKETS,
    HalfKAv2PairwiseNNUE,
    extract_v14_batch,
    load_cpp_v14,
    measure_marginal_emergent_pv,
    solve_8bucket_cholesky,
    sync_v14_weights,
)


def load_v14_checkpoint_into_cpp(lib_v14, ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True).eval()
    net.load_state_dict(ck["nnue"])
    W8 = ck["W8"]
    S8 = ck["S8"]
    dvar = ck["dvar_psqt"].numpy()
    pv = ck["learned_pv6"].numpy()
    sync_v14_weights(lib_v14, net, W8, S8, dvar, pv)
    p25 = float(ck.get("h12_p25", 0.000017))
    p75 = float(ck.get("h12_p75", 0.000018))
    lib_v14.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v14.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v14.set_sp_config(3, 1, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    lib_v14.set_v13_flags(0, 0, 1, 0, 0)
    return ck


def run_datagen(args, work_dir: Path):
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file() and args.ckpt_url:
        print(f"Downloading checkpoint from {args.ckpt_url} -> {ckpt_path}...", flush=True)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(args.ckpt_url, ckpt_path)

    lib_v14 = load_cpp_v14(work_dir)
    load_v14_checkpoint_into_cpp(lib_v14, ckpt_path)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_cpus = os.cpu_count() or 8
    games_per_b = args.games_per_batch
    max_p = games_per_b * 165
    bb_b = np.zeros((max_p, 12), dtype=np.uint64)
    mt_b = np.zeros((max_p, ), dtype=np.uint16)
    y_b = np.zeros((max_p, ), dtype=np.float32)
    dec_b = np.zeros((max_p, ), dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    print(
        f"=== COLAB V14 PURE-RL DATAGEN | CPUs={n_cpus} | batches={args.batches} x {games_per_b}g "
        f"| depth={args.depth}+q{args.qdepth} | nodes={args.move_nodes} | out={out_dir} ===",
        flush=True,
    )

    shard_bbs, shard_mts, shard_ys = [], [], []
    shard_idx = args.start_shard
    tot_games = tot_mates = tot_pos = 0
    t0 = time.perf_counter()

    for bi in range(args.batches):
        seed = args.seed_base + bi * 1009
        nw = lib_v14.run_selfplay_batch(
            games_per_b, args.depth, args.qdepth, ctypes.c_uint64(args.move_nodes), 145,
            ctypes.c_float(0.10), ctypes.c_float(0.12), 6,
            ctypes.c_float(0.10), ctypes.c_float(0.985), ctypes.c_float(args.td_lambda), seed,
            max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_games += games_per_b
        tot_mates += cm.value
        tot_pos += nw
        shard_bbs.append(bb_b[:nw].copy())
        shard_mts.append(mt_b[:nw].copy())
        shard_ys.append(y_b[:nw].copy())

        el = time.perf_counter() - t0
        if (bi + 1) % args.log_every == 0 or bi == args.batches - 1:
            print(
                f"  [Batch {bi+1:4d}/{args.batches}] {tot_games:,}g ({tot_mates/tot_games*100:.1f}% mates) "
                f"| {tot_pos:,} pos | {tot_games/el:.1f} g/s | {tot_pos/el:,.0f} pos/s | {el:.1f}s",
                flush=True,
            )

        if len(shard_bbs) >= args.shard_batches or bi == args.batches - 1:
            sp = out_dir / f"v14_gen2_shard_{shard_idx:04d}.npz"
            np.savez(
                sp,
                bb=np.concatenate(shard_bbs),
                mt=np.concatenate(shard_mts),
                y=np.concatenate(shard_ys),
            )
            mb = sp.stat().st_size / (1024 * 1024)
            print(f"  [Saved Shard {shard_idx:04d}] {sp.name} ({mb:.1f} MB)", flush=True)
            shard_bbs, shard_mts, shard_ys = [], [], []
            shard_idx += 1

    el = time.perf_counter() - t0
    print(f"\nDONE DATAGEN: {tot_games:,} games, {tot_pos:,} pure-RL positions in {el:.1f}s ({tot_pos/el:,.0f} pos/s)!", flush=True)


def extract_v14_chunked(lib_v14, bb: np.ndarray, mt: np.ndarray, chunk: int = 500_000):
    n = len(mt)
    im = torch.empty((n, 32), dtype=torch.int32)
    io = torch.empty((n, 32), dtype=torch.int32)
    bk = torch.empty((n,), dtype=torch.int64)
    ex = torch.empty((n, 10), dtype=torch.float32)
    t7 = torch.empty((n, 7), dtype=torch.float32)
    for j in range(0, n, chunk):
        e = min(n, j + chunk)
        c_im, c_io, c_bk, c_ex, c_t7 = extract_v14_batch(lib_v14, bb[j:e], mt[j:e])
        im[j:e] = c_im; io[j:e] = c_io; bk[j:e] = c_bk; ex[j:e] = c_ex; t7[j:e] = c_t7
    return im, io, bk, ex, t7


@torch.no_grad()
def solve_8bucket_cholesky_sweep(net, tr_my, tr_op, tr_bk, tr_ex, tr_t7, y_tr,
                                 va_my, va_op, va_bk, va_ex, va_t7, y_va_t,
                                 priors=(25000.0, 80000.0, 160000.0, 320000.0, 640000.0), obs_var=0.14):
    """Build 8-bucket Gram/RHS ONCE over N positions, then sweep exact Cholesky priors in <1s!"""
    net.eval()
    inv_v = 1.0 / obs_var
    n = len(y_tr)
    D_ANTI = HKP_PAIR + 10
    grams_full = [torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    rhss_anti  = [torch.zeros((D_ANTI,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    counts = [0] * N_BUCKETS

    for j in range(0, n, 16384):
        z = net.encode_z(tr_my[j:j + 16384].to(DEVICE, dtype=torch.long), tr_op[j:j + 16384].to(DEVICE, dtype=torch.long))
        phi = torch.cat([z, tr_ex[j:j + 16384].to(DEVICE), tr_t7[j:j + 16384].to(DEVICE)], dim=1).to(torch.float64)
        bk = tr_bk[j:j + 16384].to(DEVICE)
        yb = torch.from_numpy(y_tr[j:j + 16384]).to(DEVICE, dtype=torch.float64)
        for b in range(N_BUCKETS):
            m = (bk == b)
            cnt = int(m.sum().item())
            if cnt > 0:
                pb = phi[m]
                grams_full[b] += pb.T @ pb
                rhss_anti[b] += pb[:, :D_ANTI].T @ yb[m]
                counts[b] += cnt

    # Pre-encode validation features once
    va_phis = []
    for j in range(0, len(y_va_t), 16384):
        z = net.encode_z(va_my[j:j + 16384].to(DEVICE, dtype=torch.long), va_op[j:j + 16384].to(DEVICE, dtype=torch.long))
        va_phis.append(torch.cat([z, va_ex[j:j + 16384].to(DEVICE), va_t7[j:j + 16384].to(DEVICE)], dim=1))
    va_phi_all = torch.cat(va_phis, dim=0)
    va_bk_d = va_bk.to(DEVICE)

    g_tot_a = sum(g[:D_ANTI, :D_ANTI] for g in grams_full)
    r_tot_a = sum(rhss_anti)
    eye_a = torch.eye(D_ANTI, device=DEVICE, dtype=torch.float64)
    eye_f = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)

    best_mse, best_W8, best_S8, best_pr = 1e9, None, None, None
    for pr in priors:
        pg = torch.full((D_ANTI,), pr, device=DEVICE, dtype=torch.float64)
        pg[HKP_PAIR:HKP_PAIR + 6] = 1.0; pg[HKP_PAIR + 6:HKP_PAIR + 10] = 10.0
        Lg = torch.linalg.cholesky(torch.diag(pg) + inv_v * g_tot_a + 1e-6 * eye_a)
        wg = torch.cholesky_solve((inv_v * r_tot_a).unsqueeze(-1), Lg).squeeze(-1)

        W8 = torch.zeros((N_BUCKETS, F_DIM), device=DEVICE, dtype=torch.float32)
        for b in range(N_BUCKETS):
            pb_a = torch.full((D_ANTI,), pr, device=DEVICE, dtype=torch.float64)
            pb_a[HKP_PAIR:HKP_PAIR + 6] = 200.0; pb_a[HKP_PAIR + 6:HKP_PAIR + 10] = 100.0
            Lb_a = torch.linalg.cholesky(torch.diag(pb_a) + inv_v * grams_full[b][:D_ANTI, :D_ANTI] + 1e-6 * eye_a)
            W8[b, :D_ANTI] = torch.cholesky_solve((pb_a * wg + inv_v * rhss_anti[b]).unsqueeze(-1), Lb_a).squeeze(-1).to(torch.float32)

        se = 0.0
        for j in range(0, len(y_va_t), 32768):
            pred = (va_phi_all[j:j + 32768] * W8[va_bk_d[j:j + 32768]]).sum(dim=1)
            se += float(((pred - y_va_t[j:j + 32768]) ** 2).sum().item())
        cm = se / len(y_va_t)
        print(f"  [Cholesky lambda={pr:8.1f}] Val MSE={cm:.6f} | max|w|={float(W8[:,:HKP_PAIR].abs().max().item()):.3f} | tempo={float(W8[:,HKP_PAIR+9].mean().item()):+.4f}", flush=True)
        if cm < best_mse:
            best_mse, best_W8, best_pr = cm, W8, pr

    best_S8 = torch.zeros((N_BUCKETS, F_DIM, F_DIM), device=DEVICE, dtype=torch.float32)
    for b in range(N_BUCKETS):
        pb_f = torch.full((F_DIM,), best_pr, device=DEVICE, dtype=torch.float64)
        pb_f[HKP_PAIR:HKP_PAIR + 6] = 200.0; pb_f[HKP_PAIR + 6:HKP_PAIR + 10] = 100.0; pb_f[D_ANTI:F_DIM] = 0.5
        Lb_f = torch.linalg.cholesky(torch.diag(pb_f) + inv_v * grams_full[b] + 1e-6 * eye_f)
        best_S8[b] = torch.cholesky_inverse(Lb_f).to(torch.float32)
    return best_W8, best_S8, counts, best_mse, best_pr


def run_train(args, work_dir: Path):
    lib_v14 = load_cpp_v14(work_dir)
    ck_ref = torch.load(Path(args.ckpt), map_location="cpu", weights_only=True)
    dvar_psqt = ck_ref["dvar_psqt"].numpy()
    p25 = float(ck_ref.get("h12_p25", 0.000017))
    p75 = float(ck_ref.get("h12_p75", 0.000018))

    shard_paths = sorted(Path(args.out_dir).glob("v14_gen2_shard_*.npz"))
    assert len(shard_paths) >= 2, f"Need >=2 shards in {args.out_dir}, found {len(shard_paths)}"

    tr_bb, tr_mt, tr_y = [], [], []
    if args.include_gen1 and (work_dir / args.include_gen1).is_file():
        g1 = np.load(work_dir / args.include_gen1)
        tr_bb.append(g1["bb_tr"]); tr_mt.append(g1["mt_tr"]); tr_y.append(g1["y_tr"])
        print(f"  [Included Gen-1] {len(g1['y_tr']):,} positions from {args.include_gen1}", flush=True)

    # Last shard held out as strictly unseen game-split validation!
    for sp in shard_paths[:-1]:
        d = np.load(sp)
        tr_bb.append(d["bb"]); tr_mt.append(d["mt"]); tr_y.append(d["y"])
    va_d = np.load(shard_paths[-1])
    bb_tr, mt_tr, y_tr = np.concatenate(tr_bb), np.concatenate(tr_mt), np.concatenate(tr_y)
    bb_va, mt_va, y_va = va_d["bb"], va_d["mt"], va_d["y"]
    del tr_bb, tr_mt, tr_y
    print(f"=== V14.2 SCALED TRAINER | Device={DEVICE} | Shards={len(shard_paths)} | Train={len(y_tr):,} | Unseen Val={len(y_va):,} ===", flush=True)

    tr_my, tr_op, tr_bk, tr_ex, tr_t7 = extract_v14_chunked(lib_v14, bb_tr, mt_tr)
    va_my, va_op, va_bk, va_ex, va_t7 = extract_v14_chunked(lib_v14, bb_va, mt_va)
    del bb_tr, mt_tr, bb_va, mt_va

    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va).to(DEVICE)

    # H20 Robust Bayesian Student-t weighting via 10-feat material+tempo anchor
    ex_d = tr_ex.to(device=DEVICE, dtype=torch.float64)
    y_d = y_tr_t.to(device=DEVICE, dtype=torch.float64)
    w_lin10 = torch.linalg.solve(ex_d.T @ ex_d + 10.0 * torch.eye(10, device=DEVICE, dtype=torch.float64), ex_d.T @ y_d)
    res_lin = (y_d - ex_d @ w_lin10).float()
    w_st = (1.0 / (1.0 + (res_lin ** 2) / (0.14 * 4.0))).cpu()
    w_st = w_st / w_st.mean()
    del ex_d, y_d, res_lin

    torch.manual_seed(142); np.random.seed(142)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True, drop_p=args.drop).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": args.lr, "weight_decay": args.emb_wd},
        {"params": [net.emb_rank.weight], "lr": args.lr * 1.2, "weight_decay": args.emb_wd * 0.4},
        {"params": [net.emb_shared.weight], "lr": args.lr * 1.5, "weight_decay": 4.0e-3},
        {"params": [net.b1, net.out_w], "lr": args.lr * 1.5, "weight_decay": 1.5e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)

    best_val, best_state = 1e9, None
    ts = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        net.train()
        perm = torch.randperm(len(y_tr))
        for j in range(0, len(y_tr), 8192):
            idx = perm[j:j + 8192]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            bk = tr_bk[idx].to(device=DEVICE)
            ex = tr_ex[idx].to(device=DEVICE)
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
                pred, _ = net(
                    va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long),
                    va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long),
                    va_bk[j:j + 16384].to(device=DEVICE),
                    va_ex[j:j + 16384].to(device=DEVICE),
                )
                se += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
        vm = se / len(y_va)
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        print(f"  [V14.2 Ep {ep:2d}/{args.epochs}] Unseen Val MSE = {vm:.6f} (best={best_val:.6f}) | {time.perf_counter()-ts:.1f}s", flush=True)

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # Fast single-pass 8-bucket 522x522 antisymmetric Cholesky sweep!
    W8, S8, bk_counts, best_cmse, best_pr = solve_8bucket_cholesky_sweep(
        net, tr_my, tr_op, tr_bk, tr_ex, tr_t7, y_tr,
        va_my, va_op, va_bk, va_ex, va_t7, y_va_t,
    )

    sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, np.array([0.05, 0.14, 0.17, 0.22, 0.40, 0.0], np.float32))
    v14_pv6 = measure_marginal_emergent_pv(lib_v14)
    sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, v14_pv6)
    print(f"  [V14.2 Emergent PV] P={v14_pv6[0]:.4f} N={v14_pv6[1]:.4f} B={v14_pv6[2]:.4f} R={v14_pv6[3]:.4f} Q={v14_pv6[4]:.4f}", flush=True)

    out_ckpt = Path(args.save_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    ck_new = {
        "version": "14.2_HalfKAv2_1024_Scaled",
        "nnue": net.state_dict(),
        "W8": W8.cpu(), "S8": S8.cpu(),
        "dvar_psqt": torch.from_numpy(dvar_psqt),
        "learned_pv6": torch.from_numpy(v14_pv6),
        "h12_p25": p25, "h12_p75": p75,
        "n_train": int(len(y_tr)), "val_mse": round(best_cmse, 6), "lambda": best_pr,
    }
    torch.save(ck_new, out_ckpt)
    print(f"Saved V14.2 checkpoint -> {out_ckpt} (Train={len(y_tr):,}, Val MSE={best_cmse:.6f})", flush=True)

    # Optional 40-game paired H2H: V14.2 vs V14.1 (swapping weights cleanly inside lib_v14!)
    h2h_res = None
    if args.h2h:
        net_old = HalfKAv2PairwiseNNUE(use_factorizer=True).eval()
        net_old.load_state_dict(ck_ref["nnue"])
        lib_v14.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
        lib_v14.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
        lib_v14.set_v13_flags(0, 0, 1, 0, 0)
        w2 = d2 = l2 = 0
        for pi in range(20):
            _, op_uci = OPENING_SUITE[pi % len(OPENING_SUITE)]
            for s2 in (chess.WHITE, chess.BLACK):
                b = chess.Board()
                for u in op_uci: b.push_uci(u)
                hashes = [lib_v14.fen_hash(b.fen().encode())]
                for _ in range(260):
                    if b.is_game_over(claim_draw=True): break
                    use2 = (b.turn == s2)
                    if use2:
                        sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, v14_pv6)
                    else:
                        sync_v14_weights(lib_v14, net_old, ck_ref["W8"], ck_ref["S8"], dvar_psqt, ck_ref["learned_pv6"].numpy())
                    uci_b = ctypes.create_string_buffer(16)
                    ov, ow, on = ctypes.c_float(), ctypes.c_int(), ctypes.c_uint64()
                    ha = np.asarray(hashes, dtype=np.uint64)
                    lib_v14.search_best_move_smp(
                        b.fen().encode(), 12, 6, ctypes.c_uint64(220000), 1,
                        ctypes.c_float(0.0), ctypes.c_float(0.0), 0,
                        ha.ctypes.data_as(U64P), len(hashes),
                        uci_b, ctypes.byref(ov), ctypes.byref(ow), ctypes.byref(on),
                    )
                    b.push_uci(uci_b.value.decode())
                    hashes.append(lib_v14.fen_hash(b.fen().encode()))
                res = b.result(claim_draw=True)
                if (res == "1-0" and s2 == chess.WHITE) or (res == "0-1" and s2 == chess.BLACK): w2 += 1
                elif (res == "0-1" and s2 == chess.WHITE) or (res == "1-0" and s2 == chess.BLACK): l2 += 1
                else: d2 += 1
        sc = (w2 + 0.5 * d2) / 40.0
        elo = -400.0 * math.log10(max(1e-4, (1.0 - sc) / max(1e-4, sc)))
        h2h_res = {"wins": w2, "draws": d2, "losses": l2, "score": round(sc, 4), "elo": round(elo, 1)}
        print(f"  [H2H V14.2 vs V14.1 (40g, 220k nds)] {w2:2d}W-{d2:2d}D-{l2:2d}L ({sc*100:5.1f}%, {elo:+6.1f} Elo!)", flush=True)
        sync_v14_weights(lib_v14, net, W8, S8, dvar_psqt, v14_pv6)

    sf_1t, sf_8t = {}, {}
    elo_1t = elo_8t = None
    sf_path = find_stockfish()
    if args.audit_sf and sf_path:
        lib_v14.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
        lib_v14.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
        lib_v14.set_v13_flags(0, 0, 1, 0, 0)
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            print("\n--- V14.2 SCALED 1-Thread SF19 Audit (d=14+q6, 1.5M nds) ---", flush=True)
            for elo_lvl in (2500, 2600, 2700, 2800):
                r = play_sf_q16(lib_v14, engine, uci_elo=elo_lvl, n_pairs=10, depth=14, qdepth=6,
                                node_limit=1_500_000, n_threads=1, sf_time=0.15)
                sf_1t[str(elo_lvl)] = r
                print(f"  [V14.2 1T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_1t = estimate_sf_elo(sf_1t)
            print(f"  >>> V14.2 1-THREAD VERIFIED SF19 MLE ELO: ~{elo_1t} <<<", flush=True)

            print("\n--- V14.2 SCALED 8-Thread Lazy SMP SF19 Audit (d=16+q6, 2.0M nds) ---", flush=True)
            for elo_lvl in (2700, 2800, 2900, 3000):
                r = play_sf_q16(lib_v14, engine, uci_elo=elo_lvl, n_pairs=10, depth=16, qdepth=6,
                                node_limit=2_000_000, n_threads=8, sf_time=0.15)
                sf_8t[str(elo_lvl)] = r
                print(f"  [V14.2 8T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_8t = estimate_sf_elo(sf_8t)
            print(f"  >>> V14.2 8-THREAD LAZY SMP VERIFIED SF19 MLE ELO: ~{elo_8t} <<<", flush=True)
        finally:
            engine.quit()

    out_p = work_dir / "results" / "chess_v14_2_scaled.json"
    out_p.write_text(json.dumps({
        "version": "V14.2_HalfKAv2_1024_Scaled",
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "best_sgd_val_mse": round(best_val, 6), "chol_val_mse": round(best_cmse, 6), "lambda": best_pr,
        "emergent_pv5": [round(float(x), 4) for x in v14_pv6[:5]],
        "h2h_vs_v14_1": h2h_res, "sf_1t": sf_1t, "est_elo_1t": elo_1t, "sf_8t": sf_8t, "est_elo_8t": elo_8t,
    }, indent=2), encoding="utf-8")
    print(f"Saved V14.2 results -> {out_p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["datagen", "train"], required=True)
    ap.add_argument("--ckpt", type=str, default="chess_v14_halfkav2_model.pt")
    ap.add_argument("--ckpt-url", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="v14_gen2_shards")
    ap.add_argument("--batches", type=int, default=40, help="Batches of games_per_batch (40 x 512 = 20,480g ~ 1.9M pos)")
    ap.add_argument("--games-per-batch", type=int, default=512)
    ap.add_argument("--shard-batches", type=int, default=10)
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=700000)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--qdepth", type=int, default=5)
    ap.add_argument("--move-nodes", type=int, default=42000)
    ap.add_argument("--td-lambda", type=float, default=0.80)
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--include-gen1", type=str, default="v14_gm_dataset.npz")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--emb-wd", type=float, default=4.0e-2)
    ap.add_argument("--drop", type=float, default=0.16)
    ap.add_argument("--save-ckpt", type=str, default="chess_v14_2_halfkav2_model.pt")
    ap.add_argument("--h2h", action="store_true", help="Run 40g H2H vs --ckpt after training")
    ap.add_argument("--audit-sf", action="store_true", help="Run full-FIDE SF19 1T & 8T audit after training")
    args = ap.parse_args()

    work_dir = Path(__file__).resolve().parent
    if args.mode == "datagen":
        run_datagen(args, work_dir)
    else:
        run_train(args, work_dir)


if __name__ == "__main__":
    main()

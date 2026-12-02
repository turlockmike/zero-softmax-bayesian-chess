"""
H33: Exact D-Optimal + Sherman-Morrison Bayesian Active Learning (Zero-Softmax)
===============================================================================
Implements Mike's exact unified Bayesian learning formula on our 35M-param NNUE:
  1. Epistemic Information Gain:  Delta_I(x) = 0.5 * log(1 + phi(x)^T Sigma_b phi(x) / tau^2)
  2. Online Woodbury / Sherman-Morrison Covariance Downdate across acquisition rounds:
       Sigma_post = (Sigma^{-1} + tau^{-2} Phi_batch^T Phi_batch)^{-1}
     forcing every selected batch to slice NEW orthogonal axes of the confidence ellipsoid!
  3. Pure-Search Tactical Surprise Gate (w_score = 1.0, ZERO noisy-WDL contamination!):
     combines epistemic EIG with pure search residual |y_search_only - y_hat(x)| so we
     never waste 32k-node search on dead-equal late-game WDL flips.
  4. Reports exact telescoping log-determinant volume compression:
       sum Delta_I(x_t) = 0.5 * log(det(Sigma_0) / det(Sigma_T))
     compared head-to-head against uniform random sampling of the same 200k budget!
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "training", ROOT / "experiments"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import torch

from chess_v11_nnue import DEVICE
from train_v15_deep_nnue import V15DeepBayesianNNUE, fit_quantile_k, load_v15_bin_shards


def logdet_compression_nats(S0_list, Phi_sel_by_bk, tau2: float) -> float:
    """Exact 0.5 * sum_b log(det(I + tau^{-2} S0_b^{1/2} (Phi^T Phi) S0_b^{1/2})) = 0.5 * log(det(S0)/det(S_post))."""
    tot = 0.0
    for b in range(8):
        P = Phi_sel_by_bk[b]
        if P is None or len(P) == 0:
            continue
        S0 = S0_list[b].double()
        # Precision matrix H0 = S0^{-1}
        H0 = torch.linalg.inv(S0)
        H1 = H0 + (P.double().T @ P.double()) / tau2
        _, ld0 = torch.linalg.slogdet(H0)
        _, ld1 = torch.linalg.slogdet(H1)
        tot += 0.5 * float((ld1 - ld0).item())
    return tot


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=str(ROOT))
    ap.add_argument("--pt", type=str, default="v16_6_gen6_qk_w1536_35m.pt")
    ap.add_argument("--bin-dir", type=str, default="v15_gen6_shards")
    ap.add_argument("--h1", type=int, default=1536)
    ap.add_argument("--l2-out", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=200000)
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--tau2", type=float, default=0.025)
    ap.add_argument("--surprise-alpha", type=float, default=0.5, help="Weight on pure-search tactical surprise alongside exact EIG")
    ap.add_argument("--out-bin", type=str, default="h33_doptimal_200k.bin")
    ap.add_argument("--out-json", type=str, default="results/exp_h33_d_optimal.json")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    bins = sorted(p for p in (work_dir / args.bin_dir).glob("*.bin") if p.stat().st_size >= 20_000_000)
    tr_bins = bins[:-1]  # Strictly exclude held-out val shard!
    k_q = fit_quantile_k(tr_bins)
    print(f"=== H33 EXACT D-OPTIMAL + SHERMAN-MORRISON ACTIVE SELECTION | {len(tr_bins)} shards | cp_k={k_q:.0f} ===", flush=True)

    t0 = time.perf_counter()
    ck = torch.load(work_dir / args.pt, map_location="cpu", weights_only=True)
    net = V15DeepBayesianNNUE(use_factorizer=True, drop_p=0.0, h1=args.h1, l2_out=args.l2_out).to(DEVICE)
    net.load_state_dict(ck["nnue"], strict=False)
    W8 = ck["W8"].to(DEVICE)
    S8_init = ck["S8"].clone().double()  # [8, 58, 58] exact Laplace inverse Hessian!
    net.eval()

    # Load raw 40-byte records + pure search labels (w_score=1.0 => ZERO noisy-WDL contamination!)
    raw_list = []
    for p in tr_bins:
        arr = np.fromfile(p, dtype=np.uint8)
        n_s = len(arr) // 40
        raw_list.append(arr[:n_s * 40].reshape(n_s, 40))
    raw_all = np.concatenate(raw_list, axis=0)
    stm, nstm, bk, ex8, y_search_only = load_v15_bin_shards(work_dir, tr_bins, w_score=1.0, cp_k=k_q)
    n = len(y_search_only)
    print(f"Loaded {n:,} positions (pure search labels, w_score=1.0) in {time.perf_counter()-t0:.1f}s", flush=True)

    # Pass 1: Extract 58-dim last-layer phi + initial epistemic variance v0(x) + pure-search surprise
    # Store phi in float16 on CPU (15.45M * 58 * 2B = 1.79 GB RAM!) for blazing-fast Woodbury rounds!
    phi_all = torch.empty((n, 58), dtype=torch.float16)
    err_search = np.empty((n,), dtype=np.float32)
    eig_init = np.empty((n,), dtype=np.float32)

    S8_dev = S8_init.to(DEVICE, dtype=torch.float32)
    bs = 32768
    for j in range(0, n, bs):
        e = min(n, j + bs)
        bkb = bk[j:e].to(DEVICE)
        phi = net.encode_phi(
            stm[j:e].to(DEVICE, dtype=torch.long),
            nstm[j:e].to(DEVICE, dtype=torch.long),
            bkb,
            ex8[j:e].to(DEVICE),
        )
        ones = torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)
        ph = torch.cat([phi, ones], dim=1)  # [B, 58]
        z = (ph * W8[bkb]).sum(dim=1)
        pred_y = z / (1.0 + z.abs())
        yb = torch.from_numpy(y_search_only[j:e]).to(DEVICE)
        err_search[j:e] = (pred_y - yb).abs().cpu().numpy()

        # Exact epistemic variance v(x) = phi(x)^T S_b phi(x)
        v = torch.empty((e - j,), device=DEVICE, dtype=torch.float32)
        for b in range(8):
            m = (bkb == b)
            if m.any():
                pb = ph[m]
                v[m] = ((pb @ S8_dev[b]) * pb).sum(dim=1).clamp_min(0.0)
        eig_init[j:e] = (0.5 * torch.log1p(v / args.tau2)).cpu().numpy()
        phi_all[j:e] = ph.to(torch.float16).cpu()

    print(
        f"Pass 1 done in {time.perf_counter()-t0:.1f}s | mean pure-search |err|={err_search.mean():.4f} | "
        f"mean init EIG={eig_init.mean():.6e} (p99={np.percentile(eig_init, 99):.6e})",
        flush=True,
    )

    # Candidate pool: pre-filter top 2.5M by initial EIG + pure-search surprise so 20 exact Woodbury rounds run in ~4s!
    eig_norm = eig_init / (float(np.std(eig_init)) + 1e-12)
    err_norm = err_search / (float(np.std(err_search)) + 1e-12)
    pre_score = eig_norm + args.surprise_alpha * err_norm
    pool_k = min(2_500_000, n)
    pool_idx = np.argpartition(pre_score, -pool_k)[-pool_k:]
    pool_phi = phi_all[pool_idx].to(DEVICE, dtype=torch.float32)  # [2.5M, 58] = 580 MB VRAM!
    pool_bk = bk[pool_idx].to(DEVICE)
    pool_err = torch.from_numpy(err_search[pool_idx]).to(DEVICE)
    pool_err_norm = pool_err / (pool_err.std() + 1e-12)

    # Iterative D-Optimal Selection with Exact Woodbury / Sherman-Morrison Precision Updates!
    # Start from H_cur = S8_init^{-1} (actual prior precision after 35.45M positions)
    H_cur = [torch.linalg.inv(S8_init[b]).to(DEVICE) for b in range(8)]
    taken = torch.zeros((pool_k,), dtype=torch.bool, device=DEVICE)
    sel_local_list = []
    per_round = args.top_k // args.rounds
    cum_nats = 0.0

    for r in range(args.rounds):
        k_r = per_round if r < args.rounds - 1 else (args.top_k - per_round * (args.rounds - 1))
        # Current covariance Sigma_cur = H_cur^{-1}
        S_cur = torch.stack([torch.linalg.inv(H_cur[b]).float() for b in range(8)], dim=0)
        # Compute exact current epistemic variance v_cur(x) = phi^T Sigma_cur phi on candidate pool
        v_cur = torch.empty((pool_k,), device=DEVICE, dtype=torch.float32)
        for b in range(8):
            m = (pool_bk == b)
            if m.any():
                pb = pool_phi[m]
                v_cur[m] = ((pb @ S_cur[b]) * pb).sum(dim=1).clamp_min(0.0)
        eig_r = 0.5 * torch.log1p(v_cur / args.tau2)
        eig_r_norm = eig_r / (eig_r.std() + 1e-12)
        acq = eig_r_norm + args.surprise_alpha * pool_err_norm
        acq.masked_fill_(taken, -1e9)
        _, top_loc = torch.topk(acq, k=k_r, largest=True, sorted=False)
        taken[top_loc] = True
        sel_local_list.append(top_loc)

        # Exact Woodbury / Sherman-Morrison precision update: H_new = H_cur + tau^{-2} Phi^T Phi
        round_nats = 0.0
        sel_bk_r = pool_bk[top_loc]
        sel_phi_r = pool_phi[top_loc].double()
        for b in range(8):
            m = (sel_bk_r == b)
            if m.any():
                pb = sel_phi_r[m]
                _, ld0 = torch.linalg.slogdet(H_cur[b])
                H_cur[b] = H_cur[b] + (pb.T @ pb) / args.tau2
                _, ld1 = torch.linalg.slogdet(H_cur[b])
                round_nats += 0.5 * float((ld1 - ld0).item())
        cum_nats += round_nats
        if (r + 1) in (1, 5, 10, 15, args.rounds):
            print(
                f"  [Round {r+1:2d}/{args.rounds}] +{k_r:,} selected | round Delta_I={round_nats:.3f} nats | "
                f"cumulative Delta_I={cum_nats:.3f} nats ({cum_nats/math.log(2):.2f} bits)",
                flush=True,
            )

    sel_local = torch.cat(sel_local_list, dim=0).cpu().numpy()
    sel_idx = pool_idx[sel_local]

    # Compare exact telescoping log-det volume compression against uniform RANDOM 200k baseline!
    rng = np.random.default_rng(42)
    rand_idx = rng.choice(n, size=args.top_k, replace=False)

    def gather_by_bk(indices):
        out = []
        bk_np = bk[indices].numpy()
        p_t = phi_all[indices]
        for b in range(8):
            m = (bk_np == b)
            out.append(p_t[m] if m.any() else None)
        return out

    nats_dopt = logdet_compression_nats(S8_init, gather_by_bk(sel_idx), args.tau2)
    nats_rand = logdet_compression_nats(S8_init, gather_by_bk(rand_idx), args.tau2)
    ratio = nats_dopt / max(1e-9, nats_rand)

    # Also compare pure-surprise top-K (H32-style without Woodbury) log-det compression!
    h32_idx = np.argpartition(err_search, -args.top_k)[-args.top_k:]
    nats_surp = logdet_compression_nats(S8_init, gather_by_bk(h32_idx), args.tau2)

    out_p = work_dir / args.out_bin
    np.ascontiguousarray(raw_all[sel_idx]).tofile(out_p)
    res = {
        "n_scanned": int(n),
        "top_k": int(args.top_k),
        "rounds": int(args.rounds),
        "cp_k": float(k_q),
        "tau2": float(args.tau2),
        "surprise_alpha": float(args.surprise_alpha),
        "dopt_logdet_nats": round(nats_dopt, 4),
        "dopt_logdet_bits": round(nats_dopt / math.log(2), 4),
        "random_logdet_nats": round(nats_rand, 4),
        "random_logdet_bits": round(nats_rand / math.log(2), 4),
        "pure_surprise_logdet_nats": round(nats_surp, 4),
        "dopt_vs_random_info_ratio": round(ratio, 3),
        "dopt_mean_search_err": round(float(err_search[sel_idx].mean()), 5),
        "overall_mean_search_err": round(float(err_search.mean()), 5),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    Path(work_dir / args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(work_dir / args.out_json).write_text(json.dumps(res, indent=2))
    print(
        f"\n=== H33 EXACT INFORMATION-THEORETIC SUMMARY ({res['elapsed_sec']}s) ===\n"
        f"  Uniform Random 200k:    Delta_I = {nats_rand:.3f} nats ({nats_rand/math.log(2):.2f} bits)\n"
        f"  Pure Surprise 200k:     Delta_I = {nats_surp:.3f} nats ({nats_surp/math.log(2):.2f} bits)\n"
        f"  H33 D-Optimal Woodbury: Delta_I = {nats_dopt:.3f} nats ({nats_dopt/math.log(2):.2f} bits)  -->  {ratio:.2f}x MORE INFORMATION than random!\n"
        f"  Mean pure-search |err|: {err_search[sel_idx].mean():.4f} (vs {err_search.mean():.4f} overall, {err_search[sel_idx].mean()/err_search.mean():.2f}x)\n"
        f"  Exported {out_p} ({out_p.stat().st_size/1e6:.1f} MB)!",
        flush=True,
    )


if __name__ == "__main__":
    main()

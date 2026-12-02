"""
H32: Michael Jordan Deliberate Practice — Fast RTX 5080 Blindspot Extractor
===========================================================================
Scans our 16.45M Gen-6 positions on RTX 5080 in ~10s, computes exact prediction surprise
|y_search - y_model| (using zero-softmax rational residual), and exports the top-K highest-surprise
tactical/positional blind-spot positions to a compact .bin shard for 32k-node deep re-search!
"""

import argparse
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


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=str(ROOT))
    ap.add_argument("--pt", type=str, required=True)
    ap.add_argument("--bin-dir", type=str, default="v15_gen6_shards")
    ap.add_argument("--h1", type=int, default=1536)
    ap.add_argument("--l2-out", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=400000)
    ap.add_argument("--out-bin", type=str, default="h32_blindspots_400k.bin")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    bins = sorted(p for p in (work_dir / args.bin_dir).glob("*.bin") if p.stat().st_size >= 20_000_000)
    # Exclude held-out val shard (last shard) so we NEVER peek at validation!
    tr_bins = bins[:-1]
    k_q = fit_quantile_k(tr_bins)
    print(f"=== H32 DELIBERATE-PRACTICE BLINDSPOT SCAN | {len(tr_bins)} shards | cp_k={k_q:.0f} ===", flush=True)

    t0 = time.perf_counter()
    ck = torch.load(work_dir / args.pt, map_location="cpu", weights_only=True)
    net = V15DeepBayesianNNUE(use_factorizer=True, drop_p=0.0, h1=args.h1, l2_out=args.l2_out).to(DEVICE)
    net.load_state_dict(ck["nnue"], strict=False)
    W8 = ck["W8"].to(DEVICE)
    net.eval()

    # Load raw 40-byte records + extracted features
    raw_list = []
    for p in tr_bins:
        arr = np.fromfile(p, dtype=np.uint8)
        n_s = len(arr) // 40
        raw_list.append(arr[:n_s * 40].reshape(n_s, 40))
    raw_all = np.concatenate(raw_list, axis=0)
    stm, nstm, bk, ex8, y_true = load_v15_bin_shards(work_dir, tr_bins, w_score=0.80, cp_k=k_q)
    n = len(y_true)
    print(f"Loaded {n:,} positions in {time.perf_counter()-t0:.1f}s; scoring surprise on RTX 5080...", flush=True)

    errs = np.empty((n,), dtype=np.float32)
    bs = 32768
    for j in range(0, n, bs):
        e = min(n, j + bs)
        phi = net.encode_phi(
            stm[j:e].to(DEVICE, dtype=torch.long),
            nstm[j:e].to(DEVICE, dtype=torch.long),
            bk[j:e].to(DEVICE),
            ex8[j:e].to(DEVICE),
        )
        ones = torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)
        ph = torch.cat([phi, ones], dim=1)
        z = (ph * W8[bk[j:e].to(DEVICE)]).sum(dim=1)
        pred_y = z / (1.0 + z.abs())
        yb = torch.from_numpy(y_true[j:e]).to(DEVICE)
        errs[j:e] = (pred_y - yb).abs().cpu().numpy()

    top_k = min(args.top_k, n)
    idx = np.argpartition(errs, -top_k)[-top_k:]
    idx = idx[np.argsort(-errs[idx])]
    out_raw = np.ascontiguousarray(raw_all[idx])
    out_p = work_dir / args.out_bin
    out_raw.tofile(out_p)
    print(
        f"Exported top {top_k:,} highest-surprise blindspots -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {time.perf_counter()-t0:.1f}s!\n"
        f"  Overall mean |err| = {errs.mean():.4f} | Top-{top_k//1000}k mean |err| = {errs[idx].mean():.4f} (min={errs[idx[-1]]:.4f}, p99={np.percentile(errs[idx], 99):.4f})",
        flush=True,
    )


if __name__ == "__main__":
    main()

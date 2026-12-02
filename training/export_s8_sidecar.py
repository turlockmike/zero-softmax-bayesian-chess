"""
Export exact 8 x 58 Bayesian Laplace diagonal variance sidecar (.s8) + P25/P75 percentiles
for H35 (O(1) Epistemic Variance LMR on V15/V16/V17) and H37 (Live Active-Depth Datagen).
Binary format (magic "BV15S8V1"):
  char magic[8]
  int32 n_buckets (8), int32 phi_dim (58)
  float p25, float p75, float p88 (for ~12% active-depth wake!)
  float s8_diag[8][58]
"""
import argparse
import struct
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for _d in (ROOT / "training", ROOT / "experiments"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from chess_v11_nnue import DEVICE
from train_v15_deep_nnue import V15DeepBayesianNNUE, load_v15_bin_shards


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default=str(ROOT))
    ap.add_argument("--pt", type=str, required=True)
    ap.add_argument("--out-s8", type=str, required=True)
    ap.add_argument("--h1", type=int, default=1536)
    ap.add_argument("--l2-out", type=int, default=16)
    ap.add_argument("--sample-bin", type=str, default="v15_gen6_shards/gen6_tower_s0010.bin")
    args = ap.parse_args()

    wd = Path(args.work_dir)
    ck = torch.load(wd / args.pt, map_location="cpu", weights_only=True)
    S8 = ck["S8"].float()  # [8, 58, 58]
    s8_diag = torch.diagonal(S8, dim1=1, dim2=2).clamp_min(0.0).contiguous()  # [8, 58]

    net = V15DeepBayesianNNUE(use_factorizer=True, drop_p=0.0, h1=args.h1, l2_out=args.l2_out).to(DEVICE).eval()
    net.load_state_dict(ck["nnue"], strict=False)
    stm, nstm, bk, ex8, _ = load_v15_bin_shards(wd, [wd / args.sample_bin], w_score=0.8, cp_k=355.0)
    n = min(200_000, len(bk))
    dvars = np.empty((n,), dtype=np.float32)
    s8_dev = s8_diag.to(DEVICE)
    bs = 16384
    for j in range(0, n, bs):
        e = min(n, j + bs)
        bkb = bk[j:e].to(DEVICE)
        phi = net.encode_phi(
            stm[j:e].to(DEVICE, dtype=torch.long),
            nstm[j:e].to(DEVICE, dtype=torch.long),
            bkb,
            ex8[j:e].to(DEVICE),
        )
        ph = torch.cat([phi, torch.ones((e - j, 1), device=DEVICE, dtype=phi.dtype)], dim=1)
        dvars[j:e] = ((ph * ph) * s8_dev[bkb]).sum(dim=1).cpu().numpy()

    p25 = float(np.percentile(dvars, 25))
    p75 = float(np.percentile(dvars, 75))
    p88 = float(np.percentile(dvars, 88))
    p99 = float(np.percentile(dvars, 99))

    out_p = wd / args.out_s8
    with open(out_p, "wb") as f:
        f.write(b"BV15S8V1")
        f.write(struct.pack("<ii3f", s8_diag.shape[0], s8_diag.shape[1], p25, p75, p88))
        f.write(s8_diag.numpy().astype(np.float32).tobytes())
    print(
        f"Exported {out_p} ({out_p.stat().st_size} B) | "
        f"dvar P25={p25:.6e} P75={p75:.6e} P88={p88:.6e} P99={p99:.6e} (P99/P25={p99/max(1e-12,p25):.2f}x)",
        flush=True,
    )


if __name__ == "__main__":
    main()

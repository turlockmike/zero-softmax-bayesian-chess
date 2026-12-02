"""
Export a Zero-Softmax Bayesian Chess V14 (.pt) checkpoint to compact binary (.bv14) format
for instant (<20ms) loading in the standalone C++17 UCI engine (bayes_chess_v15_uci.exe).

Binary layout (.bv14, little-endian):
  - magic[8]     : b"BV14NNUE"
  - header[4]    : uint32 (HKP_IN=22528, HKP_H1=1024, N_BUCKETS=8, F_DIM=529)
  - hkp_w1_q     : int16[22528 * 1024]  (folded 3-level Factorizer weights * QA=255)
  - hkp_b1_q     : int16[1024]          (b1 * QA=255)
  - hkp_wout_q   : int16[8 * 512]       (0.5 * W8[bk, :512] * QW=4096, clamped +-2048)
  - psqt_base    : float32[6 * 64 * 8]  (per-bucket residual piece values)
  - flag_w       : float32[8 * 4]       (cK, cQ, chk, tempo per bucket)
  - dvar_psqt    : float32[6 * 64]      (H12 O(1) incremental diagonal epistemic variance)
  - learned_pv   : float32[6]           (purely emergent marginal piece values)
  - h12_p25_p75  : float32[2]           (H12 epistemic LMR thresholds)
"""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from train_v14_halfkav2 import F_DIM, HKP_H1, HKP_IN, HKP_PAIR, N_BUCKETS, HalfKAv2PairwiseNNUE

QA = 255.0
QW = 4096.0


def clamp_i16(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(arr), -32768, 32767).astype(np.int16)


def export_v14_to_bin(pt_path: Path, out_path: Path):
    ck = torch.load(pt_path, map_location="cpu", weights_only=True)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True).eval()
    net.load_state_dict(ck["nnue"])

    w1_f = net.folded_w1_numpy()                                  # (22528, 1024) float32
    b1_f = net.b1.detach().cpu().numpy().astype(np.float32)       # (1024,)
    W8 = ck["W8"].detach().cpu().numpy().astype(np.float32)       # (8, 529)
    dvar = ck["dvar_psqt"].detach().cpu().numpy().astype(np.float32)   # (6, 64)
    pv = ck["learned_pv6"].detach().cpu().numpy().astype(np.float32)   # (6,)
    p25 = float(ck.get("h12_p25", 0.000017))
    p75 = float(ck.get("h12_p75", 0.000018))

    w1_q = clamp_i16(w1_f * QA)
    b1_q = clamp_i16(b1_f * QA)
    wout_q = clamp_i16(np.clip(0.5 * W8[:, :HKP_PAIR] * QW, -2048.0, 2048.0))

    psqt_base = np.zeros((6, 64, N_BUCKETS), dtype=np.float32)
    for bk in range(N_BUCKETS):
        for p in range(6):
            psqt_base[p, :, bk] = W8[bk, HKP_PAIR + p]
    flag_w = np.ascontiguousarray(W8[:, HKP_PAIR + 6:HKP_PAIR + 10], dtype=np.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"BV14NNUE")
        f.write(struct.pack("<4I", HKP_IN, HKP_H1, N_BUCKETS, F_DIM))
        f.write(np.ascontiguousarray(w1_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(b1_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(wout_q, dtype="<i2").tobytes())
        f.write(np.ascontiguousarray(psqt_base, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(flag_w, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(dvar, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(pv, dtype="<f4").tobytes())
        f.write(struct.pack("<2f", p25, p75))

    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Exported {pt_path.name} -> {out_path} ({mb:.2f} MB) | PV={pv[:5].round(4)} | tempo={flag_w[:,3].mean():+.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pt_path", type=str)
    ap.add_argument("out_path", type=str)
    args = ap.parse_args()
    export_v14_to_bin(Path(args.pt_path), Path(args.out_path))


if __name__ == "__main__":
    main()

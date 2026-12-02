"""
Pillar 3 Overnight Pipeline: H37 Live Bayesian Active-Depth Gen-7 Harvest + V17.1 Training & CCRL Gauntlet
============================================================================================================
100% Pure Self-Play RL, strictly sequential (zero parallel CPU/GPU load):
  Stage 1: Harvest 6 x 1M shards (6M positions, ~87k games) of H37 Active-Depth (5k guard -> 36k deep wake)
           into v17_gen7_active_shards/ using bayes_chess_v17_w1536.exe + v16_3 + .s8 covariance.
  Stage 2: Train V17.1-Gen7-Active-L16 (H1=1536, L2=16) on 40.45M (Gen-7 Active + Gen-6 + Gen-5)
           with --quantile-k + Exact Laplace Cholesky, then run 40g SF19 3190 + 20g Berserk 14.
  Stage 3: Train V17.1-Gen7-Active-L32 (H1=1536, L2=32) on the exact same 40.45M bank,
           then run 40g SF19 3190 + 20g Berserk 14.
"""
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parent.parent
PY = sys.executable
_EXT = ".exe" if sys.platform.startswith("win") else ""
V17_L16 = str(WORK / f"bayes_chess_v17_w1536{_EXT}")
V17_L32 = str(WORK / f"bayes_chess_v17_w1536_l32{_EXT}")
GEN7_DIR = WORK / "v17_gen7_active_shards"
LOG = WORK / "results/overnight_v17_campaign.json"


def append_log(entry: dict):
    d = json.loads(LOG.read_text()) if LOG.exists() else {"experiments": []}
    d["experiments"].append(entry)
    LOG.write_text(json.dumps(d, indent=2))


def run_cmd(cmd, desc: str):
    t0 = time.perf_counter()
    print(f"\n>>> [{desc}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=str(WORK))
    el = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"{desc} failed with exit code {p.returncode} after {el:.1f}s")
    print(f"<<< [{desc}] DONE in {el:.1f}s", flush=True)
    return el


def main():
    GEN7_DIR.mkdir(parents=True, exist_ok=True)
    smoke = WORK / "tmp_h37_smoke.bin"
    if smoke.exists():
        smoke.unlink()

    # Stage 1: Harvest 6 x 1M shards of H37 Live Bayesian Active-Depth (5k guard -> 36k deep wake)
    n_shards = 6
    t_dg0 = time.perf_counter()
    for s in range(n_shards):
        out_bin = GEN7_DIR / f"gen7_active_s{s:04d}.bin"
        if out_bin.exists() and out_bin.stat().st_size >= 39_900_000:
            print(f"Shard {out_bin.name} already complete ({out_bin.stat().st_size/1e6:.1f} MB), skipping.", flush=True)
            continue
        run_cmd([
            V17_L16, "--datagen",
            "--net", "v16_3_lin_wdl_w1536_39m.bv15",
            "--out", str(out_bin),
            "--threads", "16",
            "--positions", "1000000",
            "--nodes", "5000",
            "--active-nodes", "36000",
            "--surp-cp", "110",
            "--epd", "engine/openings.epd",
            "--seed", str(7100 + s * 101),
        ], f"H37 Gen-7 Active Shard {s+1}/{n_shards}")

    # Measure Gen-7 Active dataset quality stats
    dt = np.dtype([("pcs", "32u1"), ("stm", "u1"), ("castle", "u1"), ("sc", "<i2"), ("wdl", "i1"), ("ply", "u1"), ("flags", "<u2")])
    chunks = [np.fromfile(p, dtype=dt) for p in sorted(GEN7_DIR.glob("*.bin")) if p.stat().st_size >= 20_000_000]
    all_g7 = np.concatenate(chunks)
    sc = all_g7["sc"].astype(np.float64)
    w = all_g7["wdl"].astype(np.float64)
    p99 = float(np.percentile(np.abs(sc), 99))
    k_q = float(max(240.0, min(600.0, round(p99 / 2.68 / 5.0) * 5.0)))
    y = sc / (k_q + np.abs(sc))
    g7_stats = {
        "id": "H37_Gen7_Active_Datagen_6M",
        "positions": int(len(all_g7)),
        "guard_nodes": 5000,
        "active_wake_nodes": 36000,
        "surp_cp": 110,
        "p99_cp": round(p99, 1),
        "cp_k": k_q,
        "wdl_corr": round(float(np.corrcoef(y, w)[0, 1]), 4),
        "wdl_mse": round(float(np.mean((y - w) ** 2)), 4),
        "decisive_pct": round(float((w != 0).mean() * 100.0), 2),
        "elapsed_sec": round(time.perf_counter() - t_dg0, 1),
    }
    print(f"\n=== H37 GEN-7 ACTIVE DATASET SUMMARY: {json.dumps(g7_stats)} ===", flush=True)
    append_log(g7_stats)

    # Stage 2: Train V17.1-Gen7-Active-L16 (40.45M: Gen-7 Active 5M + Gen-6 16.45M + Gen-5 19M, unseen val = Gen-7 s0005)
    run_cmd([
        PY, "training/train_v15_deep_nnue.py",
        "--bin-dir", "v17_gen7_active_shards",
        "--extra-bin-dir", "v15_gen6_shards",
        "--extra-bin-dir-2", "v15_gen5_shards",
        "--relabel-bin", "h33_doptimal_200k_32k.bin",
        "--relabel-rep", "1",
        "--relabel-w-score", "0.90",
        "--h1", "1536", "--l2-out", "16",
        "--w-score", "0.80", "--quantile-k", "--linear-cp", "--pure-mse",
        "--epochs", "5", "--batch-size", "16384", "--lr", "1.0e-3",
        "--drop", "0.22", "--emb-wd", "0.04",
        "--out-pt", "v17_1_gen7_act_l16.pt",
        "--out-bv15", "v17_1_gen7_act_l16.bv15",
        "--out-json", "results/chess_v17_1_gen7_act_l16.json",
    ], "Train V17.1-Gen7-Active-L16")

    run_cmd([
        PY, "training/export_s8_sidecar.py",
        "--pt", "v17_1_gen7_act_l16.pt",
        "--out-s8", "v17_1_gen7_act_l16.bv15.s8",
        "--l2-out", "16",
    ], "Export V17.1-L16 S8 Sidecar")

    run_cmd([
        PY, "benchmarks/run_v17_bench.py",
        "--tag", "V17_1_Gen7_Act_L16",
        "--exe", "bayes_chess_v17_w1536.exe",
        "--net", "v17_1_gen7_act_l16.bv15",
        "--sf-rounds", "20",
        "--berserk-rounds", "10",
    ], "Benchmark V17.1-Gen7-Active-L16 (40g SF19 + 20g Berserk 14)")

    # Stage 3: Train V17.1-Gen7-Active-L32 (2x wider L2=32 on identical 40.45M Gen-7 Active bank)
    run_cmd([
        PY, "training/train_v15_deep_nnue.py",
        "--bin-dir", "v17_gen7_active_shards",
        "--extra-bin-dir", "v15_gen6_shards",
        "--extra-bin-dir-2", "v15_gen5_shards",
        "--relabel-bin", "h33_doptimal_200k_32k.bin",
        "--relabel-rep", "1",
        "--relabel-w-score", "0.90",
        "--h1", "1536", "--l2-out", "32",
        "--w-score", "0.80", "--quantile-k", "--linear-cp", "--pure-mse",
        "--epochs", "5", "--batch-size", "16384", "--lr", "1.0e-3",
        "--drop", "0.22", "--emb-wd", "0.04",
        "--out-pt", "v17_1_gen7_act_l32.pt",
        "--out-bv15", "v17_1_gen7_act_l32.bv15",
        "--out-json", "results/chess_v17_1_gen7_act_l32.json",
    ], "Train V17.1-Gen7-Active-L32")

    run_cmd([
        PY, "training/export_s8_sidecar.py",
        "--pt", "v17_1_gen7_act_l32.pt",
        "--out-s8", "v17_1_gen7_act_l32.bv15.s8",
        "--l2-out", "32",
    ], "Export V17.1-L32 S8 Sidecar")

    run_cmd([
        PY, "benchmarks/run_v17_bench.py",
        "--tag", "V17_1_Gen7_Act_L32",
        "--exe", "bayes_chess_v17_w1536_l32.exe",
        "--net", "v17_1_gen7_act_l32.bv15",
        "--sf-rounds", "20",
        "--berserk-rounds", "10",
    ], "Benchmark V17.1-Gen7-Active-L32 (40g SF19 + 20g Berserk 14)")

    print("\n=== ALL PILLAR 3 OVERNIGHT STAGES COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()

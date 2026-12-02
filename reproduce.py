"""
Zero-Softmax Bayesian Chess — One-Command Cross-Platform Reproducibility Runner
===============================================================================
Reproduce the core pure self-play RL bootstrapping speedups on any Windows/Linux/macOS
machine with g++ (C++17 + OpenMP) and Python 3.10+:

  1. Build & verify the flagship C++17 UCI engine (~5s, CPU only):
       python reproduce.py --stage engine

  2. Reproduce 0 -> ~2,205 Elo in ~95 seconds from scratch (CPU only, zero neural nets!):
       python reproduce.py --stage fast

  3. Run a self-contained multi-generation NNUE bootstrap (datagen + GPU training):
       python reproduce.py --stage bootstrap --net v16_3_lin_wdl_w1536_39m.bv15 --shards 2 --positions 250000

Optional external referee: set STOCKFISH_PATH=/path/to/stockfish (or install `stockfish` on PATH).
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
IS_WIN = platform.system() == "Windows"
EXE_EXT = ".exe" if IS_WIN else ""


def run(cmd, desc: str):
    print(f"\n>>> [{desc}] {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.perf_counter()
    p = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    el = time.perf_counter() - t0
    if p.returncode != 0:
        raise SystemExit(f"ERROR: {desc} failed (exit code {p.returncode}) after {el:.1f}s")
    print(f"<<< [{desc}] OK ({el:.1f}s)", flush=True)
    return el


def build_engine(h1: int = 1536, l2: int = 16, portable: bool = False) -> Path:
    gpp = shutil.which("g++")
    if not gpp:
        raise SystemExit("ERROR: g++ not found on PATH. Install GCC (MinGW-w64 on Windows or g++ on Linux).")
    suffix = f"_l{l2}" if l2 != 16 else ""
    out_exe = ROOT / f"bayes_chess_v17_w{h1}{suffix}{EXE_EXT}"
    cmd = [
        gpp, "-O3", "-ffast-math",
        "-std=c++17", "-pthread",
        f"-DHKP_H1_VAL={h1}",
        f"-DV15_L2_OUT_VAL={l2}",
    ]
    if not portable:
        cmd.append("-march=native")
    cmd += ["-Iengine", "engine/bayes_chess_v17_uci.cpp", "-o", str(out_exe)]
    run(cmd, f"Compile ZeroSoftmaxBayes V17 (H1={h1}, L2={l2})")
    return out_exe


def stage_engine(args):
    exe = build_engine(h1=args.h1, l2=args.l2, portable=args.portable)
    net_arg = args.net if (args.net and (ROOT / args.net).is_file()) else "-"
    if net_arg == "-":
        for cand in ("v16_3_lin_wdl_w1536_39m.bv15", "v16_6_gen6_qk_w1536_35m.bv15", "v15_3_w1536_gen3_25m.bv15"):
            if (ROOT / cand).is_file():
                net_arg = cand
                break
    run([exe, "bench", net_arg, "1"], f"Verify Perft d5 (4,865,609) & Bench d14 (net={net_arg})")
    if net_arg == "-":
        print(
            "\nTip: Download pre-trained pure-RL flagship weights (`v16_3_lin_wdl_w1536_39m.bv15`, ~3,243 CCRL)\n"
            "     from GitHub Releases (`v16.3-gen5-linwdl`) and load via UCI option `EvalFile`!",
            flush=True,
        )


def stage_fast(args):
    """0 -> ~2,205 1T Elo in ~95s from scratch (strictly linear 814x814 exact Cholesky, CPU only)."""
    run([sys.executable, "experiments/exp_h17_opening_thompson_active.py"], "H17 0 -> ~2,205 Elo Pure Self-Play Bootstrap (95s/arm)")


def stage_bootstrap(args):
    """
    Generate pure self-play forward-quiet (or live Bayesian active-depth) shards with V17 C++ engine,
    then train a Deep Zero-Softmax Bayesian NNUE with --quantile-k + Exact Laplace Cholesky.
    """
    exe = build_engine(h1=args.h1, l2=args.l2, portable=args.portable)
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    threads = args.threads if args.threads > 0 else max(1, os.cpu_count() or 4)

    for s in range(args.shards):
        shard_path = out_dir / f"selfplay_s{s:04d}.bin"
        if shard_path.exists() and shard_path.stat().st_size >= args.positions * 40 - 4096:
            print(f"Shard {shard_path.name} already complete, skipping.", flush=True)
            continue
        dg_cmd = [
            exe, "--datagen",
            "--out", str(shard_path),
            "--epd", str(ROOT / "engine" / "openings.epd"),
            "--threads", str(threads),
            "--positions", str(args.positions),
            "--nodes", str(args.nodes),
            "--seed", str(9000 + s * 101),
        ]
        if args.active_nodes > args.nodes:
            dg_cmd += ["--active-nodes", str(args.active_nodes), "--surp-cp", str(args.surp_cp)]
        if args.net and (ROOT / args.net).is_file():
            dg_cmd += ["--net", args.net]
        run(dg_cmd, f"Pure Self-Play Datagen Shard {s+1}/{args.shards} ({args.positions:,} pos)")

    tr_cmd = [
        sys.executable, "training/train_v15_deep_nnue.py",
        "--bin-dir", str(out_dir),
        "--h1", str(args.h1),
        "--l2-out", str(args.l2),
        "--w-score", "0.80",
        "--quantile-k", "--linear-cp", "--pure-mse",
        "--epochs", str(args.epochs),
        "--batch-size", "16384",
        "--lr", "1.0e-3",
        "--drop", "0.22",
        "--emb-wd", "0.04",
        "--out-pt", str(out_dir / "model.pt"),
        "--out-bv15", str(out_dir / "model.bv15"),
        "--out-json", str(out_dir / "model_metrics.json"),
    ]
    run(tr_cmd, "Train Zero-Softmax Bayesian NNUE + Exact Laplace Cholesky")
    run([exe, "bench", str(out_dir / "model.bv15"), "1"], "Verify Trained Model Perft & Bench d14")


def main():
    ap = argparse.ArgumentParser(description="Zero-Softmax Bayesian Chess — Reproducible Pure Self-Play Runner")
    ap.add_argument("--stage", choices=["engine", "fast", "bootstrap"], default="engine",
                    help="engine: compile & verify UCI engine (~5s) | fast: 0->2205 Elo in 95s (CPU) | bootstrap: datagen + NNUE train")
    ap.add_argument("--h1", type=int, default=1536)
    ap.add_argument("--l2", type=int, default=16)
    ap.add_argument("--portable", action="store_true", help="Compile without -march=native")
    ap.add_argument("--net", type=str, default="", help="Optional .bv15 weights file for bench or next-gen datagen")
    ap.add_argument("--out-dir", type=str, default="repro_bootstrap_out")
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--positions", type=int, default=250000)
    ap.add_argument("--nodes", type=int, default=5000)
    ap.add_argument("--active-nodes", type=int, default=0, help="If > --nodes, enables H37 Live Bayesian Active-Depth wake (e.g. 36000)")
    ap.add_argument("--surp-cp", type=int, default=110)
    ap.add_argument("--threads", type=int, default=0, help="0 = auto-detect all CPU threads")
    ap.add_argument("--epochs", type=int, default=4)
    args = ap.parse_args()

    if args.stage == "engine":
        stage_engine(args)
    elif args.stage == "fast":
        stage_fast(args)
    elif args.stage == "bootstrap":
        stage_bootstrap(args)


if __name__ == "__main__":
    main()

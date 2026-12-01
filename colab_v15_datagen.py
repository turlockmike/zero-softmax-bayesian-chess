"""
Colab Linux Native C++17 Gen-3/Gen-4 Forward-Quiet Datagen Runner
=================================================================
Compiles bayes_chess_v15_2_uci.cpp natively with -O3 -march=native on Colab (takes ~3s),
downloads the latest .bv15/.bv14 pure-RL weights from GitHub Releases, and generates
40-byte/pos forward-quiet self-play shards across ALL CPU cores!
"""
import argparse
import os
import subprocess
import time
import urllib.request
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=str, default="/content/v15_datagen")
    ap.add_argument("--net-url", type=str, required=True)
    ap.add_argument("--net-name", type=str, default="v15_1.bv15")
    ap.add_argument("--src", type=str, default="bayes_chess_v15_2_uci.cpp")
    ap.add_argument("--h1", type=int, default=1024)
    ap.add_argument("--prefix", type=str, default="v15_gen3_shard")
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--pos-per-shard", type=int, default=1000000)
    ap.add_argument("--nodes", type=int, default=6000)
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=100000)
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    wd = Path(args.work_dir)
    wd.mkdir(parents=True, exist_ok=True)
    out_dir = wd / "shards"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download weights if needed
    net_path = wd / args.net_name
    if not net_path.is_file():
        print(f"Downloading {args.net_url} -> {net_path}...", flush=True)
        urllib.request.urlretrieve(args.net_url, net_path)
        print(f"Downloaded {net_path.stat().st_size / 1e6:.2f} MB", flush=True)

    # Compile native C++17 engine
    exe = wd / f"bayes_chess_h{args.h1}"
    src = wd / args.src
    if not exe.is_file() or src.stat().st_mtime > exe.stat().st_mtime:
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", f"-DHKP_H1_VAL={args.h1}", "-pthread", str(src), "-o", str(exe)]
        print("Compiling:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)

    nth = args.threads if args.threads > 0 else (os.cpu_count() or 8)
    print(f"=== COLAB V15 NATIVE DATAGEN ({args.src}, H1={args.h1}) | CPUs={nth} | {args.shards} x {args.pos_per_shard:,} pos @ {args.nodes} nodes ===", flush=True)

    t0 = time.perf_counter()
    for i in range(args.shards):
        sid = args.start_shard + i
        out_bin = out_dir / f"{args.prefix}_{sid:04d}.bin"
        seed = args.seed_base + sid * 10007
        cmd = [
            str(exe), "--datagen",
            "--net", str(net_path),
            "--out", str(out_bin),
            "--threads", str(nth),
            "--positions", str(args.pos_per_shard),
            "--nodes", str(args.nodes),
            "--seed", str(seed),
            "--epd", str(wd / "openings.epd"),
        ]
        print(f"\n--- Shard {sid:04d} ({i+1}/{args.shards}) ---", flush=True)
        subprocess.check_call(cmd)
        mb = out_bin.stat().st_size / (1024 * 1024)
        print(f"Finished {out_bin.name} ({mb:.1f} MB) | elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Crash-proof local Tower Gen-3/Gen-4 multi-shard native C++ forward-quiet datagen runner."""
import argparse
import subprocess
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", type=str, default="bayes_chess_v15_2.exe")
    ap.add_argument("--net", type=str, default="v14_2.bv14")
    ap.add_argument("--out-dir", type=str, default="v15_gen3_shards")
    ap.add_argument("--prefix", type=str, default="tower")
    ap.add_argument("--threads", type=int, default=20)
    ap.add_argument("--shards", type=int, default=20)
    ap.add_argument("--pos-per-shard", type=int, default=1000000)
    ap.add_argument("--nodes", type=int, default=5000)
    ap.add_argument("--start-shard", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=500000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for i in range(args.shards):
        sid = args.start_shard + i
        out_p = out_dir / f"{args.prefix}_s{sid:04d}.bin"
        if out_p.is_file() and out_p.stat().st_size >= args.pos_per_shard * 40:
            print(f"Skipping completed shard {out_p.name}", flush=True)
            continue
        seed = args.seed_base + sid * 10007
        print(f"\n=== Tower Shard {sid:04d} ({i+1}/{args.shards}) -> {out_p.name} ===", flush=True)
        cmd = [
            str(Path(args.exe).resolve()), "--datagen",
            "--net", args.net,
            "--out", str(out_p),
            "--threads", str(args.threads),
            "--positions", str(args.pos_per_shard),
            "--nodes", str(args.nodes),
            "--seed", str(seed),
            "--epd", "openings.epd",
        ]
        subprocess.check_call(cmd)
        el = time.perf_counter() - t0
        tot = (i + 1) * args.pos_per_shard
        print(f"  [Cumulative] {tot:,} quiet pos in {el/60:.1f} min ({tot/el:,.0f} pos/s)", flush=True)


if __name__ == "__main__":
    main()

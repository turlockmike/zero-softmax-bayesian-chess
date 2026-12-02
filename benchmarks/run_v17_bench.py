import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
FC = os.environ.get("FASTCHESS_PATH") or shutil.which("fastchess") or "fastchess"
SF19 = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or "stockfish"
BERSERK = os.environ.get("BERSERK_PATH") or shutil.which("berserk") or ""
LOG = WORK / "results/overnight_v17_campaign.json"


def run_ext(tag: str, exe: str, net: str, opp_name: str, opp_cmd: str, opp_opts: dict, rounds: int, opp_dir: str = "", extra_opts=None):
    pgn = WORK / f"{tag}_8t_vs_{opp_name}.pgn"
    if pgn.exists():
        pgn.unlink()
    cmd = [
        FC, "-engine", f"cmd={exe}", f"name={tag}",
        f"option.EvalFile={net}", "option.Threads=8", "option.Hash=256",
    ]
    for k, v in (extra_opts or {}).items():
        cmd.append(f"option.{k}={v}")
    cmd += ["-engine", f"cmd={opp_cmd}", f"name={opp_name}"]
    if opp_dir:
        cmd.append(f"dir={opp_dir}")
    for k, v in opp_opts.items():
        cmd.append(f"option.{k}={v}")
    cmd += [
        "-each", "tc=5+0.05", "-rounds", str(rounds), "-repeat",
        "-openings", "file=engine/openings.epd", "format=epd", "order=sequential",
        "-concurrency", "1", "-pgnout", f"file={pgn.name}", "-recover",
    ]
    t0 = time.perf_counter()
    print(f"\n=== [{tag} vs {opp_name}] {rounds*2}g (5+0.05s, 8T vs 1T) ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True)
    el = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr
    gs = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)", out)
    els = re.findall(r"(?<!n)Elo:\s*([-\d.]+)\s*\+/-\s*([\d.]+)", out)
    lss = re.findall(r"LOS:\s*([\d.]+)", out)
    prs = re.findall(r"PairsRatio:\s*([\d.]+|inf)", out)
    pts = re.findall(r"Ptnml\(0-2\):\s*(\[[^\]]+\])", out)
    g = gs[-1] if gs else ("0", "0", "0", "0", "0", "0")
    e = els[-1] if els else ("0", "0")
    res = {
        "id": f"{tag}_vs_{opp_name}_{rounds*2}g",
        "exe": Path(exe).name,
        "net": Path(net).name,
        "games": int(g[0]), "wins": int(g[1]), "losses": int(g[2]), "draws": int(g[3]),
        "points": float(g[4]), "score_pct": float(g[5]),
        "elo": float(e[0]), "elo_err": float(e[1]),
        "los_pct": float(lss[-1]) if lss else 0.0,
        "pairs_ratio": prs[-1] if prs else "?",
        "ptnml": pts[-1] if pts else "?",
        "pgn": pgn.name,
        "elapsed_sec": round(el, 1),
    }
    base_elo = 3190 if "SF19" in opp_name else 3628
    est_ccrl = round(base_elo + res["elo"], 1) if 0 < res["score_pct"] < 100 else (base_elo + 400 if res["score_pct"] == 100 else base_elo - 400)
    res["est_ccrl"] = est_ccrl
    print(
        f"  RESULT: {res['score_pct']:.2f}% ({res['wins']}W-{res['draws']}D-{res['losses']}L) | "
        f"Elo={res['elo']:+.2f} +/- {res['elo_err']:.1f} (est CCRL ~{est_ccrl:.0f}) | "
        f"LOS={res['los_pct']:.1f}% | PairsRatio={res['pairs_ratio']} | Ptnml={res['ptnml']} | {el:.0f}s",
        flush=True,
    )
    d = json.loads(LOG.read_text()) if LOG.exists() else {"experiments": []}
    d["experiments"].append(res)
    LOG.write_text(json.dumps(d, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--net", required=True)
    ap.add_argument("--sf-rounds", type=int, default=20)
    ap.add_argument("--berserk-rounds", type=int, default=10)
    args = ap.parse_args()

    sf_opts = {"UCI_LimitStrength": "true", "UCI_Elo": "3190", "Threads": "1", "Hash": "256"}
    berserk_opts = {"Threads": "1", "Hash": "256"}
    exe = str(WORK / args.exe)
    net = str(WORK / args.net)
    run_ext(args.tag, exe, net, "SF19_3190", SF19, sf_opts, rounds=args.sf_rounds)
    if args.berserk_rounds > 0 and BERSERK and Path(BERSERK).is_file():
        run_ext(args.tag, exe, net, "Berserk14", BERSERK, berserk_opts, rounds=args.berserk_rounds, opp_dir=str(Path(BERSERK).parent))


if __name__ == "__main__":
    main()

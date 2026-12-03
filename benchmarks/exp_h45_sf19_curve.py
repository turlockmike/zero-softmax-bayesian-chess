"""
H45a External 1T-vs-1T Stockfish 19 Elo Curve Audit (fastchess, 5+0.05s, 40g/anchor)
====================================================================================
Exports the saved H45a checkpoints (B0_Std_MSE, RatFC_ScaleInv, FC_Joint_ScaleInv at G1/G2/G3)
to .v13bin and benchmarks them via fastchess (1T vs 1T, 5+0.05s, engine/openings.epd)
against Stockfish 19 UCI_LimitStrength to measure exact 0 -> 2,400+ wall-clock trajectories!
"""

import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

WORK = Path(__file__).resolve().parent.parent
EXP_DIR = WORK / "experiments"
CKPT_DIR = EXP_DIR / "h45a_ckpts"
BIN_DIR = EXP_DIR / "h45a_bins"
EXE = WORK / "bayes_chess_v13_uci.exe"
FC = os.environ.get("FASTCHESS_PATH") or shutil.which("fastchess") or "fastchess"
SF19 = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or "stockfish"


def export_v13bin(pt_path: Path, bin_path: Path):
    ck = torch.load(pt_path, map_location="cpu", weights_only=True)
    w1 = np.ascontiguousarray(ck["nnue"]["emb.weight"][:10240].numpy(), dtype=np.float32)
    b1 = np.ascontiguousarray(ck["nnue"]["b1"].numpy(), dtype=np.float32)
    bw = np.ascontiguousarray(ck["w"].numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(ck["Sigma"].numpy(), dtype=np.float32)
    assert w1.shape == (10240, 256) and b1.shape == (256,) and bw.shape == (1070,) and bs.shape == (1070, 1070)
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<I", 0x33315642))
        f.write(w1.tobytes())
        f.write(b1.tobytes())
        f.write(bw.tobytes())
        f.write(bs.tobytes())
    return ck["meta"]


def smoke_uci(bin_path: Path):
    cmds = f"uci\nsetoption name EvalFile value {bin_path}\nisready\nposition startpos\ngo movetime 150\nquit\n"
    p = subprocess.run([str(EXE)], input=cmds, capture_output=True, text=True, timeout=15)
    assert "uciok" in p.stdout and "readyok" in p.stdout and "bestmove " in p.stdout, f"UCI smoke failed:\n{p.stdout}\n{p.stderr}"
    bm = [l for l in p.stdout.splitlines() if l.startswith("bestmove") or l.startswith("info score")]
    print(f"  [UCI Smoke OK] {bin_path.name}: {' | '.join(bm[-2:])}", flush=True)


def run_sf19_1t(tag: str, bin_path: Path, sf_elo: int, rounds: int = 20, concurrency: int = 4):
    cmd = [
        FC,
        "-engine", f"cmd={EXE}", f"name={tag}",
        f"option.EvalFile={bin_path}", "option.Threads=1", "option.Hash=64",
        "-engine", f"cmd={SF19}", f"name=SF19_{sf_elo}_1T",
        "option.UCI_LimitStrength=true", f"option.UCI_Elo={sf_elo}",
        "option.Threads=1", "option.Hash=64",
        "-each", "tc=5+0.05", "-rounds", str(rounds), "-repeat",
        "-openings", "file=engine/openings.epd", "format=epd", "order=sequential",
        "-concurrency", str(concurrency), "-recover",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True)
    el = time.perf_counter() - t0
    out = p.stdout + "\n" + p.stderr
    gs = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)", out)
    els = re.findall(r"(?<!n)Elo:\s*([-\d.]+)\s*\+/-\s*([\d.]+)", out)
    pts = re.findall(r"Ptnml\(0-2\):\s*(\[[^\]]+\])", out)
    if not gs:
        raise RuntimeError(f"fastchess failed:\n{out[-1500:]}")
    g = gs[-1]
    e = els[-1] if els else ("0", "0")
    res = {
        "sf_elo": sf_elo, "games": int(g[0]), "wins": int(g[1]), "losses": int(g[2]), "draws": int(g[3]),
        "points": float(g[4]), "score_pct": float(g[5]),
        "elo_diff": float(e[0]), "elo_err95": float(e[1]),
        "ptnml": pts[-1] if pts else "?", "elapsed_s": round(el, 1),
    }
    print(
        f"    [{tag:22s}] vs SF19 {sf_elo} (1T vs 1T, {res['games']}g): "
        f"{res['wins']:2d}W-{res['draws']:2d}D-{res['losses']:2d}L ({res['score_pct']:5.2f}%) "
        f"| Elo={res['elo_diff']:+6.1f} +/- {res['elo_err95']:5.1f} | {el:.0f}s",
        flush=True,
    )
    return res


def fit_mle(matches: list[dict]) -> dict:
    ln10_400 = math.log(10.0) / 400.0
    def ll(elo):
        s = 0.0
        for m in matches:
            p = max(1e-9, min(1.0 - 1e-9, 1.0 / (1.0 + 10.0 ** ((m["sf_elo"] - elo) / 400.0))))
            s += m["points"] * math.log(p) + (m["games"] - m["points"]) * math.log(1.0 - p)
        return s
    best_e, best_ll = 2300.0, -1e18
    for ei in range(18000, 29001):
        e = ei / 10.0
        v = ll(e)
        if v > best_ll:
            best_ll, best_e = v, e
    info = sum(
        m["games"] * (1.0 / (1.0 + 10.0 ** ((m["sf_elo"] - best_e) / 400.0)))
        * (1.0 - 1.0 / (1.0 + 10.0 ** ((m["sf_elo"] - best_e) / 400.0))) * (ln10_400 ** 2)
        for m in matches
    )
    se = 1.0 / math.sqrt(max(1e-12, info))
    return {"mle_elo_1t": round(best_e, 1), "ci95_err": round(1.96 * se, 1), "total_games": sum(m["games"] for m in matches)}


def main():
    t0 = time.perf_counter()
    BIN_DIR.mkdir(exist_ok=True)
    metas = {}
    for pt in sorted(CKPT_DIR.glob("*.pt")):
        bp = BIN_DIR / (pt.stem + ".v13bin")
        metas[pt.stem] = export_v13bin(pt, bp)
    smoke_uci(BIN_DIR / "RatFC_ScaleInv_G2.v13bin")

    targets = [
        ("RatFC_ScaleInv_G1", (2200, 2400)),
        ("RatFC_ScaleInv_G2", (2300, 2400, 2500)),
        ("RatFC_ScaleInv_G3", (2400, 2500, 2600)),
        ("B0_Std_MSE_G1",     (2200, 2400)),
        ("B0_Std_MSE_G2",     (2200, 2400)),
        ("B0_Std_MSE_G3",     (2300, 2400, 2500)),
    ]

    results = {}
    print("\n=== H45a Clean 1T-vs-1T Stockfish 19 Elo Curve (fastchess, 5+0.05s, 40g/anchor) ===", flush=True)
    for tag, anchors in targets:
        bp = BIN_DIR / f"{tag}.v13bin"
        wt = metas[tag]["cum_wall_s"]
        print(f"\n--- {tag} (train wall-clock = {wt:.1f}s = {wt/60:.2f} min) ---", flush=True)
        ms = [run_sf19_1t(tag, bp, a, rounds=20, concurrency=4) for a in anchors]
        mle = fit_mle(ms)
        results[tag] = {"train_meta": metas[tag], "mle": mle, "matches": ms}
        print(f"  >>> {tag} ({wt:.1f}s = {wt/60:.2f}m) 1T vs 1T SF19 MLE Elo: {mle['mle_elo_1t']:.1f} +/- {mle['ci95_err']:.1f} ({mle['total_games']}g) <<<", flush=True)

    out_p = WORK / "results" / "exp_h45a_sf19_curve.json"
    out_p.write_text(json.dumps({"results": results, "total_wall_s": round(time.perf_counter() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\nSaved H45a SF19 curve -> {out_p} ({time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

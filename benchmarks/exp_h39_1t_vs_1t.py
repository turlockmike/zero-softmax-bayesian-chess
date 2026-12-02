"""
H39: Clean Equal-Thread (1T vs 1T) Strength Benchmark
=====================================================
Addresses the 8T-vs-1T thread asymmetry in earlier V15-V17 fastchess runs by benchmarking
flagship `bayes_chess_v17_w1536.exe` (`v16_3_lin_wdl_w1536_39m.bv15`) at STRICTLY EQUAL
THREADS (`Threads=1` vs `Threads=1`), `Hash=256`, `5+0.05s`, paired openings (`engine/openings.epd`)
against Stockfish 19 `UCI_LimitStrength` at `UCI_Elo = 2800, 3000, 3190` (40 games each = 120g).

Note: Stockfish's `UCI_Elo` is calibrated at 120+1s rather than 5+0.05s, so we report raw W-D-L,
score %, fastchess Elo +/- 95% CI, Ptnml(0-2), and exact 3-anchor MLE Elo explicitly under
`1T vs 1T, 5+0.05s` conditions (never labeling this a CCRL 40/15 rating).
"""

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
OUT_JSON = WORK / "results" / "exp_h39_1t_vs_1t.json"


def run_1t_match(exe: str, net: str, sf_elo: int, rounds: int = 20, concurrency: int = 2):
    tag = "BayesV17_1T"
    opp = f"SF19_{sf_elo}_1T"
    pgn = WORK / f"h39_{tag}_vs_{opp}.pgn"
    if pgn.exists():
        pgn.unlink()

    cmd = [
        FC,
        "-engine", f"cmd={exe}", f"name={tag}",
        f"option.EvalFile={net}", "option.Threads=1", "option.Hash=256",
        "-engine", f"cmd={SF19}", f"name={opp}",
        "option.UCI_LimitStrength=true", f"option.UCI_Elo={sf_elo}",
        "option.Threads=1", "option.Hash=256",
        "-each", "tc=5+0.05",
        "-rounds", str(rounds), "-repeat",
        "-openings", "file=engine/openings.epd", "format=epd", "order=sequential",
        "-concurrency", str(concurrency),
        "-pgnout", f"file={pgn.name}",
        "-recover",
    ]
    t0 = time.perf_counter()
    print(f"\n=== [H39 1T vs 1T] {tag} vs {opp} ({rounds*2}g, 5+0.05s, Hash=256, conc={concurrency}) ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True)
    el = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr

    gs = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)", out)
    els = re.findall(r"(?<!n)Elo:\s*([-\d.]+)\s*\+/-\s*([\d.]+)", out)
    lss = re.findall(r"LOS:\s*([\d.]+)", out)
    prs = re.findall(r"PairsRatio:\s*([\d.]+|inf)", out)
    pts = re.findall(r"Ptnml\(0-2\):\s*(\[[^\]]+\])", out)
    if not gs:
        raise RuntimeError(f"fastchess failed or produced no summary:\n{out[-1500:]}")
    g = gs[-1]
    e = els[-1] if els else ("0", "0")
    res = {
        "sf_uci_elo": sf_elo,
        "threads_ours": 1,
        "threads_opp": 1,
        "tc": "5+0.05",
        "hash_mb": 256,
        "games": int(g[0]),
        "wins": int(g[1]),
        "losses": int(g[2]),
        "draws": int(g[3]),
        "points": float(g[4]),
        "score_pct": float(g[5]),
        "elo_diff": float(e[0]),
        "elo_err95": float(e[1]),
        "los_pct": float(lss[-1]) if lss else 0.0,
        "pairs_ratio": prs[-1] if prs else "?",
        "ptnml": pts[-1] if pts else "?",
        "elapsed_sec": round(el, 1),
    }
    print(
        f"  RESULT vs SF19 {sf_elo} (1T vs 1T, {res['games']}g): "
        f"{res['wins']}W-{res['draws']}D-{res['losses']}L ({res['score_pct']:.2f}%) | "
        f"Elo={res['elo_diff']:+.1f} +/- {res['elo_err95']:.1f} | LOS={res['los_pct']:.1f}% | "
        f"Ptnml={res['ptnml']} | {el:.0f}s",
        flush=True,
    )
    if pgn.exists():
        pgn.unlink()
    return res


def fit_mle_elo(matches: list[dict]) -> dict:
    """Maximum-likelihood logistic Elo + Fisher-information 95% CI across all SF19 anchors."""
    ln10_400 = math.log(10.0) / 400.0

    def ll(elo: float) -> float:
        s = 0.0
        for m in matches:
            p = 1.0 / (1.0 + 10.0 ** ((m["sf_uci_elo"] - elo) / 400.0))
            p = max(1e-9, min(1.0 - 1e-9, p))
            s += m["points"] * math.log(p) + (m["games"] - m["points"]) * math.log(1.0 - p)
        return s

    best_elo = 2900.0
    best_ll = -1e18
    for e_int in range(22000, 35001):
        e = e_int / 10.0
        v = ll(e)
        if v > best_ll:
            best_ll = v
            best_elo = e

    # Observed Fisher information at MLE
    info = 0.0
    for m in matches:
        p = 1.0 / (1.0 + 10.0 ** ((m["sf_uci_elo"] - best_elo) / 400.0))
        info += m["games"] * p * (1.0 - p) * (ln10_400 ** 2)
    se = 1.0 / math.sqrt(max(1e-12, info))
    return {
        "mle_sf19_uci_elo_1t": round(best_elo, 1),
        "mle_ci95_err": round(1.96 * se, 1),
        "mle_ci95_lo": round(best_elo - 1.96 * se, 1),
        "mle_ci95_hi": round(best_elo + 1.96 * se, 1),
        "total_games": sum(m["games"] for m in matches),
    }


def main():
    exe = str(WORK / "bayes_chess_v17_w1536.exe")
    net = str(WORK / "v16_3_lin_wdl_w1536_39m.bv15")
    assert Path(exe).is_file(), f"Missing {exe}"
    assert Path(net).is_file(), f"Missing {net}"

    t0 = time.perf_counter()
    matches = []
    for sf_elo in (2800, 3000, 3190):
        matches.append(run_1t_match(exe, net, sf_elo=sf_elo, rounds=20, concurrency=2))

    mle = fit_mle_elo(matches)
    print("\n" + "=" * 80, flush=True)
    print(
        f"H39 1T vs 1T (5+0.05s, Hash=256, {mle['total_games']}g) MLE on SF19 UCI_Elo ladder: "
        f"{mle['mle_sf19_uci_elo_1t']:.1f} +/- {mle['mle_ci95_err']:.1f} Elo "
        f"[{mle['mle_ci95_lo']:.1f}, {mle['mle_ci95_hi']:.1f}]",
        flush=True,
    )
    print("=" * 80, flush=True)

    out = {
        "experiment": "H39_equal_thread_1t_vs_1t_benchmark",
        "exe": Path(exe).name,
        "net": Path(net).name,
        "conditions": "1T vs 1T, 5+0.05s, Hash=256, engine/openings.epd paired, Stockfish 19 UCI_LimitStrength (note: UCI_Elo calibrated at 120+1s, not CCRL 40/15)",
        "total_elapsed_sec": round(time.perf_counter() - t0, 1),
        "mle_summary": mle,
        "matches": matches,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved H39 results -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

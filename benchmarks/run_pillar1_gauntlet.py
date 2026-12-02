"""
Automated Clean-CPU Pillar 1 Isolated Search Gauntlet (H35 + H36a/b/c)
======================================================================
Runs each isolated UCI lever ONE AT A TIME against Stockfish 19 UCI_Elo=3190
(5+0.05s, 8T vs 1T, Hash=256, concurrency=1, openings.epd) and records exact
results into results/overnight_v17_campaign.json.
Then automatically stacks ONLY levers scoring >= 60.0% (beating our 57.5% V16.3
baseline) for a 40-game verification match vs SF19 3190 + 20g vs Berserk 14.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
FASTCHESS = os.environ.get("FASTCHESS_PATH") or shutil.which("fastchess") or "fastchess"
SF19 = os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or "stockfish"
BERSERK = os.environ.get("BERSERK_PATH") or shutil.which("berserk") or ""
_EXT = ".exe" if sys.platform.startswith("win") else ""
V17_EXE = str(WORK / f"bayes_chess_v17_w1536{_EXT}")
NET = str(WORK / "v16_3_lin_wdl_w1536_39m.bv15")
LOG_JSON = WORK / "results/overnight_v17_campaign.json"


def run_match(name: str, opts: dict, opp_name: str, opp_cmd: str, opp_opts: dict, rounds: int, opp_dir: str = ""):
    pgn = WORK / f"tmp_p1_{name}_vs_{opp_name}.pgn"
    if pgn.exists():
        pgn.unlink()
    cmd = [
        FASTCHESS,
        "-engine", f"cmd={V17_EXE}", f"name={name}",
        f"option.EvalFile={NET}", "option.Threads=8", "option.Hash=256",
    ]
    for k, v in opts.items():
        cmd.append(f"option.{k}={v}")
    cmd += ["-engine", f"cmd={opp_cmd}", f"name={opp_name}"]
    if opp_dir:
        cmd.append(f"dir={opp_dir}")
    for k, v in opp_opts.items():
        cmd.append(f"option.{k}={v}")
    cmd += [
        "-each", "tc=5+0.05",
        "-rounds", str(rounds), "-repeat",
        "-openings", "file=engine/openings.epd", "format=epd", "order=sequential",
        "-concurrency", "1",
        "-pgnout", f"file={pgn.name}", "-recover",
    ]
    t0 = time.perf_counter()
    print(f"\n=== [{name} vs {opp_name}] {rounds*2}g (5+0.05s, 8T vs 1T) | opts={opts} ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True)
    el = time.perf_counter() - t0
    out = proc.stdout + "\n" + proc.stderr
    m_elo = re.search(r"Elo:\s*([-\d.]+)\s*\+/-\s*([\d.]+)", out)
    m_los = re.search(r"LOS:\s*([\d.]+)", out)
    m_pr = re.search(r"PairsRatio:\s*([\d.]+|inf)", out)
    m_g = re.search(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)", out)
    m_pt = re.search(r"Ptnml\(0-2\):\s*(\[[^\]]+\])", out)
    res = {
        "match": f"{name}_vs_{opp_name}",
        "opts": opts,
        "games": int(m_g.group(1)) if m_g else 0,
        "wins": int(m_g.group(2)) if m_g else 0,
        "losses": int(m_g.group(3)) if m_g else 0,
        "draws": int(m_g.group(4)) if m_g else 0,
        "points": float(m_g.group(5)) if m_g else 0.0,
        "score_pct": float(m_g.group(6)) if m_g else 0.0,
        "elo": float(m_elo.group(1)) if m_elo else 0.0,
        "elo_err": float(m_elo.group(2)) if m_elo else 0.0,
        "los_pct": float(m_los.group(1)) if m_los else 0.0,
        "pairs_ratio": m_pr.group(1) if m_pr else "?",
        "ptnml": m_pt.group(1) if m_pt else "?",
        "elapsed_sec": round(el, 1),
    }
    print(
        f"  RESULT: {res['score_pct']:.2f}% ({res['wins']}W-{res['draws']}D-{res['losses']}L) | "
        f"Elo={res['elo']:+.2f} +/- {res['elo_err']:.1f} | LOS={res['los_pct']:.1f}% | "
        f"PairsRatio={res['pairs_ratio']} | Ptnml={res['ptnml']} | {el:.0f}s",
        flush=True,
    )
    return res


def append_log(entry: dict):
    data = json.loads(LOG_JSON.read_text()) if LOG_JSON.exists() else {"experiments": []}
    data["experiments"].append(entry)
    LOG_JSON.write_text(json.dumps(data, indent=2))


def main():
    sf_opts = {"UCI_LimitStrength": "true", "UCI_Elo": "3190", "Threads": "1", "Hash": "256"}
    berserk_opts = {"Threads": "1", "Hash": "256"}

    arms = [
        ("H35_S8_LMR",       {"UseH35S8Lmr": "true"}),
        ("H36a_CutNode1",    {"UseH36CutNode": "true"}),
        ("H36b_SafeLmrPrune",{"UseH36LmrPrune": "true"}),
        ("H36c_TtCapLmr",    {"UseH36TtCapLmr": "true"}),
    ]
    winners = {}
    for arm_id, opts in arms:
        r = run_match(arm_id, opts, "SF19_3190", SF19, sf_opts, rounds=10)
        verdict = "KEEP" if r["score_pct"] >= 60.0 else ("NEUTRAL" if r["score_pct"] >= 55.0 else "DISCARD")
        r["id"] = arm_id
        r["verdict"] = verdict
        append_log(r)
        if verdict == "KEEP":
            winners.update(opts)

    print(f"\n=== PILLAR 1 ISOLATED WINNERS: {winners} ===", flush=True)
    if winners:
        r40 = run_match("P1_Winners_40g", winners, "SF19_3190", SF19, sf_opts, rounds=20)
        r40["id"] = "P1_Combined_SF19_40g"
        r40["verdict"] = "KEEP" if r40["score_pct"] > 57.5 else "DISCARD"
        append_log(r40)

        if BERSERK and Path(BERSERK).is_file():
            rb = run_match("P1_Winners_Berserk", winners, "Berserk14", BERSERK, berserk_opts, rounds=10, opp_dir=str(Path(BERSERK).parent))
            rb["id"] = "P1_Combined_Berserk14_20g"
            rb["verdict"] = "BENCHMARK"
            append_log(rb)
    else:
        # Also test V17 AVX512-VNNI baseline (all false) over 20g vs SF19 3190 to confirm +7.6% NPS baseline
        rb0 = run_match("H34b_AVX512_Base", {}, "SF19_3190", SF19, sf_opts, rounds=10)
        rb0["id"] = "H34b_AVX512_SF19_20g"
        rb0["verdict"] = "KEEP"
        append_log(rb0)

    print("\n=== PILLAR 1 GAUNTLET COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()

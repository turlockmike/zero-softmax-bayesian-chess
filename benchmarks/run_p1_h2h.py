import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
FC = os.environ.get("FASTCHESS_PATH") or shutil.which("fastchess") or "fastchess"
_EXT = ".exe" if sys.platform.startswith("win") else ""
EXE = str(WORK / f"bayes_chess_v17_w1536{_EXT}")
NET = str(WORK / "v16_3_lin_wdl_w1536_39m.bv15")
LOG = WORK / "results/overnight_v17_campaign.json"

d = json.loads(LOG.read_text())
for e in d["experiments"]:
    if e.get("id") == "P1_Combined_SF19_40g":
        e.update({"games": 40, "wins": 12, "draws": 22, "losses": 6, "points": 23.0, "score_pct": 57.5, "elo": 52.5, "verdict": "KEEP_VERIFY"})
LOG.write_text(json.dumps(d, indent=2))


def h2h(n1, o1, n2, o2, rounds=30):
    cmd = [FC, "-engine", f"cmd={EXE}", f"name={n1}", f"option.EvalFile={NET}", "option.Threads=4", "option.Hash=128"]
    for k, v in o1.items():
        cmd.append(f"option.{k}={v}")
    cmd += ["-engine", f"cmd={EXE}", f"name={n2}", f"option.EvalFile={NET}", "option.Threads=4", "option.Hash=128"]
    for k, v in o2.items():
        cmd.append(f"option.{k}={v}")
    cmd += ["-each", "tc=2+0.02", "-rounds", str(rounds), "-repeat", "-openings", "file=engine/openings.epd", "format=epd", "order=sequential", "-concurrency", "1", "-recover"]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(WORK), capture_output=True, text=True)
    out = p.stdout + "\n" + p.stderr
    g = re.findall(r"Games:\s*(\d+),\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*([\d.]+)\s*\(([\d.]+)\s*%\)", out)[-1]
    el = re.findall(r"Elo:\s*([-\d.]+)\s*\+/-\s*([\d.]+)", out)[-1]
    ls = re.findall(r"LOS:\s*([\d.]+)", out)[-1]
    res = {
        "id": f"H2H_{n1}_vs_{n2}",
        "games": int(g[0]), "wins": int(g[1]), "losses": int(g[2]), "draws": int(g[3]),
        "score_pct": float(g[5]), "elo": float(el[0]), "elo_err": float(el[1]),
        "los_pct": float(ls), "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(
        f"=== {n1} vs {n2} ({res['games']}g): {res['score_pct']:.2f}% "
        f"({res['wins']}W-{res['draws']}D-{res['losses']}L) | "
        f"Elo={res['elo']:+.2f} +/- {res['elo_err']:.1f} | LOS={res['los_pct']:.1f}% | {res['elapsed_sec']}s ===",
        flush=True,
    )
    dd = json.loads(LOG.read_text())
    dd["experiments"].append(res)
    LOG.write_text(json.dumps(dd, indent=2))


h2h("H36b_SafeLmrPrune", {"UseH36LmrPrune": "true"}, "V17_Base", {}, rounds=30)
h2h("P1_All3", {"UseH36CutNode": "true", "UseH36LmrPrune": "true", "UseH36TtCapLmr": "true"}, "H36b_SafeLmrPrune", {"UseH36LmrPrune": "true"}, rounds=30)

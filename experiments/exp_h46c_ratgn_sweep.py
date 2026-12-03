"""
H46c: Pure Single-Equation RatGN (alpha=0) Sharp Sweep on G1 + G2 (V14 HalfKAv2_hm 1024)
========================================================================================
Compares c in {1.5, 2.0, 2.5, 3.5} with exact Gauss-Newton Cholesky (psi'(v)^2 / g_bar)
vs unweighted Cholesky at alpha=0 (ZERO extra data, ZERO overhead vs B0_Std_MSE!),
plus checks exact V17 fastchess 1T vs 1T vs SF19 2400 on the top 2 G2 models!
"""

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h46_zero_to_2400_proof import (
    BIN_DIR,
    export_v14_state_to_bv14,
    generate_rich_v14,
    load_cpp_v14_lab,
    run_fastchess_vs_sf,
    run_stage0_zero_bootstrap,
    sync_linear_v14,
)
from exp_h46a_v14_equation_lab import bind_h2h_v14, h2h_v14
from exp_h46b_ratfc_peak_sweep import train_candidate
from train_v14_halfkav2 import extract_v14_batch, sync_v14_weights


def run_stage(lib, label: str, data: dict, fens: list[str], seed: int, export_top: bool = False):
    n_all = len(data["y"])
    n_val = max(4096, int(0.10 * n_all))
    n_tr = n_all - n_val
    tr = extract_v14_batch(lib, data["bb"][:n_tr], data["mt"][:n_tr])
    va = extract_v14_batch(lib, data["bb"][n_tr:], data["mt"][n_tr:])
    rtr = extract_v14_batch(lib, data["rbb"][:n_tr], data["rmt"][:n_tr])[:4]
    cache = {
        "tr": tr, "va": va, "rtr": rtr,
        "y_tr": data["y"][:n_tr], "y_va": data["y"][n_tr:],
        "vpv_tr": data["vpv"][:n_tr], "rbnd_tr": data["rbnd"][:n_tr], "href_tr": data["href"][:n_tr],
    }

    arms = [
        ("B0_Std_MSE",       {"loss": "mse",   "chol": "unweighted", "alpha_ref": 0.0}),
        ("RatGN_c15",        {"loss": "ratfc", "rat_c": 1.5, "alpha_ref": 0.0, "chol": "gn"}),
        ("RatGN_c20",        {"loss": "ratfc", "rat_c": 2.0, "alpha_ref": 0.0, "chol": "gn"}),
        ("RatGN_c25",        {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.0, "chol": "gn"}),
        ("RatGN_c35",        {"loss": "ratfc", "rat_c": 3.5, "alpha_ref": 0.0, "chol": "gn"}),
        ("RatUnw_c20",       {"loss": "ratfc", "rat_c": 2.0, "alpha_ref": 0.0, "chol": "unweighted"}),
        ("RatUnw_c25",       {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.0, "chol": "unweighted"}),
        ("RatFish_c25",      {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.0, "chol": "fish"}),
    ]

    print(f"\n=== {label} ({n_tr:,} train pos) ===", flush=True)
    mdls = {}
    objs = {}
    res = {}
    for name, cfg in arms:
        net, W8, S8, dv, pv6, mdl, meta = train_candidate(lib, cache, cfg, seed=seed)
        mdls[name] = mdl
        objs[name] = (net, W8, S8, dv, pv6)
        res[name] = {"cfg": cfg, "train": meta}
        print(f"  [Train {name:14s}] {meta['train_sec']:4.1f}s | w_norm={meta['final_w_norm']:.2f} | PV5={meta['pv5']}", flush=True)

    base = mdls["B0_Std_MSE"]
    print(f"  --- {label}: 200g Paired H2H vs B0_Std_MSE ---", flush=True)
    for name, _ in arms:
        if name == "B0_Std_MSE":
            continue
        r = h2h_v14(lib, mdls[name], base, fens, depth=5, qdepth=5, node_limit=22000)
        res[name]["h2h_vs_B0"] = r
        print(
            f"  {name:14s} vs B0: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
            f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} "
            f"(p={r['p_val']:.2e}) | Ptnml={r['ptnml']} | {r['sec']:.1f}s",
            flush=True,
        )

    if export_top:
        BIN_DIR.mkdir(parents=True, exist_ok=True)
        for nm in ("B0_Std_MSE", "RatGN_c25", "RatUnw_c25", "RatGN_c20"):
            net, W8, _, dv, pv6 = objs[nm]
            bp = BIN_DIR / f"h46c_{nm}.bv14"
            export_v14_state_to_bv14(net, W8, dv, pv6, bp)
            res[nm]["sf19_2400"] = run_fastchess_vs_sf(bp, f"h46c_{nm}", 2400, rounds=20, concurrency=4)

    return res, objs["RatGN_c25"]


def main():
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    fens = build_100_opening_fens()

    W0, S0, _, _, _ = run_stage0_zero_bootstrap(lib, 4604)
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    d1, dg1 = generate_rich_v14(lib, 3072, 5, 5, 18000, 140, 0.12, 0.12, 6, 0.10, 1, 46041000, gamma=0.992, td_lambda=0.92)
    res_g1, (net1, W8_1, S8_1, dv1, pv1) = run_stage(lib, "G1 (Linear-Generated)", d1, fens, seed=4604, export_top=False)

    sync_v14_weights(lib, net1, W8_1, S8_1, dv1, pv1)
    lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
    lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    d2, dg2 = generate_rich_v14(lib, 3072, 5, 5, 22000, 145, 0.10, 0.12, 6, 0.10, 1, 46042000, gamma=0.992, td_lambda=0.85)
    res_g2, _ = run_stage(lib, "G2 (NNUE-Generated)", d2, fens, seed=4605, export_top=True)

    out_p = ROOT / "results" / "exp_h46c_ratgn_sweep.json"
    out_p.write_text(json.dumps({"g1": res_g1, "g2": res_g2}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

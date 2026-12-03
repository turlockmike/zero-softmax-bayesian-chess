"""
H47b: Cross-Architecture 3-Seed Confirmation of RatGN (c=2.0) on V13 HalfKP-256
===============================================================================
Verifies that the EXACT SAME single learning equation RatGN (c=2.0 vs c=0.0,
zero retuning, zero extra data, zero extra wall-clock) also dominates standard
TD-Leaf + MSE on the completely separate V13 HalfKP-256 residual architecture
across 3 independent random seeds (711, 712, 713; 600 paired games total).
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v11_nnue import DEVICE, HalfKPResidualNNUE, extract_v11_lin_and_hkp
from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h41_equation_ablation import h2h_v13, load_cpp_v13_lab, solve_cholesky_1070
from exp_h42_fast_equation_lab import solve_cholesky_weighted_1070
from exp_h43_fisher_equation_sweep import solve_cholesky_weighted_1070_linonly
from exp_h45a_multigen_race import gen_fresh_gen


def fit_v13_ratgn(lib, bb, mt, y, vpv, c_val: float, seed: int):
    t0 = time.perf_counter()
    n = len(y)
    use_r = c_val > 0.0
    if use_r:
        sv = max(0.05, float(np.sqrt(np.mean(vpv.astype(np.float64) ** 2))))
        sc = c_val / sv
        psq = (1.0 + sc * np.abs(vpv.astype(np.float64))) ** (-4.0)
        gb = float(np.mean(psq))
        w_gn = (psq / gb).astype(np.float32)
        w_lin, _ = solve_cholesky_weighted_1070_linonly(lib, bb, mt, y, sample_w=w_gn)
    else:
        sc = gb = 1.0
        w_gn = None
        w_lin, _ = solve_cholesky_1070(lib, None, False, bb, mt, y)

    my_a = np.zeros((n, 32), dtype=np.int32)
    op_a = np.zeros((n, 32), dtype=np.int32)
    mu_a = np.zeros(n, dtype=np.float32)
    with torch.no_grad():
        for j in range(0, n, 16384):
            lin, _, im, io = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
            mu_a[j:j + 16384] = (lin @ w_lin[:807]).cpu().numpy()
            my_a[j:j + 16384] = im.cpu().numpy()
            op_a[j:j + 16384] = io.cpu().numpy()

    tr_my = torch.from_numpy(my_a)
    tr_op = torch.from_numpy(op_a)
    tr_mu = torch.from_numpy(mu_a)
    yt = torch.from_numpy(y)

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HalfKPResidualNNUE().to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 1.4e-3, "weight_decay": 4e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 1.4e-3, "weight_decay": 2e-3},
    ])
    for _ in range(6):
        net.train()
        perm = torch.randperm(n)
        for j in range(0, n, 4096):
            idx = perm[j:j + 4096]
            pred = tr_mu[idx].to(DEVICE) + net(
                tr_my[idx].to(DEVICE, dtype=torch.long),
                tr_op[idx].to(DEVICE, dtype=torch.long),
            )[0]
            yb = yt[idx].to(DEVICE)
            if use_r:
                pf = pred / (1.0 + sc * torch.abs(pred))
                py = yb / (1.0 + sc * torch.abs(yb))
                loss = ((pf - py) ** 2).mean() / gb
            else:
                loss = ((pred - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    net.eval()
    if use_r:
        wf, sf = solve_cholesky_weighted_1070(lib, net, bb, mt, y, sample_w=w_gn)
    else:
        wf, sf = solve_cholesky_1070(lib, net, True, bb, mt, y)
    return net, wf, sf, round(time.perf_counter() - t0, 2)


def main():
    lib = load_cpp_v13_lab(EXP_DIR)
    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")
    results = []

    print("=== H47b: Cross-Architecture V13 HalfKP-256 3-Seed Confirmation (RatGN c=2.0 vs B0 c=0.0) ===", flush=True)
    for sd in (711, 712, 713):
        w0 = torch.zeros(1070, device=DEVICE)
        s0 = torch.eye(1070, device=DEVICE)
        b0a, _ = gen_fresh_gen(lib, None, False, w0, s0, 2, 512, 3, 4000, sd * 1000 + 1)
        w_l, s_l = solve_cholesky_1070(lib, None, False, b0a.bb[:b0a.n], b0a.mt[:b0a.n], b0a.y_td[:b0a.n])
        b1, _ = gen_fresh_gen(lib, None, False, w_l, s_l, 4, 512, 5, 22000, sd * 1000 + 2)
        n = b1.n
        bb, mt, y, vpv = b1.bb[:n], b1.mt[:n], b1.y_td[:n], b1.v_pv[:n]

        nB, wB, sB, tB = fit_v13_ratgn(lib, bb, mt, y, vpv, 0.0, sd)
        nR, wR, sR, tR = fit_v13_ratgn(lib, bb, mt, y, vpv, 2.0, sd)
        r = h2h_v13(lib, {"net": nR, "w": wR, "sig": sR}, {"net": nB, "w": wB, "sig": sB},
                    fens_bytes, len(fens), depth=5, node_limit=25000)
        results.append({"seed": sd, "n_pos": n, "train_sec_b0": tB, "train_sec_ratgn": tR, "h2h": r})
        print(
            f"  V13 Seed {sd} ({n:,} pos, B0={tB}s vs RatGN={tR}s): "
            f"{r['wins']}W-{r['draws']}D-{r['losses']}L ({r['score_pct']:.2f}%) | "
            f"Elo={r['elo_diff']:+.1f} +/- {r['elo_err95']:.1f} | z={r['z_score']:+.2f} (p={r['p_value_two_sided']:.2e})",
            flush=True,
        )

    w = sum(x["h2h"]["wins"] for x in results)
    d = sum(x["h2h"]["draws"] for x in results)
    l = sum(x["h2h"]["losses"] for x in results)
    tot = w + d + l
    sc = (w + 0.5 * d) / tot
    var = (w * (1.0 - sc) ** 2 + d * (0.5 - sc) ** 2 + l * (0.0 - sc) ** 2) / (tot - 1)
    se = math.sqrt(var / tot)
    z = (sc - 0.5) / se
    pv = math.erfc(abs(z) / math.sqrt(2.0))
    elo = -400.0 * math.log10((1.0 - sc) / sc)
    lo = max(1e-4, sc - 1.96 * se)
    hi = min(1.0 - 1e-4, sc + 1.96 * se)
    ci95 = 0.5 * (-400.0 * math.log10((1.0 - hi) / hi) - (-400.0 * math.log10((1.0 - lo) / lo)))
    pooled = {
        "games": tot, "wins": w, "draws": d, "losses": l,
        "score_pct": round(sc * 100.0, 2),
        "elo": round(elo, 1), "ci95": round(ci95, 1),
        "z": round(z, 2), "p_val": float(f"{pv:.3e}"),
    }
    print(f"  POOLED V13 3-Seed ({tot}g): {w}W-{d}D-{l}L ({sc*100:.2f}%) | Elo={elo:+.1f} +/- {ci95:.1f} | z={z:+.2f} (p={pv:.2e})", flush=True)

    out_p = ROOT / "results" / "exp_h47b_v13_ratgn_3seed.json"
    out_p.write_text(json.dumps({"seeds": results, "pooled": pooled}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

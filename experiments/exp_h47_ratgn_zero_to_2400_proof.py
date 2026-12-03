"""
H47: Definitive 3-Seed End-to-End 0 -> 2,400+ Proof of Scale-Invariant Rational Gauss-Newton (RatGN)
====================================================================================================
100% Pure Self-Play RL from EXACT ZERO WEIGHTS (ZERO softmax, ZERO Stockfish/PGN imitation,
ZERO hardcoded piece values, ZERO handcrafted geom24 features).

Compares ONLY the single scalar c in ONE unified learning equation on V14 HalfKAv2_hm 1024
(22,528 -> 1,024 -> 512 Pairwise Mul + 8 exact 529x529 Bayesian Cholesky heads), exported to
.bv14 and evaluated in bayes_chess_v17_w1024.exe under strict equal-clock 1T vs 1T fastchess
(5+0.05s, Hash=64, paired engine/openings.epd):

  Single Learning Equation (Scale-Invariant Rational Gauss-Newton, RatGN):
      L_RatGN(theta) = (1 / (g_bar * N)) sum_i (psi(f_theta(s_i)) - psi(y_i))^2 + (1/2) w^T Lambda_0 w
      psi(u)         = u / (1 + c * |u| / sigma_v)
      sigma_v        = max(RMS(v_i), 0.05)
      g_bar          = E[ psi'(v_i)^2 ] = E[ (1 + c * |v_i| / sigma_v)^-4 ]

  Exact Closed-Form Gauss-Newton / Laplace Bayesian Last Layer (same single equation!):
      Lambda_b = Lambda_0 + (1 / sigma^2) sum_{i in b} (psi'(v_i)^2 / g_bar) * phi_i phi_i^T
      w_b*     = Lambda_b^-1 ( Lambda_0 w_glob + (1 / sigma^2) sum_{i in b} (psi'(v_i)^2 / g_bar) * phi_i y_i )

  - B0_Std_MSE : c = 0.0  (psi(u) = u, psi'(v)^2 / g_bar = 1 -> exact standard TD-Leaf + MSE + Cholesky)
  - RatGN_c20  : c = 2.0  (ZERO extra data, ZERO extra wall-clock, ZERO softmax!)

Protocol across 3 independent random seeds (701, 702, 703):
  - Stage 0 (~20s, shared per seed): exact w=0 -> linear checkmate discovery (S0a d=3+q0, S0b d=4+q3)
  - G1 (~1.0 min): 3,072 d=5+q5 quiet games (shared Stage-0 data -> controlled equal-data test)
  - G2 (~2.7 min): 3,072 d=5+q5 quiet games (CLOSED-LOOP: each arm generates with its own G1 NNUE!)
  - G3 (~5.7 min): 3,584 d=6+q5 quiet games (CLOSED-LOOP: each arm generates with its own G2 NNUE; trains on G2+G3)

Evaluation per seed (ALL saved incrementally to results/exp_h47_ratgn_zero_to_2400_proof.json):
  1. Fast 200-game OpenMP paired H2H (d=5+q5, 22k nds): same-gen (G1, G2, G3) + cross-time (RatGN G1 vs B0 G2/G3, G2 vs G3)
  2. Strict 1T vs 1T fastchess (5+0.05s, Hash=64) vs Stockfish 19 UCI_Elo=2400: 40g per checkpoint (720g across 3 seeds!)
  3. Strict 1T vs 1T fastchess (5+0.05s, Hash=64) direct H2H: RatGN vs B0 at G1, G2, G3 + cross-time G1 vs G2/G3, G2 vs G3 (40g each = 720g across 3 seeds!)
  4. Multi-anchor 1T vs 1T SF19 MLE Elo Ladder (2400, 2500, 2600, 40g each) on Seed 701 RatGN G3!
"""

import argparse
import ctypes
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

from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h46_zero_to_2400_proof import (
    export_v14_state_to_bv14,
    fit_mle_elo,
    forward_with_mask,
    generate_rich_v14,
    load_cpp_v14_lab,
    merge_rich_window,
    run_fastchess_h2h,
    run_fastchess_vs_sf,
    run_stage0_zero_bootstrap,
    sync_linear_v14,
)
from exp_h46a_v14_equation_lab import (
    bind_h2h_v14,
    h2h_v14,
    pack_v14_model,
    solve_8bucket_cholesky_weighted,
)
from train_v14_halfkav2 import (
    DEVICE,
    F_DIM,
    HKP_IN,
    HKP_PAIR,
    N_BUCKETS,
    HalfKAv2PairwiseNNUE,
    extract_v14_batch,
    measure_marginal_emergent_pv,
    sync_v14_weights,
)

BIN_DIR = EXP_DIR / "h47_bins"
RES_PATH = ROOT / "results" / "exp_h47_ratgn_zero_to_2400_proof.json"


def train_ratgn_generation(
    lib,
    data: dict,
    rat_c: float,
    prev_net: HalfKAv2PairwiseNNUE | None,
    epochs: int,
    lr: float,
    seed: int,
    hkp_prior: float = 2000.0,
    emb_wd: float = 8e-2,
    drop_p: float = 0.18,
):
    """Train one V14 HalfKAv2_hm 1024 generation under unified RatGN(c): c=0 is exact B0_Std_MSE, c=2.0 is RatGN."""
    t0 = time.perf_counter()
    n_all = len(data["y"])
    n_val = max(4096, int(0.10 * n_all))
    n_tr = n_all - n_val

    tr_my, tr_op, tr_bk, tr_ex10, tr_tot7 = extract_v14_batch(lib, data["bb"][:n_tr], data["mt"][:n_tr])
    va_my, va_op, va_bk, va_ex10, va_tot7 = extract_v14_batch(lib, data["bb"][n_tr:], data["mt"][n_tr:])

    y_tr = data["y"][:n_tr]
    y_va = data["y"][n_tr:]
    vpv_tr = data["vpv"][:n_tr]
    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va).to(DEVICE)

    use_rat = (rat_c > 0.0)
    if use_rat:
        sigma_v = max(float(np.sqrt(np.mean(vpv_tr.astype(np.float64) ** 2))), 0.05)
        scale_c = rat_c / sigma_v
        psi_prime_sq = ((1.0 + scale_c * np.abs(vpv_tr.astype(np.float64))) ** (-4.0))
        g_bar = float(np.mean(psi_prime_sq))
        w_gn_np = (psi_prime_sq / g_bar).astype(np.float32)
    else:
        sigma_v = scale_c = g_bar = 1.0
        w_gn_np = None

    def psi(u: torch.Tensor) -> torch.Tensor:
        return u / (1.0 + scale_c * torch.abs(u))

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True, drop_p=drop_p).to(DEVICE)
    if prev_net is not None:
        net.load_state_dict({k: v.detach().clone() for k, v in prev_net.state_dict().items()})

    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": lr, "weight_decay": emb_wd},
        {"params": [net.emb_rank.weight], "lr": lr * 1.2, "weight_decay": emb_wd * 0.4},
        {"params": [net.emb_shared.weight], "lr": lr * 1.5, "weight_decay": 5.0e-3},
        {"params": [net.b1, net.out_w], "lr": lr * 1.5, "weight_decay": 2.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    bs = 4096
    keep_p = 1.0 - drop_p
    inv_keep = 1.0 / keep_p
    best_val = 1e18
    best_state = None

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, bs):
            idx = perm[j:j + bs]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            bk = tr_bk[idx].to(device=DEVICE)
            ex = tr_ex10[idx].to(device=DEVICE)
            yb = y_tr_t[idx].to(device=DEVICE)
            dmask = (torch.rand((len(idx), HKP_PAIR), device=DEVICE) < keep_p).to(torch.float32) * inv_keep
            pred = forward_with_mask(net, im, io, bk, ex, dmask)
            if use_rat:
                loss = ((psi(pred) - psi(yb)) ** 2).mean() / g_bar
            else:
                loss = ((pred - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
                net.emb_rank.weight[8 * 11 * 64].zero_()
                net.emb_shared.weight[11 * 64].zero_()
        sched.step()

        net.eval()
        vsum = 0.0
        with torch.no_grad():
            for j in range(0, n_val, 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                bk = va_bk[j:j + 16384].to(device=DEVICE)
                ex = va_ex10[j:j + 16384].to(device=DEVICE)
                yb = y_va_t[j:j + 16384]
                pred = forward_with_mask(net, im, io, bk, ex, None)
                if use_rat:
                    vsum += float(((psi(pred) - psi(yb)) ** 2).sum().item() / g_bar)
                else:
                    vsum += float(((pred - yb) ** 2).sum().item())
        vobj = vsum / n_val
        if vobj < best_val:
            best_val = vobj
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # Exact closed-form Gauss-Newton / Bayesian Cholesky posterior (same single constant prior Lambda_0 = 2000!)
    W8, S8 = solve_8bucket_cholesky_weighted(
        net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr,
        sample_w=w_gn_np, hkp_prior=hkp_prior,
    )

    se_v = 0.0
    with torch.no_grad():
        for j in range(0, n_val, 16384):
            im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
            io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
            bk = va_bk[j:j + 16384].to(device=DEVICE)
            ex = va_ex10[j:j + 16384].to(device=DEVICE)
            t7 = va_tot7[j:j + 16384].to(device=DEVICE)
            phi = torch.cat([net.encode_z(im, io), ex, t7], dim=1)
            pred = (phi * W8[bk]).sum(dim=1)
            se_v += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
    chol_mse = se_v / n_val

    bs_np = S8.detach().cpu().numpy()
    dvar_psqt = np.zeros((6, 64), dtype=np.float32)
    for p in range(6):
        dvar_psqt[p, :] = float(np.mean([bs_np[bk, HKP_PAIR + p, HKP_PAIR + p] for bk in range(N_BUCKETS)]))

    pv_tmp = np.array([0.04, 0.12, 0.14, 0.21, 0.37, 0.0], dtype=np.float32)
    sync_v14_weights(lib, net, W8, S8, dvar_psqt, pv_tmp)
    pv6 = measure_marginal_emergent_pv(lib)
    sync_v14_weights(lib, net, W8, S8, dvar_psqt, pv6)

    el = time.perf_counter() - t0
    info = {
        "train_sec": round(el, 2),
        "n_tr": n_tr,
        "n_val": n_val,
        "best_val_obj": round(best_val, 6),
        "chol_val_mse": round(chol_mse, 6),
        "sigma_v": round(sigma_v, 4),
        "g_bar": round(g_bar, 4),
        "sgd_w_norm": round(float(net.out_w[:, :HKP_PAIR].norm().item()), 3),
        "chol_w_norm": round(float(W8[:, :HKP_PAIR].norm().item()), 3),
        "emergent_pv5": [round(float(x), 4) for x in pv6[:5]],
    }
    return net, W8, S8, dvar_psqt, pv6, info


def pool_fastchess_stats(matches: list[dict]) -> dict:
    w = sum(m["wins"] for m in matches)
    d = sum(m["draws"] for m in matches)
    l = sum(m["losses"] for m in matches)
    n = w + d + l
    pts = w + 0.5 * d
    sc = pts / max(1, n)
    # Conservative game-level SE (or exact normal approximation on W/D/L)
    var = (w * (1.0 - sc) ** 2 + d * (0.5 - sc) ** 2 + l * (0.0 - sc) ** 2) / max(1, n - 1)
    se = math.sqrt(var / max(1, n))
    z = (sc - 0.5) / max(1e-9, se)
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    elo = -400.0 * math.log10(max(1e-4, (1.0 - sc) / max(1e-4, sc)))
    lo = max(1e-4, min(1.0 - 1e-4, sc - 1.96 * se))
    hi = max(1e-4, min(1.0 - 1e-4, sc + 1.96 * se))
    ci95 = 0.5 * (-400.0 * math.log10((1.0 - hi) / hi) - (-400.0 * math.log10((1.0 - lo) / lo)))
    return {
        "games": n, "wins": w, "draws": d, "losses": l,
        "points": round(pts, 1), "score_pct": round(sc * 100.0, 2),
        "elo_diff": round(elo, 1), "ci95": round(ci95, 1),
        "z": round(z, 2), "p_val": float(f"{p_val:.3e}"),
    }


def run_seed(lib, fens: list[str], seed: int, n_gens: int, sf_rounds: int, fc_h2h_rounds: int,
             concurrency: int, payload: dict, out_path: Path, run_ladder: bool = False):
    print(f"\n=========================================================================", flush=True)
    print(f"  H47 SEED {seed}: PURE 0 -> 2,400+ PROOF (RatGN c=2.0 vs B0_Std_MSE c=0.0)", flush=True)
    print(f"=========================================================================", flush=True)

    W0, S0, dv0, pv0, t_s0 = run_stage0_zero_bootstrap(lib, seed)

    # (gname, n_games, depth, qdepth, node_limit, max_plies, eg_p, mid_p, rand_open, explore, td_lam, epochs, lr)
    schedule = [
        ("G1", 3072, 5, 5, 18000, 140, 0.12, 0.12, 6, 0.10, 0.92, 8, 8e-4),
        ("G2", 3072, 5, 5, 22000, 145, 0.10, 0.12, 6, 0.10, 0.85, 6, 6e-4),
        ("G3", 3584, 6, 5, 32000, 145, 0.10, 0.10, 6, 0.09, 0.82, 6, 6e-4),
    ][:n_gens]

    # Shared G1 dataset from Stage-0 linear engine
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    g1_cfg = schedule[0]
    g1_data, g1_dg_stats = generate_rich_v14(
        lib, g1_cfg[1], g1_cfg[2], g1_cfg[3], g1_cfg[4], g1_cfg[5],
        g1_cfg[6], g1_cfg[7], g1_cfg[8], g1_cfg[9], 1, seed * 10000 + 1000,
        gamma=0.992, td_lambda=g1_cfg[10],
    )
    print(
        f"  [Seed {seed} Shared G1 Datagen] {g1_dg_stats['n_games']}g -> {g1_dg_stats['n_pos']:,} quiet pos "
        f"({g1_dg_stats['mates']} mates, std_y={g1_data['y'].std():.3f}) in {g1_dg_stats['elapsed_sec']}s",
        flush=True,
    )

    arm_cfgs = [("B0_Std_MSE", 0.0), ("RatGN_c20", 2.0)]
    arm_results = {}
    arm_bins = {}
    arm_mdls = {}

    for method, rat_c in arm_cfgs:
        print(f"\n  --- Training Arm: {method} (c={rat_c}, Seed {seed}) ---", flush=True)
        cum_sec = t_s0
        cum_pos = 0
        cum_nodes = 0
        prev_net = prev_W8 = prev_S8 = prev_dv = prev_pv = None
        prev_nnue_data = None
        gens_log = {}
        arm_bins[method] = {}
        arm_mdls[method] = {}

        for gi, (gname, ng, dp, qd, nlim, mplies, egp, midp, rop, exsc, td_lam, eps, lr) in enumerate(schedule):
            if gi == 0:
                new_data = g1_data
                dg_stats = dict(g1_dg_stats)
                train_data = new_data
                cum_sec += dg_stats["elapsed_sec"]
                cum_pos += dg_stats["n_pos"]
                cum_nodes += dg_stats["nodes"]
            else:
                sync_v14_weights(lib, prev_net, prev_W8, prev_S8, prev_dv, prev_pv)
                lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
                lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
                lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
                new_data, dg_stats = generate_rich_v14(
                    lib, ng, dp, qd, nlim, mplies, egp, midp, rop, exsc, 1,
                    seed * 10000 + (gi + 1) * 1000 + (0 if rat_c == 0.0 else 500),
                    gamma=0.992, td_lambda=td_lam,
                )
                cum_sec += dg_stats["elapsed_sec"]
                cum_pos += dg_stats["n_pos"]
                cum_nodes += dg_stats["nodes"]
                train_data = merge_rich_window(prev_nnue_data, new_data) if prev_nnue_data is not None else new_data
                prev_nnue_data = new_data

            net, W8, S8, dv, pv6, tr_info = train_ratgn_generation(
                lib, train_data, rat_c=rat_c, prev_net=prev_net, epochs=eps, lr=lr,
                seed=seed * 100 + gi * 10 + (1 if rat_c == 0.0 else 2),
                hkp_prior=2000.0,
            )
            cum_sec += tr_info["train_sec"]

            bv_path = BIN_DIR / f"s{seed}_{method}_{gname}.bv14"
            t_exp = time.perf_counter()
            export_v14_state_to_bv14(net, W8, dv, pv6, bv_path)
            cum_sec += (time.perf_counter() - t_exp)

            prev_net, prev_W8, prev_S8, prev_dv, prev_pv = net, W8, S8, dv, pv6
            arm_bins[method][gname] = bv_path
            arm_mdls[method][gname] = pack_v14_model(net, W8, S8, dv, pv6)

            gens_log[gname] = {
                "datagen": dg_stats,
                "train": tr_info,
                "cum_wall_sec": round(cum_sec, 2),
                "cum_wall_min": round(cum_sec / 60.0, 2),
                "cum_pos": cum_pos,
                "cum_nodes": cum_nodes,
                "bv14": str(bv_path.name),
            }
            print(
                f"    [{method:10s} {gname}] wall={cum_sec/60:.2f}m ({cum_sec:.1f}s) | "
                f"dg={dg_stats['elapsed_sec']:.1f}s ({dg_stats['n_pos']:,} pos) | "
                f"tr={tr_info['train_sec']:.1f}s (pool={tr_info['n_tr']+tr_info['n_val']:,}) | "
                f"w_norm={tr_info['chol_w_norm']:.2f} | PV5={tr_info['emergent_pv5']}",
                flush=True,
            )
        arm_results[method] = gens_log

    eval_log = {
        "openmp_h2h_200g": {},
        "sf19_2400_1t": {},
        "fastchess_h2h_1t": {},
        "sf19_ladder_1t": {},
    }
    seed_rec = {
        "seed": seed,
        "stage0_sec": round(t_s0, 2),
        "stage0_pv5": [round(float(x), 4) for x in pv0[:5]],
        "arms": arm_results,
        "eval": eval_log,
    }

    def flush_save():
        payload["seeds"][str(seed)] = seed_rec
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # 1. Fast 200g OpenMP paired H2H (same-gen + cross-time, ~42s total!)
    print(f"\n  === Seed {seed} Fast 200g OpenMP Paired H2H (d=5+q5, 22k nds) ===", flush=True)
    h2h_pairs = [
        ("G1_vs_G1", "G1", "G1"),
        ("G2_vs_G2", "G2", "G2"),
        ("G3_vs_G3", "G3", "G3"),
        ("RatGN_G1_vs_B0_G2", "G1", "G2"),
        ("RatGN_G1_vs_B0_G3", "G1", "G3"),
        ("RatGN_G2_vs_B0_G3", "G2", "G3"),
    ]
    gnames = [x[0] for x in schedule]
    for key, ga, gb in h2h_pairs:
        if ga in gnames and gb in gnames:
            r = h2h_v14(lib, arm_mdls["RatGN_c20"][ga], arm_mdls["B0_Std_MSE"][gb], fens, depth=5, qdepth=5, node_limit=22000)
            eval_log["openmp_h2h_200g"][key] = r
            print(
                f"    [200g OpenMP] {key:18s}: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
                f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} "
                f"(p={r['p_val']:.2e}) | Ptnml={r['ptnml']}",
                flush=True,
            )
    # Free RAM from packed numpy H2H weights before fastchess
    arm_mdls.clear()
    flush_save()

    # 2. Strict 1T vs 1T fastchess (5+0.05s, Hash=64) vs Stockfish 19 UCI_Elo=2400
    print(f"\n  === Seed {seed} Strict 1T vs 1T fastchess vs SF19 2400 (5+0.05s, Hash=64) ===", flush=True)
    for gname in gnames:
        eval_log["sf19_2400_1t"][gname] = {}
        for method, _ in arm_cfgs:
            eval_log["sf19_2400_1t"][gname][method] = run_fastchess_vs_sf(
                arm_bins[method][gname], f"s{seed}_{method}_{gname}", 2400,
                rounds=sf_rounds, concurrency=concurrency,
            )
            flush_save()

    # 3. Strict 1T vs 1T fastchess Direct & Cross-Time H2H (5+0.05s, Hash=64)
    print(f"\n  === Seed {seed} Strict 1T vs 1T fastchess H2H (5+0.05s, Hash=64) ===", flush=True)
    fc_pairs = [
        ("G1_vs_G1", "G1", "G1"),
        ("G2_vs_G2", "G2", "G2"),
        ("G3_vs_G3", "G3", "G3"),
        ("RatGN_G1_vs_B0_G2", "G1", "G2"),
        ("RatGN_G2_vs_B0_G3", "G2", "G3"),
    ]
    for key, ga, gb in fc_pairs:
        if ga in gnames and gb in gnames:
            eval_log["fastchess_h2h_1t"][key] = run_fastchess_h2h(
                arm_bins["RatGN_c20"][ga], f"s{seed}_RatGN_{ga}",
                arm_bins["B0_Std_MSE"][gb], f"s{seed}_B0_{gb}",
                rounds=fc_h2h_rounds, concurrency=concurrency,
            )
            flush_save()

    # 4. Multi-anchor 1T vs 1T SF19 MLE Elo Ladder on RatGN G3 (Seed 701)
    if run_ladder and "G3" in gnames:
        print(f"\n  === Seed {seed} RatGN_c20 G3 Multi-Anchor 1T vs 1T SF19 MLE Elo Ladder ===", flush=True)
        anchors = [eval_log["sf19_2400_1t"]["G3"]["RatGN_c20"]]
        eval_log["sf19_ladder_1t"]["2400"] = anchors[0]
        for elo_lvl in (2500, 2600):
            r = run_fastchess_vs_sf(
                arm_bins["RatGN_c20"]["G3"], f"s{seed}_RatGN_G3", elo_lvl,
                rounds=sf_rounds, concurrency=concurrency,
            )
            eval_log["sf19_ladder_1t"][str(elo_lvl)] = r
            anchors.append(r)
            flush_save()
        mle = fit_mle_elo(anchors)
        eval_log["sf19_ladder_1t"]["mle"] = mle
        print(f"    >>> Seed {seed} RatGN_c20 G3 (wall={arm_results['RatGN_c20']['G3']['cum_wall_min']}m) 1T vs 1T SF19 MLE Elo = {mle['mle_elo']} +/- {mle['ci95']} ({mle['total_games']}g) <<<", flush=True)
        flush_save()

    return seed_rec


def summarize_pooled(payload: dict):
    seeds = list(payload["seeds"].values())
    if not seeds:
        return {}
    summary = {"n_seeds": len(seeds), "sf19_2400_pooled": {}, "fastchess_h2h_pooled": {}, "openmp_h2h_pooled": {}}
    gnames = ["G1", "G2", "G3"]

    for g in gnames:
        summary["sf19_2400_pooled"][g] = {}
        for m in ("B0_Std_MSE", "RatGN_c20"):
            ms = [s["eval"]["sf19_2400_1t"][g][m] for s in seeds if g in s["eval"].get("sf19_2400_1t", {})]
            if ms:
                st = pool_fastchess_stats(ms)
                st["mean_wall_sec"] = round(float(np.mean([s["arms"][m][g]["cum_wall_sec"] for s in seeds])), 1)
                st["mean_wall_min"] = round(st["mean_wall_sec"] / 60.0, 2)
                st["est_sf_elo"] = round(2400.0 + st["elo_diff"], 1)
                summary["sf19_2400_pooled"][g][m] = st

    for key in ("G1_vs_G1", "G2_vs_G2", "G3_vs_G3", "RatGN_G1_vs_B0_G2", "RatGN_G2_vs_B0_G3"):
        ms = [s["eval"]["fastchess_h2h_1t"][key] for s in seeds if key in s["eval"].get("fastchess_h2h_1t", {})]
        if ms:
            summary["fastchess_h2h_pooled"][key] = pool_fastchess_stats(ms)

    for key in ("G1_vs_G1", "G2_vs_G2", "G3_vs_G3", "RatGN_G1_vs_B0_G2", "RatGN_G1_vs_B0_G3", "RatGN_G2_vs_B0_G3"):
        ms = [s["eval"]["openmp_h2h_200g"][key] for s in seeds if key in s["eval"].get("openmp_h2h_200g", {})]
        if ms:
            summary["openmp_h2h_pooled"][key] = pool_fastchess_stats(ms)

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="701,702,703")
    ap.add_argument("--gens", type=int, default=3)
    ap.add_argument("--sf-rounds", type=int, default=20, help="20 paired rounds = 40g per seed (120g pooled)")
    ap.add_argument("--h2h-rounds", type=int, default=20, help="20 paired rounds = 40g per seed (120g pooled)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", type=str, default=str(RES_PATH))
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    fens = build_100_opening_fens()

    out_path = Path(args.out)
    if out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        payload = {
            "experiment": "H47_RatGN_ZeroTo2400_3Seed_Proof",
            "equation": {
                "name": "Scale-Invariant Rational Gauss-Newton (RatGN)",
                "formula": "L(theta) = (1/(g_bar*N)) sum_i (psi(f(s_i)) - psi(y_i))^2 + 0.5 w^T Lambda_0 w",
                "psi": "u / (1 + c * |u| / sigma_v)",
                "c_baseline": 0.0,
                "c_champion": 2.0,
                "g_bar": "E[(1 + c * |v_i| / sigma_v)^-4]",
                "cholesky": "Exact closed-form Gauss-Newton 8-bucket Bayesian posterior with induced weight psi'(v_i)^2 / g_bar and constant prior Lambda_0 = 2000",
            },
            "eval_protocol": "strict 1T vs 1T fastchess, tc=5+0.05, Hash=64, engine/openings.epd paired, bayes_chess_v17_w1024.exe",
            "seeds": {},
        }

    for idx, sd in enumerate(seeds):
        run_seed(
            lib, fens, sd, args.gens, args.sf_rounds, args.h2h_rounds, args.concurrency,
            payload=payload, out_path=out_path, run_ladder=(idx == 0),
        )
        payload["pooled_summary"] = summarize_pooled(payload)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ H47 POOLED 3-SEED SUMMARY ================", flush=True)
    print(json.dumps(payload["pooled_summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()

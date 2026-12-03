"""
H46b: Unified Exact Gauss-Newton RatFC Peak Sweep on V14 HalfKAv2_hm 1024 (G1 + G2!)
====================================================================================
Tests the exact single-equation Gauss-Newton formulation where ONE transform
psi(u) = u / (1 + c * |u| / sigma_v) defines BOTH:
  1. Backbone SGD loss:
       L_RatFC(theta) = (1 / (g_bar * N)) sum_i [
           (psi(f(s_i^+)) - psi(y_i))^2
           + alpha * I_quiet_ref,i * [(psi(f(s_i^ref)) - psi(f(s_i^+)))
                                      - (psi(u_i^ref) - psi(v_i))]_+^2
       ]
  2. Exact closed-form 8-bucket Bayesian Cholesky last layer using the EXACT
     induced Gauss-Newton metric w_psi(v_i) = psi'(v_i)^2 / g_bar = (1 + c|v_i|/sigma_v)^-4 / g_bar!

Sweeps c in {1.8, 2.5, 3.5, 5.0}, alpha in {0.0, 0.75, 1.25}, and Cholesky metric
(exact Gauss-Newton psi'(v)^2 vs unweighted) on BOTH G1 (linear-generated) AND G2
(NNUE-generated ~2400 data), using 200g paired OpenMP H2H (~7s each)!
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
    forward_with_mask,
    generate_rich_v14,
    load_cpp_v14_lab,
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


def train_candidate(lib, cache: dict, cfg: dict, seed: int = 4602):
    t0 = time.perf_counter()
    tr_my, tr_op, tr_bk, tr_ex10, tr_tot7 = cache["tr"]
    va_my, va_op, va_bk, va_ex10, va_tot7 = cache["va"]
    rtr_my, rtr_op, rtr_bk, rtr_ex10 = cache["rtr"]
    y_tr, y_va = cache["y_tr"], cache["y_va"]
    vpv_tr, rbnd_tr, href_tr = cache["vpv_tr"], cache["rbnd_tr"], cache["href_tr"]
    n_tr, n_val = len(y_tr), len(y_va)

    y_tr_t = torch.from_numpy(y_tr)
    y_va_t = torch.from_numpy(y_va).to(DEVICE)
    vpv_tr_t = torch.from_numpy(vpv_tr)
    rbnd_tr_t = torch.from_numpy(rbnd_tr)
    href_tr_t = torch.from_numpy(href_tr)

    sigma_v = max(float(np.sqrt(np.mean(vpv_tr ** 2))), 0.05)
    loss_type = cfg["loss"]
    rat_c = cfg.get("rat_c", 2.5)
    alpha_ref = cfg.get("alpha_ref", 0.75)
    chol_mode = cfg.get("chol", "gn")  # unweighted, gn (exact psi'^2/g_bar), fish
    hkp_prior = cfg.get("prior", 2000.0)
    epochs = cfg.get("epochs", 8)
    drop_p = 0.18

    scale_c = rat_c / sigma_v
    psi_prime_sq = ((1.0 + scale_c * np.abs(vpv_tr)) ** (-4.0)).astype(np.float64)
    g_bar = float(np.mean(psi_prime_sq))
    w_gn_np = (psi_prime_sq / g_bar).astype(np.float32)

    fish_np = (1.0 / ((1.0 + ((vpv_tr / sigma_v) ** 2)) ** 2)).astype(np.float32)
    fish_np = fish_np / float(fish_np.mean())

    def psi(u: torch.Tensor) -> torch.Tensor:
        return u / (1.0 + scale_c * torch.abs(u))

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = HalfKAv2PairwiseNNUE(use_factorizer=True, drop_p=drop_p).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 8e-4, "weight_decay": 8e-2},
        {"params": [net.emb_rank.weight], "lr": 8e-4 * 1.2, "weight_decay": 8e-2 * 0.4},
        {"params": [net.emb_shared.weight], "lr": 8e-4 * 1.5, "weight_decay": 5.0e-3},
        {"params": [net.b1, net.out_w], "lr": 8e-4 * 1.5, "weight_decay": 2.0e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    bs = 4096
    keep_p = 1.0 - drop_p
    inv_keep = 1.0 / keep_p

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

            if loss_type == "mse":
                loss = ((pred - yb) ** 2).mean()
            else:
                psi_f = psi(pred)
                loss_val = ((psi_f - psi(yb)) ** 2).mean()
                if alpha_ref > 0.0:
                    mc = (href_tr_t[idx] == 1)  # QUIET refuted rivals ONLY!
                    if mc.any():
                        idx_m = idx[mc]
                        mg = mc.to(device=DEVICE)
                        pred_ref = forward_with_mask(
                            net, rtr_my[idx_m].to(DEVICE, dtype=torch.long),
                            rtr_op[idx_m].to(DEVICE, dtype=torch.long),
                            rtr_bk[idx_m].to(DEVICE), rtr_ex10[idx_m].to(DEVICE), dmask[mg],
                        )
                        vpv_m = vpv_tr_t[idx_m].to(DEVICE)
                        uref_m = torch.minimum(rbnd_tr_t[idx_m].to(DEVICE), vpv_m)
                        hinge = torch.clamp((psi(pred_ref) - psi_f[mg]) - (psi(uref_m) - psi(vpv_m)), min=0.0)
                        loss_ref = (hinge ** 2).sum() / float(len(idx))
                    else:
                        loss_ref = 0.0
                    loss = (loss_val + alpha_ref * loss_ref) / g_bar
                else:
                    loss = loss_val / g_bar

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
    sw = None if chol_mode == "unweighted" else (w_gn_np if chol_mode == "gn" else fish_np)
    W8, S8 = solve_8bucket_cholesky_weighted(net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr,
                                             sample_w=sw, hkp_prior=hkp_prior)

    bs_np = S8.detach().cpu().numpy()
    dv = np.zeros((6, 64), dtype=np.float32)
    for p in range(6):
        dv[p, :] = float(np.mean([bs_np[bk, HKP_PAIR + p, HKP_PAIR + p] for bk in range(N_BUCKETS)]))
    pv_tmp = np.array([0.04, 0.12, 0.14, 0.21, 0.37, 0.0], dtype=np.float32)
    sync_v14_weights(lib, net, W8, S8, dv, pv_tmp)
    pv6 = measure_marginal_emergent_pv(lib)
    sync_v14_weights(lib, net, W8, S8, dv, pv6)

    mdl = pack_v14_model(net, W8, S8, dv, pv6)
    meta = {
        "train_sec": round(time.perf_counter() - t0, 1),
        "g_bar": round(g_bar, 4),
        "final_w_norm": round(float(W8[:, :HKP_PAIR].norm().item()), 2),
        "pv5": [round(float(x), 4) for x in pv6[:5]],
    }
    return net, W8, S8, dv, pv6, mdl, meta


def eval_stage(lib, label: str, data: dict, fens: list[str], seed: int):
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
        ("B0_Std_MSE",            {"loss": "mse",   "chol": "unweighted"}),
        ("RatGN_c18_a075",        {"loss": "ratfc", "rat_c": 1.8, "alpha_ref": 0.75, "chol": "gn"}),
        ("RatGN_c25_a000_NoRef",  {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.00, "chol": "gn"}),
        ("RatGN_c25_a075",        {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.75, "chol": "gn"}),
        ("RatGN_c25_a125",        {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 1.25, "chol": "gn"}),
        ("RatGN_c35_a075",        {"loss": "ratfc", "rat_c": 3.5, "alpha_ref": 0.75, "chol": "gn"}),
        ("RatGN_c50_a075",        {"loss": "ratfc", "rat_c": 5.0, "alpha_ref": 0.75, "chol": "gn"}),
        ("RatUnw_c25_a075",       {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.75, "chol": "unweighted"}),
        ("RatFish_c25_a075",      {"loss": "ratfc", "rat_c": 2.5, "alpha_ref": 0.75, "chol": "fish"}),
    ]

    print(f"\n=== {label} ({n_tr:,} train pos, quiet_ref={(data['href']==1).mean()*100:.1f}%) ===", flush=True)
    mdls = {}
    res = {}
    best_obj = None
    for name, cfg in arms:
        net, W8, S8, dv, pv6, mdl, meta = train_candidate(lib, cache, cfg, seed=seed)
        mdls[name] = mdl
        res[name] = {"cfg": cfg, "train": meta}
        if name == "RatGN_c25_a075":
            best_obj = (net, W8, S8, dv, pv6)
        print(f"  [Train {name:22s}] {meta['train_sec']:4.1f}s | g_bar={meta['g_bar']:.4f} | w_norm={meta['final_w_norm']:.2f} | PV5={meta['pv5']}", flush=True)

    base = mdls["B0_Std_MSE"]
    print(f"  --- {label}: 200g Paired H2H vs B0_Std_MSE ---", flush=True)
    for name, _ in arms:
        if name == "B0_Std_MSE":
            continue
        r = h2h_v14(lib, mdls[name], base, fens, depth=5, qdepth=5, node_limit=22000)
        res[name]["h2h_vs_B0"] = r
        print(
            f"  {name:22s} vs B0: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
            f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} "
            f"(p={r['p_val']:.2e}) | Ptnml={r['ptnml']} | {r['sec']:.1f}s",
            flush=True,
        )
    return res, best_obj


def main():
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    fens = build_100_opening_fens()

    # Stage 0 -> G1 (linear-generated quiet data)
    W0, S0, _, _, _ = run_stage0_zero_bootstrap(lib, 4602)
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    d1, dg1 = generate_rich_v14(lib, 3072, 5, 5, 18000, 140, 0.12, 0.12, 6, 0.10, 1, 46021000, gamma=0.992, td_lambda=0.92)
    res_g1, (net1, W8_1, S8_1, dv1, pv1) = eval_stage(lib, "G1 (Linear-Generated Data)", d1, fens, seed=4602)

    # G2 (NNUE-generated ~2400 quiet data!)
    sync_v14_weights(lib, net1, W8_1, S8_1, dv1, pv1)
    lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
    lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    d2, dg2 = generate_rich_v14(lib, 3072, 5, 5, 22000, 145, 0.10, 0.12, 6, 0.10, 1, 46022000, gamma=0.992, td_lambda=0.85)
    res_g2, _ = eval_stage(lib, "G2 (NNUE-Generated ~2400 Data)", d2, fens, seed=4603)

    out_p = ROOT / "results" / "exp_h46b_ratfc_peak_sweep.json"
    out_p.write_text(json.dumps({"g1_datagen": dg1, "g1": res_g1, "g2_datagen": dg2, "g2": res_g2}, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

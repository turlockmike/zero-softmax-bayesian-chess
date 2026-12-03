"""
H46a: Fast Controlled Equation Lab on V14 HalfKAv2_hm 1024 (200g OpenMP H2H per arm)
====================================================================================
Tests 9 surgical loss/Cholesky hypotheses on the EXACT SAME pure zero-knowledge V14
Stage-0 -> G1 quiet self-play dataset (~260k quiet pos, d=5+q5, 100% equal data) and
measures 200-game paired OpenMP H2H (100 openings x 2 colors) vs B0_Std_MSE in ~6 minutes:

  B0_Std_MSE               : Standard MSE + unweighted 8-bucket Cholesky (pr=2000)
  B0_SGD_Only              : Standard MSE, keeping net.out_w directly (no Cholesky overwrite)
  M1_RatVal_Only           : Pure rational value-space (psi(f)-psi(y))^2 / g_bar (c=1.2), no ref
  M2_Fisher_Only           : Pure scale-inv Fisher I(v)*(f-y)^2, no ref
  M3_RatFC_AllRef          : RatFC (c=1.2, alpha=0.75) with ALL refuted rivals (incl. captures)
  M4_RatFC_QuietRef        : RatFC (c=1.2, alpha=0.75) with QUIET refuted rivals ONLY (has_ref==1)
  M5_RatFC_QuietRef_NoChol : Same as M4, keeping net.out_w (tests if MSE Cholesky erases RatFC!)
  M6_FisherJoint_QuietRef  : Unified Scale-Inv Fisher-Contrast in BOTH SGD & Fisher-Weighted Cholesky!
  M7_RatFC_QuietRef_FishCh : M4 SGD + Fisher-Weighted 8-bucket Cholesky!
  M8_RatFC_c25_Quiet_Fish  : Stronger critical focus (c=2.5) + Quiet Ref + Fisher-Weighted Cholesky!
"""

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
    FP,
    I32P,
    encode_z_with_mask,
    forward_with_mask,
    generate_rich_v14,
    load_cpp_v14_lab,
    run_stage0_zero_bootstrap,
    sync_linear_v14,
)
from train_v14_halfkav2 import (
    DEVICE,
    F_DIM,
    HKP_H1,
    HKP_IN,
    HKP_PAIR,
    N_BUCKETS,
    HalfKAv2PairwiseNNUE,
    extract_v14_batch,
    measure_marginal_emergent_pv,
    solve_8bucket_cholesky,
    sync_v14_weights,
)


def bind_h2h_v14(lib):
    lib.play_h2h_v14_batch.argtypes = [
        FP, FP, ctypes.c_int, FP, FP, FP, FP,
        FP, FP, ctypes.c_int, FP, FP, FP, FP,
        ctypes.c_char_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]


def pack_v14_model(net: HalfKAv2PairwiseNNUE, W8: torch.Tensor, S8: torch.Tensor,
                   dv: np.ndarray, pv6: np.ndarray) -> dict:
    return {
        "w1": np.ascontiguousarray(net.folded_w1_numpy(), dtype=np.float32),
        "b1": np.ascontiguousarray(net.b1.detach().cpu().numpy(), dtype=np.float32),
        "W8": np.ascontiguousarray(W8.detach().cpu().numpy(), dtype=np.float32),
        "S8": np.ascontiguousarray(S8.detach().cpu().numpy(), dtype=np.float32),
        "dv": np.ascontiguousarray(dv, dtype=np.float32),
        "pv": np.ascontiguousarray(pv6, dtype=np.float32),
    }


def h2h_v14(lib, mA: dict, mB: dict, fens: list[str], depth: int = 5, qdepth: int = 5,
            node_limit: int = 22000, max_plies: int = 200) -> dict:
    fens_bytes = ("\n".join(fens)).encode("utf-8")
    ow, od, ol, ocd = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    pt = (ctypes.c_int * 5)()
    t0 = time.perf_counter()
    lib.play_h2h_v14_batch(
        mA["w1"].ctypes.data_as(FP), mA["b1"].ctypes.data_as(FP), 1,
        mA["W8"].ctypes.data_as(FP), mA["S8"].ctypes.data_as(FP), mA["dv"].ctypes.data_as(FP), mA["pv"].ctypes.data_as(FP),
        mB["w1"].ctypes.data_as(FP), mB["b1"].ctypes.data_as(FP), 1,
        mB["W8"].ctypes.data_as(FP), mB["S8"].ctypes.data_as(FP), mB["dv"].ctypes.data_as(FP), mB["pv"].ctypes.data_as(FP),
        fens_bytes, len(fens), depth, qdepth, ctypes.c_uint64(node_limit), max_plies,
        ctypes.byref(ow), ctypes.byref(od), ctypes.byref(ol), ctypes.byref(ocd), pt,
    )
    el = time.perf_counter() - t0
    w, d, l = ow.value, od.value, ol.value
    ptnml = [pt[i] for i in range(5)]
    n = w + d + l
    sc = (w + 0.5 * d) / max(1, n)
    # Pentanomial standard error
    n_pairs = sum(ptnml)
    pair_scores = [0.0, 0.25, 0.5, 0.75, 1.0]
    mu_p = sum(ptnml[i] * pair_scores[i] for i in range(5)) / max(1, n_pairs)
    var_p = sum(ptnml[i] * ((pair_scores[i] - mu_p) ** 2) for i in range(5)) / max(1, n_pairs - 1)
    se = math.sqrt(var_p / max(1, n_pairs))
    z = (sc - 0.5) / max(1e-9, se)
    p_val = math.erfc(abs(z) / math.sqrt(2.0))
    elo = -400.0 * math.log10(max(1e-4, (1.0 - sc) / max(1e-4, sc)))
    lo_sc = max(1e-4, min(1.0 - 1e-4, sc - 1.96 * se))
    hi_sc = max(1e-4, min(1.0 - 1e-4, sc + 1.96 * se))
    elo_ci = 0.5 * (-400.0 * math.log10((1.0 - hi_sc) / hi_sc) - (-400.0 * math.log10((1.0 - lo_sc) / lo_sc)))
    return {
        "wins": w, "draws": d, "losses": l, "cap_draws": ocd.value,
        "score_pct": round(sc * 100.0, 2),
        "elo": round(elo, 1), "ci95": round(elo_ci, 1),
        "z": round(z, 2), "p_val": float(f"{p_val:.3e}"),
        "ptnml": ptnml, "sec": round(el, 1),
    }


@torch.no_grad()
def solve_8bucket_cholesky_weighted(net: HalfKAv2PairwiseNNUE, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7,
                                    y_tr: np.ndarray, sample_w: np.ndarray | None = None,
                                    hkp_prior: float = 2000.0, obs_var: float = 0.14):
    net.eval()
    inv_v = 1.0 / obs_var
    n = len(y_tr)
    D_ANTI = HKP_PAIR + 10
    grams_full = [torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]
    rhss_anti = [torch.zeros((D_ANTI,), device=DEVICE, dtype=torch.float64) for _ in range(N_BUCKETS)]

    for j in range(0, n, 16384):
        im = tr_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = tr_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        ex = tr_ex10[j:j + 16384].to(device=DEVICE)
        t7 = tr_tot7[j:j + 16384].to(device=DEVICE)
        bk = tr_bk[j:j + 16384].to(device=DEVICE)
        yb = torch.from_numpy(y_tr[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        sw = torch.from_numpy(sample_w[j:j + 16384]).to(device=DEVICE, dtype=torch.float64) if sample_w is not None else None
        z = net.encode_z(im, io)
        phi = torch.cat([z, ex, t7], dim=1).to(torch.float64)
        for b in range(N_BUCKETS):
            m = (bk == b)
            if m.any():
                pb = phi[m]
                if sw is not None:
                    wb = sw[m].unsqueeze(1)
                    grams_full[b] += (pb * wb).T @ pb
                    rhss_anti[b] += (pb[:, :D_ANTI] * wb).T @ yb[m]
                else:
                    grams_full[b] += pb.T @ pb
                    rhss_anti[b] += pb[:, :D_ANTI].T @ yb[m]

    g_tot_a = sum(g[:D_ANTI, :D_ANTI] for g in grams_full)
    r_tot_a = sum(rhss_anti)
    p_glob = torch.full((D_ANTI,), hkp_prior, device=DEVICE, dtype=torch.float64)
    p_glob[HKP_PAIR:HKP_PAIR + 6] = 1.0
    p_glob[HKP_PAIR + 6:HKP_PAIR + 10] = 10.0
    eye_a = torch.eye(D_ANTI, device=DEVICE, dtype=torch.float64)
    eye_f = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    Lg = torch.linalg.cholesky(torch.diag(p_glob) + inv_v * g_tot_a + 1e-6 * eye_a)
    w_glob = torch.cholesky_solve((inv_v * r_tot_a).unsqueeze(-1), Lg).squeeze(-1)

    W8 = torch.zeros((N_BUCKETS, F_DIM), device=DEVICE, dtype=torch.float32)
    S8 = torch.zeros((N_BUCKETS, F_DIM, F_DIM), device=DEVICE, dtype=torch.float32)
    for b in range(N_BUCKETS):
        pb_a = torch.full((D_ANTI,), hkp_prior, device=DEVICE, dtype=torch.float64)
        pb_a[HKP_PAIR:HKP_PAIR + 6] = 200.0
        pb_a[HKP_PAIR + 6:HKP_PAIR + 10] = 100.0
        lam_a = torch.diag(pb_a) + inv_v * grams_full[b][:D_ANTI, :D_ANTI]
        eta_a = pb_a * w_glob + inv_v * rhss_anti[b]
        Lb_a = torch.linalg.cholesky(lam_a + 1e-6 * eye_a)
        W8[b, :D_ANTI] = torch.cholesky_solve(eta_a.unsqueeze(-1), Lb_a).squeeze(-1).to(torch.float32)

        pb_f = torch.full((F_DIM,), hkp_prior, device=DEVICE, dtype=torch.float64)
        pb_f[HKP_PAIR:HKP_PAIR + 6] = 200.0
        pb_f[HKP_PAIR + 6:HKP_PAIR + 10] = 100.0
        pb_f[D_ANTI:F_DIM] = 0.5
        Lb_f = torch.linalg.cholesky(torch.diag(pb_f) + inv_v * grams_full[b] + 1e-6 * eye_f)
        S8[b] = torch.cholesky_inverse(Lb_f).to(torch.float32)
    return W8, S8


def run_arm(lib, cache: dict, cfg: dict, seed: int = 4601):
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
    rat_c = cfg.get("rat_c", 1.2)
    alpha_ref = cfg.get("alpha_ref", 0.0)
    ref_mode = cfg.get("ref_mode", "none")  # none, all, quiet
    chol_mode = cfg.get("chol", "unweighted")  # unweighted, fisher, none
    hkp_prior = cfg.get("prior", 2000.0)
    epochs = cfg.get("epochs", 8)
    drop_p = 0.18

    scale_c = rat_c / sigma_v
    g_bar = float(np.mean((1.0 + scale_c * np.abs(vpv_tr)) ** (-4.0)))
    fish_np = (1.0 / ((1.0 + ((vpv_tr / sigma_v) ** 2)) ** 2)).astype(np.float32)
    fish_np = fish_np / float(fish_np.mean())
    fish_t = torch.from_numpy(fish_np)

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
            elif loss_type == "fisher":
                wb = fish_t[idx].to(device=DEVICE)
                loss_val = (wb * (pred - yb) ** 2).mean()
                if ref_mode != "none" and alpha_ref > 0.0:
                    hrb = href_tr_t[idx]
                    mc = (hrb == 1) if ref_mode == "quiet" else (hrb >= 1)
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
                        hinge = torch.clamp((pred_ref - pred[mg]) - (uref_m - vpv_m), min=0.0)
                        loss_ref = (wb[mg] * (hinge ** 2)).sum() / float(len(idx))
                    else:
                        loss_ref = 0.0
                    loss = loss_val + alpha_ref * loss_ref
                else:
                    loss = loss_val
            elif loss_type == "ratfc":
                psi_f = psi(pred)
                loss_val = ((psi_f - psi(yb)) ** 2).mean()
                if ref_mode != "none" and alpha_ref > 0.0:
                    hrb = href_tr_t[idx]
                    mc = (hrb == 1) if ref_mode == "quiet" else (hrb >= 1)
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
    if chol_mode == "none":
        W8 = torch.zeros((N_BUCKETS, F_DIM), device=DEVICE, dtype=torch.float32)
        W8[:, :HKP_PAIR + 10] = net.out_w.detach()
        S8 = torch.stack([torch.eye(F_DIM, device=DEVICE, dtype=torch.float32) * 1e-4 for _ in range(N_BUCKETS)])
    elif chol_mode == "fisher":
        W8, S8 = solve_8bucket_cholesky_weighted(net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr,
                                                 sample_w=fish_np, hkp_prior=hkp_prior)
    else:
        W8, S8 = solve_8bucket_cholesky_weighted(net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr,
                                                 sample_w=None, hkp_prior=hkp_prior)

    # Val MSE
    se_v = 0.0
    with torch.no_grad():
        for j in range(0, n_val, 16384):
            im = va_my[j:j + 16384].to(DEVICE, dtype=torch.long)
            io = va_op[j:j + 16384].to(DEVICE, dtype=torch.long)
            bk = va_bk[j:j + 16384].to(DEVICE)
            ex = va_ex10[j:j + 16384].to(DEVICE)
            t7 = va_tot7[j:j + 16384].to(DEVICE)
            phi = torch.cat([net.encode_z(im, io), ex, t7], dim=1)
            pred = (phi * W8[bk]).sum(dim=1)
            se_v += float(((pred - y_va_t[j:j + 16384]) ** 2).sum().item())
    vmse = se_v / n_val

    bs_np = S8.detach().cpu().numpy()
    dv = np.zeros((6, 64), dtype=np.float32)
    for p in range(6):
        dv[p, :] = float(np.mean([bs_np[bk, HKP_PAIR + p, HKP_PAIR + p] for bk in range(N_BUCKETS)]))
    pv_tmp = np.array([0.04, 0.12, 0.14, 0.21, 0.37, 0.0], dtype=np.float32)
    sync_v14_weights(lib, net, W8, S8, dv, pv_tmp)
    pv6 = measure_marginal_emergent_pv(lib)

    el = time.perf_counter() - t0
    mdl = pack_v14_model(net, W8, S8, dv, pv6)
    meta = {
        "train_sec": round(el, 1),
        "val_mse": round(vmse, 5),
        "sgd_w_norm": round(float(net.out_w[:, :HKP_PAIR].norm().item()), 2),
        "final_w_norm": round(float(W8[:, :HKP_PAIR].norm().item()), 2),
        "max_w": round(float(W8[:, :HKP_PAIR].abs().max().item()), 3),
        "pv5": [round(float(x), 4) for x in pv6[:5]],
    }
    return mdl, meta


def main():
    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    fens = build_100_opening_fens()

    print("=== H46a: V14 HalfKAv2_hm 1024 Controlled Equation Lab (200g Paired OpenMP H2H) ===", flush=True)
    W0, S0, dv0, pv0, t_s0 = run_stage0_zero_bootstrap(lib, 4601)
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    data, dg = generate_rich_v14(
        lib, 3072, 5, 5, 18000, 140, 0.12, 0.12, 6, 0.10, 1, 46011000, gamma=0.992, td_lambda=0.92,
    )
    href = data["href"]
    q_rate = float((href == 1).mean())
    t_rate = float((href == 2).mean())
    print(
        f"  [Shared G1 Data] {dg['n_pos']:,} quiet pos in {dg['elapsed_sec']}s | "
        f"has_ref: quiet={q_rate*100:.1f}%, tactical_cap_chk={t_rate*100:.1f}%, none={(href==0).mean()*100:.1f}%",
        flush=True,
    )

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
        ("B0_Std_MSE",               {"loss": "mse",    "chol": "unweighted", "prior": 2000.0}),
        ("B0_SGD_Only",              {"loss": "mse",    "chol": "none"}),
        ("M1_RatVal_Only",           {"loss": "ratfc",  "rat_c": 1.2, "ref_mode": "none",  "chol": "unweighted", "prior": 2000.0}),
        ("M2_Fisher_Only",           {"loss": "fisher", "ref_mode": "none",  "chol": "unweighted", "prior": 2000.0}),
        ("M3_RatFC_AllRef",          {"loss": "ratfc",  "rat_c": 1.2, "alpha_ref": 0.75, "ref_mode": "all",   "chol": "unweighted", "prior": 2000.0}),
        ("M4_RatFC_QuietRef",        {"loss": "ratfc",  "rat_c": 1.2, "alpha_ref": 0.75, "ref_mode": "quiet", "chol": "unweighted", "prior": 2000.0}),
        ("M5_RatFC_QuietRef_NoChol", {"loss": "ratfc",  "rat_c": 1.2, "alpha_ref": 0.75, "ref_mode": "quiet", "chol": "none"}),
        ("M6_FisherJoint_QuietRef",  {"loss": "fisher", "alpha_ref": 0.75, "ref_mode": "quiet", "chol": "fisher", "prior": 2000.0}),
        ("M7_RatFC_QuietRef_FishCh", {"loss": "ratfc",  "rat_c": 1.2, "alpha_ref": 0.75, "ref_mode": "quiet", "chol": "fisher", "prior": 2000.0}),
        ("M8_RatFC_c25_Quiet_Fish",  {"loss": "ratfc",  "rat_c": 2.5, "alpha_ref": 0.75, "ref_mode": "quiet", "chol": "fisher", "prior": 2000.0}),
    ]

    models = {}
    results = {}
    for name, cfg in arms:
        mdl, meta = run_arm(lib, cache, cfg, seed=4601)
        models[name] = mdl
        results[name] = {"cfg": cfg, "train": meta}
        print(
            f"  [Train {name:25s}] {meta['train_sec']:4.1f}s | val_mse={meta['val_mse']:.5f} | "
            f"w_norm={meta['sgd_w_norm']:.2f}->{meta['final_w_norm']:.2f} (max={meta['max_w']:.3f}) | PV5={meta['pv5']}",
            flush=True,
        )

    print("\n--- 200-Game Paired H2H vs B0_Std_MSE (d=5+q5, 22k nodes/mv, 100 openings x 2) ---", flush=True)
    base = models["B0_Std_MSE"]
    for name, _ in arms:
        if name == "B0_Std_MSE":
            continue
        r = h2h_v14(lib, models[name], base, fens, depth=5, qdepth=5, node_limit=22000)
        results[name]["h2h_vs_B0"] = r
        print(
            f"  {name:25s} vs B0_Std_MSE: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
            f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | z={r['z']:+5.2f} "
            f"(p={r['p_val']:.2e}) | Ptnml={r['ptnml']} | {r['sec']:.1f}s",
            flush=True,
        )

    out_p = ROOT / "results" / "exp_h46a_v14_equation_lab.json"
    out_p.write_text(json.dumps({
        "dataset": dg,
        "ref_breakdown": {"quiet_pct": round(q_rate * 100, 2), "tactical_pct": round(t_rate * 100, 2)},
        "results": results,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

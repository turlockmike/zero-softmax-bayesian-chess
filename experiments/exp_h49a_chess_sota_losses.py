"""
H49a: Head-to-Head SOTA Value Loss Benchmark on V14 HalfKAv2_hm 1024 (3 Seeds)
==============================================================================
Compares our single-equation, zero-softmax Rational Gauss-Newton loss
`RatGN (c=2.0)` directly against standard and SOTA RL / chess value losses on
exact shared G2 NNUE-generated quiet self-play datasets (~200k pos per seed,
3 independent seeds: 801, 802, 803; pure zero-knowledge bootstrap from W8 = 0).

Pipeline per seed:
  1. Stage-0 zero-knowledge bootstrap (W8 = 0 -> linear checkmate discovery).
  2. G1 self-play (2,560 games, d=5+q5 quiet, gamma=0.992, td_lambda=0.92),
     followed by a neutral G1 NNUE (`B0_MSE`) so no candidate loss gets a
     data-generation advantage.
  3. ONE shared G2 quiet dataset (3,072 games, d=5+q5 quiet, gamma=0.992,
     td_lambda=0.85, ~200k positions) extracted once and shared identically
     across all 7 candidate methods.

7 Candidate Value Loss Methods (8 epochs, AdamW lr=8e-4, bs=4096, drop_p=0.18,
constant prior hkp_prior=2000.0):
  1. B0_MSE          : Standard unweighted MSE (f - y)^2 + unweighted 8-bucket
                       Cholesky posterior.
  2. Huber_d015      : Smooth Huber loss (delta = 0.15, ~3 pawns, 2x-scaled for
                       unit small-error curvature matching MSE) + unweighted
                       Cholesky.
  3. Sigmoid_WDL     : Stockfish-style WDL MSE in sigmoid space sig(u / k) with
                       scale-matched k = sigma_v / 1.5, unit-curvature
                       normalized by E[(sig'(v/k) / k)^2] + exact Laplace /
                       Gauss-Newton Cholesky weighted by sig'(v/k)^2.
  4. Symlog_GN       : DreamerV3 symlog(u) = sign(u) * log(1 + c_s * |u| / sigma_v)
                       (c_s = 2.0, exact analytical derivative at u=0, unit-
                       curvature normalized by E[symlog'(v)^2]) + exact
                       Gauss-Newton Cholesky weighted by symlog'(v)^2 / g_bar.
  5. HL_Gauss_51     : Farebrother et al. (ICML 2024, "Stop Regressing") 51-bin
                       categorical softmax cross-entropy over [-1.0, +1.0] with
                       Gaussian target smoothing (sigma_bin = 0.75 * bin_width)
                       using an 8-bucket 51-bin head (8, 51, 522) + bias (8, 51)
                       trained via AdamW.
                       Fair V14 C++ Export: After evaluating the 51-bin softmax
                       head's direct validation MSE (`hl_head_val_mse`), we
                       project HL-Gauss's predicted expected values
                       `E_HL[y|x] = sum_k p_k * center_k` on the training set
                       into the exact 8-bucket antisymmetric Cholesky head `W8`
                       (z -> E_HL[y|x]) so the exact learned HalfKAv2
                       representation and HL-Gauss value calibration run in the
                       identical V14 C++ search engine with zero speed penalty
                       (also logging projection RMSE and R^2 on validation).
  6. RatGN_c20       : Single-fraction Rational Gauss-Newton
                       E[(psi(f) - psi(y))^2] / E[psi'(v)^2] with
                       psi(u) = u / (1 + 2.0 * |u| / sigma_v) + exact
                       Gauss-Newton Cholesky weighted by psi'(v)^2 / g_bar.
  7. RatGN_SkipEasy50: Identical RatGN_c20 objective, but on every minibatch
                       skips forward + backward on the 50% of examples with the
                       smallest decision sensitivity psi'(v_i)^2 (backprop ONLY
                       on the top-50% highest-sensitivity examples!) + exact
                       Gauss-Newton Cholesky, logging exact GPU SGD seconds and
                       the fraction of total Fisher/GN curvature retained.

Evaluation:
  - 200-game paired OpenMP H2H (d=5+q5, 22k nodes, 100 openings x 2 colors) for
    all 6 non-baseline methods vs B0_MSE AND all 5 other non-baseline methods
    vs RatGN_c20 (600 paired games per pairing pooled across 3 seeds).
  - On Seed 801, exports .bv14 weights for B0_MSE, Sigmoid_WDL, Symlog_GN,
    HL_Gauss_51, RatGN_c20, and RatGN_SkipEasy50 to `experiments/h49a_bins/`
    and optionally runs strict 1T vs 1T fastchess (5+0.05s, Hash=64, 40g) vs
    Stockfish 19 UCI_Elo=2400 when FASTCHESS_PATH & STOCKFISH_PATH are set.
"""

import argparse
import ctypes
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h46_zero_to_2400_proof import (
    V17_EXE,
    encode_z_with_mask,
    export_v14_state_to_bv14,
    forward_with_mask,
    generate_rich_v14,
    load_cpp_v14_lab,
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

BIN_DIR = EXP_DIR / "h49a_bins"
RES_PATH = ROOT / "results" / "exp_h49a_chess_sota_losses.json"

CANDIDATE_ARMS = [
    ("B0_MSE",           {"method": "mse"}),
    ("Huber_d015",       {"method": "huber", "delta": 0.15}),
    ("Sigmoid_WDL",      {"method": "sigmoid_wdl", "k_div": 1.5}),
    ("Symlog_GN",        {"method": "symlog_gn", "c_s": 2.0}),
    ("HL_Gauss_51",      {"method": "hl_gauss", "n_bins": 51, "sigma_ratio": 0.75}),
    ("RatGN_c20",        {"method": "ratgn", "rat_c": 2.0}),
    ("RatGN_SkipEasy50", {"method": "ratgn_skip50", "rat_c": 2.0, "keep_frac": 0.50}),
]

SF_EXPORT_ARMS = (
    "B0_MSE",
    "Sigmoid_WDL",
    "Symlog_GN",
    "HL_Gauss_51",
    "RatGN_c20",
    "RatGN_SkipEasy50",
)


class _ExactSymlogFn(torch.autograd.Function):
    """
    Smooth DreamerV3 symlog(u) = sign(u) * log(1 + scale * |u|) with exact
    analytical derivative scale / (1 + scale * |u|) everywhere (including u = 0,
    where naive torch.sign(0) * torch.log1p(scale * torch.abs(0)) would yield a
    zero subgradient on step 0 when out_w is zero-initialized).
    """

    @staticmethod
    def forward(ctx, u: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        ctx.save_for_backward(u)
        return torch.sign(u) * torch.log1p(ctx.scale * torch.abs(u))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (u,) = ctx.saved_tensors
        deriv = ctx.scale / (1.0 + ctx.scale * torch.abs(u))
        return grad_out * deriv, None


def exact_symlog(u: torch.Tensor, scale: float) -> torch.Tensor:
    return _ExactSymlogFn.apply(u, scale)


def _gpu_sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def _hl_forward_logits(feat: torch.Tensor, bk: torch.Tensor,
                       hl_w: torch.Tensor, hl_b: torch.Tensor) -> torch.Tensor:
    """Compute [B, K] bucketed categorical logits via 8 small GEMMs (low VRAM)."""
    logits = torch.empty((feat.shape[0], hl_w.shape[1]), device=feat.device, dtype=feat.dtype)
    for b in range(N_BUCKETS):
        m = (bk == b)
        if m.any():
            logits[m] = feat[m] @ hl_w[b].T + hl_b[b]
    return logits


def _hl_gauss_targets(y_batch: torch.Tensor, edges: torch.Tensor,
                      sigma_bin: float, v_min: float = -1.0, v_max: float = 1.0) -> torch.Tensor:
    """Exact Farebrother et al. (ICML 2024) HL-Gauss truncated Gaussian CDF bin targets."""
    yc = torch.clamp(y_batch, v_min, v_max).unsqueeze(1)
    inv_denom = 1.0 / (math.sqrt(2.0) * sigma_bin)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - yc) * inv_denom))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


@torch.no_grad()
def _eval_chol_val(net: HalfKAv2PairwiseNNUE, W8: torch.Tensor, va: tuple,
                   y_va: np.ndarray, vpv_va: np.ndarray, sigma_v: float):
    """Evaluate exported 8-bucket Cholesky head W8 on validation (overall & critical)."""
    net.eval()
    va_my, va_op, va_bk, va_ex10, va_tot7 = va
    n_val = len(y_va)
    preds = np.empty(n_val, dtype=np.float32)
    for j in range(0, n_val, 16384):
        im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        bk = va_bk[j:j + 16384].to(device=DEVICE)
        ex = va_ex10[j:j + 16384].to(device=DEVICE)
        t7 = va_tot7[j:j + 16384].to(device=DEVICE)
        z = net.encode_z(im, io)
        phi = torch.cat([z, ex, t7], dim=1)
        preds[j:j + 16384] = (phi * W8[bk]).sum(dim=1).cpu().numpy()

    diff_sq = (preds.astype(np.float64) - y_va.astype(np.float64)) ** 2
    val_mse = float(np.mean(diff_sq))
    crit_mask = np.abs(vpv_va) <= sigma_v
    val_mse_crit = float(np.mean(diff_sq[crit_mask])) if np.any(crit_mask) else val_mse
    return preds, val_mse, val_mse_crit


@torch.no_grad()
def _predict_hl_expected(net: HalfKAv2PairwiseNNUE, hl_w: torch.Tensor, hl_b: torch.Tensor,
                         centers: torch.Tensor, batch_tuple: tuple, n_items: int) -> np.ndarray:
    """Compute HL-Gauss 51-bin expected value E_HL[y|x] = sum_k p_k * center_k."""
    net.eval()
    b_my, b_op, b_bk, b_ex10 = batch_tuple[:4]
    out = np.empty(n_items, dtype=np.float32)
    for j in range(0, n_items, 16384):
        im = b_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        io = b_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
        bk = b_bk[j:j + 16384].to(device=DEVICE)
        ex = b_ex10[j:j + 16384].to(device=DEVICE)
        z = net.encode_z(im, io)
        feat = torch.cat([z, ex], dim=1)
        logits = _hl_forward_logits(feat, bk, hl_w, hl_b)
        probs = torch.softmax(logits, dim=-1)
        out[j:j + 16384] = (probs * centers).sum(dim=-1).cpu().numpy()
    return out


def train_sota_arm(lib, cache: dict, cfg: dict, seed: int, epochs: int = 8,
                   hkp_prior: float = 2000.0, drop_p: float = 0.18, bs: int = 4096):
    """Train one candidate loss arm on a shared extracted V14 dataset cache."""
    t_total0 = time.perf_counter()
    tr_my, tr_op, tr_bk, tr_ex10, tr_tot7 = cache["tr"]
    va = cache["va"]
    y_tr, y_va = cache["y_tr"], cache["y_va"]
    vpv_tr, vpv_va = cache["vpv_tr"], cache["vpv_va"]
    n_tr, n_val = len(y_tr), len(y_va)

    y_tr_t = torch.from_numpy(y_tr)
    vpv_f64 = vpv_tr.astype(np.float64)
    sigma_v = max(float(np.sqrt(np.mean(vpv_f64 ** 2))), 0.05)

    method = cfg["method"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    net = HalfKAv2PairwiseNNUE(use_factorizer=True, drop_p=drop_p).to(DEVICE)

    # Method-specific transforms, curvature normalizers, and Cholesky sample weights
    sample_w_np = None
    g_bar = 1.0
    extra_meta = {}

    hl_w = hl_b = hl_edges = hl_centers = None
    sigma_bin = 0.0

    if method == "mse":
        pass

    elif method == "huber":
        huber_delta = float(cfg.get("delta", 0.15))
        extra_meta["huber_delta"] = huber_delta

    elif method == "sigmoid_wdl":
        k_sig = sigma_v / float(cfg.get("k_div", 1.5))
        s_v = 1.0 / (1.0 + np.exp(-np.clip(vpv_f64 / k_sig, -40.0, 40.0)))
        sig_deriv_sq = ((s_v * (1.0 - s_v)) / k_sig) ** 2
        g_bar = max(float(np.mean(sig_deriv_sq)), 1e-12)
        sample_w_np = (sig_deriv_sq / g_bar).astype(np.float32)
        extra_meta["k_sig"] = round(k_sig, 5)

    elif method == "symlog_gn":
        c_s = float(cfg.get("c_s", 2.0))
        scale_s = c_s / sigma_v
        sym_deriv_sq = (scale_s / (1.0 + scale_s * np.abs(vpv_f64))) ** 2
        g_bar = max(float(np.mean(sym_deriv_sq)), 1e-12)
        sample_w_np = (sym_deriv_sq / g_bar).astype(np.float32)
        extra_meta["c_s"] = c_s

    elif method == "hl_gauss":
        n_bins = int(cfg.get("n_bins", 51))
        sigma_ratio = float(cfg.get("sigma_ratio", 0.75))
        bin_width = 2.0 / n_bins
        sigma_bin = sigma_ratio * bin_width
        hl_edges = torch.linspace(-1.0, 1.0, n_bins + 1, device=DEVICE, dtype=torch.float32)
        hl_centers = 0.5 * (hl_edges[:-1] + hl_edges[1:])
        hl_w = nn.Parameter(torch.zeros((N_BUCKETS, n_bins, HKP_PAIR + 10), device=DEVICE))
        hl_b = nn.Parameter(torch.zeros((N_BUCKETS, n_bins), device=DEVICE))
        extra_meta["n_bins"] = n_bins
        extra_meta["sigma_bin"] = round(sigma_bin, 6)

    elif method in ("ratgn", "ratgn_skip50"):
        rat_c = float(cfg.get("rat_c", 2.0))
        scale_c = rat_c / sigma_v
        psi_prime_sq = (1.0 + scale_c * np.abs(vpv_f64)) ** (-4.0)
        g_bar = max(float(np.mean(psi_prime_sq)), 1e-12)
        sample_w_np = (psi_prime_sq / g_bar).astype(np.float32)
        extra_meta["rat_c"] = rat_c
        if method == "ratgn_skip50":
            keep_frac = float(cfg.get("keep_frac", 0.50))
            w_gn_t = torch.from_numpy(sample_w_np)
            k_tot = max(1, int(round(n_tr * keep_frac)))
            top_part = np.partition(psi_prime_sq, n_tr - k_tot)[n_tr - k_tot:]
            g_bar_top = max(float(np.mean(top_part)), 1e-12)
            kept_mass = float(np.sum(top_part) / max(float(np.sum(psi_prime_sq)), 1e-12))
            extra_meta["keep_frac"] = keep_frac
            extra_meta["kept_fisher_mass_pct"] = round(kept_mass * 100.0, 2)
    else:
        raise ValueError(f"Unknown method: {method}")

    # Optimizer (identical AdamW groups across all 7 methods)
    if method == "hl_gauss":
        head_params = [net.b1, hl_w, hl_b]
    else:
        head_params = [net.b1, net.out_w]

    opt = torch.optim.AdamW([
        {"params": [net.emb.weight],        "lr": 8e-4,       "weight_decay": 8e-2},
        {"params": [net.emb_rank.weight],   "lr": 8e-4 * 1.2, "weight_decay": 8e-2 * 0.4},
        {"params": [net.emb_shared.weight], "lr": 8e-4 * 1.5, "weight_decay": 5.0e-3},
        {"params": head_params,             "lr": 8e-4 * 1.5, "weight_decay": 2.0e-3},
    ])
    all_opt_params = [p for g in opt.param_groups for p in g["params"]]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    keep_p = 1.0 - drop_p
    inv_keep = 1.0 / keep_p
    total_backprop_samples = 0

    _gpu_sync()
    t_sgd0 = time.perf_counter()

    for _ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, bs):
            idx = perm[j:j + bs]

            if method == "ratgn_skip50":
                k_keep = max(1, int(round(len(idx) * keep_frac)))
                _, top_rel = torch.topk(w_gn_t[idx], k_keep, sorted=False)
                idx_act = idx[top_rel]
            else:
                idx_act = idx

            total_backprop_samples += int(len(idx_act))
            im = tr_my[idx_act].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx_act].to(device=DEVICE, dtype=torch.long)
            bk = tr_bk[idx_act].to(device=DEVICE)
            ex = tr_ex10[idx_act].to(device=DEVICE)
            yb = y_tr_t[idx_act].to(device=DEVICE)
            dmask = (torch.rand((len(idx_act), HKP_PAIR), device=DEVICE) < keep_p).to(torch.float32) * inv_keep

            if method == "hl_gauss":
                z = encode_z_with_mask(net, im, io, dmask)
                feat = torch.cat([z, ex], dim=1)
                logits = _hl_forward_logits(feat, bk, hl_w, hl_b)
                target_probs = _hl_gauss_targets(yb, hl_edges, sigma_bin)
                log_probs = torch.log_softmax(logits, dim=-1)
                loss = -(target_probs * log_probs).sum(dim=-1).mean()
            else:
                pred = forward_with_mask(net, im, io, bk, ex, dmask)
                if method == "mse":
                    loss = ((pred - yb) ** 2).mean()
                elif method == "huber":
                    # 2x F.huber_loss matches exact small-residual curvature of (pred - y)^2
                    loss = 2.0 * F.huber_loss(pred, yb, reduction="mean", delta=huber_delta)
                elif method == "sigmoid_wdl":
                    pf = torch.sigmoid(pred / k_sig)
                    py = torch.sigmoid(yb / k_sig)
                    loss = ((pf - py) ** 2).mean() / g_bar
                elif method == "symlog_gn":
                    pf = exact_symlog(pred, scale_s)
                    py = exact_symlog(yb, scale_s)
                    loss = ((pf - py) ** 2).mean() / g_bar
                elif method == "ratgn":
                    pf = pred / (1.0 + scale_c * torch.abs(pred))
                    py = yb / (1.0 + scale_c * torch.abs(yb))
                    loss = ((pf - py) ** 2).mean() / g_bar
                elif method == "ratgn_skip50":
                    pf = pred / (1.0 + scale_c * torch.abs(pred))
                    py = yb / (1.0 + scale_c * torch.abs(yb))
                    loss = ((pf - py) ** 2).mean() / g_bar_top

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_opt_params, 2.0)
            opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
                net.emb_rank.weight[8 * 11 * 64].zero_()
                net.emb_shared.weight[11 * 64].zero_()
        sched.step()

    _gpu_sync()
    sgd_gpu_sec = time.perf_counter() - t_sgd0

    # Exact 8-bucket Cholesky posterior solve
    net.eval()
    t_chol0 = time.perf_counter()
    hl_va_pred = None
    if method == "hl_gauss":
        # Direct validation evaluation of the 51-bin softmax categorical head
        hl_va_pred = _predict_hl_expected(net, hl_w, hl_b, hl_centers, va, n_val)
        hl_diff_sq = (hl_va_pred.astype(np.float64) - y_va.astype(np.float64)) ** 2
        extra_meta["hl_head_val_mse"] = round(float(np.mean(hl_diff_sq)), 6)
        crit_m = np.abs(vpv_va) <= sigma_v
        extra_meta["hl_head_val_mse_crit"] = round(
            float(np.mean(hl_diff_sq[crit_m])) if np.any(crit_m) else float(np.mean(hl_diff_sq)), 6
        )
        # Project HL-Gauss predicted expected values E_HL[y|x] into the exact 8-bucket V14 head W8
        y_chol_target = _predict_hl_expected(net, hl_w, hl_b, hl_centers, cache["tr"], n_tr)
        W8, S8 = solve_8bucket_cholesky_weighted(
            net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_chol_target,
            sample_w=None, hkp_prior=hkp_prior,
        )
    else:
        W8, S8 = solve_8bucket_cholesky_weighted(
            net, tr_my, tr_op, tr_bk, tr_ex10, tr_tot7, y_tr,
            sample_w=sample_w_np, hkp_prior=hkp_prior,
        )
    _gpu_sync()
    chol_sec = time.perf_counter() - t_chol0

    chol_va_pred, val_mse, val_mse_crit = _eval_chol_val(net, W8, va, y_va, vpv_va, sigma_v)
    if hl_va_pred is not None:
        proj_diff = chol_va_pred.astype(np.float64) - hl_va_pred.astype(np.float64)
        hl_var = max(float(np.var(hl_va_pred.astype(np.float64))), 1e-12)
        extra_meta["hl_proj_rmse"] = round(float(np.sqrt(np.mean(proj_diff ** 2))), 6)
        extra_meta["hl_proj_r2"] = round(1.0 - float(np.mean(proj_diff ** 2)) / hl_var, 5)

    # Diagonal epistemic variance & purely emergent marginal piece values
    bs_np = S8.detach().cpu().numpy()
    dv = np.zeros((6, 64), dtype=np.float32)
    for p in range(6):
        dv[p, :] = float(np.mean([bs_np[bk_i, HKP_PAIR + p, HKP_PAIR + p] for bk_i in range(N_BUCKETS)]))
    pv_tmp = np.array([0.04, 0.12, 0.14, 0.21, 0.37, 0.0], dtype=np.float32)
    sync_v14_weights(lib, net, W8, S8, dv, pv_tmp)
    pv6 = measure_marginal_emergent_pv(lib)
    sync_v14_weights(lib, net, W8, S8, dv, pv6)

    mdl = pack_v14_model(net, W8, S8, dv, pv6)
    meta = {
        "sgd_gpu_sec": round(sgd_gpu_sec, 2),
        "chol_sec": round(chol_sec, 2),
        "total_train_sec": round(time.perf_counter() - t_total0, 2),
        "backprop_samples": total_backprop_samples,
        "sigma_v": round(sigma_v, 4),
        "g_bar": round(g_bar, 6),
        "val_mse": round(val_mse, 6),
        "val_mse_crit": round(val_mse_crit, 6),
        "final_w_norm": round(float(W8[:, :HKP_PAIR].norm().item()), 2),
        "pv5": [round(float(x), 4) for x in pv6[:5]],
        **extra_meta,
    }
    return net, W8, S8, dv, pv6, mdl, meta


def pool_h2h_matches(matches: list[dict]) -> dict:
    """Pool paired OpenMP H2H matches across seeds using exact pentanomial variance."""
    w = sum(m["wins"] for m in matches)
    d = sum(m["draws"] for m in matches)
    l = sum(m["losses"] for m in matches)
    cd = sum(m.get("cap_draws", 0) for m in matches)
    ptnml = [sum(m["ptnml"][i] for m in matches) for i in range(5)]
    n = w + d + l
    sc = (w + 0.5 * d) / max(1, n)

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
    seed_elos = [m["elo"] for m in matches]
    return {
        "games": n,
        "wins": w,
        "draws": d,
        "losses": l,
        "cap_draws": cd,
        "score_pct": round(sc * 100.0, 2),
        "elo": round(elo, 1),
        "ci95": round(elo_ci, 1),
        "z": round(z, 2),
        "p_val": float(f"{p_val:.3e}"),
        "ptnml": ptnml,
        "per_seed_elos": seed_elos,
        "mean_seed_elo": round(float(np.mean(seed_elos)), 1),
        "std_seed_elo": round(float(np.std(seed_elos)), 1),
    }


def build_pooled_summary(seed_records: list[dict]) -> dict:
    """Aggregate 3-seed training metrics and pooled pentanomial H2H tables."""
    summary = {}
    for name, _ in CANDIDATE_ARMS:
        t_recs = [sr["arms"][name]["train"] for sr in seed_records]
        entry = {
            "mean_sgd_gpu_sec": round(float(np.mean([r["sgd_gpu_sec"] for r in t_recs])), 2),
            "mean_total_train_sec": round(float(np.mean([r["total_train_sec"] for r in t_recs])), 2),
            "mean_val_mse": round(float(np.mean([r["val_mse"] for r in t_recs])), 6),
            "mean_val_mse_crit": round(float(np.mean([r["val_mse_crit"] for r in t_recs])), 6),
        }
        if "hl_head_val_mse" in t_recs[0]:
            entry["mean_hl_head_val_mse"] = round(float(np.mean([r["hl_head_val_mse"] for r in t_recs])), 6)
            entry["mean_hl_proj_rmse"] = round(float(np.mean([r["hl_proj_rmse"] for r in t_recs])), 6)
            entry["mean_hl_proj_r2"] = round(float(np.mean([r["hl_proj_r2"] for r in t_recs])), 5)
        if "kept_fisher_mass_pct" in t_recs[0]:
            entry["mean_kept_fisher_mass_pct"] = round(
                float(np.mean([r["kept_fisher_mass_pct"] for r in t_recs])), 2
            )
        if name != "B0_MSE":
            m_b0 = [sr["arms"][name]["h2h_vs_B0"] for sr in seed_records]
            entry["pooled_vs_B0"] = pool_h2h_matches(m_b0)
        if name not in ("B0_MSE", "RatGN_c20"):
            m_rg = [sr["arms"][name]["h2h_vs_RatGN"] for sr in seed_records]
            entry["pooled_vs_RatGN"] = pool_h2h_matches(m_rg)
        summary[name] = entry
    return summary


def build_cache(lib, data: dict) -> dict:
    n_all = len(data["y"])
    n_val = max(4096, int(0.10 * n_all))
    n_tr = n_all - n_val
    tr = extract_v14_batch(lib, data["bb"][:n_tr], data["mt"][:n_tr])
    va = extract_v14_batch(lib, data["bb"][n_tr:], data["mt"][n_tr:])
    return {
        "tr": tr,
        "va": va,
        "y_tr": data["y"][:n_tr],
        "y_va": data["y"][n_tr:],
        "vpv_tr": data["vpv"][:n_tr],
        "vpv_va": data["vpv"][n_tr:],
    }


def run_seed(lib, seed: int, fens: list[str], args, do_sf: bool) -> dict:
    t_seed0 = time.perf_counter()
    print(f"\n======================================================================", flush=True)
    print(f"H49a SEED {seed}: Stage-0 -> G1 ({args.g1_games}g) -> Neutral G1 Net -> Shared G2 ({args.g2_games}g)", flush=True)
    print(f"======================================================================", flush=True)

    # 1. Stage-0 pure zero-knowledge bootstrap (W8 = 0 -> linear)
    W0, S0, _, _, s0_sec = run_stage0_zero_bootstrap(lib, seed)
    sync_linear_v14(lib, W0, S0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(0.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    # 2. G1 quiet self-play & neutral G1 NNUE (B0_MSE)
    d1, dg1 = generate_rich_v14(
        lib, args.g1_games, 5, 5, 18000, 140, 0.12, 0.12, 6, 0.10, 1,
        seed * 10000 + 1000, gamma=0.992, td_lambda=0.92,
    )
    print(
        f"  [Seed {seed} G1 Datagen] {dg1['n_pos']:,} quiet pos from {dg1['n_games']}g | "
        f"mates={dg1['mates']} ({dg1['mate_rate']*100:.1f}%) | {dg1['elapsed_sec']:.1f}s",
        flush=True,
    )
    cache_g1 = build_cache(lib, d1)
    net1, W8_1, S8_1, dv1, pv1, _, g1_meta = train_sota_arm(
        lib, cache_g1, {"method": "mse"}, seed=seed * 10 + 1, epochs=args.epochs,
    )
    print(
        f"  [Seed {seed} G1 Neutral B0_MSE] sgd={g1_meta['sgd_gpu_sec']:.2f}s | "
        f"val_mse={g1_meta['val_mse']:.6f} | PV5={g1_meta['pv5']}",
        flush=True,
    )

    # 3. Shared G2 NNUE-generated quiet dataset (~200k pos)
    sync_v14_weights(lib, net1, W8_1, S8_1, dv1, pv1)
    lib.set_ulmr_config(1, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
    lib.set_urfp_config(0, ctypes.c_float(0.000017), ctypes.c_float(0.000018))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))
    d2, dg2 = generate_rich_v14(
        lib, args.g2_games, 5, 5, 22000, 145, 0.10, 0.12, 6, 0.10, 1,
        seed * 10000 + 2000, gamma=0.992, td_lambda=0.85,
    )
    del net1, W8_1, S8_1, cache_g1, d1
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    cache_g2 = build_cache(lib, d2)
    n_tr_g2, n_va_g2 = len(cache_g2["y_tr"]), len(cache_g2["y_va"])
    print(
        f"  [Seed {seed} Shared G2 Datagen] {dg2['n_pos']:,} quiet pos ({n_tr_g2:,} tr / {n_va_g2:,} val) "
        f"from {dg2['n_games']}g | mates={dg2['mates']} ({dg2['mate_rate']*100:.1f}%) | {dg2['elapsed_sec']:.1f}s",
        flush=True,
    )
    del d2

    # 4. Train all 7 SOTA candidate loss methods on the EXACT SAME G2 dataset
    mdls = {}
    arms_res = {}
    exported_bins = {}
    if seed == 801:
        BIN_DIR.mkdir(parents=True, exist_ok=True)

    print(f"  --- Seed {seed}: Training 7 Candidate Losses on Shared G2 ---", flush=True)
    for name, cfg in CANDIDATE_ARMS:
        net, W8, S8, dv, pv6, mdl, meta = train_sota_arm(
            lib, cache_g2, cfg, seed=seed * 10 + 2, epochs=args.epochs,
        )
        mdls[name] = mdl
        arms_res[name] = {"cfg": cfg, "train": meta}

        if seed == 801 and name in SF_EXPORT_ARMS:
            bp = BIN_DIR / f"h49a_s{seed}_{name}.bv14"
            export_v14_state_to_bv14(net, W8, dv, pv6, bp)
            exported_bins[name] = bp
            arms_res[name]["bv14_relpath"] = str(bp.relative_to(ROOT).as_posix())

        extra_str = ""
        if "hl_head_val_mse" in meta:
            extra_str = (
                f" | hl_mse={meta['hl_head_val_mse']:.6f} "
                f"proj_rmse={meta['hl_proj_rmse']:.5f} R2={meta['hl_proj_r2']:.4f}"
            )
        elif "kept_fisher_mass_pct" in meta:
            extra_str = f" | kept_GN_mass={meta['kept_fisher_mass_pct']:.1f}%"

        print(
            f"  [Train {name:16s}] sgd={meta['sgd_gpu_sec']:5.2f}s (tot={meta['total_train_sec']:5.2f}s) | "
            f"val_mse={meta['val_mse']:.6f} (crit={meta['val_mse_crit']:.6f}) | "
            f"w_norm={meta['final_w_norm']:5.2f}{extra_str}",
            flush=True,
        )
        del net, W8, S8
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    del cache_g2

    # 5. 200-game paired OpenMP H2H (d=5+q5, 22k nodes) vs B0_MSE and vs RatGN_c20
    base_mdl = mdls["B0_MSE"]
    ratgn_mdl = mdls["RatGN_c20"]

    print(f"  --- Seed {seed}: 200g Paired H2H vs B0_MSE (d=5+q5, 22k nds) ---", flush=True)
    for name, _ in CANDIDATE_ARMS:
        if name == "B0_MSE":
            continue
        r = h2h_v14(lib, mdls[name], base_mdl, fens, depth=5, qdepth=5, node_limit=22000)
        arms_res[name]["h2h_vs_B0"] = r
        print(
            f"  {name:16s} vs B0_MSE   : {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
            f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | "
            f"z={r['z']:+5.2f} (p={r['p_val']:.2e}) | Ptnml={r['ptnml']} | {r['sec']:.1f}s",
            flush=True,
        )

    print(f"  --- Seed {seed}: 200g Paired H2H vs RatGN_c20 (d=5+q5, 22k nds) ---", flush=True)
    for name, _ in CANDIDATE_ARMS:
        if name in ("B0_MSE", "RatGN_c20"):
            continue
        r = h2h_v14(lib, mdls[name], ratgn_mdl, fens, depth=5, qdepth=5, node_limit=22000)
        arms_res[name]["h2h_vs_RatGN"] = r
        print(
            f"  {name:16s} vs RatGN_c20: {r['wins']:3d}W-{r['draws']:2d}D-{r['losses']:3d}L "
            f"({r['score_pct']:5.2f}%) | Elo={r['elo']:+6.1f} +/- {r['ci95']:4.1f} | "
            f"z={r['z']:+5.2f} (p={r['p_val']:.2e}) | Ptnml={r['ptnml']} | {r['sec']:.1f}s",
            flush=True,
        )

    # 6. Optional strict 1T vs 1T fastchess vs SF19 2400 on Seed 801
    sf_results = {}
    if seed == 801 and do_sf:
        if not Path(V17_EXE).is_file():
            print(f"  [Seed 801 SF19] Skipping fastchess: V17 engine not found at {V17_EXE}", flush=True)
        else:
            print(
                f"  --- Seed 801: 1T vs 1T fastchess vs SF19 {args.sf_elo} "
                f"(5+0.05s, Hash=64, {args.sf_rounds * 2}g) ---",
                flush=True,
            )
            for name in SF_EXPORT_ARMS:
                bp = exported_bins[name]
                sf_r = run_fastchess_vs_sf(
                    bp, f"h49a_s{seed}_{name}", args.sf_elo,
                    rounds=args.sf_rounds, concurrency=args.sf_concurrency,
                )
                arms_res[name][f"sf19_{args.sf_elo}"] = sf_r
                sf_results[name] = sf_r

    return {
        "seed": seed,
        "stage0_sec": round(s0_sec, 2),
        "g1_datagen": dg1,
        "g1_neutral_b0": g1_meta,
        "g2_datagen": dg2,
        "g2_n_tr": n_tr_g2,
        "g2_n_val": n_va_g2,
        "arms": arms_res,
        "sf19_benchmark": sf_results,
        "seed_elapsed_sec": round(time.perf_counter() - t_seed0, 1),
    }


def parse_args():
    p = argparse.ArgumentParser(description="H49a: 3-seed SOTA Value Loss Benchmark on V14 HalfKAv2_hm 1024")
    p.add_argument("--seeds", type=str, default="801,802,803", help="Comma-separated random seeds")
    p.add_argument("--g1-games", type=int, default=2560, help="Number of G1 bootstrap games")
    p.add_argument("--g2-games", type=int, default=3072, help="Number of shared G2 games (~200k quiet pos)")
    p.add_argument("--epochs", type=int, default=8, help="AdamW training epochs per arm")
    p.add_argument("--sf-elo", type=int, default=2400, help="Stockfish 19 UCI_Elo target on Seed 801")
    p.add_argument("--sf-rounds", type=int, default=20, help="fastchess rounds (2 games per round -> 40g)")
    p.add_argument("--sf-concurrency", type=int, default=4, help="fastchess concurrent 1T vs 1T games")
    p.add_argument(
        "--run-sf",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run strict 1T vs 1T fastchess vs SF19 on Seed 801 (default: True iff FASTCHESS_PATH & STOCKFISH_PATH are set)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    env_sf_ready = bool(os.environ.get("FASTCHESS_PATH") and os.environ.get("STOCKFISH_PATH"))
    do_sf = env_sf_ready if args.run_sf is None else bool(args.run_sf)

    print(
        f"H49a Chess SOTA Value Loss Benchmark | device={DEVICE} | seeds={seeds} | "
        f"G1={args.g1_games}g G2={args.g2_games}g | epochs={args.epochs} | run_sf={do_sf}",
        flush=True,
    )

    lib = load_cpp_v14_lab()
    bind_h2h_v14(lib)
    fens = build_100_opening_fens()

    RES_PATH.parent.mkdir(parents=True, exist_ok=True)
    seed_records = []
    t_all0 = time.perf_counter()

    for sd in seeds:
        rec = run_seed(lib, sd, fens, args, do_sf=do_sf)
        seed_records.append(rec)
        # Incremental checkpoint save after each seed
        pooled_so_far = build_pooled_summary(seed_records)
        payload = {
            "config": {
                "seeds": seeds,
                "completed_seeds": [r["seed"] for r in seed_records],
                "g1_games": args.g1_games,
                "g2_games": args.g2_games,
                "epochs": args.epochs,
                "batch_size": 4096,
                "drop_p": 0.18,
                "hkp_prior": 2000.0,
                "run_sf": do_sf,
                "sf_elo": args.sf_elo,
                "sf_rounds": args.sf_rounds,
            },
            "seeds": seed_records,
            "pooled_summary": pooled_so_far,
            "total_elapsed_sec": round(time.perf_counter() - t_all0, 1),
        }
        RES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print final pooled summary table
    pooled = build_pooled_summary(seed_records)
    print("\n======================================================================", flush=True)
    print(f"H49a POOLED {len(seed_records)}-SEED SUMMARY ({len(seed_records) * 200}g paired H2H per matchup)", flush=True)
    print("======================================================================", flush=True)
    for name, _ in CANDIDATE_ARMS:
        s = pooled[name]
        vs_b0 = ""
        if "pooled_vs_B0" in s:
            r = s["pooled_vs_B0"]
            vs_b0 = f" | vs B0: {r['elo']:+6.1f} +/- {r['ci95']:4.1f} (z={r['z']:+5.2f}, p={r['p_val']:.1e})"
        vs_rg = ""
        if "pooled_vs_RatGN" in s:
            r = s["pooled_vs_RatGN"]
            vs_rg = f" | vs RatGN: {r['elo']:+6.1f} +/- {r['ci95']:4.1f} (z={r['z']:+5.2f})"
        print(
            f"  {name:16s} | sgd={s['mean_sgd_gpu_sec']:5.2f}s | val_mse={s['mean_val_mse']:.6f}{vs_b0}{vs_rg}",
            flush=True,
        )
    print(f"\nSaved -> {RES_PATH}", flush=True)


if __name__ == "__main__":
    main()

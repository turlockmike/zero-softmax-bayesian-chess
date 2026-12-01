"""
Experiment H11: Bayesian Surprise / Epistemic Weighting for HalfKP Residual Training
====================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

Controlled 4-Arm A/B on the EXACT SAME leak-free game-split dataset (tmp_h15_d5_dataset.npz,
identical 90/10 train/val game split, identical random seed, identical HalfKP 256-unit SCReLU
architecture, identical epoch budget, evaluated by EXACT post-Cholesky 1070x1070 unseen Val MSE!):

  1. uniform          : Standard V11.2 uniform MSE (baseline)
  2. surprise_up      : Bayesian surprise weighting w_i = clip(|y - mu| / sqrt(obs_var + sigma^2), 0.3, 2.5)
  3. epistemic_sigma  : Pure epistemic uncertainty weighting w_i = clip(sigma_i / mean_sigma, 0.4, 2.5)
  4. student_t_down   : Robust Bayesian Student-t precision weighting w_i = 1 / (1 + z_i^2 / nu) (nu=4)
                        (downweights noisy blunder/draw outliers instead of chasing them!)
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from chess_v11_nnue import (
    DEVICE,
    F_DIM,
    HKP_H1,
    HKP_IN,
    LIN_DIM,
    ExactBayesianHead846 as ExactBayesianHead1070,
    HalfKPResidualNNUE,
    extract_v11_lin_and_hkp,
    load_cpp_v11,
)


@torch.no_grad()
def fit_linear_anchor_and_uncertainty(lib, bb_tr, mt_tr, y_tr, obs_var: float = 0.14):
    """Exact 814x814 linear Cholesky posterior on train split -> returns anchor w, Sigma."""
    n = len(y_tr)
    inv_v = 1.0 / obs_var
    gram = torch.zeros((814, 814), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((814,), device=DEVICE, dtype=torch.float64)
    for j in range(0, n, 16384):
        lin, tot7, _, _ = extract_v11_lin_and_hkp(lib, bb_tr[j:j + 16384], mt_tr[j:j + 16384])
        phi = torch.cat([lin, tot7], dim=1).to(torch.float64)
        yb = torch.from_numpy(y_tr[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        gram += phi.T @ phi
        rhs += phi.T @ yb

    scale = max(1.0, float(n) * inv_v)
    prior64 = torch.full((814,), 0.035 * scale, device=DEVICE, dtype=torch.float64)
    prior64[384:768] = 0.050 * scale
    prior64[768:774] = 1.0
    prior64[774:780] = 0.030 * scale
    prior64[780:807] = 0.002 * scale
    prior64[799:803] = 0.010 * scale
    prior64[807:814] = 0.5

    lam64 = torch.diag(prior64) + inv_v * gram
    eta64 = inv_v * rhs
    L = torch.linalg.cholesky(lam64 + 1e-6 * torch.eye(814, device=DEVICE, dtype=torch.float64))
    sig64 = torch.cholesky_inverse(L)
    w64 = torch.cholesky_solve(eta64.unsqueeze(-1), L).squeeze(-1)
    w64[807:814] = 0.0
    return w64.to(torch.float32), sig64.to(torch.float32)


def preextract_all(lib, bb, mt, y, w_lin, sig_lin):
    """Pre-extract sparse HalfKP indices, linear predictions mu_lin, and exact sigma_lin on GPU."""
    n = len(y)
    idx_my = torch.empty((n, 32), dtype=torch.int32)
    idx_op = torch.empty((n, 32), dtype=torch.int32)
    mu_lin = torch.empty((n,), dtype=torch.float32)
    sig_ep = torch.empty((n,), dtype=torch.float32)
    with torch.no_grad():
        for j in range(0, n, 16384):
            lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
            phi = torch.cat([lin, tot7], dim=1)
            mu = phi @ w_lin
            ev = ((phi @ sig_lin) * phi).sum(dim=1).clamp(min=1e-6).sqrt()
            idx_my[j:j + 16384] = im.cpu().to(torch.int32)
            idx_op[j:j + 16384] = io.cpu().to(torch.int32)
            mu_lin[j:j + 16384] = mu.cpu()
            sig_ep[j:j + 16384] = ev.cpu()
    return idx_my, idx_op, mu_lin, sig_ep


def train_and_eval_arm(lib, name: str, sample_weights: torch.Tensor,
                       tr_my, tr_op, tr_res, tr_y, tr_bb, tr_mt,
                       va_my, va_op, va_mu_lin, va_y, va_bb, va_mt,
                       epochs: int = 8, batch_size: int = 4096):
    torch.manual_seed(2026)
    np.random.seed(2026)

    net = HalfKPResidualNNUE().to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 8e-4, "weight_decay": 6e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 8e-4, "weight_decay": 3e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    n_tr = len(tr_y)
    n_va = len(va_y)
    va_y_t = torch.from_numpy(va_y).to(DEVICE)
    va_mu_t = va_mu_lin.to(DEVICE)
    base_val_mse = float(((va_mu_t - va_y_t) ** 2).mean().item())

    best_val_mse = base_val_mse
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_ep = 0
    ep_curve = []

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, batch_size):
            idx = perm[j:j + batch_size]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            rb = tr_res[idx].to(device=DEVICE)
            wb = sample_weights[idx].to(device=DEVICE)

            pred_r, _ = net(im, io)
            loss = (wb * (pred_r - rb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
        sched.step()

        # Unseen Val MSE (always unweighted true MSE!)
        net.eval()
        se_sum = 0.0
        with torch.no_grad():
            for j in range(0, n_va, 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                pr, _ = net(im, io)
                se_sum += float(((va_mu_t[j:j + 16384] + pr - va_y_t[j:j + 16384]) ** 2).sum().item())
        val_mse = se_sum / n_va
        ep_curve.append(round(val_mse, 6))
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # Exact Post-Cholesky 1070x1070 Joint Refit & True Unseen Val MSE!
    head = ExactBayesianHead1070(obs_var=0.14)
    head.exact_refit(lib, net, True, tr_bb, tr_mt, tr_y)

    se_chol = 0.0
    with torch.no_grad():
        for j in range(0, n_va, 16384):
            lin, tot7, im, io = extract_v11_lin_and_hkp(lib, va_bb[j:j + 16384], va_mt[j:j + 16384])
            z = net.encode_z(im, io)
            phi = torch.cat([lin, z, tot7], dim=1)
            mu = phi @ head.w
            se_chol += float(((mu - va_y_t[j:j + 16384]) ** 2).sum().item())
    chol_val_mse = se_chol / n_va
    sgd_gain = (base_val_mse - best_val_mse) / base_val_mse * 100.0
    chol_gain = (base_val_mse - chol_val_mse) / base_val_mse * 100.0
    el = time.perf_counter() - t0
    print(
        f"  [H11 {name:16s}] ({el:4.1f}s) | Best SGD Val MSE={best_val_mse:.6f} ({sgd_gain:+.2f}%, ep={best_ep}) | "
        f"Exact 1070x1070 Cholesky Val MSE={chol_val_mse:.6f} ({chol_gain:+.2f}%)",
        flush=True,
    )
    return {
        "name": name,
        "base_val_mse": round(base_val_mse, 6),
        "best_sgd_val_mse": round(best_val_mse, 6),
        "sgd_gain_pct": round(sgd_gain, 3),
        "best_ep": best_ep,
        "cholesky_val_mse": round(chol_val_mse, 6),
        "cholesky_gain_pct": round(chol_gain, 3),
        "ep_curve": ep_curve,
    }


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v11(work_dir)
    ds_path = work_dir / "tmp_h15_d5_dataset.npz"
    assert ds_path.is_file(), f"Run exp_h15_crp_habits.py first to create {ds_path}"
    z = np.load(ds_path)
    bb_tr, mt_tr, y_tr = z["bb_tr"], z["mt_tr"], z["y_tr"]
    bb_va, mt_va, y_va = z["bb_va"], z["mt_va"], z["y_va"]
    print(f"=== EXPERIMENT H11: BAYESIAN SURPRISE / EPISTEMIC REPLAY ({len(y_tr):,} train / {len(y_va):,} unseen val) ===", flush=True)

    w_lin, sig_lin = fit_linear_anchor_and_uncertainty(lib, bb_tr, mt_tr, y_tr)
    tr_my, tr_op, tr_mu_lin, tr_sig = preextract_all(lib, bb_tr, mt_tr, y_tr, w_lin, sig_lin)
    va_my, va_op, va_mu_lin, va_sig = preextract_all(lib, bb_va, mt_va, y_va, w_lin, sig_lin)

    tr_y_t = torch.from_numpy(y_tr)
    tr_res = tr_y_t - tr_mu_lin
    obs_var = 0.14
    z_surprise = tr_res.abs() / torch.sqrt(obs_var + tr_sig ** 2)

    # Construct 4 normalized Bayesian weighting schemes (all mean == 1.0!)
    w_uniform = torch.ones_like(tr_res)
    w_surprise_up = z_surprise.clamp(0.30, 2.50)
    w_surprise_up = w_surprise_up / w_surprise_up.mean()

    w_epistemic = (tr_sig / tr_sig.mean()).clamp(0.40, 2.50)
    w_epistemic = w_epistemic / w_epistemic.mean()

    # Robust Student-t (nu=4) precision weighting: downweights noisy draw/blunder outliers!
    w_student_t = 1.0 / (1.0 + (z_surprise ** 2) / 4.0)
    w_student_t = w_student_t / w_student_t.mean()

    print(
        f"  Stats: mean|res|={tr_res.abs().mean():.4f} | mean_sigma={tr_sig.mean():.4f} | "
        f"surprise z p50/p90={z_surprise.median():.2f}/{z_surprise.quantile(0.9):.2f}",
        flush=True,
    )

    results = {}
    for name, w_vec in [
        ("uniform", w_uniform),
        ("surprise_up", w_surprise_up),
        ("epistemic_sigma", w_epistemic),
        ("student_t_down", w_student_t),
    ]:
        results[name] = train_and_eval_arm(
            lib, name, w_vec,
            tr_my, tr_op, tr_res, y_tr, bb_tr, mt_tr,
            va_my, va_op, va_mu_lin, y_va, bb_va, mt_va,
            epochs=8, batch_size=4096,
        )

    out_p = work_dir / "exp_h11_results.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved H11 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""
H49c: Non-MNIST, Non-Chess Classification Benchmarks for RatGN (c=2.0) + Exact Gauss-Newton Cholesky
====================================================================================================
Controlled 5-seed benchmarks comparing simplified 1-fraction RatGN (c=2.0) and exact 5-step
Gauss-Newton Cholesky against LR-tuned Softmax Cross-Entropy (lr=1e-3 and lr=3e-3) and MSE baselines
on two completely distinct non-MNIST, non-chess domains:

  Benchmark A — Fashion-MNIST (10-class visual classification, 60k train / 10k test)
    - SmallCNN (Conv32-Conv64-FC128), 5 seeds [301..305]
    - Full 60k (12 epochs, bs=128): final accuracy + steps & GPU seconds to [85, 88, 90, 91, 91.5]%
    - Low-Data N=1,000 (25 epochs, bs=128)

  Benchmark B — Standard Tabular & Text Classification (sklearn built-in / standard datasets)
    - B1: Forest Covertype (7-class hard tabular, 40k train / 10k test stratified, standardized)
          TabularResMLP (54 -> 256 -> 256 -> 128 -> 7), 5 seeds [301..305]
          Full 40k (15 epochs, bs=256): final accuracy + steps & GPU seconds to [75, 80, 84, 87]%
          Low-Data N=2,000 (25 epochs, bs=128)
          (Graceful offline fallback to sklearn load_digits if download fails.)
    - B2: 20 Newsgroups Vectorized (20-class text, TF-IDF -> TruncatedSVD 256 dims)
          TextMLP (256 -> 128 -> 20), 5 seeds [301..305]
          Full (~11.3k train / ~7.5k test, 20 epochs, bs=128) + Low-Data N=1,000 (30 epochs, bs=64)
          (Graceful offline fallback to sklearn load_digits / load_breast_cancer if download fails.)

Arms compared across every benchmark:
  1. Softmax_CE_lr1e3 : AdamW lr=1e-3, standard Softmax Cross-Entropy
  2. Softmax_CE_lr3e3 : AdamW lr=3e-3, LR-tuned Softmax Cross-Entropy
  3. MSE_SGD          : AdamW lr=1e-3, MSE on {-1, +1} one-hot targets
  4. MSE_Chol         : MSE_SGD backbone + exact unweighted Cholesky last layer
  5. RatGN_SGD        : AdamW lr=1e-3, simplified 1-fraction RatGN (c=2.0)
  6. RatGN_Chol       : RatGN_SGD backbone + exact 5-step Gauss-Newton Cholesky last layer
                        (large [N, D] weighted Gram matrix in float32; tiny [D, D] Cholesky in float64)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import (
    fetch_20newsgroups_vectorized,
    fetch_covtype,
    load_breast_cancer,
    load_digits,
)
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SKLEARN_CACHE = DATA_DIR / "sklearn_cache"
OUT_PATH = ROOT / "results" / "exp_h49c_other_classification_ratgn.json"

SEEDS = [301, 302, 303, 304, 305]
ARMS = [
    "Softmax_CE_lr1e3",
    "Softmax_CE_lr3e3",
    "MSE_SGD",
    "MSE_Chol",
    "RatGN_SGD",
    "RatGN_Chol",
]


def _sync() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def one_hot_pm1(y: torch.Tensor, n_classes: int) -> torch.Tensor:
    oh = torch.full((len(y), n_classes), -1.0, device=y.device, dtype=torch.float32)
    oh.scatter_(1, y.unsqueeze(1), 1.0)
    return oh


def stratified_subset(
    x_full: torch.Tensor,
    y_full: torch.Tensor,
    n_sub: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Proportional stratified subsample of exact size n_sub (preserving class ratios)."""
    n_total = len(y_full)
    if n_sub >= n_total:
        return x_full, y_full.clone()
    y_np = y_full.detach().cpu().numpy()
    sss = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=seed)
    train_idx, _ = next(sss.split(np.zeros(n_total, dtype=np.int8), y_np))
    idx_t = torch.as_tensor(train_idx, dtype=torch.long, device=x_full.device)
    return x_full[idx_t], y_full[idx_t].clone()


# ---------------------------------------------------------------------------
# Backbones (identical feature-extractor interface: .extract(x) and .head)
# ---------------------------------------------------------------------------


class SmallCNN(nn.Module):
    """Conv32-Conv64-FC128 backbone for 28x28 grayscale images (matches H48)."""

    def __init__(self, feat_dim: int = 128, n_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, feat_dim)
        self.head = nn.Linear(feat_dim, n_classes)

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        h = F.max_pool2d(F.relu(self.conv1(x)), 2)
        h = F.max_pool2d(F.relu(self.conv2(h)), 2)
        h = h.flatten(1)
        return F.relu(self.fc1(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract(x))


class TabularResMLP(nn.Module):
    """3-layer Residual MLP: in_dim -> 256 -> 256 (residual) -> 128 -> n_classes."""

    def __init__(self, in_dim: int, n_classes: int, hidden: int = 256, feat_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.ln2 = nn.LayerNorm(hidden)
        self.fc3 = nn.Linear(hidden, feat_dim)
        self.ln3 = nn.LayerNorm(feat_dim)
        self.head = nn.Linear(feat_dim, n_classes)

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.ln1(self.fc1(x)))
        h = F.relu(h + self.ln2(self.fc2(h)))
        return F.relu(self.ln3(self.fc3(h)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract(x))


class TextMLP(nn.Module):
    """2-layer MLP for SVD text/feature classification: in_dim -> 128 -> n_classes."""

    def __init__(self, in_dim: int, n_classes: int, feat_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, feat_dim)
        self.ln1 = nn.LayerNorm(feat_dim)
        self.head = nn.Linear(feat_dim, n_classes)

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.ln1(self.fc1(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract(x))


# ---------------------------------------------------------------------------
# Fast Mixed-Precision Exact Cholesky Solvers (FP32 Gram -> FP64 Cholesky)
# ---------------------------------------------------------------------------


def _safe_cholesky(H: torch.Tensor, eye64: torch.Tensor) -> torch.Tensor:
    jitter = 0.0
    for _ in range(6):
        try:
            return torch.linalg.cholesky(H if jitter == 0.0 else H + jitter * eye64)
        except RuntimeError:
            jitter = 1e-6 if jitter == 0.0 else jitter * 10.0
    return torch.linalg.cholesky(H + 1e-1 * eye64)


@torch.no_grad()
def extract_features_all(model: nn.Module, x: torch.Tensor, bs: int = 2048) -> torch.Tensor:
    model.eval()
    feats = []
    for j in range(0, len(x), bs):
        h = model.extract(x[j:j + bs])
        ones = torch.ones((len(h), 1), device=h.device, dtype=h.dtype)
        feats.append(torch.cat([h, ones], dim=1))
    return torch.cat(feats, dim=0)


@torch.no_grad()
def solve_unweighted_cholesky(
    phi: torch.Tensor,
    y_pm1: torch.Tensor,
    lam: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact unweighted Bayesian linear posterior: W = (Phi^T Phi + lam I)^-1 Phi^T Y.
    Computes the large [N, D] Gram matrix in float32 on GPU, then casts only the
    tiny [D, D] matrix and [D, K] RHS to float64 for Cholesky stability.
    """
    phi32 = phi.to(torch.float32)
    y32 = y_pm1.to(torch.float32)
    d = phi32.shape[1]
    eye64 = torch.eye(d, device=phi32.device, dtype=torch.float64)
    H32 = phi32.T @ phi32
    H64 = H32.to(torch.float64)
    H = 0.5 * (H64 + H64.T) + lam * eye64
    rhs = (phi32.T @ y32).to(torch.float64)
    L = _safe_cholesky(H, eye64)
    W = torch.cholesky_solve(rhs, L)
    Sig = torch.cholesky_inverse(L)
    return W.to(torch.float32), Sig.to(torch.float32)


@torch.no_grad()
def solve_ratgn_cholesky(
    phi: torch.Tensor,
    y_pm1: torch.Tensor,
    w_init: torch.Tensor,
    c: float = 2.0,
    lam: float = 1.0,
    n_steps: int = 5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Gauss-Newton / Laplace Bayesian Cholesky solver for RatGN:
      min_w  (1/g_bar) sum_i (psi(w^T phi_i) - psi(y_ik))^2 + lam * ||w||^2
    Uses float32 for the large [N, D] weighted Gram matrix Hk = (phi * wt[:, None]).T @ phi
    and casts only the tiny [D, D] Hk and [D] RHS to float64 for torch.linalg.cholesky.
    """
    phi32 = phi.to(torch.float32)
    y32 = y_pm1.to(torch.float32)
    W64 = w_init.to(torch.float64).clone()  # [D, K]
    d, K = W64.shape
    eye64 = torch.eye(d, device=phi32.device, dtype=torch.float64)
    Sigs = torch.zeros((K, d, d), device=phi32.device, dtype=torch.float32)

    for step in range(n_steps):
        W32 = W64.to(torch.float32)
        F_mat = phi32 @ W32  # [N, K] in float32
        sigma_f = torch.sqrt(torch.mean(F_mat * F_mat)).clamp(min=0.25)
        sc = c / sigma_f
        for k in range(K):
            fk = F_mat[:, k]
            yk = y32[:, k]
            denom_f = 1.0 + sc * torch.abs(fk)
            psi_f = fk / denom_f
            psi_y = yk / (1.0 + sc * torch.abs(yk))
            dpsi = 1.0 / (denom_f * denom_f)
            dpsi2 = dpsi * dpsi
            g_bar = dpsi2.mean().clamp(min=1e-6)
            wt = dpsi2 / g_bar
            # Exact Gauss-Newton normal equation target: psi_y - psi_f + dpsi * fk
            z_rhs = (dpsi / g_bar) * (psi_y - psi_f + dpsi * fk)
            # Fast FP32 [D, N] @ [N, D] weighted Gram -> FP64 [D, D] Cholesky
            Hk32 = (phi32 * wt.unsqueeze(1)).T @ phi32
            Hk64 = Hk32.to(torch.float64)
            Hk = 0.5 * (Hk64 + Hk64.T) + lam * eye64
            rhs_k = (phi32.T @ z_rhs).to(torch.float64).unsqueeze(1)
            Lk = _safe_cholesky(Hk, eye64)
            wk_new = torch.cholesky_solve(rhs_k, Lk).squeeze(1)
            # Gentle damping (0.75 step) ensures monotonic Gauss-Newton convergence
            W64[:, k] = 0.25 * W64[:, k] + 0.75 * wk_new
            if step == n_steps - 1:
                Sigs[k] = torch.cholesky_inverse(Lk).to(torch.float32)

    return W64.to(torch.float32), Sigs


@torch.no_grad()
def eval_accuracy(
    model: nn.Module,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    W_chol: torch.Tensor | None = None,
    bs: int = 2048,
) -> float:
    model.eval()
    correct = 0
    total = len(y_te)
    for j in range(0, total, bs):
        xb = x_te[j:j + bs]
        yb = y_te[j:j + bs]
        if W_chol is None:
            logits = model(xb)
        else:
            h = model.extract(xb)
            ones = torch.ones((len(h), 1), device=h.device, dtype=h.dtype)
            phi = torch.cat([h, ones], dim=1)
            logits = phi @ W_chol
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return (correct / total) * 100.0


# ---------------------------------------------------------------------------
# Training + Fine-Grained Step / GPU-Second Threshold Tracking
# ---------------------------------------------------------------------------


def _update_thresholds(
    tracker: dict[float, tuple[int, float] | None],
    thresholds: list[float],
    acc: float,
    step: int,
    gpu_sec: float,
) -> None:
    for thr in thresholds:
        if tracker[thr] is None and acc >= thr:
            tracker[thr] = (step, gpu_sec)


def train_and_track(
    model_fn: Callable[[], nn.Module],
    loss_mode: str,
    lr: float,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    n_classes: int,
    epochs: int,
    bs: int,
    seed: int,
    thresholds: list[float],
    lam: float,
    rat_c: float = 2.0,
    chol_mode: str | None = None,
) -> dict:
    """
    Trains one backbone+loss arm while tracking:
      - Exact GPU training seconds (pausing timer during test eval & Cholesky probes)
      - Step & GPU-second crossings for every accuracy threshold (both SGD and paired Chol arm)
      - Per-epoch accuracy curves, epoch-1 accuracy, and final accuracy
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = model_fn().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    n = len(y_tr)
    y_pm1 = one_hot_pm1(y_tr, n_classes)
    steps_per_epoch = (n + bs - 1) // bs
    eval_every = max(1, steps_per_epoch // 8)
    early_chol_batches = set()
    if chol_mode is not None and steps_per_epoch >= 6:
        early_chol_batches = {max(1, steps_per_epoch // 3), max(2, (2 * steps_per_epoch) // 3)}

    sgd_thresh: dict[float, tuple[int, float] | None] = {thr: None for thr in thresholds}
    chol_thresh: dict[float, tuple[int, float] | None] = {thr: None for thr in thresholds}
    sgd_curve: list[dict] = []
    chol_curve: list[dict] = []

    ep1_sgd = 0.0
    final_sgd = 0.0
    ep1_chol = 0.0
    final_chol = 0.0
    final_chol_sec = 0.0
    train_sec = 0.0
    global_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        batch_gen = torch.Generator(device=DEVICE).manual_seed(seed * 1000 + ep)
        perm = torch.randperm(n, generator=batch_gen, device=DEVICE)

        _sync()
        t_chunk = time.perf_counter()

        for batch_idx, j in enumerate(range(0, n, bs), start=1):
            idx = perm[j:j + bs]
            xb = x_tr[idx]
            logits = model(xb)

            if loss_mode == "softmax":
                loss = F.cross_entropy(logits, y_tr[idx])
            elif loss_mode == "mse":
                loss = ((logits - y_pm1[idx]) ** 2).mean()
            elif loss_mode == "ratgn":
                yb = y_pm1[idx]
                with torch.no_grad():
                    logits_d = logits.detach()
                    sigma_f = torch.sqrt(torch.mean(logits_d * logits_d)).clamp(min=0.25)
                    sc = rat_c / sigma_f
                    g_bar = torch.mean((1.0 + sc * torch.abs(logits_d)).pow(-4.0)).clamp(min=1e-4)
                psi_f = logits / (1.0 + sc * torch.abs(logits))
                psi_y = yb / (1.0 + sc * torch.abs(yb))
                loss = ((psi_f - psi_y).pow(2)).mean() / g_bar
            else:
                raise ValueError(f"Unknown loss_mode: {loss_mode}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            global_step += 1

            is_epoch_end = (j + bs) >= n
            need_sgd_eval = is_epoch_end or (global_step % eval_every == 0)
            need_chol_eval = (chol_mode is not None) and (
                is_epoch_end or (ep == 1 and batch_idx in early_chol_batches)
            )

            if need_sgd_eval or need_chol_eval:
                _sync()
                train_sec += time.perf_counter() - t_chunk

                if need_sgd_eval:
                    acc_sgd = eval_accuracy(model, x_te, y_te)
                    _update_thresholds(sgd_thresh, thresholds, acc_sgd, global_step, train_sec)
                    if is_epoch_end:
                        if ep == 1:
                            ep1_sgd = acc_sgd
                        if ep == epochs:
                            final_sgd = acc_sgd
                        sgd_curve.append({
                            "epoch": ep,
                            "step": global_step,
                            "gpu_sec": round(train_sec, 4),
                            "acc": round(acc_sgd, 2),
                        })

                if need_chol_eval:
                    _sync()
                    t_c0 = time.perf_counter()
                    phi_tr = extract_features_all(model, x_tr)
                    if chol_mode == "mse":
                        W_chol, _ = solve_unweighted_cholesky(phi_tr, y_pm1, lam=lam)
                    elif chol_mode == "ratgn":
                        w_init = torch.cat(
                            [model.head.weight.detach().T, model.head.bias.detach().unsqueeze(0)],
                            dim=0,
                        )
                        W_chol, _ = solve_ratgn_cholesky(
                            phi_tr, y_pm1, w_init, c=rat_c, lam=lam, n_steps=5
                        )
                    else:
                        raise ValueError(f"Unknown chol_mode: {chol_mode}")
                    _sync()
                    this_chol_sec = time.perf_counter() - t_c0
                    acc_chol = eval_accuracy(model, x_te, y_te, W_chol)
                    _update_thresholds(
                        chol_thresh, thresholds, acc_chol, global_step, train_sec + this_chol_sec
                    )
                    if is_epoch_end:
                        if ep == 1:
                            ep1_chol = acc_chol
                        if ep == epochs:
                            final_chol = acc_chol
                            final_chol_sec = this_chol_sec
                        chol_curve.append({
                            "epoch": ep,
                            "step": global_step,
                            "gpu_sec": round(train_sec + this_chol_sec, 4),
                            "chol_sec": round(this_chol_sec, 4),
                            "acc": round(acc_chol, 2),
                        })

                model.train()
                _sync()
                t_chunk = time.perf_counter()

        sched.step()

    out = {
        "sgd": {
            "ep1": ep1_sgd,
            "final": final_sgd,
            "train_sec": train_sec,
            "chol_sec": 0.0,
            "thresholds": sgd_thresh,
            "curve": sgd_curve,
        }
    }
    if chol_mode is not None:
        out["chol"] = {
            "ep1": ep1_chol,
            "final": final_chol,
            "train_sec": train_sec,
            "chol_sec": final_chol_sec,
            "thresholds": chol_thresh,
            "curve": chol_curve,
        }
    return out


# ---------------------------------------------------------------------------
# Regime Runner & Summary Aggregation
# ---------------------------------------------------------------------------


def _summarize_arm(records: list[dict], thresholds: list[float]) -> dict:
    n_seeds = len(records)
    ep1_m, ep1_s = _mean_std([r["ep1"] for r in records])
    fn_m, fn_s = _mean_std([r["final"] for r in records])
    tr_m, tr_s = _mean_std([r["train_sec"] for r in records])
    ch_m, ch_s = _mean_std([r["chol_sec"] for r in records])
    tot_m, tot_s = _mean_std([r["train_sec"] + r["chol_sec"] for r in records])

    thr_summary = {}
    for thr in thresholds:
        key = f"{thr:g}"
        hits = [r["thresholds"][thr] for r in records]
        steps_valid = [h[0] for h in hits if h is not None]
        secs_valid = [h[1] for h in hits if h is not None]
        st_m, st_s = _mean_std(steps_valid)
        sc_m, sc_s = _mean_std(secs_valid)
        thr_summary[key] = {
            "reached": f"{len(steps_valid)}/{n_seeds}",
            "n_reached": len(steps_valid),
            "n_seeds": n_seeds,
            "steps_mean": round(st_m, 1) if st_m is not None else None,
            "steps_std": round(st_s, 1) if st_s is not None else None,
            "steps_median": round(float(np.median(steps_valid)), 1) if steps_valid else None,
            "steps_per_seed": [h[0] if h is not None else None for h in hits],
            "sec_mean": round(sc_m, 3) if sc_m is not None else None,
            "sec_std": round(sc_s, 3) if sc_s is not None else None,
            "sec_median": round(float(np.median(secs_valid)), 3) if secs_valid else None,
            "sec_per_seed": [round(h[1], 3) if h is not None else None for h in hits],
        }

    # Mean epoch curve across seeds
    n_ep = len(records[0]["curve"]) if records and records[0]["curve"] else 0
    mean_curve = []
    for ei in range(n_ep):
        accs = [r["curve"][ei]["acc"] for r in records]
        secs = [r["curve"][ei]["gpu_sec"] for r in records]
        am, a_s = _mean_std(accs)
        sm, _ = _mean_std(secs)
        mean_curve.append({
            "epoch": records[0]["curve"][ei]["epoch"],
            "step": records[0]["curve"][ei]["step"],
            "gpu_sec_mean": round(sm, 3) if sm is not None else 0.0,
            "acc_mean": round(am, 2) if am is not None else 0.0,
            "acc_std": round(a_s, 2) if a_s is not None else 0.0,
        })

    return {
        "ep1_mean": round(ep1_m, 2),
        "ep1_std": round(ep1_s, 2),
        "final_mean": round(fn_m, 2),
        "final_std": round(fn_s, 2),
        "per_seed": [round(float(r["final"]), 2) for r in records],
        "train_sec_mean": round(tr_m, 3),
        "train_sec_std": round(tr_s, 3),
        "chol_sec_mean": round(ch_m, 3),
        "chol_sec_std": round(ch_s, 3),
        "total_sec_mean": round(tot_m, 3),
        "total_sec_std": round(tot_s, 3),
        "thresholds": thr_summary,
        "mean_epoch_curve": mean_curve,
    }


def run_regime(
    regime_name: str,
    model_fn: Callable[[], nn.Module],
    x_tr_full: torch.Tensor,
    y_tr_full: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    n_classes: int,
    n_sub: int | None,
    epochs: int,
    bs: int,
    seeds: list[int],
    thresholds: list[float],
    rat_c: float = 2.0,
) -> dict:
    n_train = n_sub if (n_sub is not None and n_sub < len(y_tr_full)) else len(y_tr_full)
    lam = 1.0 if n_train >= 5000 else 2.0
    print(
        f"\n=== {regime_name} (N_train={n_train}, N_test={len(y_te)}, K={n_classes}, "
        f"epochs={epochs}, bs={bs}, lam={lam}, {len(seeds)} seeds) ===",
        flush=True,
    )

    arm_records: dict[str, list[dict]] = {a: [] for a in ARMS}
    t_reg = time.perf_counter()

    for si, sd in enumerate(seeds, start=1):
        t_sd = time.perf_counter()
        if n_sub is not None and n_sub < len(y_tr_full):
            x_tr, y_tr = stratified_subset(x_tr_full, y_tr_full, n_sub, seed=sd * 100 + n_sub)
        else:
            x_tr, y_tr = x_tr_full, y_tr_full

        # 1. Softmax CE (lr=1e-3)
        res_sm1 = train_and_track(
            model_fn, "softmax", 1e-3, x_tr, y_tr, x_te, y_te,
            n_classes, epochs, bs, sd, thresholds, lam, rat_c=rat_c, chol_mode=None,
        )
        arm_records["Softmax_CE_lr1e3"].append(res_sm1["sgd"])

        # 2. Softmax CE (lr=3e-3, LR-tuned control)
        res_sm3 = train_and_track(
            model_fn, "softmax", 3e-3, x_tr, y_tr, x_te, y_te,
            n_classes, epochs, bs, sd, thresholds, lam, rat_c=rat_c, chol_mode=None,
        )
        arm_records["Softmax_CE_lr3e3"].append(res_sm3["sgd"])

        # 3 & 4. MSE SGD + MSE Cholesky
        res_mse = train_and_track(
            model_fn, "mse", 1e-3, x_tr, y_tr, x_te, y_te,
            n_classes, epochs, bs, sd, thresholds, lam, rat_c=rat_c, chol_mode="mse",
        )
        arm_records["MSE_SGD"].append(res_mse["sgd"])
        arm_records["MSE_Chol"].append(res_mse["chol"])

        # 5 & 6. RatGN SGD + RatGN Exact 5-Step Gauss-Newton Cholesky
        res_rg = train_and_track(
            model_fn, "ratgn", 1e-3, x_tr, y_tr, x_te, y_te,
            n_classes, epochs, bs, sd, thresholds, lam, rat_c=rat_c, chol_mode="ratgn",
        )
        arm_records["RatGN_SGD"].append(res_rg["sgd"])
        arm_records["RatGN_Chol"].append(res_rg["chol"])

        print(
            f"  [Seed {si}/{len(seeds)} sd={sd} | {time.perf_counter() - t_sd:.1f}s] "
            f"SM1e3={res_sm1['sgd']['final']:.2f}% SM3e3={res_sm3['sgd']['final']:.2f}% "
            f"MSE={res_mse['sgd']['final']:.2f}%/{res_mse['chol']['final']:.2f}% "
            f"RatGN={res_rg['sgd']['final']:.2f}%/{res_rg['chol']['final']:.2f}% "
            f"(chol={res_rg['chol']['chol_sec']*1000:.0f}ms)",
            flush=True,
        )

    summary = {a: _summarize_arm(arm_records[a], thresholds) for a in ARMS}

    print(f"  --- Summary ({time.perf_counter() - t_reg:.1f}s) ---", flush=True)
    for a in ARMS:
        s = summary[a]
        chol_str = f" (+{s['chol_sec_mean']*1000:.0f}ms chol)" if s["chol_sec_mean"] > 0 else ""
        print(
            f"  {a:17s} | Ep1: {s['ep1_mean']:6.2f}% +/- {s['ep1_std']:4.2f} "
            f"| Final: {s['final_mean']:6.2f}% +/- {s['final_std']:4.2f} "
            f"| Time: {s['total_sec_mean']:5.2f}s{chol_str}",
            flush=True,
        )

    if thresholds:
        thr_header = " | ".join(f"{t:g}%" for t in thresholds)
        print(f"  --- Thresholds (steps / GPU sec [reached]): {thr_header} ---", flush=True)
        for a in ARMS:
            cells = []
            for t in thresholds:
                th = summary[a]["thresholds"][f"{t:g}"]
                if th["n_reached"] == 0:
                    cells.append(f"  ---   (0/{th['n_seeds']})")
                else:
                    cells.append(
                        f"{th['steps_mean']:5.0f}st/{th['sec_mean']:4.2f}s ({th['reached']})"
                    )
            print(f"  {a:17s} | " + " | ".join(cells), flush=True)

    return {
        "name": regime_name,
        "n_train": n_train,
        "n_test": len(y_te),
        "n_classes": n_classes,
        "epochs": epochs,
        "batch_size": bs,
        "lam": lam,
        "thresholds": thresholds,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# Dataset Loaders (with Graceful Offline Fallbacks)
# ---------------------------------------------------------------------------


def load_fashion_mnist() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tr = datasets.FashionMNIST(str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(str(DATA_DIR), train=False, download=True)

    x_tr = tr.data.float().unsqueeze(1) / 255.0
    x_te = te.data.float().unsqueeze(1) / 255.0
    mean = x_tr.mean()
    std = x_tr.std()
    x_tr = ((x_tr - mean) / std).to(DEVICE)
    x_te = ((x_te - mean) / std).to(DEVICE)
    y_tr = tr.targets.long().to(DEVICE)
    y_te = te.targets.long().to(DEVICE)
    return x_tr, y_tr, x_te, y_te


def _prep_tabular_tensors(
    X_tr_np: np.ndarray,
    y_tr_np: np.ndarray,
    X_te_np: np.ndarray,
    y_te_np: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr_np).astype(np.float32)
    X_te_s = scaler.transform(X_te_np).astype(np.float32)
    return (
        torch.from_numpy(X_tr_s).to(DEVICE),
        torch.from_numpy(y_tr_np.astype(np.int64)).to(DEVICE),
        torch.from_numpy(X_te_s).to(DEVICE),
        torch.from_numpy(y_te_np.astype(np.int64)).to(DEVICE),
    )


def load_covertype_or_fallback() -> dict:
    """
    Loads Forest Covertype (7-class tabular, 40k train / 10k test stratified, standardized).
    Falls back cleanly to sklearn.datasets.load_digits if offline/unavailable.
    """
    SKLEARN_CACHE.mkdir(parents=True, exist_ok=True)
    try:
        print("Loading Forest Covertype (sklearn.datasets.fetch_covtype)...", flush=True)
        X, y = fetch_covtype(
            data_home=str(SKLEARN_CACHE),
            download_if_missing=True,
            return_X_y=True,
        )
        y = y.astype(np.int64) - 1  # Covertype labels are 1..7 -> 0..6
        # Stratified 50k slice -> 40k train / 10k test
        X_sub, _, y_sub, _ = train_test_split(
            X, y, train_size=50000, stratify=y, random_state=42
        )
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_sub, y_sub, train_size=40000, test_size=10000, stratify=y_sub, random_state=42
        )
        x_tr, y_tr_t, x_te, y_te_t = _prep_tabular_tensors(X_tr, y_tr, X_te, y_te)
        return {
            "dataset": "Forest_Covertype",
            "fallback": False,
            "x_tr": x_tr,
            "y_tr": y_tr_t,
            "x_te": x_te,
            "y_te": y_te_t,
            "in_dim": int(x_tr.shape[1]),
            "n_classes": 7,
            "full_epochs": 15,
            "full_bs": 256,
            "full_thresholds": [75.0, 80.0, 84.0, 87.0],
            "low_n": 2000,
            "low_epochs": 25,
            "low_bs": 128,
            "low_thresholds": [68.0, 72.0, 75.0, 78.0],
        }
    except Exception as exc:
        print(
            f"[WARN] fetch_covtype unavailable ({type(exc).__name__}: {exc}); "
            "falling back cleanly to sklearn.datasets.load_digits.",
            flush=True,
        )
        X, y = load_digits(return_X_y=True)
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=42
        )
        x_tr, y_tr_t, x_te, y_te_t = _prep_tabular_tensors(X_tr, y_tr, X_te, y_te)
        return {
            "dataset": "Digits_Fallback",
            "fallback": True,
            "x_tr": x_tr,
            "y_tr": y_tr_t,
            "x_te": x_te,
            "y_te": y_te_t,
            "in_dim": int(x_tr.shape[1]),
            "n_classes": 10,
            "full_epochs": 25,
            "full_bs": 64,
            "full_thresholds": [88.0, 92.0, 95.0, 97.0],
            "low_n": 300,
            "low_epochs": 30,
            "low_bs": 32,
            "low_thresholds": [80.0, 85.0, 90.0, 93.0],
        }


def load_20newsgroups_or_fallback(digits_already_used: bool) -> list[dict]:
    """
    Loads 20 Newsgroups Vectorized (TF-IDF -> TruncatedSVD 256 dims -> standardized).
    Caches SVD features locally in DATA_DIR/sklearn_cache to speed up repeat runs.
    Falls back cleanly to load_digits (+ load_breast_cancer) if offline/unavailable.
    """
    SKLEARN_CACHE.mkdir(parents=True, exist_ok=True)
    svd_cache = SKLEARN_CACHE / "20newsgroups_svd256.npz"

    try:
        if svd_cache.exists():
            print(f"Loading cached 20 Newsgroups SVD-256 from {svd_cache.name}...", flush=True)
            npz = np.load(svd_cache)
            X_tr_svd, y_tr = npz["X_tr"], npz["y_tr"]
            X_te_svd, y_te = npz["X_te"], npz["y_te"]
        else:
            print(
                "Loading 20 Newsgroups Vectorized (TF-IDF -> TruncatedSVD 256 dims)...",
                flush=True,
            )
            X_tr_sp, y_tr = fetch_20newsgroups_vectorized(
                subset="train",
                data_home=str(SKLEARN_CACHE),
                download_if_missing=True,
                return_X_y=True,
                normalize=True,
            )
            X_te_sp, y_te = fetch_20newsgroups_vectorized(
                subset="test",
                data_home=str(SKLEARN_CACHE),
                download_if_missing=True,
                return_X_y=True,
                normalize=True,
            )
            t_svd = time.perf_counter()
            svd = TruncatedSVD(n_components=256, random_state=42)
            X_tr_svd = svd.fit_transform(X_tr_sp).astype(np.float32)
            X_te_svd = svd.transform(X_te_sp).astype(np.float32)
            print(
                f"  TruncatedSVD(256) done in {time.perf_counter() - t_svd:.1f}s "
                f"(explained variance={svd.explained_variance_ratio_.sum()*100:.1f}%)",
                flush=True,
            )
            np.savez_compressed(
                svd_cache,
                X_tr=X_tr_svd,
                y_tr=y_tr.astype(np.int64),
                X_te=X_te_svd,
                y_te=y_te.astype(np.int64),
            )

        x_tr, y_tr_t, x_te, y_te_t = _prep_tabular_tensors(X_tr_svd, y_tr, X_te_svd, y_te)
        return [{
            "key": "benchmark_b2_20newsgroups",
            "dataset": "20Newsgroups_SVD256",
            "fallback": False,
            "x_tr": x_tr,
            "y_tr": y_tr_t,
            "x_te": x_te,
            "y_te": y_te_t,
            "in_dim": int(x_tr.shape[1]),
            "n_classes": 20,
            "full_epochs": 20,
            "full_bs": 128,
            "full_thresholds": [55.0, 60.0, 65.0, 68.0, 70.0],
            "low_n": 1000,
            "low_epochs": 30,
            "low_bs": 64,
            "low_thresholds": [35.0, 42.0, 48.0, 52.0],
        }]
    except Exception as exc:
        print(
            f"[WARN] fetch_20newsgroups_vectorized unavailable ({type(exc).__name__}: {exc}); "
            "falling back cleanly to built-in sklearn datasets.",
            flush=True,
        )
        fallbacks = []
        if not digits_already_used:
            Xd, yd = load_digits(return_X_y=True)
            Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(
                Xd, yd, test_size=0.30, stratify=yd, random_state=42
            )
            xd_tr, yd_tr_t, xd_te, yd_te_t = _prep_tabular_tensors(Xd_tr, yd_tr, Xd_te, yd_te)
            fallbacks.append({
                "key": "benchmark_b2_digits_fallback",
                "dataset": "Digits_Fallback",
                "fallback": True,
                "x_tr": xd_tr,
                "y_tr": yd_tr_t,
                "x_te": xd_te,
                "y_te": yd_te_t,
                "in_dim": int(xd_tr.shape[1]),
                "n_classes": 10,
                "full_epochs": 25,
                "full_bs": 64,
                "full_thresholds": [88.0, 92.0, 95.0, 97.0],
                "low_n": 300,
                "low_epochs": 30,
                "low_bs": 32,
                "low_thresholds": [80.0, 85.0, 90.0, 93.0],
            })

        Xb, yb = load_breast_cancer(return_X_y=True)
        Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(
            Xb, yb, test_size=0.30, stratify=yb, random_state=42
        )
        xb_tr, yb_tr_t, xb_te, yb_te_t = _prep_tabular_tensors(Xb_tr, yb_tr, Xb_te, yb_te)
        fallbacks.append({
            "key": "benchmark_b2_breast_cancer_fallback",
            "dataset": "BreastCancer_Fallback",
            "fallback": True,
            "x_tr": xb_tr,
            "y_tr": yb_tr_t,
            "x_te": xb_te,
            "y_te": yb_te_t,
            "in_dim": int(xb_tr.shape[1]),
            "n_classes": 2,
            "full_epochs": 25,
            "full_bs": 32,
            "full_thresholds": [92.0, 95.0, 97.0, 98.0],
            "low_n": 120,
            "low_epochs": 30,
            "low_bs": 16,
            "low_thresholds": [90.0, 93.0, 95.0, 97.0],
        })
        return fallbacks


def _cuda_warmup() -> None:
    """Warm up cuDNN / cublas kernels before timing so the first arm isn't penalized."""
    if DEVICE.type != "cuda":
        return
    m = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    x = torch.randn(64, 1, 28, 28, device=DEVICE)
    y = torch.randint(0, 10, (64,), device=DEVICE)
    for _ in range(3):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    phi = torch.randn(512, 129, device=DEVICE)
    _ = torch.linalg.cholesky((phi.T @ phi).to(torch.float64) + torch.eye(129, device=DEVICE, dtype=torch.float64))
    _sync()


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    t0 = time.perf_counter()
    dev_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    print(
        f"H49c Other Classification Benchmarks | Device={DEVICE} ({dev_name}) "
        f"| torch={torch.__version__} | sklearn={sklearn.__version__}",
        flush=True,
    )
    _cuda_warmup()

    benchmarks: dict[str, dict] = {}

    # -----------------------------------------------------------------------
    # Benchmark A: Fashion-MNIST (10-class visual classification)
    # -----------------------------------------------------------------------
    print("\n" + "=" * 76, flush=True)
    print("BENCHMARK A: Fashion-MNIST (10-class visual, SmallCNN Conv32-Conv64-FC128)", flush=True)
    print("=" * 76, flush=True)
    x_tr_fm, y_tr_fm, x_te_fm, y_te_fm = load_fashion_mnist()
    print(f"Loaded Fashion-MNIST on {DEVICE}: {len(y_tr_fm)} train / {len(y_te_fm)} test", flush=True)

    fm_model_fn = lambda: SmallCNN(feat_dim=128, n_classes=10)
    fm_full = run_regime(
        "Fashion-MNIST Full 60k",
        fm_model_fn,
        x_tr_fm, y_tr_fm, x_te_fm, y_te_fm,
        n_classes=10,
        n_sub=None,
        epochs=12,
        bs=128,
        seeds=SEEDS,
        thresholds=[85.0, 88.0, 90.0, 91.0, 91.5],
        rat_c=2.0,
    )
    fm_low = run_regime(
        "Fashion-MNIST Low-Data N=1,000",
        fm_model_fn,
        x_tr_fm, y_tr_fm, x_te_fm, y_te_fm,
        n_classes=10,
        n_sub=1000,
        epochs=25,
        bs=128,
        seeds=SEEDS,
        thresholds=[70.0, 75.0, 80.0, 82.0],
        rat_c=2.0,
    )
    benchmarks["benchmark_a_fashion_mnist"] = {
        "dataset": "Fashion-MNIST",
        "n_classes": 10,
        "n_train_full": int(len(y_tr_fm)),
        "n_test": int(len(y_te_fm)),
        "model": "SmallCNN(Conv32-Conv64-FC128)",
        "regimes": {
            "full_60k": fm_full,
            "lowdata_1000": fm_low,
        },
    }

    # -----------------------------------------------------------------------
    # Benchmark B1: Forest Covertype (7-class hard tabular) or Digits fallback
    # -----------------------------------------------------------------------
    print("\n" + "=" * 76, flush=True)
    print("BENCHMARK B1: Hard Tabular Classification (Forest Covertype / fallback)", flush=True)
    print("=" * 76, flush=True)
    b1 = load_covertype_or_fallback()
    print(
        f"Loaded {b1['dataset']} on {DEVICE}: {len(b1['y_tr'])} train / {len(b1['y_te'])} test "
        f"(D_in={b1['in_dim']}, K={b1['n_classes']})",
        flush=True,
    )

    b1_in_dim = b1["in_dim"]
    b1_n_classes = b1["n_classes"]
    b1_model_fn = lambda: TabularResMLP(in_dim=b1_in_dim, n_classes=b1_n_classes, hidden=256, feat_dim=128)

    b1_full = run_regime(
        f"{b1['dataset']} Full ({len(b1['y_tr'])})",
        b1_model_fn,
        b1["x_tr"], b1["y_tr"], b1["x_te"], b1["y_te"],
        n_classes=b1_n_classes,
        n_sub=None,
        epochs=b1["full_epochs"],
        bs=b1["full_bs"],
        seeds=SEEDS,
        thresholds=b1["full_thresholds"],
        rat_c=2.0,
    )
    b1_low = run_regime(
        f"{b1['dataset']} Low-Data N={b1['low_n']}",
        b1_model_fn,
        b1["x_tr"], b1["y_tr"], b1["x_te"], b1["y_te"],
        n_classes=b1_n_classes,
        n_sub=b1["low_n"],
        epochs=b1["low_epochs"],
        bs=b1["low_bs"],
        seeds=SEEDS,
        thresholds=b1["low_thresholds"],
        rat_c=2.0,
    )
    benchmarks["benchmark_b1_tabular"] = {
        "dataset": b1["dataset"],
        "fallback": b1["fallback"],
        "in_dim": b1_in_dim,
        "n_classes": b1_n_classes,
        "n_train_full": int(len(b1["y_tr"])),
        "n_test": int(len(b1["y_te"])),
        "model": f"TabularResMLP({b1_in_dim}->256->256->128->{b1_n_classes})",
        "regimes": {
            "full": b1_full,
            f"lowdata_{b1['low_n']}": b1_low,
        },
    }

    # -----------------------------------------------------------------------
    # Benchmark B2: 20 Newsgroups (TF-IDF -> SVD 256) or sklearn built-in fallback
    # -----------------------------------------------------------------------
    print("\n" + "=" * 76, flush=True)
    print("BENCHMARK B2: Multi-Class Text / Feature Classification (20 Newsgroups / fallback)", flush=True)
    print("=" * 76, flush=True)
    b2_list = load_20newsgroups_or_fallback(digits_already_used=b1["fallback"])
    for b2 in b2_list:
        print(
            f"Loaded {b2['dataset']} on {DEVICE}: {len(b2['y_tr'])} train / {len(b2['y_te'])} test "
            f"(D_in={b2['in_dim']}, K={b2['n_classes']})",
            flush=True,
        )
        in_d = b2["in_dim"]
        n_cls = b2["n_classes"]
        b2_model_fn = lambda d=in_d, k=n_cls: TextMLP(in_dim=d, n_classes=k, feat_dim=128)

        b2_full = run_regime(
            f"{b2['dataset']} Full ({len(b2['y_tr'])})",
            b2_model_fn,
            b2["x_tr"], b2["y_tr"], b2["x_te"], b2["y_te"],
            n_classes=n_cls,
            n_sub=None,
            epochs=b2["full_epochs"],
            bs=b2["full_bs"],
            seeds=SEEDS,
            thresholds=b2["full_thresholds"],
            rat_c=2.0,
        )
        b2_low = run_regime(
            f"{b2['dataset']} Low-Data N={b2['low_n']}",
            b2_model_fn,
            b2["x_tr"], b2["y_tr"], b2["x_te"], b2["y_te"],
            n_classes=n_cls,
            n_sub=b2["low_n"],
            epochs=b2["low_epochs"],
            bs=b2["low_bs"],
            seeds=SEEDS,
            thresholds=b2["low_thresholds"],
            rat_c=2.0,
        )
        benchmarks[b2["key"]] = {
            "dataset": b2["dataset"],
            "fallback": b2["fallback"],
            "in_dim": in_d,
            "n_classes": n_cls,
            "n_train_full": int(len(b2["y_tr"])),
            "n_test": int(len(b2["y_te"])),
            "model": f"TextMLP({in_d}->128->{n_cls})",
            "regimes": {
                "full": b2_full,
                f"lowdata_{b2['low_n']}": b2_low,
            },
        }

    elapsed = time.perf_counter() - t0
    payload = {
        "experiment": "H49c_Other_Classification_RatGN_5Seed",
        "device": f"{DEVICE} ({dev_name})",
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "elapsed_sec": round(elapsed, 1),
        "seeds": SEEDS,
        "arms": ARMS,
        "benchmarks": benchmarks,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nAll H49c benchmarks complete in {elapsed:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

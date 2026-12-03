"""
H48: Standard ML Benchmark — RatGN (Zero-Softmax + Exact Gauss-Newton Cholesky) on MNIST
========================================================================================
Controlled 5-seed comparison using the exact same lightweight CNN backbone (Conv32-Conv64-FC128)
and swapping ONLY the loss + last layer:

  1. Softmax_CE  : Standard 10-way Softmax Cross-Entropy (universal ML baseline)
  2. MSE_SGD     : Standard MSE on {-1, +1} one-hot targets (zero softmax)
  3. MSE_Chol    : MSE_SGD + exact unweighted 129x129 Cholesky last layer (LS-DQN/BDQN style)
  4. RatGN_SGD   : Zero-softmax Scale-Invariant Rational loss psi(u) = u / (1 + c*|u|/sigma_f), c=2.0
  5. RatGN_Chol  : RatGN_SGD + exact 5-step Gauss-Newton / Laplace Cholesky last layer (129x129)

Evaluated across 4 standard ML stress regimes (5 independent seeds [101..105] each):
  - Regime 1: Clean 60k MNIST (Epoch-1 speed & Final 10-epoch test accuracy)
  - Regime 2: Low-Data Sample Efficiency (N = 500, 2,000, 5,000 labeled digits)
  - Regime 3: Symmetric Label Noise Robustness (20% and 40% corrupted training labels, clean test)
  - Regime 4: OOD Detection (Clean MNIST vs Fashion-MNIST test AUROC: Softmax MSP/Entropy vs Bayesian Sigma)
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_PATH = ROOT / "results" / "exp_h48_mnist_ratgn.json"


class SmallCNN(nn.Module):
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


def load_tensors():
    tr = datasets.MNIST(str(DATA_DIR), train=True, download=True)
    te = datasets.MNIST(str(DATA_DIR), train=False, download=True)
    fm = datasets.FashionMNIST(str(DATA_DIR), train=False, download=True)

    def prep(ds):
        x = ds.data.float().unsqueeze(1) / 255.0
        x = (x - 0.1307) / 0.3081
        y = ds.targets.long()
        return x.to(DEVICE), y.to(DEVICE)

    x_tr, y_tr = prep(tr)
    x_te, y_te = prep(te)
    x_ood, _ = prep(fm)
    return x_tr, y_tr, x_te, y_te, x_ood


def one_hot_pm1(y: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    oh = torch.full((len(y), n_classes), -1.0, device=y.device, dtype=torch.float32)
    oh.scatter_(1, y.unsqueeze(1), 1.0)
    return oh


@torch.no_grad()
def extract_features_all(model: SmallCNN, x: torch.Tensor, bs: int = 2048) -> torch.Tensor:
    model.eval()
    feats = []
    for j in range(0, len(x), bs):
        h = model.extract(x[j:j + bs])
        ones = torch.ones((len(h), 1), device=h.device, dtype=h.dtype)
        feats.append(torch.cat([h, ones], dim=1))
    return torch.cat(feats, dim=0)


@torch.no_grad()
def solve_unweighted_cholesky(phi: torch.Tensor, y_pm1: torch.Tensor, lam: float = 1.0):
    """Exact unweighted Bayesian linear posterior W = (Phi^T Phi + lam I)^-1 Phi^T Y."""
    p64 = phi.to(torch.float64)
    y64 = y_pm1.to(torch.float64)
    d = p64.shape[1]
    eye = torch.eye(d, device=phi.device, dtype=torch.float64)
    H = p64.T @ p64 + lam * eye
    L = torch.linalg.cholesky(H)
    W = torch.cholesky_solve(p64.T @ y64, L)  # [D, K]
    Sig = torch.cholesky_inverse(L)           # [D, D] shared covariance
    return W.to(torch.float32), Sig.to(torch.float32)


@torch.no_grad()
def solve_ratgn_cholesky(phi: torch.Tensor, y_pm1: torch.Tensor, w_init: torch.Tensor,
                         c: float = 2.0, lam: float = 1.0, n_steps: int = 5):
    """
    Exact Gauss-Newton / Laplace Bayesian Cholesky solver for RatGN:
      min_w  (1/g_bar) sum_i (psi(w^T phi_i) - psi(y_ik))^2 + lam * ||w||^2
    Linearizing psi(w^T phi_i) around f_ik = w_old^T phi_i yields exact per-class
    Hessian H_k = lam I + sum_i (psi'(f_ik)^2 / g_bar_k) phi_i phi_i^T and exact
    Laplace covariance Sigma_k = H_k^-1.
    """
    p64 = phi.to(torch.float64)
    y64 = y_pm1.to(torch.float64)
    W = w_init.to(torch.float64).clone()  # [D, K]
    d, K = W.shape
    eye = torch.eye(d, device=phi.device, dtype=torch.float64)
    Sigs = torch.zeros((K, d, d), device=phi.device, dtype=torch.float64)

    for step in range(n_steps):
        F_mat = p64 @ W  # [N, K]
        sigma_f = max(0.25, float(torch.sqrt(torch.mean(F_mat ** 2)).item()))
        sc = c / sigma_f
        for k in range(K):
            fk = F_mat[:, k]
            yk = y64[:, k]
            denom_f = 1.0 + sc * torch.abs(fk)
            psi_f = fk / denom_f
            psi_y = yk / (1.0 + sc * torch.abs(yk))
            dpsi = 1.0 / (denom_f * denom_f)
            dpsi2 = dpsi * dpsi
            g_bar = max(1e-6, float(dpsi2.mean().item()))
            wt = dpsi2 / g_bar
            # Exact Gauss-Newton normal equation target: psi_y - psi_f + dpsi * fk
            z_rhs = (dpsi / g_bar) * (psi_y - psi_f + dpsi * fk)
            Hk = (p64 * wt.unsqueeze(1)).T @ p64 + lam * eye
            Lk = torch.linalg.cholesky(Hk)
            wk_new = torch.cholesky_solve((p64.T @ z_rhs).unsqueeze(1), Lk).squeeze(1)
            # Gentle damping (0.75 step) ensures monotonic Gauss-Newton convergence
            W[:, k] = 0.25 * W[:, k] + 0.75 * wk_new
            if step == n_steps - 1:
                Sigs[k] = torch.cholesky_inverse(Lk)

    return W.to(torch.float32), Sigs.to(torch.float32)


@torch.no_grad()
def eval_accuracy(model: SmallCNN, x_te: torch.Tensor, y_te: torch.Tensor, W_chol: torch.Tensor | None = None) -> float:
    model.eval()
    if W_chol is None:
        logits = model(x_te)
    else:
        phi = extract_features_all(model, x_te)
        logits = phi @ W_chol
    return float((logits.argmax(dim=1) == y_te).float().mean().item()) * 100.0


@torch.no_grad()
def eval_ood_auroc(model: SmallCNN, x_id: torch.Tensor, x_ood: torch.Tensor,
                   mode: str, W_chol: torch.Tensor | None = None, Sig: torch.Tensor | None = None) -> dict:
    model.eval()
    out = {}
    labels = np.concatenate([np.zeros(len(x_id)), np.ones(len(x_ood))])  # 1 = OOD

    if mode == "softmax":
        p_id = F.softmax(model(x_id), dim=1)
        p_oo = F.softmax(model(x_ood), dim=1)
        msp_scores = np.concatenate([(1.0 - p_id.max(dim=1).values).cpu().numpy(),
                                     (1.0 - p_oo.max(dim=1).values).cpu().numpy()])
        ent_id = -(p_id * torch.log(p_id.clamp(min=1e-9))).sum(dim=1)
        ent_oo = -(p_oo * torch.log(p_oo.clamp(min=1e-9))).sum(dim=1)
        ent_scores = np.concatenate([ent_id.cpu().numpy(), ent_oo.cpu().numpy()])
        out["msp_auroc"] = round(float(roc_auc_score(labels, msp_scores)) * 100.0, 2)
        out["ent_auroc"] = round(float(roc_auc_score(labels, ent_scores)) * 100.0, 2)
    elif mode == "mse_chol":
        phi_id = extract_features_all(model, x_id)
        phi_oo = extract_features_all(model, x_ood)
        v_id = ((phi_id @ Sig) * phi_id).sum(dim=1)
        v_oo = ((phi_oo @ Sig) * phi_oo).sum(dim=1)
        scores = np.concatenate([v_id.cpu().numpy(), v_oo.cpu().numpy()])
        out["var_auroc"] = round(float(roc_auc_score(labels, scores)) * 100.0, 2)
    elif mode == "ratgn_chol":
        phi_id = extract_features_all(model, x_id)
        phi_oo = extract_features_all(model, x_ood)
        # Mean epistemic variance across all 10 Gauss-Newton Laplace posteriors + predicted-class variance
        sig_mean = Sig.mean(dim=0)
        vm_id = ((phi_id @ sig_mean) * phi_id).sum(dim=1)
        vm_oo = ((phi_oo @ sig_mean) * phi_oo).sum(dim=1)
        out["mean_var_auroc"] = round(float(roc_auc_score(labels, np.concatenate([vm_id.cpu().numpy(), vm_oo.cpu().numpy()]))) * 100.0, 2)
        # Predicted-class variance
        pred_id = (phi_id @ W_chol).argmax(dim=1)
        pred_oo = (phi_oo @ W_chol).argmax(dim=1)
        vp_id = torch.einsum("bi,bij,bj->b", phi_id, Sig[pred_id], phi_id)
        vp_oo = torch.einsum("bi,bij,bj->b", phi_oo, Sig[pred_oo], phi_oo)
        out["pred_var_auroc"] = round(float(roc_auc_score(labels, np.concatenate([vp_id.cpu().numpy(), vp_oo.cpu().numpy()]))) * 100.0, 2)
    return out


def train_one(loss_mode: str, x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor,
              epochs: int, seed: int, rat_c: float = 2.0, bs: int = 128):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = SmallCNN().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)

    n = len(y_tr)
    y_pm1 = one_hot_pm1(y_tr)
    ep1_acc = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for j in range(0, n, bs):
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
                    sigma_f = max(0.25, float(torch.sqrt(torch.mean(logits.detach() ** 2)).item()))
                    sc = rat_c / sigma_f
                    g_bar = max(1e-4, float(torch.mean((1.0 + sc * torch.abs(logits.detach())) ** (-4.0)).item()))
                psi_f = logits / (1.0 + sc * torch.abs(logits))
                psi_y = yb / (1.0 + sc * torch.abs(yb))
                loss = ((psi_f - psi_y) ** 2).mean() / g_bar
            else:
                raise ValueError(loss_mode)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
        if ep == 1:
            ep1_acc = eval_accuracy(model, x_te, y_te)

    final_acc = eval_accuracy(model, x_te, y_te)
    return model, ep1_acc, final_acc


def run_regime(name: str, x_tr_full, y_tr_full, x_te, y_te, x_ood,
               n_sub: int | None, noise_rate: float, epochs: int, seeds: list[int], do_ood: bool = False):
    print(f"\n=== Regime: {name} (N={n_sub or len(y_tr_full)}, noise={noise_rate*100:.0f}%, epochs={epochs}, {len(seeds)} seeds) ===", flush=True)
    arms = ["Softmax_CE", "MSE_SGD", "MSE_Chol", "RatGN_SGD", "RatGN_Chol"]
    rec = {a: {"ep1": [], "final": []} for a in arms}
    ood_rec = {"Softmax_CE": [], "MSE_Chol": [], "RatGN_Chol": []}

    for sd in seeds:
        g = torch.Generator(device=DEVICE).manual_seed(sd * 1000 + (n_sub or 60000) + int(noise_rate * 100))
        if n_sub is not None and n_sub < len(y_tr_full):
            # Stratified subset so every class has equal samples
            idxs = []
            per_c = n_sub // 10
            for c in range(10):
                ci = torch.nonzero(y_tr_full == c, as_tuple=False).squeeze(1)
                perm_c = ci[torch.randperm(len(ci), generator=g, device=DEVICE)[:per_c]]
                idxs.append(perm_c)
            sel = torch.cat(idxs)
            x_tr = x_tr_full[sel]
            y_tr = y_tr_full[sel].clone()
        else:
            x_tr = x_tr_full
            y_tr = y_tr_full.clone()

        if noise_rate > 0.0:
            flip_mask = torch.rand(len(y_tr), generator=g, device=DEVICE) < noise_rate
            rand_lbl = torch.randint(0, 10, (len(y_tr),), generator=g, device=DEVICE)
            y_tr = torch.where(flip_mask, rand_lbl, y_tr)

        y_pm1 = one_hot_pm1(y_tr)
        lam = 1.0 if len(y_tr) >= 5000 else 2.0

        # 1. Softmax CE
        m_sm, e1_sm, fn_sm = train_one("softmax", x_tr, y_tr, x_te, y_te, epochs, sd)
        rec["Softmax_CE"]["ep1"].append(e1_sm); rec["Softmax_CE"]["final"].append(fn_sm)
        if do_ood:
            ood_rec["Softmax_CE"].append(eval_ood_auroc(m_sm, x_te, x_ood, "softmax"))

        # 2 & 3. MSE SGD + MSE Cholesky
        m_ms, e1_ms, fn_ms = train_one("mse", x_tr, y_tr, x_te, y_te, epochs, sd)
        phi_ms = extract_features_all(m_ms, x_tr)
        W_ms, Sig_ms = solve_unweighted_cholesky(phi_ms, y_pm1, lam=lam)
        fn_mc = eval_accuracy(m_ms, x_te, y_te, W_ms)
        rec["MSE_SGD"]["ep1"].append(e1_ms); rec["MSE_SGD"]["final"].append(fn_ms)
        rec["MSE_Chol"]["ep1"].append(e1_ms); rec["MSE_Chol"]["final"].append(fn_mc)
        if do_ood:
            ood_rec["MSE_Chol"].append(eval_ood_auroc(m_ms, x_te, x_ood, "mse_chol", W_ms, Sig_ms))

        # 4 & 5. RatGN SGD + Exact Gauss-Newton Cholesky
        m_rg, e1_rg, fn_rg = train_one("ratgn", x_tr, y_tr, x_te, y_te, epochs, sd, rat_c=2.0)
        phi_rg = extract_features_all(m_rg, x_tr)
        w_init = torch.cat([m_rg.head.weight.detach().T, m_rg.head.bias.detach().unsqueeze(0)], dim=0)
        W_rg, Sigs_rg = solve_ratgn_cholesky(phi_rg, y_pm1, w_init, c=2.0, lam=lam, n_steps=5)
        fn_rc = eval_accuracy(m_rg, x_te, y_te, W_rg)
        rec["RatGN_SGD"]["ep1"].append(e1_rg); rec["RatGN_SGD"]["final"].append(fn_rg)
        rec["RatGN_Chol"]["ep1"].append(e1_rg); rec["RatGN_Chol"]["final"].append(fn_rc)
        if do_ood:
            ood_rec["RatGN_Chol"].append(eval_ood_auroc(m_rg, x_te, x_ood, "ratgn_chol", W_rg, Sigs_rg))

    summary = {}
    for a in arms:
        e1 = np.array(rec[a]["ep1"])
        fn = np.array(rec[a]["final"])
        summary[a] = {
            "ep1_mean": round(float(e1.mean()), 2), "ep1_std": round(float(e1.std(ddof=1)), 2),
            "final_mean": round(float(fn.mean()), 2), "final_std": round(float(fn.std(ddof=1)), 2),
            "per_seed": [round(float(v), 2) for v in fn],
        }
        print(f"  {a:12s} | Ep1: {e1.mean():6.2f}% +/- {e1.std(ddof=1):4.2f} | Final: {fn.mean():6.2f}% +/- {fn.std(ddof=1):4.2f}", flush=True)

    ood_summary = {}
    if do_ood:
        print("  --- OOD Detection AUROC (Clean MNIST vs Fashion-MNIST) ---", flush=True)
        for k, rows in ood_rec.items():
            ood_summary[k] = {
                mk: f"{np.mean([r[mk] for r in rows]):.2f} +/- {np.std([r[mk] for r in rows], ddof=1):.2f}"
                for mk in rows[0].keys()
            }
            print(f"  {k:12s} | {ood_summary[k]}", flush=True)

    return {"accuracy": summary, "ood": ood_summary}


def main():
    t0 = time.perf_counter()
    x_tr, y_tr, x_te, y_te, x_ood = load_tensors()
    seeds = [101, 102, 103, 104, 105]
    print(f"Loaded MNIST + FashionMNIST on {DEVICE} ({len(y_tr)} train / {len(y_te)} test)", flush=True)

    results = {}
    results["clean_60k"] = run_regime("Clean 60k MNIST", x_tr, y_tr, x_te, y_te, x_ood, None, 0.0, 10, seeds, do_ood=True)
    results["lowdata_500"] = run_regime("Low-Data N=500", x_tr, y_tr, x_te, y_te, x_ood, 500, 0.0, 25, seeds)
    results["lowdata_2000"] = run_regime("Low-Data N=2000", x_tr, y_tr, x_te, y_te, x_ood, 2000, 0.0, 25, seeds)
    results["lowdata_5000"] = run_regime("Low-Data N=5000", x_tr, y_tr, x_te, y_te, x_ood, 5000, 0.0, 20, seeds)
    results["noise_20pct"] = run_regime("20% Label Noise (60k)", x_tr, y_tr, x_te, y_te, x_ood, None, 0.20, 10, seeds)
    results["noise_40pct"] = run_regime("40% Label Noise (60k)", x_tr, y_tr, x_te, y_te, x_ood, None, 0.40, 10, seeds)

    el = time.perf_counter() - t0
    payload = {"experiment": "H48_MNIST_RatGN_5Seed", "elapsed_sec": round(el, 1), "seeds": seeds, "regimes": results}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nDone in {el:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

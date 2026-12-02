"""
Experiment H24: HalfKP Capacity Scaling (128 vs 256 vs 512 vs 768 Units) under H20 Student-t Loss
==================================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

Tests whether H20 (Robust Bayesian Student-t Precision Weighting w_i = 1 / (1 + z_i^2 / 4))
unlocks wider Direct-SCReLU HalfKP architectures without overfitting on the exact same
leak-free game-split clean H17+H10 dataset (tmp_h26_clean_d6_dataset.npz):
  - H1 = 128  (F_DIM =   942 Cholesky)
  - H1 = 256  (F_DIM = 1,070 Cholesky)  [V11.2 / V12 baseline width]
  - H1 = 512  (F_DIM = 1,326 Cholesky)
  - H1 = 768  (F_DIM = 1,582 Cholesky)
Also compares Uniform MSE vs Student-t at H1=256 and H1=512 on the fresh clean H17+H10 data!
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from chess_v11_nnue import DEVICE, HKP_IN, extract_v11_lin_and_hkp, load_cpp_v11, screlu
from exp_h11_surprise_replay import fit_linear_anchor_and_uncertainty, preextract_all


class WideHalfKPNNUE(nn.Module):
    def __init__(self, h1: int):
        super().__init__()
        self.h1 = h1
        self.emb = nn.EmbeddingBag(HKP_IN + 1, h1, mode="sum", padding_idx=HKP_IN)
        self.b1 = nn.Parameter(torch.full((h1,), 0.15))
        self.drop = nn.Dropout(0.25)
        self.res_head = nn.Linear(h1, 1, bias=False)
        nn.init.normal_(self.emb.weight, std=0.03)
        with torch.no_grad():
            self.emb.weight[HKP_IN].zero_()
        nn.init.zeros_(self.res_head.weight)

    def encode_z(self, idx_my: torch.Tensor, idx_op: torch.Tensor) -> torch.Tensor:
        z = 0.5 * (screlu(self.emb(idx_my) + self.b1) - screlu(self.emb(idx_op) + self.b1))
        return self.drop(z) if self.training else z

    def forward(self, idx_my: torch.Tensor, idx_op: torch.Tensor):
        z = self.encode_z(idx_my, idx_op)
        return self.res_head(z).squeeze(-1), z


@torch.no_grad()
def exact_cholesky_wide(lib, net: WideHalfKPNNUE, bb_tr, mt_tr, y_tr, bb_va, mt_va, y_va, obs_var: float = 0.14):
    net.eval()
    h1 = net.h1
    fdim = 807 + h1 + 7
    inv_v = 1.0 / obs_var
    gram = torch.zeros((fdim, fdim), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((fdim,), device=DEVICE, dtype=torch.float64)
    n = len(y_tr)
    for j in range(0, n, 16384):
        lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb_tr[j:j + 16384], mt_tr[j:j + 16384])
        z = net.encode_z(im, io)
        phi = torch.cat([lin, z, tot7], dim=1).to(torch.float64)
        yb = torch.from_numpy(y_tr[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        gram += phi.T @ phi
        rhs += phi.T @ yb

    scale = max(1.0, float(n) * inv_v)
    prior64 = torch.full((fdim,), 0.035 * scale, device=DEVICE, dtype=torch.float64)
    prior64[384:768] = 0.050 * scale
    prior64[768:774] = 1.0
    prior64[774:780] = 0.030 * scale
    prior64[780:807] = 0.002 * scale
    prior64[799:803] = 0.010 * scale
    prior64[807:807 + h1] = 0.015 * scale
    prior64[807 + h1:fdim] = 0.5

    lam64 = torch.diag(prior64) + inv_v * gram
    L = torch.linalg.cholesky(lam64 + 1e-6 * torch.eye(fdim, device=DEVICE, dtype=torch.float64))
    w64 = torch.cholesky_solve((inv_v * rhs).unsqueeze(-1), L).squeeze(-1)
    w64[807 + h1:fdim] = 0.0
    w = w64.to(torch.float32)

    se = 0.0
    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    for j in range(0, len(y_va), 16384):
        lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb_va[j:j + 16384], mt_va[j:j + 16384])
        z = net.encode_z(im, io)
        phi = torch.cat([lin, z, tot7], dim=1)
        se += float((((phi @ w) - va_y_t[j:j + 16384]) ** 2).sum().item())
    return se / len(y_va), float(w[807:807 + h1].norm().item())


def run_width(lib, h1: int, use_student_t: bool, w_vec: torch.Tensor,
              tr_my, tr_op, tr_res, y_tr, bb_tr, mt_tr,
              va_my, va_op, va_mu_lin, y_va, bb_va, mt_va, epochs: int = 8):
    torch.manual_seed(2026)
    np.random.seed(2026)
    net = WideHalfKPNNUE(h1).to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 8e-4, "weight_decay": 6e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 8e-4, "weight_decay": 3e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=8e-5)

    n_tr, n_va = len(y_tr), len(y_va)
    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    va_mu_t = va_mu_lin.to(DEVICE)
    base_mse = float(((va_mu_t - va_y_t) ** 2).mean().item())
    best_sgd = base_mse
    best_ep = 0
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, 4096):
            idx = perm[j:j + 4096]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            rb = tr_res[idx].to(device=DEVICE)
            wb = w_vec[idx].to(device=DEVICE)
            pr, _ = net(im, io)
            loss = (wb * (pr - rb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
        sched.step()

        net.eval()
        se = 0.0
        with torch.no_grad():
            for j in range(0, n_va, 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                pr, _ = net(im, io)
                se += float(((va_mu_t[j:j + 16384] + pr - va_y_t[j:j + 16384]) ** 2).sum().item())
        vm = se / n_va
        if vm < best_sgd:
            best_sgd = vm; best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    chol_mse, hkp_l2 = exact_cholesky_wide(lib, net, bb_tr, mt_tr, y_tr, bb_va, mt_va, y_va)
    sgd_g = (base_mse - best_sgd) / base_mse * 100.0
    chol_g = (base_mse - chol_mse) / base_mse * 100.0
    tag = f"H1={h1:3d}_{'student_t' if use_student_t else 'uniform  '}"
    print(
        f"  [{tag}] ({time.perf_counter()-t0:4.1f}s) | SGD={best_sgd:.6f} ({sgd_g:+.2f}%, ep={best_ep}) | "
        f"Exact Cholesky={chol_mse:.6f} ({chol_g:+.2f}%) | ||w_hkp||={hkp_l2:.3f}",
        flush=True,
    )
    return {
        "h1": h1, "student_t": use_student_t, "base_mse": round(base_mse, 6),
        "sgd_mse": round(best_sgd, 6), "sgd_gain_pct": round(sgd_g, 3), "best_ep": best_ep,
        "chol_mse": round(chol_mse, 6), "chol_gain_pct": round(chol_g, 3), "hkp_l2": round(hkp_l2, 4),
    }


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_v11(work_dir)
    ds = np.load(work_dir / "tmp_h26_clean_d6_dataset.npz")
    bb_tr, mt_tr, y_tr = ds["bb_tr"], ds["mt_tr"], ds["y_tr"]
    bb_va, mt_va, y_va = ds["bb_va"], ds["mt_va"], ds["y_va"]
    print(f"=== EXPERIMENT H24: HalfKP CAPACITY SCALING (128/256/512/768) ON CLEAN H17+H10 DATA ({len(y_tr):,} tr / {len(y_va):,} val) ===", flush=True)

    w_lin, sig_lin = fit_linear_anchor_and_uncertainty(lib, bb_tr, mt_tr, y_tr)
    tr_my, tr_op, tr_mu_lin, tr_sig = preextract_all(lib, bb_tr, mt_tr, y_tr, w_lin, sig_lin)
    va_my, va_op, va_mu_lin, va_sig = preextract_all(lib, bb_va, mt_va, y_va, w_lin, sig_lin)

    tr_res = torch.from_numpy(y_tr) - tr_mu_lin
    z2 = (tr_res ** 2) / (0.14 + tr_sig ** 2)
    w_unif = torch.ones_like(tr_res)
    w_st = 1.0 / (1.0 + z2 / 4.0)
    w_st = w_st / w_st.mean()

    res = {}
    for h1, st in [(256, False), (512, False), (128, True), (256, True), (512, True), (768, True)]:
        key = f"h1_{h1}_{'st' if st else 'unif'}"
        res[key] = run_width(lib, h1, st, w_st if st else w_unif,
                             tr_my, tr_op, tr_res, y_tr, bb_tr, mt_tr,
                             va_my, va_op, va_mu_lin, y_va, bb_va, mt_va, epochs=8)

    out_p = work_dir / "exp_h24_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved H24 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

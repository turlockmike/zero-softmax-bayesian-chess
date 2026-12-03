"""
H51: Fixing Multi-Class RatGN — Zero-Softmax Margin-Centered Decision Geometry
==============================================================================
H49b and H49c exposed the exact failure mode of naive coordinate-wise {-1, +1} RatGN
on large-K (20 Newsgroups, K=20) and hard BatchNorm vision (CIFAR-10 ResNet-18):
  - With {-1, +1}^K targets, ZERO targets lie near 0, and (K-1)/K (90-95%) of outputs
    are easy negatives (-1) that dominate sigma_f and starve the true positive class.

In K-class classification, the TRUE decision boundary is NOT f_k = 0 — it is the
pairwise class margin:
    m_{ik} = f_{i, y_i} - f_{i, k}   (for all rival classes k != y_i)
where m_{ik} = 0 is literally the decision boundary, m_{ik} >> 0 means rival k is
already defeated ("up a queen"), and m_{ik} < 0 is an active misclassification.

Applying our EXACT 1-fraction zero-softmax unit-curvature principle to m_{ik}:
    L_MarginRatGN(theta) = E[(psi(m_{ik}) - psi(M))^2] / E[psi'(m_{ik})^2] + beta * E[mean_k(f_{ik})^2]

Compares 6 methods across 5 seeds [301..305] on the exact H49c benchmarks:
  1. Softmax_CE_lr1e3   : Standard Softmax Cross-Entropy (lr=1e-3)
  2. Softmax_CE_lr3e3   : LR-tuned Softmax Cross-Entropy (lr=3e-3)
  3. MSE_SGD            : Standard zero-softmax {-1, +1} MSE (lr=1e-3)
  4. RatGN_Coord        : Naive coordinate-wise {-1, +1} RatGN (c=2.0) — H49c baseline
  5. MarginRatGN_Sym    : Symmetric zero-softmax pairwise margin RatGN (c=2.0, M=2.0)
  6. MarginRatGN_Asym   : Asymmetric zero-softmax pairwise margin RatGN (strong squash on
                          won margins m > 0; gentle polynomial tail on mistakes m < 0)

Benchmarks (5 seeds each, strictly reusing cached data in ROOT / "data"):
  - 20 Newsgroups SVD-256 (K=20): Full 11.3k & Low-Data N=1,000
  - Forest Covertype (K=7): Full 40k
  - Fashion-MNIST (K=10): Full 60k & Low-Data N=1,000
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from exp_h49c_other_classification_ratgn import (
    DEVICE,
    SmallCNN,
    TabularResMLP,
    TextMLP,
    load_20newsgroups_or_fallback,
    load_covertype_or_fallback,
    load_fashion_mnist,
    stratified_subset,
)

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "exp_h51_multiclass_margin_ratgn.json"


def _compute_margins(logits: torch.Tensor, y: torch.Tensor):
    """Return pairwise margins m_{ik} = f_{i, y_i} - f_{i, k} for all k != y_i, shape (B, K-1)."""
    B, K = logits.shape
    f_true = logits.gather(1, y.unsqueeze(1))  # (B, 1)
    diff = f_true - logits                      # (B, K), zero on true class
    mask = torch.ones((B, K), device=logits.device, dtype=torch.bool)
    mask.scatter_(1, y.unsqueeze(1), False)
    return diff[mask].view(B, K - 1)


def loss_ratgn_coord(logits: torch.Tensor, y: torch.Tensor, K: int, c: float = 2.0) -> torch.Tensor:
    y_oh = torch.full_like(logits, -1.0)
    y_oh.scatter_(1, y.unsqueeze(1), 1.0)
    with torch.no_grad():
        sf = torch.sqrt((logits.detach() ** 2).mean()).clamp_min(0.25)
        sc = c / sf
        g_bar = ((1.0 + sc * logits.detach().abs()) ** (-4.0)).mean().clamp_min(1e-4)
    psi_f = logits / (1.0 + sc * logits.abs())
    psi_y = y_oh / (1.0 + sc * y_oh.abs())
    return ((psi_f - psi_y) ** 2).mean() / g_bar


def loss_margin_ratgn(
    logits: torch.Tensor,
    y: torch.Tensor,
    c_pos: float = 2.0,
    c_neg: float = 2.0,
    target_m: float = 2.0,
    gauge_w: float = 0.02,
) -> torch.Tensor:
    """
    Zero-softmax unit-curvature rational loss on pairwise class margins m_{ik} = f_y - f_k.
      - c_pos = c_neg = 2.0  -> MarginRatGN_Sym  (symmetric rational squash around boundary m=0)
      - c_pos = 2.0, c_neg = 0.25 -> MarginRatGN_Asym (strong squash on won margins m>0,
        gentle polynomial tail on active errors m<0 so mistakes get full corrective push)
    """
    m = _compute_margins(logits, y)  # (B, K-1)
    with torch.no_grad():
        sm = torch.sqrt((m.detach() ** 2).mean()).clamp_min(0.50)
        s_pos = c_pos / sm
        s_neg = c_neg / sm
        s_m = torch.where(m.detach() >= 0.0, s_pos, s_neg)
        psi_p2 = (1.0 + s_m * m.detach().abs()) ** (-4.0)
        g_bar = psi_p2.mean().clamp_min(1e-3)

    s_eff = torch.where(m >= 0.0, s_pos, s_neg)
    psi_m = m / (1.0 + s_eff * m.abs())
    psi_t = target_m / (1.0 + s_pos * target_m)
    loss = ((psi_m - psi_t) ** 2).mean() / g_bar
    if gauge_w > 0.0:
        loss = loss + gauge_w * (logits.mean(dim=1) ** 2).mean()
    return loss


@torch.no_grad()
def eval_acc(model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor, bs: int = 1024) -> float:
    model.eval()
    correct = 0
    for j in range(0, len(y_te), bs):
        logits = model(x_te[j:j + bs])
        correct += int((logits.argmax(dim=1) == y_te[j:j + bs]).sum().item())
    return 100.0 * correct / len(y_te)


def run_benchmark(
    name: str,
    model_fn,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    K: int,
    epochs: int,
    bs: int,
    seeds: list[int],
    thresholds: list[float],
):
    print(f"\n=== {name} (N_tr={len(y_tr)}, N_te={len(y_te)}, K={K}, ep={epochs}, bs={bs}, {len(seeds)} seeds) ===", flush=True)
    arms = [
        ("Softmax_CE_lr1e3", 1e-3),
        ("Softmax_CE_lr3e3", 3e-3),
        ("MSE_SGD", 1e-3),
        ("RatGN_Coord", 1e-3),
        ("MarginRatGN_Sym", 1e-3),
        ("MarginRatGN_Asym", 1e-3),
    ]
    per_arm = {a: {"final": [], "ep1": [], "sec": [], "th": {str(t): [] for t in thresholds}} for a, _ in arms}

    for si, sd in enumerate(seeds):
        torch.manual_seed(sd)
        np.random.seed(sd)
        base_model = model_fn().to(DEVICE)
        init_state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

        n_tr = len(y_tr)
        perms = []
        g = torch.Generator(device=DEVICE)
        g.manual_seed(sd * 997 + 13)
        for _ in range(epochs):
            perms.append(torch.randperm(n_tr, generator=g, device=DEVICE))

        seed_accs = {}
        for arm_name, lr in arms:
            model = model_fn().to(DEVICE)
            model.load_state_dict({k: v.clone() for k, v in init_state.items()})
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

            hit_st = {t: None for t in thresholds}
            step = 0
            ep1_acc = 0.0
            n_batches = (n_tr + bs - 1) // bs
            eval_every = max(1, n_batches // 4)

            torch.cuda.synchronize()
            t_train = 0.0
            for ep in range(epochs):
                perm = perms[ep]
                model.train()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for bi, j in enumerate(range(0, n_tr, bs)):
                    idx = perm[j:j + bs]
                    xb, yb = x_tr[idx], y_tr[idx]
                    opt.zero_grad(set_to_none=True)
                    logits = model(xb)
                    if arm_name.startswith("Softmax"):
                        loss = F.cross_entropy(logits, yb)
                    elif arm_name == "MSE_SGD":
                        y_oh = torch.full_like(logits, -1.0)
                        y_oh.scatter_(1, yb.unsqueeze(1), 1.0)
                        loss = ((logits - y_oh) ** 2).mean()
                    elif arm_name == "RatGN_Coord":
                        loss = loss_ratgn_coord(logits, yb, K=K, c=2.0)
                    elif arm_name == "MarginRatGN_Sym":
                        loss = loss_margin_ratgn(logits, yb, c_pos=2.0, c_neg=2.0, target_m=2.0)
                    elif arm_name == "MarginRatGN_Asym":
                        loss = loss_margin_ratgn(logits, yb, c_pos=2.0, c_neg=0.25, target_m=2.0)
                    loss.backward()
                    opt.step()
                    step += 1

                    need_eval = ((bi + 1) % eval_every == 0) or (bi + 1 == n_batches)
                    if need_eval and any(v is None for v in hit_st.values()):
                        torch.cuda.synchronize()
                        t_train += time.perf_counter() - t0
                        acc_now = eval_acc(model, x_te, y_te)
                        for th in thresholds:
                            if hit_st[th] is None and acc_now >= th:
                                hit_st[th] = (step, t_train)
                        model.train()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                torch.cuda.synchronize()
                t_train += time.perf_counter() - t0
                sched.step()
                if ep == 0:
                    ep1_acc = eval_acc(model, x_te, y_te)

            final_acc = eval_acc(model, x_te, y_te)
            per_arm[arm_name]["final"].append(final_acc)
            per_arm[arm_name]["ep1"].append(ep1_acc)
            per_arm[arm_name]["sec"].append(t_train)
            for th in thresholds:
                if hit_st[th] is not None:
                    per_arm[arm_name]["th"][str(th)].append(hit_st[th])
            seed_accs[arm_name] = final_acc

        print(
            f"  [Seed {si+1}/{len(seeds)} sd={sd}] "
            f"SM1e3={seed_accs['Softmax_CE_lr1e3']:.2f}% SM3e3={seed_accs['Softmax_CE_lr3e3']:.2f}% "
            f"MSE={seed_accs['MSE_SGD']:.2f}% Coord={seed_accs['RatGN_Coord']:.2f}% "
            f"MrgSym={seed_accs['MarginRatGN_Sym']:.2f}% MrgAsym={seed_accs['MarginRatGN_Asym']:.2f}%",
            flush=True,
        )

    summary = {}
    print(f"  --- Summary: {name} ---", flush=True)
    for arm_name, _ in arms:
        d = per_arm[arm_name]
        f_m, f_s = float(np.mean(d["final"])), float(np.std(d["final"]))
        e1_m, e1_s = float(np.mean(d["ep1"])), float(np.std(d["ep1"]))
        t_m = float(np.mean(d["sec"]))
        th_sum = {}
        th_str = []
        for th in thresholds:
            hits = d["th"][str(th)]
            if hits:
                ms = float(np.mean([h[0] for h in hits]))
                mt = float(np.mean([h[1] for h in hits]))
                th_sum[str(th)] = {"steps": round(ms, 1), "sec": round(mt, 3), "reached": f"{len(hits)}/{len(seeds)}"}
                th_str.append(f"{th:g}%@{ms:.0f}st/{mt:.2f}s({len(hits)}/{len(seeds)})")
            else:
                th_sum[str(th)] = {"steps": None, "sec": None, "reached": f"0/{len(seeds)}"}
                th_str.append(f"{th:g}%@---")
        summary[arm_name] = {
            "ep1_mean": round(e1_m, 2), "ep1_std": round(e1_s, 2),
            "final_mean": round(f_m, 2), "final_std": round(f_s, 2),
            "train_sec_mean": round(t_m, 2),
            "thresholds": th_sum,
            "per_seed_final": [round(x, 2) for x in d["final"]],
        }
        print(
            f"  {arm_name:18s} | Ep1={e1_m:5.2f}+/-{e1_s:4.2f} | Final={f_m:5.2f}+/-{f_s:4.2f} | "
            f"GPU={t_m:5.2f}s | {' | '.join(th_str)}",
            flush=True,
        )
    return summary


def main():
    t_all = time.perf_counter()
    seeds = [301, 302, 303, 304, 305]
    print(f"H51 Multi-Class MarginRatGN Benchmark | device={DEVICE} | seeds={seeds}", flush=True)

    # Warmup CUDA
    _w = torch.randn((256, 256), device=DEVICE)
    _ = _w @ _w
    torch.cuda.synchronize()

    out = {"experiment": "H51_multiclass_margin_ratgn", "seeds": seeds, "benchmarks": {}}

    # 1. 20 Newsgroups (K=20) — where naive RatGN failed hardest!
    ng = load_20newsgroups_or_fallback(digits_already_used=False)[0]
    x_tr, y_tr, x_te, y_te, d_in, K = ng["x_tr"], ng["y_tr"], ng["x_te"], ng["y_te"], ng["in_dim"], ng["n_classes"]
    out["benchmarks"]["20Newsgroups_Full"] = run_benchmark(
        "20Newsgroups SVD-256 Full (K=20)", lambda: TextMLP(d_in, K),
        x_tr, y_tr, x_te, y_te, K=K, epochs=20, bs=128, seeds=seeds, thresholds=[60.0, 68.0, 70.0, 71.0],
    )
    x_lo, y_lo = stratified_subset(x_tr, y_tr, 1000, seed=777)
    out["benchmarks"]["20Newsgroups_Low1000"] = run_benchmark(
        "20Newsgroups SVD-256 Low-Data N=1,000 (K=20)", lambda: TextMLP(d_in, K),
        x_lo, y_lo, x_te, y_te, K=K, epochs=30, bs=64, seeds=seeds, thresholds=[45.0, 52.0, 56.0, 58.0],
    )

    # 2. Forest Covertype (K=7)
    cov = load_covertype_or_fallback()
    x_tr, y_tr, x_te, y_te, d_in, K = cov["x_tr"], cov["y_tr"], cov["x_te"], cov["y_te"], cov["in_dim"], cov["n_classes"]
    out["benchmarks"]["Covertype_Full40k"] = run_benchmark(
        "Forest Covertype Full 40k (K=7)", lambda: TabularResMLP(d_in, K),
        x_tr, y_tr, x_te, y_te, K=K, epochs=15, bs=256, seeds=seeds, thresholds=[75.0, 80.0, 84.0, 85.0],
    )

    # 3. Fashion-MNIST (K=10)
    x_tr, y_tr, x_te, y_te = load_fashion_mnist()
    out["benchmarks"]["FashionMNIST_Full60k"] = run_benchmark(
        "Fashion-MNIST Full 60k (K=10)", lambda: SmallCNN(feat_dim=128, n_classes=10),
        x_tr, y_tr, x_te, y_te, K=10, epochs=12, bs=128, seeds=seeds, thresholds=[88.0, 90.0, 91.5, 92.5],
    )
    x_lo, y_lo = stratified_subset(x_tr, y_tr, 1000, seed=777)
    out["benchmarks"]["FashionMNIST_Low1000"] = run_benchmark(
        "Fashion-MNIST Low-Data N=1,000 (K=10)", lambda: SmallCNN(feat_dim=128, n_classes=10),
        x_lo, y_lo, x_te, y_te, K=10, epochs=25, bs=128, seeds=seeds, thresholds=[75.0, 80.0, 82.0, 83.5],
    )

    out["total_sec"] = round(time.perf_counter() - t_all, 1)
    RES_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nAll H51 benchmarks complete in {out['total_sec']}s -> {RES_PATH}", flush=True)


if __name__ == "__main__":
    main()

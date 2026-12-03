"""
H49b: Reviewer-Proof CIFAR-10 ResNet-18 Benchmark — RatGN vs LR-Tuned Softmax CE & MSE
======================================================================================
Controlled 3-seed comparison (seeds [201, 202, 203], 30 epochs, bs=128, AdamW, cosine LR)
on standard CIFAR-10 ResNet-18 (3x3 conv1 stride 1, no initial maxpool, ~11.17M params,
512-dim penultimate feature vector phi(x) + bias = 513-dim for exact closed-form Cholesky).

Directly addresses the LR-control critique from MNIST by pitting RatGN against BOTH
default-LR and 3x LR-tuned Softmax Cross-Entropy on identical backbones & augmentation:

  1. Softmax_CE_lr1e3 : Standard 10-way Softmax CE (lr=1e-3, wd=1e-2)
  2. Softmax_CE_lr3e3 : LR-tuned Softmax CE (lr=3e-3, wd=1e-2) — tests geometry vs LR
  3. MSE_SGD_lr1e3    : Zero-softmax MSE on {-1, +1} one-hot targets (lr=1e-3, wd=1e-2)
       + MSE_Chol     : Exact unweighted 513x513 Cholesky readout on frozen penultimate features
  4. RatGN_c20_lr1e3  : Zero-softmax 1-fraction RatGN E[(psi(f)-psi(y))^2] / E[psi'(f)^2]
                        with psi(u) = u / (1 + c*|u|/sigma_f), c=2.0, sigma_min=0.25 (lr=1e-3, wd=1e-2)
       + RatGN_Chol   : Exact 5-step Gauss-Newton 513x513 Cholesky readout (float64)
  5. RatGN_SkipEasy50 : True compute-saving Skip-Easy RatGN — runs no_grad forward on pool
                        batch bs=256, scores unsupervised decision sensitivity
                        w_i = mean_k psi'(f_ik)^2, and runs forward+backward ONLY on the
                        top-50% (128) boundary samples (half the backward passes per epoch!).
       + RatGN_SkipEasy50_Chol : Exact 5-step Gauss-Newton 513x513 Cholesky readout

Also runs a 1-seed Low-Data N=5,000 (10% labeled CIFAR-10, stratified, 60 epochs) regime
across all 5 arms (+ Cholesky readouts) to test sample efficiency.

Logs EVERY epoch: test accuracy, exact GPU training seconds (synchronized once per epoch,
never per batch), optimizer steps, backward-pass sample budget, and exact epochs/steps/
backward-samples/seconds to reach accuracy thresholds [70, 75, 80, 85, 88, 90]%.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_PATH = ROOT / "results" / "exp_h49b_cifar10_ratgn.json"

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

FULL_THRESHOLDS = [70.0, 75.0, 80.0, 85.0, 88.0, 90.0]
LOWDATA_THRESHOLDS = [50.0, 60.0, 65.0, 70.0, 75.0, 80.0]

ARMS_CONFIG = [
    {"name": "Softmax_CE_lr1e3", "loss": "softmax", "lr": 1e-3, "wd": 1e-2, "skip_easy": False},
    {"name": "Softmax_CE_lr3e3", "loss": "softmax", "lr": 3e-3, "wd": 1e-2, "skip_easy": False},
    {"name": "MSE_SGD_lr1e3",    "loss": "mse",     "lr": 1e-3, "wd": 1e-2, "skip_easy": False},
    {"name": "RatGN_c20_lr1e3",  "loss": "ratgn",   "lr": 1e-3, "wd": 1e-2, "skip_easy": False},
    {"name": "RatGN_SkipEasy50", "loss": "ratgn",   "lr": 1e-3, "wd": 1e-2, "skip_easy": True},
]


# ---------------------------------------------------------------------------
# Standard CIFAR-10 ResNet-18 (3x3 conv1 stride 1, no maxpool, ~11.17M params)
# ---------------------------------------------------------------------------

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out, inplace=True)


class CIFARResNet18(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(512, num_classes)
        self._init_weights()

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        h = self.avgpool(h)
        return torch.flatten(h, 1)  # [B, 512]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract(x))


# ---------------------------------------------------------------------------
# GPU-Resident CIFAR-10 Loading & Exact Vectorized Standard Augmentation
# ---------------------------------------------------------------------------

def load_cifar10():
    """
    Loads CIFAR-10 into ROOT/data and keeps uint8 NHWC/NCHW tensors on DEVICE.
    Keeping uint8 images on GPU (~150 MB) eliminates Windows DataLoader overhead
    while preserving exact standard RandomCrop(32, padding=4) + RandomHorizontalFlip
    + per-channel CIFAR-10 normalization.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr = datasets.CIFAR10(str(DATA_DIR), train=True, download=True)
    te = datasets.CIFAR10(str(DATA_DIR), train=False, download=True)

    # tr.data / te.data: numpy uint8 [N, 32, 32, 3]
    x_tr_u8 = torch.from_numpy(tr.data).permute(0, 3, 1, 2).contiguous().to(DEVICE)
    y_tr = torch.tensor(tr.targets, dtype=torch.long, device=DEVICE)

    x_te_u8 = torch.from_numpy(te.data).permute(0, 3, 1, 2).contiguous().to(DEVICE)
    y_te = torch.tensor(te.targets, dtype=torch.long, device=DEVICE)

    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32, device=DEVICE).view(1, 3, 1, 1)

    x_te_norm = (x_te_u8.float().div_(255.0) - mean_t) / std_t
    return x_tr_u8, y_tr, x_te_norm, y_te, mean_t, std_t


class CifarAugmenter:
    """Exact GPU-native RandomCrop(32, padding=4, fill=0) + RandomHorizontalFlip(0.5) + Normalize."""

    def __init__(self, mean_t: torch.Tensor, std_t: torch.Tensor, device: torch.device):
        self.mean_t = mean_t
        self.std_t = std_t
        self.device = device
        self.arange32 = torch.arange(32, device=device)

    def __call__(self, x_u8: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        bsz = x_u8.shape[0]
        # Pad in [0, 1] space with 0.0 (identical to torchvision RandomCrop(32, padding=4) before Normalize)
        x_f = x_u8.float().mul_(1.0 / 255.0)
        xp = F.pad(x_f, (4, 4, 4, 4), mode="constant", value=0.0)  # [B, 3, 40, 40]

        top = torch.randint(0, 9, (bsz,), generator=gen, device=self.device)
        left = torch.randint(0, 9, (bsz,), generator=gen, device=self.device)

        b_idx = torch.arange(bsz, device=self.device)[:, None, None]
        h_idx = top[:, None, None] + self.arange32[None, :, None]
        w_idx = left[:, None, None] + self.arange32[None, None, :]

        # Index in BHWC layout -> [B, 32, 32, 3] -> NCHW
        cropped = xp.permute(0, 2, 3, 1)[b_idx, h_idx, w_idx].permute(0, 3, 1, 2).contiguous()

        flip_mask = torch.rand((bsz,), generator=gen, device=self.device) < 0.5
        cropped = torch.where(flip_mask[:, None, None, None], cropped.flip(-1), cropped)

        return (cropped - self.mean_t) / self.std_t


def one_hot_pm1(y: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
    oh = torch.full((len(y), n_classes), -1.0, device=y.device, dtype=torch.float32)
    oh.scatter_(1, y.unsqueeze(1), 1.0)
    return oh


# ---------------------------------------------------------------------------
# Feature Extraction, Evaluation & Exact 513x513 Closed-Form Cholesky Solvers
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_features_u8(model: CIFARResNet18, x_u8: torch.Tensor,
                        mean_t: torch.Tensor, std_t: torch.Tensor, bs: int = 512) -> torch.Tensor:
    """Extracts clean unaugmented 513-dim features [phi(x), 1] in float32."""
    model.eval()
    feats = []
    for j in range(0, len(x_u8), bs):
        xb = (x_u8[j:j + bs].float().mul_(1.0 / 255.0) - mean_t) / std_t
        h = model.extract(xb).float()
        ones = torch.ones((len(h), 1), device=h.device, dtype=torch.float32)
        feats.append(torch.cat([h, ones], dim=1))
    return torch.cat(feats, dim=0)


@torch.no_grad()
def eval_accuracy(model: CIFARResNet18, x_te_norm: torch.Tensor, y_te: torch.Tensor,
                  W_chol: torch.Tensor | None = None, bs: int = 512) -> float:
    model.eval()
    correct = 0
    total = len(y_te)
    for j in range(0, total, bs):
        xb = x_te_norm[j:j + bs]
        yb = y_te[j:j + bs]
        if W_chol is None:
            logits = model(xb).float()
        else:
            h = model.extract(xb).float()
            ones = torch.ones((len(h), 1), device=h.device, dtype=torch.float32)
            phi = torch.cat([h, ones], dim=1)
            logits = phi @ W_chol
        correct += int((logits.argmax(dim=1) == yb).sum().item())
    return (correct / total) * 100.0


@torch.no_grad()
def solve_unweighted_cholesky(phi: torch.Tensor, y_pm1: torch.Tensor, lam: float = 1.0) -> torch.Tensor:
    """Exact unweighted 513x513 Cholesky posterior W = (Phi^T Phi + lam I)^-1 Phi^T Y in float64."""
    p64 = phi.to(torch.float64)
    y64 = y_pm1.to(torch.float64)
    d = p64.shape[1]
    eye = torch.eye(d, device=phi.device, dtype=torch.float64)
    H = p64.T @ p64 + lam * eye
    H = 0.5 * (H + H.T)
    L = torch.linalg.cholesky(H)
    W = torch.cholesky_solve(p64.T @ y64, L)  # [513, 10]
    return W.to(torch.float32)


@torch.no_grad()
def solve_ratgn_cholesky(phi: torch.Tensor, y_pm1: torch.Tensor, w_init: torch.Tensor,
                         c: float = 2.0, sigma_min: float = 0.25,
                         lam: float = 1.0, n_steps: int = 5) -> torch.Tensor:
    """
    Exact 5-step Gauss-Newton Cholesky readout (513x513 in float64) for RatGN:
      min_w  (1/g_bar) sum_i (psi(w^T phi_i) - psi(y_ik))^2 + lam * ||w||^2
    """
    p64 = phi.to(torch.float64)
    y64 = y_pm1.to(torch.float64)
    W = w_init.to(torch.float64).clone()  # [513, 10]
    d, K = W.shape
    eye = torch.eye(d, device=phi.device, dtype=torch.float64)

    for _ in range(n_steps):
        F_mat = p64 @ W  # [N, K]
        sigma_f = max(sigma_min, float(torch.sqrt(torch.mean(F_mat * F_mat)).item()))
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
            z_rhs = (dpsi / g_bar) * (psi_y - psi_f + dpsi * fk)
            Hk = (p64 * wt.unsqueeze(1)).T @ p64 + lam * eye
            Hk = 0.5 * (Hk + Hk.T)
            Lk = torch.linalg.cholesky(Hk)
            wk_new = torch.cholesky_solve((p64.T @ z_rhs).unsqueeze(1), Lk).squeeze(1)
            W[:, k] = 0.25 * W[:, k] + 0.75 * wk_new

    return W.to(torch.float32)


# ---------------------------------------------------------------------------
# Losses (Zero Host Sync Inside Training Loop)
# ---------------------------------------------------------------------------

def compute_ratgn_loss(logits_f32: torch.Tensor, yb_pm1: torch.Tensor,
                       rat_c: float = 2.0, sigma_min: float = 0.25) -> torch.Tensor:
    """
    Simplified 1-fraction zero-softmax RatGN loss:
      L = E[(psi(f) - psi(y))^2] / E[psi'(f)^2]
      psi(u) = u / (1 + (c / sigma_f) * |u|),  sigma_f = max(sigma_min, rms(f))
    Keeps all scalars as 0-D device tensors to avoid per-batch CPU-GPU sync.
    """
    with torch.no_grad():
        f_det = logits_f32.detach()
        sigma_f = torch.sqrt(torch.mean(f_det * f_det)).clamp(min=sigma_min)
        sc = rat_c / sigma_f
        g_bar = torch.mean((1.0 + sc * torch.abs(f_det)) ** (-4.0)).clamp(min=1e-4)
    psi_f = logits_f32 / (1.0 + sc * torch.abs(logits_f32))
    psi_y = yb_pm1 / (1.0 + sc * torch.abs(yb_pm1))
    return torch.mean((psi_f - psi_y) ** 2) / g_bar


# ---------------------------------------------------------------------------
# Single-Run Trainer (Exact Epoch-Level GPU Timing + Threshold Tracking)
# ---------------------------------------------------------------------------

def warmup_cuda(aug: CifarAugmenter, x_tr_u8: torch.Tensor, y_tr: torch.Tensor):
    """Warms up cuDNN / bfloat16 kernels before timed runs so arm 1 pays no cold-start penalty."""
    if DEVICE.type != "cuda":
        return
    m = CIFARResNet18().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    g = torch.Generator(device=DEVICE).manual_seed(0)
    m.train()
    for bs in (128, 256):
        xb = aug(x_tr_u8[:bs], g)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            out = m(xb)
        loss = F.cross_entropy(out.float(), y_tr[:bs])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    del m, opt
    torch.cuda.empty_cache()


def train_arm(
    arm_cfg: dict,
    x_tr_u8: torch.Tensor,
    y_tr: torch.Tensor,
    x_te_norm: torch.Tensor,
    y_te: torch.Tensor,
    aug: CifarAugmenter,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    epochs: int,
    seed: int,
    thresholds: list[float],
    bs: int = 128,
    rat_c: float = 2.0,
    sigma_min: float = 0.25,
    log_every: int = 5,
) -> dict:
    name = arm_cfg["name"]
    loss_mode = arm_cfg["loss"]
    lr = arm_cfg["lr"]
    wd = arm_cfg["wd"]
    skip_easy = arm_cfg["skip_easy"]

    torch.manual_seed(seed)
    np.random.seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = CIFARResNet18(num_classes=10).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)

    n = len(y_tr)
    y_pm1 = one_hot_pm1(y_tr)
    gen = torch.Generator(device=DEVICE).manual_seed(seed * 10007 + n)

    pool_bs = bs * 2 if skip_easy else bs

    cum_gpu_sec = 0.0
    cum_steps = 0
    cum_backward_samples = 0
    epoch_logs = []
    thresh_hits: dict[str, dict | None] = {f"{t:g}": None for t in thresholds}
    best_acc = 0.0

    for ep in range(1, epochs + 1):
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ep_t0 = time.perf_counter()

        perm = torch.randperm(n, generator=gen, device=DEVICE)

        if not skip_easy:
            model.train()
            for j in range(0, n, bs):
                idx = perm[j:j + bs]
                xb = aug(x_tr_u8[idx], gen)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                    logits = model(xb)
                logits_f32 = logits.float()
                if loss_mode == "softmax":
                    loss = F.cross_entropy(logits_f32, y_tr[idx])
                elif loss_mode == "mse":
                    loss = torch.mean((logits_f32 - y_pm1[idx]) ** 2)
                elif loss_mode == "ratgn":
                    loss = compute_ratgn_loss(logits_f32, y_pm1[idx], rat_c=rat_c, sigma_min=sigma_min)
                else:
                    raise ValueError(f"Unknown loss_mode: {loss_mode}")

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                cum_steps += 1
                cum_backward_samples += int(idx.shape[0])
        else:
            # True compute-saving Skip-Easy RatGN:
            # 1) Lightweight no_grad screening pass on full pool batch (bs=256) in eval mode
            #    so BN running stats are not double-mutated.
            # 2) Rank samples by unsupervised decision sensitivity w_i = mean_k psi'(f_ik)^2.
            # 3) Run forward + backward + AdamW step ONLY on top-50% (128) boundary samples.
            for j in range(0, n, pool_bs):
                idx = perm[j:j + pool_bs]
                pool_len = int(idx.shape[0])
                if pool_len < 4:
                    continue
                xb_pool = aug(x_tr_u8[idx], gen)

                with torch.no_grad():
                    model.eval()
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                        f_scr = model(xb_pool)
                    f_scr = f_scr.float()
                    sigma_scr = torch.sqrt(torch.mean(f_scr * f_scr)).clamp(min=sigma_min)
                    sc_scr = rat_c / sigma_scr
                    # Per-sample Fisher/Gauss-Newton sensitivity across all 10 classes (label-free)
                    w_sample = torch.mean((1.0 + sc_scr * torch.abs(f_scr)) ** (-4.0), dim=1)
                    k_keep = max(1, pool_len // 2)
                    top_local = torch.topk(w_sample, k=k_keep, largest=True, sorted=False).indices
                    xb = xb_pool[top_local]
                    yb_pm1 = y_pm1[idx[top_local]]

                model.train()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
                    logits = model(xb)
                loss = compute_ratgn_loss(logits.float(), yb_pm1, rat_c=rat_c, sigma_min=sigma_min)

                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                cum_steps += 1
                cum_backward_samples += k_keep

        sched.step()

        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ep_gpu_sec = time.perf_counter() - ep_t0
        cum_gpu_sec += ep_gpu_sec

        # Evaluate outside the training timer
        test_acc = eval_accuracy(model, x_te_norm, y_te)
        if test_acc > best_acc:
            best_acc = test_acc

        for t in thresholds:
            key = f"{t:g}"
            if thresh_hits[key] is None and test_acc >= t:
                thresh_hits[key] = {
                    "epoch": ep,
                    "steps": cum_steps,
                    "backward_samples": cum_backward_samples,
                    "gpu_sec": round(cum_gpu_sec, 3),
                }

        epoch_logs.append({
            "epoch": ep,
            "test_acc": round(test_acc, 2),
            "epoch_gpu_sec": round(ep_gpu_sec, 3),
            "cum_gpu_sec": round(cum_gpu_sec, 3),
            "cum_steps": cum_steps,
            "cum_backward_samples": cum_backward_samples,
        })

        if ep == 1 or ep % log_every == 0 or ep == epochs:
            print(
                f"    [{name:16s} | sd={seed}] ep {ep:2d}/{epochs} | "
                f"acc={test_acc:5.2f}% | gpu={cum_gpu_sec:5.1f}s | "
                f"steps={cum_steps:5d} | bwd={cum_backward_samples:7d}",
                flush=True,
            )

    result = {
        "arm": name,
        "seed": seed,
        "final_acc": round(epoch_logs[-1]["test_acc"], 2),
        "best_acc": round(best_acc, 2),
        "ep1_acc": round(epoch_logs[0]["test_acc"], 2),
        "total_gpu_sec": round(cum_gpu_sec, 3),
        "total_steps": cum_steps,
        "total_backward_samples": cum_backward_samples,
        "thresholds": thresh_hits,
        "epochs": epoch_logs,
        "cholesky": None,
    }

    # Closed-form exact 513x513 Cholesky readout for zero-softmax arms
    if loss_mode in ("mse", "ratgn"):
        lam = 1.0 if n >= 10000 else 2.0
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        c_t0 = time.perf_counter()
        phi_tr = extract_features_u8(model, x_tr_u8, mean_t, std_t)
        if loss_mode == "mse":
            W_chol = solve_unweighted_cholesky(phi_tr, y_pm1, lam=lam)
            chol_name = "MSE_Chol"
        else:
            w_init = torch.cat([model.head.weight.detach().float().T,
                                model.head.bias.detach().float().unsqueeze(0)], dim=0)
            W_chol = solve_ratgn_cholesky(phi_tr, y_pm1, w_init, c=rat_c,
                                          sigma_min=sigma_min, lam=lam, n_steps=5)
            chol_name = "RatGN_Chol" if not skip_easy else "RatGN_SkipEasy50_Chol"
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        chol_sec = time.perf_counter() - c_t0
        chol_acc = eval_accuracy(model, x_te_norm, y_te, W_chol=W_chol)
        result["cholesky"] = {
            "name": chol_name,
            "lam": lam,
            "acc": round(chol_acc, 2),
            "delta_vs_sgd": round(chol_acc - result["final_acc"], 2),
            "solve_gpu_sec": round(chol_sec, 3),
            "total_gpu_sec_with_chol": round(cum_gpu_sec + chol_sec, 3),
        }
        print(
            f"    [{chol_name:21s} | sd={seed}] acc={chol_acc:5.2f}% "
            f"(delta={chol_acc - result['final_acc']:+5.2f}%) | chol_sec={chol_sec:.2f}s",
            flush=True,
        )
        del phi_tr, W_chol

    del model, opt, sched
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# Aggregation & Regime Runner
# ---------------------------------------------------------------------------

def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    s = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return round(m, 2), round(s, 2)


def summarize_arm_runs(runs: list[dict], thresholds: list[float]) -> dict:
    final_m, final_s = _mean_std([r["final_acc"] for r in runs])
    best_m, best_s = _mean_std([r["best_acc"] for r in runs])
    ep1_m, ep1_s = _mean_std([r["ep1_acc"] for r in runs])
    sec_m, sec_s = _mean_std([r["total_gpu_sec"] for r in runs])

    n_ep = len(runs[0]["epochs"])
    curve = []
    for i in range(n_ep):
        am, as_ = _mean_std([r["epochs"][i]["test_acc"] for r in runs])
        gm, _ = _mean_std([r["epochs"][i]["cum_gpu_sec"] for r in runs])
        curve.append({
            "epoch": i + 1,
            "acc_mean": am,
            "acc_std": as_,
            "cum_gpu_sec_mean": gm,
            "cum_steps": runs[0]["epochs"][i]["cum_steps"],
            "cum_backward_samples": runs[0]["epochs"][i]["cum_backward_samples"],
        })

    thresh_summary = {}
    for t in thresholds:
        key = f"{t:g}"
        hits = [r["thresholds"][key] for r in runs if r["thresholds"][key] is not None]
        if hits:
            ep_m, ep_s = _mean_std([h["epoch"] for h in hits])
            st_m, st_s = _mean_std([h["steps"] for h in hits])
            bw_m, bw_s = _mean_std([h["backward_samples"] for h in hits])
            tm_m, tm_s = _mean_std([h["gpu_sec"] for h in hits])
            thresh_summary[key] = {
                "n_reached": len(hits),
                "n_total": len(runs),
                "epoch_mean": ep_m, "epoch_std": ep_s,
                "steps_mean": st_m, "steps_std": st_s,
                "backward_samples_mean": bw_m, "backward_samples_std": bw_s,
                "gpu_sec_mean": tm_m, "gpu_sec_std": tm_s,
            }
        else:
            thresh_summary[key] = {"n_reached": 0, "n_total": len(runs)}

    chol_summary = None
    if runs[0]["cholesky"] is not None:
        cm, cs = _mean_std([r["cholesky"]["acc"] for r in runs])
        dm, ds = _mean_std([r["cholesky"]["delta_vs_sgd"] for r in runs])
        sm, _ = _mean_std([r["cholesky"]["solve_gpu_sec"] for r in runs])
        chol_summary = {
            "name": runs[0]["cholesky"]["name"],
            "acc_mean": cm, "acc_std": cs,
            "per_seed": [r["cholesky"]["acc"] for r in runs],
            "delta_vs_sgd_mean": dm, "delta_vs_sgd_std": ds,
            "solve_gpu_sec_mean": sm,
        }

    return {
        "ep1_mean": ep1_m, "ep1_std": ep1_s,
        "final_mean": final_m, "final_std": final_s,
        "best_mean": best_m, "best_std": best_s,
        "per_seed_final": [r["final_acc"] for r in runs],
        "per_seed_best": [r["best_acc"] for r in runs],
        "total_gpu_sec_mean": sec_m, "total_gpu_sec_std": sec_s,
        "total_steps": runs[0]["total_steps"],
        "total_backward_samples": runs[0]["total_backward_samples"],
        "thresholds": thresh_summary,
        "cholesky": chol_summary,
        "epoch_curve": curve,
    }


def stratified_subset(x_u8: torch.Tensor, y: torch.Tensor, n_sub: int, seed: int):
    g = torch.Generator(device=DEVICE).manual_seed(seed * 997 + n_sub)
    per_c = n_sub // 10
    idxs = []
    for c in range(10):
        ci = torch.nonzero(y == c, as_tuple=False).squeeze(1)
        perm_c = ci[torch.randperm(len(ci), generator=g, device=DEVICE)[:per_c]]
        idxs.append(perm_c)
    sel = torch.cat(idxs)
    return x_u8[sel].contiguous(), y[sel].contiguous()


def run_regime(
    title: str,
    x_tr_u8: torch.Tensor,
    y_tr: torch.Tensor,
    x_te_norm: torch.Tensor,
    y_te: torch.Tensor,
    aug: CifarAugmenter,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    seeds: list[int],
    epochs: int,
    thresholds: list[float],
    log_every: int = 5,
) -> dict:
    print(f"\n{'=' * 78}", flush=True)
    print(f"Regime: {title} (N={len(y_tr)}, epochs={epochs}, seeds={seeds})", flush=True)
    print(f"{'=' * 78}", flush=True)

    raw_by_arm: dict[str, list[dict]] = {cfg["name"]: [] for cfg in ARMS_CONFIG}

    for sd in seeds:
        print(f"\n  --- Seed {sd} ---", flush=True)
        for cfg in ARMS_CONFIG:
            res = train_arm(
                arm_cfg=cfg,
                x_tr_u8=x_tr_u8,
                y_tr=y_tr,
                x_te_norm=x_te_norm,
                y_te=y_te,
                aug=aug,
                mean_t=mean_t,
                std_t=std_t,
                epochs=epochs,
                seed=sd,
                thresholds=thresholds,
                log_every=log_every,
            )
            raw_by_arm[cfg["name"]].append(res)

    summary_by_arm = {}
    print(f"\n  === Summary: {title} ===", flush=True)
    for cfg in ARMS_CONFIG:
        aname = cfg["name"]
        s = summarize_arm_runs(raw_by_arm[aname], thresholds)
        summary_by_arm[aname] = s
        t85 = s["thresholds"].get("85") or s["thresholds"].get("70")
        t_lbl = "85%" if "85" in s["thresholds"] else "70%"
        if t85 and t85["n_reached"] > 0:
            t_str = f"{t_lbl}@{t85['epoch_mean']:.1f}ep/{t85['gpu_sec_mean']:.1f}s/{int(t85['backward_samples_mean'])}bwd"
        else:
            t_str = f"{t_lbl}:N/R"
        print(
            f"  {aname:18s} | Ep1={s['ep1_mean']:5.2f}+/-{s['ep1_std']:4.2f} | "
            f"Final={s['final_mean']:5.2f}+/-{s['final_std']:4.2f} | "
            f"GPU={s['total_gpu_sec_mean']:5.1f}s | {t_str}",
            flush=True,
        )
        if s["cholesky"] is not None:
            ch = s["cholesky"]
            print(
                f"    -> {ch['name']:21s} | Final={ch['acc_mean']:5.2f}+/-{ch['acc_std']:4.2f} "
                f"(delta={ch['delta_vs_sgd_mean']:+5.2f}%, solve={ch['solve_gpu_sec_mean']:.2f}s)",
                flush=True,
            )

    return {
        "n_train": int(len(y_tr)),
        "epochs": epochs,
        "seeds": seeds,
        "thresholds": thresholds,
        "summary": summary_by_arm,
        "runs": raw_by_arm,
    }


def main():
    t0 = time.perf_counter()
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    gpu_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    n_params = sum(p.numel() for p in CIFARResNet18().parameters())
    print(f"H49b CIFAR-10 ResNet-18 RatGN Benchmark | device={DEVICE} ({gpu_name}) | params={n_params:,}", flush=True)

    x_tr_u8, y_tr, x_te_norm, y_te, mean_t, std_t = load_cifar10()
    aug = CifarAugmenter(mean_t, std_t, DEVICE)
    print(f"Loaded CIFAR-10: train={len(y_tr)}, test={len(y_te)} | amp_bf16={USE_AMP}", flush=True)

    warmup_cuda(aug, x_tr_u8, y_tr)

    # Regime 1: Full 50k CIFAR-10, 3 seeds, 30 epochs
    full_res = run_regime(
        title="Full 50k CIFAR-10 (ResNet-18, 30 ep, 3 seeds)",
        x_tr_u8=x_tr_u8,
        y_tr=y_tr,
        x_te_norm=x_te_norm,
        y_te=y_te,
        aug=aug,
        mean_t=mean_t,
        std_t=std_t,
        seeds=[201, 202, 203],
        epochs=30,
        thresholds=FULL_THRESHOLDS,
        log_every=5,
    )

    # Regime 2: Low-Data 10% (N=5,000 stratified), 1 seed, 60 epochs
    x_sub, y_sub = stratified_subset(x_tr_u8, y_tr, n_sub=5000, seed=201)
    lowdata_res = run_regime(
        title="Low-Data 10% CIFAR-10 (N=5,000 stratified, 60 ep, 1 seed)",
        x_tr_u8=x_sub,
        y_tr=y_sub,
        x_te_norm=x_te_norm,
        y_te=y_te,
        aug=aug,
        mean_t=mean_t,
        std_t=std_t,
        seeds=[201],
        epochs=60,
        thresholds=LOWDATA_THRESHOLDS,
        log_every=15,
    )

    elapsed = time.perf_counter() - t0
    payload = {
        "experiment": "H49b_CIFAR10_ResNet18_RatGN",
        "device": str(DEVICE),
        "gpu_name": gpu_name,
        "amp_bfloat16": USE_AMP,
        "model": "CIFARResNet18",
        "model_params": int(n_params),
        "feature_dim_with_bias": 513,
        "batch_size": 128,
        "skip_easy_pool_batch_size": 256,
        "ratgn_c": 2.0,
        "ratgn_sigma_min": 0.25,
        "optimizer": "AdamW",
        "weight_decay": 1e-2,
        "lr_schedule": "CosineAnnealingLR(eta_min=0.01*lr)",
        "arms": ARMS_CONFIG,
        "elapsed_sec": round(elapsed, 1),
        "regimes": {
            "full_50k_3seed": full_res,
            "lowdata_5k_1seed": lowdata_res,
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nAll done in {elapsed:.1f}s -> results/{OUT_PATH.name}", flush=True)


if __name__ == "__main__":
    main()

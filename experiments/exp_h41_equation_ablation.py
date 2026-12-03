"""
H41: Controlled Fast Ablation Ladder of Single Learning Equations (0 -> 180s From Scratch)
=========================================================================================
Goal: Discover a single principled learning equation that PROVABLY reduces wall-clock time
from exact zero knowledge (w=0, random HalfKP-256, ZERO Stockfish, ZERO PGN, ZERO hardcoded
piece values, ZERO softmax) to 2,400+ (1T SF19 Elo) on identical V13 engine & hardware!

All 6 arms share:
  - Exact same C++17 engine (`bayes_chess_v13_lab.cpp`, Lazy AVX2 int16 HalfKP-256 + H29b)
  - Exact same architecture (807 linear + 256 HalfKP Direct-SCReLU + 7 OOD = 1,070 dims)
  - Exact same true constant Bayesian prior Lambda_0 (zero N-scaling bug)
  - Strictly equal 180-second (3.0 min) wall-clock budget from exact zero weights!

6 Equations Compared:
  B0_Std_TD80_MSE       : Standard TD-Leaf(0.80) + scalar MSE + AdamW + final Cholesky
  E1_CensoredBellman    : + Zero-cost refuted-rival exact bound max(0, f(s_ref) - u_ref)^2
  E2_HorizonPrecision   : Exact horizon-precision fusion of search PV v_t & outcome z_t
  E3_OutlierMix         : Hard-bounded Outlier-Mixture NLL -log((1-e)exp(-z^2/2) + e_floor)
  E4_VarPro_Cholesky    : Exact Variable Projection (closed-form Cholesky inside HalfKP loop)
  E5_Unified_All        : Single unified equation combining E1 + E2 + E3 + E4
"""

import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
import torch.nn as nn

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v11_nnue import (
    DEVICE,
    F_DIM,
    HKP_H1,
    HKP_IN,
    HalfKPResidualNNUE,
    estimate_sf_elo,
    extract_v11_lin_and_hkp,
    find_stockfish,
)
from exp_h13_h12_q16_ulmr import play_sf_q16
from exp_h38_uncertainty_allocation import build_100_opening_fens, pentanomial_stats

FP = ctypes.POINTER(ctypes.c_float)
IP = ctypes.POINTER(ctypes.c_int)
U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
U8P = ctypes.POINTER(ctypes.c_uint8)
I16P = ctypes.POINTER(ctypes.c_int16)
I32P = ctypes.POINTER(ctypes.c_int32)

OBS_VAR = 0.14


def load_cpp_v13_lab(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v13_lab.cpp"
    lib_path = work_dir / f"bayes_chess_v13_lab{ext}"
    if is_win:
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent))
    if (not lib_path.is_file()) or (src.stat().st_mtime > lib_path.stat().st_mtime):
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-fopenmp", "-shared"]
        cmd += ["-static-libgcc", "-static-libstdc++"] if is_win else ["-fPIC"]
        cmd += [str(src), "-o", str(lib_path)]
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.perft_fen.restype = ctypes.c_uint64
    lib.fen_hash.argtypes = [ctypes.c_char_p]
    lib.fen_hash.restype = ctypes.c_uint64
    lib.compute_geom24_batch.argtypes = [ctypes.c_int, U64P, U16P, FP]
    lib.extract_hkp_idx_batch.argtypes = [ctypes.c_int, U64P, U16P, I32P, I32P]
    lib.set_weights_v11.argtypes = [FP, FP, ctypes.c_int, FP, FP]
    lib.set_v13_flags.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.set_ulmr_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_urfp_config.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.set_sp_config.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.get_sp_nodes.argtypes = []
    lib.get_sp_nodes.restype = ctypes.c_uint64
    lib.eval_diag_var_fen.argtypes = [ctypes.c_char_p]
    lib.eval_diag_var_fen.restype = ctypes.c_float
    lib.search_best_move_smp.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, U64P, ctypes.c_int,
        ctypes.c_char_p, FP, IP, U64P,
    ]
    lib.run_selfplay_batch_rich.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_int,
        U64P, U16P, FP, FP, FP, FP, I16P, U8P,
        U64P, U16P, FP, FP, U8P, IP, IP,
    ]
    lib.run_selfplay_batch_rich.restype = ctypes.c_int
    lib.play_h2h_v13_batch.argtypes = [
        FP, FP, ctypes.c_int, FP, FP,
        FP, FP, ctypes.c_int, FP, FP,
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        IP, IP, IP, IP, IP,
    ]
    lib.init_engine()
    return lib


def constant_prior_1070(hkp_prior: float = 500.0) -> torch.Tensor:
    """True N-independent constant Bayesian prior Lambda_0 for all 1,070 features."""
    p = torch.full((F_DIM,), 2500.0, device=DEVICE, dtype=torch.float64)
    p[384:768] = 3500.0
    p[768:774] = 1.0
    p[774:780] = 50.0
    p[780:807] = 400.0
    p[799:803] = 800.0
    p[807:1063] = float(hkp_prior)
    p[1063:1070] = 0.5
    return p


class RichReplayBuffer:
    def __init__(self, cap: int = 1_200_000):
        self.cap = cap
        self.n = 0
        self.ptr = 0
        self.bb = np.zeros((cap, 12), dtype=np.uint64)
        self.mt = np.zeros(cap, dtype=np.uint16)
        self.y_td = np.zeros(cap, dtype=np.float32)
        self.v_pv = np.zeros(cap, dtype=np.float32)
        self.v_st = np.zeros(cap, dtype=np.float32)
        self.z_mv = np.zeros(cap, dtype=np.float32)
        self.rem = np.zeros(cap, dtype=np.int16)
        self.dec = np.zeros(cap, dtype=np.uint8)
        self.ref_bb = np.zeros((cap, 12), dtype=np.uint64)
        self.ref_mt = np.zeros(cap, dtype=np.uint16)
        self.ref_bnd = np.zeros(cap, dtype=np.float32)
        self.ref_st = np.zeros(cap, dtype=np.float32)
        self.has_ref = np.zeros(cap, dtype=np.uint8)

    def add(self, bb, mt, y_td, v_pv, v_st, z_mv, rem, dec, ref_bb, ref_mt, ref_bnd, ref_st, has_ref):
        m = len(y_td)
        if m == 0:
            return
        idx = (np.arange(m) + self.ptr) % self.cap
        self.bb[idx] = bb
        self.mt[idx] = mt
        self.y_td[idx] = y_td
        self.v_pv[idx] = v_pv
        self.v_st[idx] = v_st
        self.z_mv[idx] = z_mv
        self.rem[idx] = rem
        self.dec[idx] = dec
        self.ref_bb[idx] = ref_bb
        self.ref_mt[idx] = ref_mt
        self.ref_bnd[idx] = ref_bnd
        self.ref_st[idx] = ref_st
        self.has_ref[idx] = has_ref
        self.ptr = (self.ptr + m) % self.cap
        self.n = min(self.cap, self.n + m)

    def sample_indices(self, k: int, dec_frac: float = 0.70, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or np.random.default_rng()
        k = min(k, self.n)
        dec_idx = np.flatnonzero(self.dec[:self.n])
        if len(dec_idx) < 512 or dec_frac <= 0.0:
            return rng.integers(0, self.n, size=k)
        kd = int(k * dec_frac)
        ka = k - kd
        i1 = dec_idx[rng.integers(0, len(dec_idx), size=kd)]
        i2 = rng.integers(0, self.n, size=ka)
        out = np.concatenate([i1, i2])
        rng.shuffle(out)
        return out


def compute_targets(buf: RichReplayBuffer, idx: np.ndarray, use_hp: bool, stage: int) -> np.ndarray:
    """Compute scalar PV target y+: either standard TD-Leaf(0.80) or Horizon-Precision Fusion."""
    if not use_hp:
        return buf.y_td[idx].copy()
    # Exact Horizon-Precision Bayesian Fusion of search PV v_pv and discounted terminal outcome z_mv:
    # Near mate (rem small): trust exact terminal outcome z_mv; far from mate (rem large): trust search PV v_pv!
    rem = buf.rem[idx].astype(np.float32)
    z_disc = buf.z_mv[idx] * (0.985 ** (0.5 * rem))
    v_pv = buf.v_pv[idx]
    # Stage 1 (initial linear warmup) has noisy v_pv, so tau_s is smaller; Stage 2/3 has sharp search PV!
    tau_s = 0.35 if stage == 1 else 1.25
    tau_z = 2.0 * np.exp(-0.045 * rem)
    y_hp = (tau_s * v_pv + tau_z * z_disc) / (tau_s + tau_z)
    return np.clip(y_hp, -1.0, 1.0).astype(np.float32)


@torch.no_grad()
def solve_cholesky_1070(
    lib, net: HalfKPResidualNNUE | None, has_hkp: bool,
    bb: np.ndarray, mt: np.ndarray, y: np.ndarray,
    ref_bb: np.ndarray | None = None, ref_mt: np.ndarray | None = None,
    ref_bnd: np.ndarray | None = None, has_ref: np.ndarray | None = None,
    use_cb_tobit: bool = False, cb_alpha: float = 0.35, hkp_prior: float = 500.0,
):
    """Exact Constant-Prior 1,070x1,070 Cholesky Posterior (+ optional Tobit active-set refutation step)."""
    if net is not None:
        net.eval()
    inv_v = 1.0 / OBS_VAR
    prior64 = constant_prior_1070(hkp_prior=hkp_prior)
    eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)

    gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
    n = len(y)
    for j in range(0, n, 16384):
        lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
        if has_hkp and net is not None:
            z = net.encode_z(im, io)
        else:
            z = torch.zeros((len(lin), HKP_H1), device=DEVICE, dtype=torch.float32)
        phi = torch.cat([lin, z, tot7], dim=1).to(torch.float64)
        yb = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        gram += phi.T @ phi
        rhs += phi.T @ yb

    lam64 = torch.diag(prior64) + inv_v * gram
    L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
    w64 = torch.cholesky_solve((inv_v * rhs).unsqueeze(-1), L).squeeze(-1)
    w64[1063:1070] = 0.0

    # Optional 1-step exact active-set Censored-Bellman Tobit Cholesky update on violated refuted traps!
    if use_cb_tobit and ref_bb is not None and has_ref is not None:
        r_idx = np.flatnonzero(has_ref)
        if len(r_idx) > 256:
            w32 = w64.to(torch.float32)
            g_ref = torch.zeros_like(gram)
            r_ref = torch.zeros_like(rhs)
            for j in range(0, len(r_idx), 16384):
                sub = r_idx[j:j + 16384]
                lin, tot7, im, io = extract_v11_lin_and_hkp(lib, ref_bb[sub], ref_mt[sub])
                z = net.encode_z(im, io) if (has_hkp and net is not None) else torch.zeros((len(lin), HKP_H1), device=DEVICE)
                phi32 = torch.cat([lin, z, tot7], dim=1)
                pred = phi32 @ w32
                ub = torch.from_numpy(ref_bnd[sub]).to(device=DEVICE)
                viol = pred > (ub + 0.003)
                if viol.any():
                    pv = phi32[viol].to(torch.float64)
                    uv = ub[viol].to(torch.float64)
                    g_ref += pv.T @ pv
                    r_ref += pv.T @ uv
            lam64 = torch.diag(prior64) + inv_v * (gram + cb_alpha * g_ref)
            L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
            w64 = torch.cholesky_solve((inv_v * (rhs + cb_alpha * r_ref)).unsqueeze(-1), L).squeeze(-1)
            w64[1063:1070] = 0.0

    sig64 = torch.cholesky_inverse(L)
    return w64.to(torch.float32), sig64.to(torch.float32)


def sync_v13(lib, net: HalfKPResidualNNUE | None, has_hkp: bool, w: torch.Tensor, sig: torch.Tensor):
    bw = np.ascontiguousarray(w.detach().cpu().numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(sig.detach().cpu().numpy(), dtype=np.float32)
    if has_hkp and net is not None:
        w1 = np.ascontiguousarray(net.emb.weight[:HKP_IN].detach().cpu().numpy(), dtype=np.float32)
        b1 = np.ascontiguousarray(net.b1.detach().cpu().numpy(), dtype=np.float32)
        lib.set_weights_v11(w1.ctypes.data_as(FP), b1.ctypes.data_as(FP), 1, bw.ctypes.data_as(FP), bs.ctypes.data_as(FP))
    else:
        lib.set_weights_v11(None, None, 0, bw.ctypes.data_as(FP), bs.ctypes.data_as(FP))


def train_halfkp_equation(
    lib, buf: RichReplayBuffer, idx_tr: np.ndarray, idx_va: np.ndarray,
    use_cb: bool, use_hp: bool, use_mix: bool, use_varpro: bool,
    stage: int, seed: int, init_net: HalfKPResidualNNUE | None = None,
):
    """Train HalfKP-256 + Exact 1,070x1,070 Cholesky under the specified single learning equation."""
    bb_tr, mt_tr = buf.bb[idx_tr], buf.mt[idx_tr]
    bb_va, mt_va = buf.bb[idx_va], buf.mt[idx_va]
    y_tr = compute_targets(buf, idx_tr, use_hp=use_hp, stage=stage)
    y_va = compute_targets(buf, idx_va, use_hp=use_hp, stage=stage)

    # Fit linear anchor first (constant prior, fast <0.3s)
    w_lin, sig_lin = solve_cholesky_1070(lib, None, False, bb_tr, mt_tr, y_tr)

    # Pre-extract HalfKP indices + linear predictions on GPU/CPU RAM
    def preextract_hkp(bb_a, mt_a):
        n = len(mt_a)
        my_all = np.zeros((n, 32), dtype=np.int32)
        op_all = np.zeros((n, 32), dtype=np.int32)
        mu_all = np.zeros(n, dtype=np.float32)
        sig_all = np.zeros(n, dtype=np.float32)
        with torch.no_grad():
            for j in range(0, n, 16384):
                lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb_a[j:j + 16384], mt_a[j:j + 16384])
                z0 = torch.zeros((len(lin), HKP_H1), device=DEVICE)
                phi = torch.cat([lin, z0, tot7], dim=1)
                mu_all[j:j + 16384] = (phi @ w_lin).cpu().numpy()
                epv = ((phi @ sig_lin) * phi).sum(dim=1).clamp(min=1e-6)
                sig_all[j:j + 16384] = torch.sqrt(epv).cpu().numpy()
                my_all[j:j + 16384] = im.cpu().numpy()
                op_all[j:j + 16384] = io.cpu().numpy()
        return (
            torch.from_numpy(my_all), torch.from_numpy(op_all),
            torch.from_numpy(mu_all), torch.from_numpy(sig_all),
        )

    tr_my, tr_op, tr_mu_lin, tr_sig = preextract_hkp(bb_tr, mt_tr)
    va_my, va_op, va_mu_lin, _ = preextract_hkp(bb_va, mt_va)

    # Optional pre-extraction of zero-cost refuted trap siblings for Censored-Bellman (E1 / E5)
    if use_cb:
        href_tr = buf.has_ref[idx_tr]
        ref_bb_tr = buf.ref_bb[idx_tr]
        ref_mt_tr = buf.ref_mt[idx_tr]
        ref_bnd_tr = buf.ref_bnd[idx_tr]
        r_my, r_op, r_mu_lin, _ = preextract_hkp(ref_bb_tr, ref_mt_tr)
        tr_href_t = torch.from_numpy(href_tr.astype(np.float32))
        tr_rbnd_t = torch.from_numpy(ref_bnd_tr)
    else:
        r_my = r_op = r_mu_lin = tr_href_t = tr_rbnd_t = None

    torch.manual_seed(seed)
    net = HalfKPResidualNNUE().to(DEVICE)
    if init_net is not None:
        net.load_state_dict(init_net.state_dict())

    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 1.4e-3, "weight_decay": 4e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 1.4e-3, "weight_decay": 2e-3},
    ])
    epochs = 6
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    tr_y_t = torch.from_numpy(y_tr)
    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    va_mu_t = va_mu_lin.to(DEVICE)
    tr_vtot_t = OBS_VAR + tr_sig ** 2
    n_tr, n_va = len(y_tr), len(y_va)
    log1me = math.log(0.95)
    logef = math.log(0.05)

    best_val = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for ep in range(1, epochs + 1):
        # E4: Exact Variable Projection — solve exact 1,070x1,070 Cholesky inside the loop every 2 epochs!
        if use_varpro and ep in (3, 5):
            w_vp, _ = solve_cholesky_1070(lib, net, True, bb_tr, mt_tr, y_tr, hkp_prior=500.0)
            with torch.no_grad():
                net.res_head.weight.copy_(w_vp[807:1063].unsqueeze(0))
                # Refresh linear baseline prediction to joint optimal w_vp[:807]
                for j in range(0, n_tr, 16384):
                    lin, tot7, _, _ = extract_v11_lin_and_hkp(lib, bb_tr[j:j + 16384], mt_tr[j:j + 16384])
                    tr_mu_lin[j:j + 16384] = (lin @ w_vp[:807]).cpu()
                for j in range(0, n_va, 16384):
                    lin, tot7, _, _ = extract_v11_lin_and_hkp(lib, bb_va[j:j + 16384], mt_va[j:j + 16384])
                    va_mu_t[j:j + 16384] = (lin @ w_vp[:807])
                if use_cb:
                    for j in range(0, n_tr, 16384):
                        lin, tot7, _, _ = extract_v11_lin_and_hkp(lib, ref_bb_tr[j:j + 16384], ref_mt_tr[j:j + 16384])
                        r_mu_lin[j:j + 16384] = (lin @ w_vp[:807]).cpu()

        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, 4096):
            idx = perm[j:j + 4096]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            yb = tr_y_t[idx].to(device=DEVICE)
            mub = tr_mu_lin[idx].to(device=DEVICE)
            pr, _ = net(im, io)
            pred = mub + pr
            err = pred - yb

            if use_mix:
                # Exact hard-bounded Outlier-Mixture NLL (H40b): full MSE on inliers, smooth cap on flukes!
                vt = tr_vtot_t[idx].to(device=DEVICE)
                z2 = (err * err) / vt
                a = log1me - 0.5 * z2
                loss_pv = (-torch.logaddexp(a, torch.full_like(a, logef))).mean()
            else:
                loss_pv = (err * err).mean()

            loss = loss_pv
            if use_cb:
                hm = tr_href_t[idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = r_my[idx].to(device=DEVICE, dtype=torch.long)
                    rio = r_op[idx].to(device=DEVICE, dtype=torch.long)
                    rmu = r_mu_lin[idx].to(device=DEVICE)
                    rub = tr_rbnd_t[idx].to(device=DEVICE)
                    rpr, _ = net(rim, rio)
                    # Exact one-sided Censored-Bellman violation: max(0, f(s_ref) - u_ref)
                    viol = torch.relu((rmu + rpr) - rub)
                    if use_mix:
                        vt = tr_vtot_t[idx].to(device=DEVICE)
                        z2r = (viol * viol) / vt
                        ar = log1me - 0.5 * z2r
                        # Subtract baseline -log(1-eps+eps_floor) = 0 when viol=0
                        l_ref = -torch.logaddexp(ar, torch.full_like(ar, logef))
                        loss_cb = (hm * l_ref).sum() / hm.sum().clamp(min=1.0)
                    else:
                        loss_cb = (hm * (viol * viol)).sum() / hm.sum().clamp(min=1.0)
                    loss = loss + 0.5 * loss_cb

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
                se += float((((va_mu_t[j:j + 16384] + pr) - va_y_t[j:j + 16384]) ** 2).sum().item())
        vm = se / max(1, n_va)
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()

    # Final exact constant-prior 1,070x1,070 Cholesky posterior (+ Tobit refutation step if use_cb!)
    w_fin, sig_fin = solve_cholesky_1070(
        lib, net, True, bb_tr, mt_tr, y_tr,
        ref_bb=buf.ref_bb[idx_tr] if use_cb else None,
        ref_mt=buf.ref_mt[idx_tr] if use_cb else None,
        ref_bnd=buf.ref_bnd[idx_tr] if use_cb else None,
        has_ref=buf.has_ref[idx_tr] if use_cb else None,
        use_cb_tobit=use_cb, cb_alpha=0.35, hkp_prior=500.0,
    )
    return net, w_fin, sig_fin, best_val


def run_equation_arm(lib, name: str, use_cb: bool, use_hp: bool, use_mix: bool, use_varpro: bool,
                     budget_s: float = 180.0, seed: int = 4101):
    """Train one complete V13 (HalfKP-256 + 1,070 Cholesky) engine from EXACT ZERO WEIGHTS in `budget_s` wall-clock!"""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Fixed V13 Frontier Search flags (H29b ON, H12/H25 off for pure eval comparison!)
    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))  # Opening-only Thompson, uniform depth (H38 winner!)

    buf = RichReplayBuffer(cap=1_200_000)
    w = torch.zeros(F_DIM, device=DEVICE, dtype=torch.float32)
    sig = torch.eye(F_DIM, device=DEVICE, dtype=torch.float32) * 0.01
    net = None
    has_hkp = False

    max_p = 256 * 150
    bb = np.zeros((max_p, 12), dtype=np.uint64); mt = np.zeros(max_p, dtype=np.uint16)
    ytd = np.zeros(max_p, dtype=np.float32); vpv = np.zeros(max_p, dtype=np.float32)
    vst = np.zeros(max_p, dtype=np.float32); zm = np.zeros(max_p, dtype=np.float32)
    rp = np.zeros(max_p, dtype=np.int16); dec = np.zeros(max_p, dtype=np.uint8)
    rbb = np.zeros((max_p, 12), dtype=np.uint64); rmt = np.zeros(max_p, dtype=np.uint16)
    rbnd = np.zeros(max_p, dtype=np.float32); rst = np.zeros(max_p, dtype=np.float32); href = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    tot_games = tot_mates = tot_nodes = rd = 0

    def play_batch(ng, sd, qd, nlim, eg, mp, tdl, exp_sc):
        nonlocal tot_games, tot_mates, tot_nodes, rd
        rd += 1
        sync_v13(lib, net, has_hkp, w, sig)
        nw = lib.run_selfplay_batch_rich(
            ng, sd, qd, ctypes.c_uint64(nlim), mp,
            ctypes.c_float(eg), ctypes.c_float(0.16), 5,
            ctypes.c_float(exp_sc), ctypes.c_float(0.985), ctypes.c_float(tdl),
            seed * 1000 + rd * 97, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_games += ng; tot_mates += cm.value; tot_nodes += int(lib.get_sp_nodes())
        buf.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])
        return nw

    # Stage 1 (0 -> 25s): Fast linear bootstrap from exact zero weights
    s1_end = 25.0
    while (time.perf_counter() - t0) < s1_end:
        el = time.perf_counter() - t0
        if el < 6.0:
            play_batch(224, 2, 3, 2500, 0.42, 95, 0.96, 0.22)
        elif el < 14.0:
            play_batch(192, 3, 4, 8000, 0.20, 115, 0.85, 0.16)
        else:
            play_batch(160, 4, 5, 16000, 0.12, 125, 0.80, 0.12)
        idx = buf.sample_indices(min(150_000, buf.n), dec_frac=0.72, rng=rng)
        y_s = compute_targets(buf, idx, use_hp=use_hp, stage=1)
        w, sig = solve_cholesky_1070(
            lib, None, False, buf.bb[idx], buf.mt[idx], y_s,
            ref_bb=buf.ref_bb[idx] if use_cb else None,
            ref_mt=buf.ref_mt[idx] if use_cb else None,
            ref_bnd=buf.ref_bnd[idx] if use_cb else None,
            has_ref=buf.has_ref[idx] if use_cb else None,
            use_cb_tobit=use_cb, cb_alpha=0.25,
        )

    # Stage 2 (25s -> 95s): Gen-1 HalfKP-256 self-play (~50s) + first HalfKP fit (~18s)
    s2_sp_end = 78.0
    while (time.perf_counter() - t0) < s2_sp_end:
        play_batch(160, 4, 5, 18000, 0.10, 130, 0.80, 0.10)
        if rd % 4 == 0:
            idx = buf.sample_indices(min(220_000, buf.n), dec_frac=0.70, rng=rng)
            y_s = compute_targets(buf, idx, use_hp=use_hp, stage=2)
            w, sig = solve_cholesky_1070(
                lib, None, False, buf.bb[idx], buf.mt[idx], y_s,
                ref_bb=buf.ref_bb[idx] if use_cb else None,
                ref_mt=buf.ref_mt[idx] if use_cb else None,
                ref_bnd=buf.ref_bnd[idx] if use_cb else None,
                has_ref=buf.has_ref[idx] if use_cb else None,
                use_cb_tobit=use_cb, cb_alpha=0.35,
            )

    n_all = buf.n
    n_va = max(16_000, min(40_000, n_all // 10))
    idx_va = np.arange(n_all - n_va, n_all)
    idx_tr = np.arange(0, n_all - n_va)
    if len(idx_tr) > 360_000:
        idx_tr = idx_tr[rng.choice(len(idx_tr), size=360_000, replace=False)]
    net, w, sig, vm1 = train_halfkp_equation(
        lib, buf, idx_tr, idx_va, use_cb=use_cb, use_hp=use_hp, use_mix=use_mix, use_varpro=use_varpro,
        stage=2, seed=seed + 1, init_net=None,
    )
    has_hkp = True

    # Stage 3 (95s -> budget_s): Gen-2 HalfKP-256 self-play (d=5, 30k nodes) + final HalfKP fit!
    s3_sp_end = budget_s - 25.0
    while (time.perf_counter() - t0) < s3_sp_end:
        play_batch(128, 5, 5, 30000, 0.08, 135, 0.80, 0.08)

    n_all = buf.n
    n_va = max(20_000, min(50_000, n_all // 10))
    idx_va = np.arange(n_all - n_va, n_all)
    idx_tr = np.arange(0, n_all - n_va)
    if len(idx_tr) > 520_000:
        idx_tr = idx_tr[rng.choice(len(idx_tr), size=520_000, replace=False)]
    net, w, sig, vm2 = train_halfkp_equation(
        lib, buf, idx_tr, idx_va, use_cb=use_cb, use_hp=use_hp, use_mix=use_mix, use_varpro=use_varpro,
        stage=3, seed=seed + 2, init_net=net,
    )

    el = time.perf_counter() - t0
    mg_w = [round(float((w[768 + i] - 0.5 * w[774 + i]).item()), 4) for i in range(5)]
    print(
        f"  [{name:22s}] t={el:5.1f}s | games={tot_games:5d} ({tot_mates/max(1,tot_games)*100:4.1f}% mates) | "
        f"pos={buf.n:7,d} | nodes={tot_nodes/1e9:.2f}B | val1={vm1:.5f} val2={vm2:.5f} | "
        f"||w_hkp||={w[807:1063].norm():.2f} | MG={mg_w}",
        flush=True,
    )
    ckpt = {
        "name": name, "net": net, "w": w, "sig": sig,
        "meta": {
            "wall_s": round(el, 1), "games": tot_games, "mates": tot_mates,
            "mate_pct": round(tot_mates / max(1, tot_games) * 100.0, 1),
            "pos": buf.n, "nodes_B": round(tot_nodes / 1e9, 3),
            "val_mse_s2": round(vm1, 6), "val_mse_s3": round(vm2, 6),
            "hkp_norm": round(float(w[807:1063].norm().item()), 3),
            "mg_diffs": mg_w,
        },
    }
    return ckpt


def h2h_v13(lib, ckA: dict, ckB: dict, fens_bytes: bytes, n_fens: int, depth: int = 7, node_limit: int = 50_000):
    w1A = np.ascontiguousarray(ckA["net"].emb.weight[:HKP_IN].detach().cpu().numpy(), dtype=np.float32)
    b1A = np.ascontiguousarray(ckA["net"].b1.detach().cpu().numpy(), dtype=np.float32)
    bwA = np.ascontiguousarray(ckA["w"].detach().cpu().numpy(), dtype=np.float32)
    bsA = np.ascontiguousarray(ckA["sig"].detach().cpu().numpy(), dtype=np.float32)
    w1B = np.ascontiguousarray(ckB["net"].emb.weight[:HKP_IN].detach().cpu().numpy(), dtype=np.float32)
    b1B = np.ascontiguousarray(ckB["net"].b1.detach().cpu().numpy(), dtype=np.float32)
    bwB = np.ascontiguousarray(ckB["w"].detach().cpu().numpy(), dtype=np.float32)
    bsB = np.ascontiguousarray(ckB["sig"].detach().cpu().numpy(), dtype=np.float32)
    ow, od, ol, ocap = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    optn = (ctypes.c_int * 5)()
    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.play_h2h_v13_batch(
        w1A.ctypes.data_as(FP), b1A.ctypes.data_as(FP), 1, bwA.ctypes.data_as(FP), bsA.ctypes.data_as(FP),
        w1B.ctypes.data_as(FP), b1B.ctypes.data_as(FP), 1, bwB.ctypes.data_as(FP), bsB.ctypes.data_as(FP),
        fens_bytes, n_fens, depth, 5, ctypes.c_uint64(node_limit), 260,
        ctypes.byref(ow), ctypes.byref(od), ctypes.byref(ol), ctypes.byref(ocap), optn,
    )
    ptnml = [int(optn[i]) for i in range(5)]
    st = pentanomial_stats(ptnml)
    return {"wins": ow.value, "draws": od.value, "losses": ol.value, "cap_draws": ocap.value, **st}


def audit_sf19_1t(lib, ck: dict, sf_path: str, anchors=(2200, 2300, 2400, 2500), n_pairs: int = 10):
    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    sync_v13(lib, ck["net"], True, ck["w"], ck["sig"])
    engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    res = {}
    try:
        for lvl in anchors:
            r = play_sf_q16(lib, engine, uci_elo=lvl, n_pairs=n_pairs, depth=12, qdepth=6,
                            node_limit=1_200_000, n_threads=1, sf_time=0.15)
            res[str(lvl)] = r
            print(
                f"    [{ck['name']:22s}] vs SF19 {lvl} (1T, {2*n_pairs}g): "
                f"{r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) "
                f"[CapD:{r['cap_draws']}] | {r['nps']/1e6:.2f}M nps",
                flush=True,
            )
        mle = estimate_sf_elo(res)
        res["mle_elo_1t"] = mle
        print(f"    >>> {ck['name']} 1T SF19 MLE Elo: ~{mle} <<<", flush=True)
    finally:
        engine.quit()
    return res


def main():
    t_all = time.perf_counter()
    lib = load_cpp_v13_lab(EXP_DIR)
    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")

    arm_specs = [
        ("B0_Std_TD80_MSE",     False, False, False, False),
        ("E1_CensoredBellman",  True,  False, False, False),
        ("E2_HorizonPrecision", False, True,  False, False),
        ("E3_OutlierMix",       False, False, True,  False),
        ("E4_VarPro_Cholesky",  False, False, False, True),
        ("E5_Unified_All",      True,  True,  True,  True),
    ]

    print("=" * 96, flush=True)
    print("H41: Single Learning Equation Controlled Ablation Ladder (0 -> 180s From Scratch, V13 HalfKP-256)", flush=True)
    print("=" * 96, flush=True)

    ckpts = {}
    for name, cb, hp, mix, vp in arm_specs:
        ckpts[name] = run_equation_arm(lib, name, cb, hp, mix, vp, budget_s=180.0, seed=4101)

    print("\n--- H41 200-Game Paired H2H vs B0_Std_TD80_MSE (d=7+q5, 50k nodes, 100 openings x 2 colors) ---", flush=True)
    h2h = {}
    best_name = "B0_Std_TD80_MSE"
    best_elo = 0.0
    for name, _, _, _, _ in arm_specs[1:]:
        r = h2h_v13(lib, ckpts[name], ckpts["B0_Std_TD80_MSE"], fens_bytes, len(fens))
        h2h[f"{name}_vs_B0"] = r
        print(
            f"  {name:22s} vs B0 (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
            f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo "
            f"| z={r['z_score']:+5.2f} | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )
        if r["elo_diff"] > best_elo:
            best_elo = r["elo_diff"]
            best_name = name

    # Also run SF19 1T audit on B0 and top winner!
    sf_path = find_stockfish()
    sf_audit = {}
    if sf_path:
        print(f"\n--- H41 External 1T Stockfish 19 Audit (B0 vs Best Winner: {best_name}) ---", flush=True)
        for nm in (["B0_Std_TD80_MSE", best_name] if best_name != "B0_Std_TD80_MSE" else ["B0_Std_TD80_MSE"]):
            sf_audit[nm] = audit_sf19_1t(lib, ckpts[nm], sf_path, anchors=(2200, 2300, 2400, 2500), n_pairs=10)

    out = {
        "experiment": "H41_single_learning_equation_ablation_180s",
        "budget_s": 180.0,
        "arms": {k: v["meta"] for k, v in ckpts.items()},
        "h2h_vs_B0": h2h,
        "best_arm": best_name,
        "best_elo_vs_B0": best_elo,
        "sf_audit_1t": sf_audit,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    out_p = REPO_ROOT / "results" / "exp_h41_equation_ablation.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H41 results -> {out_p} (total time {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

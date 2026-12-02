"""
H40: Empirical Test of the Unified Student-t Switching Latent-Cause Equation
===========================================================================
Directly tests the single unified Bayesian objective:

  L(w, c) = ((nu + 1) / 2) * sum_k log(1 + z_{c,k}^2 / nu)
            + 0.5 * (w_c - w_anchor)^T Lambda_0 (w_c - w_anchor) - log(pi_c)

where z_{c,k}^2 = (y_k - phi_k^T w_c)^2 / (obs_var + phi_k^T Sigma_c phi_k) and nu = 4.

Three simultaneous predictions tested across 5 seeds in a 4-phase continual stream (ZERO task IDs):
  Phase 1 (Rds 1-3):   Clean Standard FIDE chess -> build Habit 0 (true constant prior Lambda_0).
  Phase 2 (Rds 4-6):   Standard FIDE + Corrupted Fluke Bursts:
                         - Rd 4: 2% extreme outlier spikes (y += +/-3.5)
                         - Rd 5: 12% random game-outcome flips (y -> -y)
                         - Rd 6: 3% extreme outlier spikes (y += +/-3.5)
                       Ideal: 0 false context switches AND uncorrupted Standard Chess play!
  Phase 3 (Rds 7-11):  SILENT Rule Shift -> King-of-the-Hill (d4/e4/d5/e5 = instant win).
                       Ideal: +0 round detection, freeze Habit 0, spawn prior-anchored Habit 1!
  Phase 4 (Rds 12-14): SILENT Return -> Standard FIDE (+ 2% outlier spike on Rd 13).
                       Ideal: +0 round recall of Habit 0, 0 false switches, 100% Standard retention!

4 Controlled Arms compared head-to-head:
  1. Unified-StudentT-Switch : Exact Student-t (nu=4) windowed context posterior + Student-t damper
                               1/(1 + z^2/nu) on updates + prior-anchored transfer on spawn.
  2. Gaussian-Switch         : Quadratic Gaussian NLL (nu -> inf, H16-style) switching + unweighted
                               Gaussian updates + prior-anchored transfer on spawn.
  3. Single-Robust           : Student-t damper only (K=1, no context switching).
  4. Single-Naive            : Plain unweighted Gaussian (K=1, no context switching).

Evaluation:
  - Part A: Threshold-free Signal-to-Fluke Separation Ratio (KOTH jump / Fluke jump) for S_t vs S_G.
  - Part B: End-to-end false switches, detection/recall latency, and habit counts across 5 seeds.
  - Part C: High-N paired H2H:
      * 1,000 paired Standard Chess games (200/seed, d=5+q4) vs clean Phase-1 anchor (after Ph2 & Ph4)
      * 100 paired King-of-the-Hill games (20/seed, d=4) vs clean Phase-1 anchor (after Ph3)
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
REPO_ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v10_train import DEVICE, F_DIM, DualBuffer, load_cpp_v10, states12_to_v10_phi
from exp_h15_crp_habits import SENS_DIM, load_cpp_v12_crp, sync_crp_weights
from exp_h16_koth_continual import king_center_psqt, play_koth_h2h
from exp_h38_uncertainty_allocation import (
    bind_h38_cpp,
    build_100_opening_fens,
    pentanomial_stats,
)

U64P = ctypes.POINTER(ctypes.c_uint64)
U16P = ctypes.POINTER(ctypes.c_uint16)
FP = ctypes.POINTER(ctypes.c_float)
U8P = ctypes.POINTER(ctypes.c_uint8)
IP = ctypes.POINTER(ctypes.c_int)

SEEDS = [101, 202, 303, 404, 505]
OBS_VAR = 0.14
NU = 4.0


def constant_prior_diag(is_transfer: bool = False) -> torch.Tensor:
    """True N-independent constant Bayesian prior precision Lambda_0."""
    if not is_transfer:
        p = torch.full((F_DIM,), 2500.0, device=DEVICE, dtype=torch.float64)
        p[384:768] = 3500.0
        p[768:774] = 1.0
        p[774:780] = 50.0
        p[780:807] = 400.0
        p[799:803] = 800.0
        p[807:814] = 0.5
        return p
    # Hierarchical transfer prior around frozen Habit 0 (looser on King PSQT so King learns KOTH hill!)
    p = torch.full((F_DIM,), 4000.0, device=DEVICE, dtype=torch.float64)
    p[384:768] = 5000.0
    p[320:384] = 400.0   # King MG PSQT free to adapt to d4/e4/d5/e5 hill
    p[704:768] = 600.0   # King EG PSQT
    p[768:774] = 2500.0  # Anchor global piece values so Habit 1 keeps tactical mastery
    p[774:780] = 3000.0
    p[780:807] = 600.0
    p[807:814] = 0.5
    return p


@torch.no_grad()
def solve_cholesky_weighted(
    lib_crp,
    bb: np.ndarray,
    mt: np.ndarray,
    y: np.ndarray,
    w_prev: torch.Tensor | None = None,
    sig_prev: torch.Tensor | None = None,
    w_anchor: torch.Tensor | None = None,
    use_student_t: bool = False,
    nu: float = NU,
    irls_iters: int = 2,
    obs_var: float = OBS_VAR,
):
    """Exact Constant-Prior Cholesky solve with optional Student-t damper 1 / (1 + z^2 / nu)."""
    n = len(y)
    inv_v = 1.0 / obs_var
    prior64 = constant_prior_diag(is_transfer=(w_anchor is not None))
    w_a64 = w_anchor.to(torch.float64) if w_anchor is not None else torch.zeros(F_DIM, device=DEVICE, dtype=torch.float64)
    eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)

    # Precompute phi chunks on GPU for fast IRLS
    w_cur = w_prev.clone() if w_prev is not None else None
    sig_cur = sig_prev.clone() if sig_prev is not None else None

    n_iters = irls_iters if use_student_t else 1
    mean_damper = 1.0

    for it in range(n_iters):
        gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
        rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
        w_sum = 0.0
        for j in range(0, n, 16384):
            phi32 = states12_to_v10_phi(lib_crp, bb[j:j + 16384], mt[j:j + 16384])
            yb32 = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE)
            if use_student_t and w_cur is not None and sig_cur is not None:
                mu = phi32 @ w_cur
                ep_v = ((phi32 @ sig_cur) * phi32).sum(dim=1).clamp(min=1e-6)
                z2 = ((yb32 - mu) ** 2) / (obs_var + ep_v)
                damper = 1.0 / (1.0 + z2 / nu)
                w_sum += float(damper.sum().item())
                phi64 = phi32.to(torch.float64)
                d64 = damper.to(torch.float64)
                yb64 = yb32.to(torch.float64)
                gram += (phi64 * d64.unsqueeze(1)).T @ phi64
                rhs += phi64.T @ (d64 * yb64)
            else:
                w_sum += len(yb32)
                phi64 = phi32.to(torch.float64)
                yb64 = yb32.to(torch.float64)
                gram += phi64.T @ phi64
                rhs += phi64.T @ yb64

        mean_damper = w_sum / max(1, n)
        lam64 = torch.diag(prior64) + inv_v * gram
        eta64 = prior64 * w_a64 + inv_v * rhs
        L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
        sig64 = torch.cholesky_inverse(L)
        w64 = torch.cholesky_solve(eta64.unsqueeze(-1), L).squeeze(-1)
        w64[807:814] = 0.0
        w_cur = w64.to(torch.float32)
        sig_cur = sig64.to(torch.float32)

    return w_cur, sig_cur, mean_damper


@torch.no_grad()
def batch_surprise_metrics(lib_crp, bb: np.ndarray, mt: np.ndarray, y: np.ndarray,
                           w: torch.Tensor, sig: torch.Tensor, nu: float = NU, obs_var: float = OBS_VAR):
    """Exact Student-t NLPD (S_t) and Gaussian NLPD (S_G) on a batch."""
    n = len(y)
    st_sum = 0.0
    sg_sum = 0.0
    z2_sum = 0.0
    log_term_sum = 0.0
    for j in range(0, n, 8192):
        phi = states12_to_v10_phi(lib_crp, bb[j:j + 8192], mt[j:j + 8192])
        yb = torch.from_numpy(y[j:j + 8192]).to(device=DEVICE)
        mu = phi @ w
        ep_v = ((phi @ sig) * phi).sum(dim=1).clamp(min=1e-6)
        tot_v = obs_var + ep_v
        z2 = ((yb - mu) ** 2) / tot_v
        half_logv = 0.5 * torch.log(tot_v)
        # Exact negative log predictive densities (up to additive constants independent of data/habit)
        st = 0.5 * (nu + 1.0) * torch.log1p(z2 / nu) + half_logv
        sg = 0.5 * z2 + half_logv
        st_sum += float(st.sum().item())
        sg_sum += float(sg.sum().item())
        z2_sum += float(z2.sum().item())
        log_term_sum += float(torch.log1p(z2 / nu).sum().item())
    return {
        "S_t": st_sum / max(1, n),
        "S_G": sg_sum / max(1, n),
        "mean_z2": z2_sum / max(1, n),
        "mean_log1p": log_term_sum / max(1, n),
    }


def gen_round_batch(lib_crp, w_play: torch.Tensor, sig_play: torch.Tensor,
                    rule_variant: int, n_games: int, depth: int, node_limit: int,
                    seed: int, eg_p: float = 0.12, mid_p: float = 0.12, max_plies: int = 120):
    lib_crp.set_rule_variant(rule_variant)
    lib_crp.set_sp_config(2, ctypes.c_float(0.02), 0, ctypes.c_float(1.2), ctypes.c_float(0.001), 2)
    s_mu1 = np.zeros((1, SENS_DIM), dtype=np.float32)
    s_iv1 = np.ones((1, SENS_DIM), dtype=np.float32)
    s_c1 = np.zeros((1,), dtype=np.float32)
    pv = np.asarray([max(0.0, float(w_play[768 + p].item())) for p in range(6)], dtype=np.float32)
    sync_crp_weights(lib_crp, [w_play], [sig_play], s_mu1, s_iv1, s_c1, pv, route_mode=0)

    max_p = n_games * (max_plies + 10)
    bb = np.zeros((max_p, 12), dtype=np.uint64)
    mt = np.zeros(max_p, dtype=np.uint16)
    y = np.zeros(max_p, dtype=np.float32)
    dec = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()
    nw = lib_crp.run_selfplay_batch(
        n_games, depth, 4, ctypes.c_uint64(node_limit), max_plies,
        ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
        ctypes.c_float(0.0), ctypes.c_float(0.985), ctypes.c_float(0.82), seed,
        max_p, bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), y.ctypes.data_as(FP), dec.ctypes.data_as(U8P),
        ctypes.byref(cm), ctypes.byref(cd),
    )
    return bb[:nw].copy(), mt[:nw].copy(), y[:nw].copy(), dec[:nw].copy(), cm.value


def apply_fluke(y: np.ndarray, fluke_type: str, seed: int) -> np.ndarray:
    """Inject realistic fluke corruption into a Standard Chess batch (same underlying rules!)."""
    out = y.copy()
    if fluke_type == "none":
        return out
    rng = np.random.default_rng(seed)
    n = len(out)
    if fluke_type == "spike2":
        idx = rng.choice(n, size=max(1, int(0.02 * n)), replace=False)
        signs = rng.choice([-1.0, 1.0], size=len(idx)).astype(np.float32)
        out[idx] = out[idx] + signs * 3.5
    elif fluke_type == "spike3":
        idx = rng.choice(n, size=max(1, int(0.03 * n)), replace=False)
        signs = rng.choice([-1.0, 1.0], size=len(idx)).astype(np.float32)
        out[idx] = out[idx] + signs * 3.5
    elif fluke_type == "flip12":
        idx = rng.choice(n, size=max(1, int(0.12 * n)), replace=False)
        out[idx] = -out[idx]
    else:
        raise ValueError(fluke_type)
    return out


def eval_std_h2h(lib_v10, wA: torch.Tensor, sigA: torch.Tensor, wB: torch.Tensor, sigB: torch.Tensor,
                 fens_bytes: bytes, n_fens: int):
    wA_np = np.ascontiguousarray(wA.detach().cpu().numpy(), dtype=np.float32)
    sA_np = np.ascontiguousarray(sigA.detach().cpu().numpy(), dtype=np.float32)
    wB_np = np.ascontiguousarray(wB.detach().cpu().numpy(), dtype=np.float32)
    sB_np = np.ascontiguousarray(sigB.detach().cpu().numpy(), dtype=np.float32)
    ow, od, ol, ocap = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    optn = (ctypes.c_int * 5)()
    lib_v10.play_h2h_v10_batch(
        wA_np.ctypes.data_as(FP), sA_np.ctypes.data_as(FP),
        wB_np.ctypes.data_as(FP), sB_np.ctypes.data_as(FP),
        fens_bytes, n_fens, 5, 4, ctypes.c_uint64(50_000), 240,
        ctypes.byref(ow), ctypes.byref(od), ctypes.byref(ol), ctypes.byref(ocap), optn,
    )
    ptnml = [int(optn[i]) for i in range(5)]
    return {"wins": ow.value, "draws": od.value, "losses": ol.value, "cap_draws": ocap.value, "ptnml": ptnml}


class ContinualAgent:
    """Implements all 4 arms of H40 under one clean shared interface."""
    def __init__(self, name: str, use_switch: bool, use_student_t: bool,
                 w0: torch.Tensor, sig0: torch.Tensor, base_buf: DualBuffer,
                 base_s_t: float, base_s_g: float, switch_margin: float = 0.22):
        self.name = name
        self.use_switch = use_switch
        self.use_student_t = use_student_t
        self.switch_margin = switch_margin
        self.base_score = base_s_t if use_student_t else base_s_g

        # Habit bank: list of dicts {w, sig, buf, frozen, anchor}
        self.habits = [{
            "w": w0.clone(),
            "sig": sig0.clone(),
            "buf": self._clone_buf(base_buf),
            "frozen": False,
            "anchor": None,
        }]
        self.active_h = 0
        self.trace = []

    @staticmethod
    def _clone_buf(src: DualBuffer) -> DualBuffer:
        dst = DualBuffer(cap_all=src.cap_all, cap_dec=src.cap_dec)
        dst.a_len, dst.a_ptr = src.a_len, src.a_ptr
        dst.d_len, dst.d_ptr = src.d_len, src.d_ptr
        dst.a_bb[:src.a_len] = src.a_bb[:src.a_len]
        dst.a_mt[:src.a_len] = src.a_mt[:src.a_len]
        dst.a_y[:src.a_len] = src.a_y[:src.a_len]
        dst.d_bb[:src.d_len] = src.d_bb[:src.d_len]
        dst.d_mt[:src.d_len] = src.d_mt[:src.d_len]
        dst.d_y[:src.d_len] = src.d_y[:src.d_len]
        return dst

    def current_weights(self):
        h = self.habits[self.active_h]
        return h["w"], h["sig"]

    def observe_and_update(self, lib_crp, bb, mt, y, dec, round_idx: int, phase_tag: str):
        scores = []
        for h in self.habits:
            m = batch_surprise_metrics(lib_crp, bb, mt, y, h["w"], h["sig"])
            scores.append(m["S_t"] if self.use_student_t else m["S_G"])

        spawned = False
        recalled = False
        if self.use_switch:
            best_h = int(np.argmin(scores))
            best_score = scores[best_h]
            if best_score > self.base_score + self.switch_margin and len(self.habits) < 6:
                # Sustained surprise exceeded context stickiness -> freeze current habit & spawn anchored new habit!
                self.habits[self.active_h]["frozen"] = True
                w_anchor = self.habits[0]["w"].clone()
                new_buf = DualBuffer(cap_all=500_000, cap_dec=400_000)
                self.habits.append({
                    "w": w_anchor.clone(),
                    "sig": self.habits[0]["sig"].clone(),
                    "buf": new_buf,
                    "frozen": False,
                    "anchor": w_anchor,
                })
                self.active_h = len(self.habits) - 1
                spawned = True
            else:
                if best_h != self.active_h:
                    recalled = True
                self.active_h = best_h

        # Update active habit (unless it is frozen AND matched cleanly on return!)
        h = self.habits[self.active_h]
        mean_damper = 1.0
        if not h["frozen"]:
            h["buf"].add(bb, mt, y, dec)
            r_bb, r_mt, r_y = h["buf"].sample(min(180_000, h["buf"].a_len), dec_frac=0.72)
            h["w"], h["sig"], mean_damper = solve_cholesky_weighted(
                lib_crp, r_bb, r_mt, r_y,
                w_prev=h["w"], sig_prev=h["sig"],
                w_anchor=h["anchor"],
                use_student_t=self.use_student_t,
                irls_iters=2,
            )

        self.trace.append({
            "round": round_idx,
            "phase": phase_tag,
            "active_h": self.active_h,
            "n_habits": len(self.habits),
            "spawned": spawned,
            "recalled": recalled,
            "scores": [round(s, 4) for s in scores],
            "mean_damper": round(mean_damper, 4),
        })
        return spawned, recalled


def main():
    t0 = time.perf_counter()
    lib_crp = load_cpp_v12_crp(EXP_DIR)
    lib_v10 = load_cpp_v10(EXP_DIR)
    bind_h38_cpp(lib_v10)

    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")

    arm_specs = [
        ("Unified-StudentT-Switch", True, True),
        ("Gaussian-Switch", True, False),
        ("Single-Robust", False, True),
        ("Single-Naive", False, False),
    ]

    print("=" * 90, flush=True)
    print("H40: Unified Student-t Switching Latent-Cause Equation — 5-Seed 4-Phase Stress Test", flush=True)
    print("     Ph1: Clean Std | Ph2: Std + Flukes (2% spike, 12% flip, 3% spike) | Ph3: KOTH | Ph4: Std Return", flush=True)
    print("=" * 90, flush=True)

    # Aggregators
    sep_records = []
    agg_metrics = {
        name: {
            "ph2_false_switches": 0,
            "ph3_detected_r1": 0,
            "ph3_detected_ever": 0,
            "ph4_recalled_h0_r1": 0,
            "ph4_false_switches": 0,
            "final_n_habits": [],
            "ph2_std_ptnml": [0, 0, 0, 0, 0],
            "ph4_std_ptnml": [0, 0, 0, 0, 0],
            "ph3_koth_w": 0, "ph3_koth_d": 0, "ph3_koth_l": 0,
            "ph3_hill_surge": [],
        }
        for name, _, _ in arm_specs
    }
    per_seed = {}

    for si, seed in enumerate(SEEDS, 1):
        ts = time.perf_counter()
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"\n--- Seed {si}/{len(SEEDS)} (seed={seed}) ---", flush=True)

        # Phase 1: Bootstrap clean Standard Chess Habit 0 from exact zero weights!
        base_buf = DualBuffer(cap_all=600_000, cap_dec=450_000)
        w0 = torch.zeros(F_DIM, device=DEVICE)
        sig0 = torch.eye(F_DIM, device=DEVICE) * 0.01
        for rd, (ng, dp, nlim, eg, mp) in enumerate([
            (256, 2, 2500, 0.45, 95),
            (224, 3, 8000, 0.22, 115),
            (192, 4, 16000, 0.14, 120),
            (192, 4, 16000, 0.10, 125),
        ], 1):
            bb, mt, y, dec, _ = gen_round_batch(lib_crp, w0, sig0, 0, ng, dp, nlim, seed * 1000 + rd, eg, eg, mp)
            base_buf.add(bb, mt, y, dec)
            r_bb, r_mt, r_y = base_buf.sample(min(180_000, base_buf.a_len), dec_frac=0.72)
            w0, sig0, _ = solve_cholesky_weighted(lib_crp, r_bb, r_mt, r_y, use_student_t=False)

        # Part A: Threshold-free separation audit on held-out probes (Clean Std, Fluke-Spike2, Fluke-Flip12, KOTH)
        p_bb, p_mt, p_y_clean, _, _ = gen_round_batch(lib_crp, w0, sig0, 0, 128, 4, 16000, seed * 1000 + 50, 0.10, 0.10, 120)
        p_y_sp2 = apply_fluke(p_y_clean, "spike2", seed * 100 + 1)
        p_y_sp3 = apply_fluke(p_y_clean, "spike3", seed * 100 + 2)
        p_y_fl12 = apply_fluke(p_y_clean, "flip12", seed * 100 + 3)
        k_bb, k_mt, k_y, _, _ = gen_round_batch(lib_crp, w0, sig0, 1, 128, 4, 16000, seed * 1000 + 51, 0.05, 0.05, 110)

        m_clean = batch_surprise_metrics(lib_crp, p_bb, p_mt, p_y_clean, w0, sig0)
        m_sp2 = batch_surprise_metrics(lib_crp, p_bb, p_mt, p_y_sp2, w0, sig0)
        m_sp3 = batch_surprise_metrics(lib_crp, p_bb, p_mt, p_y_sp3, w0, sig0)
        m_fl12 = batch_surprise_metrics(lib_crp, p_bb, p_mt, p_y_fl12, w0, sig0)
        m_koth = batch_surprise_metrics(lib_crp, k_bb, k_mt, k_y, w0, sig0)

        d_st_sp2 = m_sp2["S_t"] - m_clean["S_t"]
        d_sg_sp2 = m_sp2["S_G"] - m_clean["S_G"]
        d_st_fl12 = m_fl12["S_t"] - m_clean["S_t"]
        d_sg_fl12 = m_fl12["S_G"] - m_clean["S_G"]
        d_st_koth = m_koth["S_t"] - m_clean["S_t"]
        d_sg_koth = m_koth["S_G"] - m_clean["S_G"]

        snr_t_sp2 = d_st_koth / max(1e-6, d_st_sp2)
        snr_g_sp2 = d_sg_koth / max(1e-6, d_sg_sp2)
        snr_t_fl12 = d_st_koth / max(1e-6, d_st_fl12)
        snr_g_fl12 = d_sg_koth / max(1e-6, d_sg_fl12)
        sep_records.append({
            "seed": seed,
            "clean_St": round(m_clean["S_t"], 4), "clean_SG": round(m_clean["S_G"], 4),
            "dSt_spike2": round(d_st_sp2, 4), "dSG_spike2": round(d_sg_sp2, 4),
            "dSt_spike3": round(m_sp3["S_t"] - m_clean["S_t"], 4), "dSG_spike3": round(m_sp3["S_G"] - m_clean["S_G"], 4),
            "dSt_flip12": round(d_st_fl12, 4), "dSG_flip12": round(d_sg_fl12, 4),
            "dSt_koth": round(d_st_koth, 4), "dSG_koth": round(d_sg_koth, 4),
            "SNR_t_vs_spike2": round(snr_t_sp2, 2), "SNR_G_vs_spike2": round(snr_g_sp2, 2),
            "SNR_t_vs_flip12": round(snr_t_fl12, 2), "SNR_G_vs_flip12": round(snr_g_fl12, 2),
        })
        print(
            f"  [Probe Separation] KOTH jump: dSt=+{d_st_koth:.3f} vs dSG=+{d_sg_koth:.3f} | "
            f"2% Spike: dSt=+{d_st_sp2:.3f} vs dSG=+{d_sg_sp2:.3f} (SNR: St={snr_t_sp2:.2f}x vs SG={snr_g_sp2:.2f}x) | "
            f"12% Flip: dSt=+{d_st_fl12:.3f} vs dSG=+{d_sg_fl12:.3f} (SNR: St={snr_t_fl12:.2f}x vs SG={snr_g_fl12:.2f}x)",
            flush=True,
        )

        # Part B: Full 4-phase continual stream (identical schedule for all 4 arms!)
        # Switch margin: calibrated at 0.25 nats above clean Standard baseline for BOTH switchers!
        agents = {
            name: ContinualAgent(name, use_sw, use_st, w0, sig0, base_buf, m_clean["S_t"], m_clean["S_G"], switch_margin=0.25)
            for name, use_sw, use_st in arm_specs
        }

        timeline = [
            # Phase 2: Standard FIDE + Fluke Bursts
            (4, "Ph2_Std_Spike2", 0, "spike2", 144),
            (5, "Ph2_Std_Flip12", 0, "flip12", 144),
            (6, "Ph2_Std_Spike3", 0, "spike3", 144),
            # Phase 3: Silent Real Rule Shift -> King-of-the-Hill (ZERO task IDs!)
            (7,  "Ph3_KOTH_1", 1, "none", 192),
            (8,  "Ph3_KOTH_2", 1, "none", 192),
            (9,  "Ph3_KOTH_3", 1, "none", 192),
            (10, "Ph3_KOTH_4", 1, "none", 192),
            (11, "Ph3_KOTH_5", 1, "none", 192),
            # Phase 4: Silent Return -> Standard FIDE (+ 2% outlier spike on Rd 13!)
            (12, "Ph4_StdRet_1",      0, "none",   144),
            (13, "Ph4_StdRet_Spike2", 0, "spike2", 144),
            (14, "Ph4_StdRet_3",      0, "none",   144),
        ]

        seed_arm_out = {}
        for name, _, _ in arm_specs:
            ag = agents[name]
            ph2_false = 0
            ph3_det_r1 = False
            ph3_det_ever = False
            ph4_rec_r1 = False
            ph4_false = 0
            ph2_std_eval = None
            ph3_koth_eval = None
            ph3_hill = None

            for rd, tag, rv, fluke, ng in timeline:
                wp, sp = ag.current_weights()
                bb, mt, y, dec, _ = gen_round_batch(
                    lib_crp, wp, sp, rv, ng, 4, 16000,
                    seed * 10000 + rd * 97,
                    0.05 if rv == 1 else 0.10,
                    0.05 if rv == 1 else 0.10,
                    110 if rv == 1 else 120,
                )
                y_obs = apply_fluke(y, fluke, seed * 1000 + rd * 31)
                spawned, recalled = ag.observe_and_update(lib_crp, bb, mt, y_obs, dec, rd, tag)

                if tag.startswith("Ph2") and (spawned or ag.active_h != 0):
                    ph2_false += 1
                if tag == "Ph3_KOTH_1" and spawned:
                    ph3_det_r1 = True
                if tag.startswith("Ph3") and spawned:
                    ph3_det_ever = True
                if tag == "Ph4_StdRet_1" and ag.active_h == 0:
                    ph4_rec_r1 = True
                if tag.startswith("Ph4") and spawned:
                    ph4_false += 1

                # Mid-stream checkpoints: after Phase 2 (fluke robustness) and after Phase 3 (KOTH mastery)
                if rd == 6:
                    w_now, s_now = ag.current_weights()
                    ph2_std_eval = eval_std_h2h(lib_v10, w_now, s_now, w0, sig0, fens_bytes, len(fens))
                if rd == 11:
                    w_now, s_now = ag.current_weights()
                    ph3_hill = king_center_psqt(w_now)
                    ph3_koth_eval = play_koth_h2h(lib_crp, w_now, s_now, w0, sig0, n_pairs=10, depth=4, node_limit=40_000)

            # Final Standard Chess retention after Phase 4 (200 paired games vs clean Phase-1 anchor!)
            w_fin, s_fin = ag.current_weights()
            ph4_std_eval = eval_std_h2h(lib_v10, w_fin, s_fin, w0, sig0, fens_bytes, len(fens))
            st2 = pentanomial_stats(ph2_std_eval["ptnml"])
            st4 = pentanomial_stats(ph4_std_eval["ptnml"])

            am = agg_metrics[name]
            am["ph2_false_switches"] += ph2_false
            am["ph3_detected_r1"] += int(ph3_det_r1)
            am["ph3_detected_ever"] += int(ph3_det_ever)
            am["ph4_recalled_h0_r1"] += int(ph4_rec_r1)
            am["ph4_false_switches"] += ph4_false
            am["final_n_habits"].append(len(ag.habits))
            for k in range(5):
                am["ph2_std_ptnml"][k] += ph2_std_eval["ptnml"][k]
                am["ph4_std_ptnml"][k] += ph4_std_eval["ptnml"][k]
            am["ph3_koth_w"] += ph3_koth_eval["wins"]
            am["ph3_koth_d"] += ph3_koth_eval["draws"]
            am["ph3_koth_l"] += ph3_koth_eval["losses"]
            am["ph3_hill_surge"].append(ph3_hill["king_hill_mg"])

            print(
                f"    [{name:23s}] H={len(ag.habits)} | Ph2_false={ph2_false} | Ph3_detR1={int(ph3_det_r1)} | "
                f"Ph4_recH0={int(ph4_rec_r1)} (f={ph4_false}) | "
                f"Ph2_Std={st2['score_pct']:5.1f}% | Ph3_KOTH={ph3_koth_eval['score']*100:5.1f}% | "
                f"Ph4_StdRet={st4['score_pct']:5.1f}%",
                flush=True,
            )
            seed_arm_out[name] = {
                "ph2_false_switches": ph2_false,
                "ph3_detected_r1": ph3_det_r1,
                "ph3_detected_ever": ph3_det_ever,
                "ph4_recalled_h0_r1": ph4_rec_r1,
                "ph4_false_switches": ph4_false,
                "final_n_habits": len(ag.habits),
                "ph2_std": {**ph2_std_eval, **st2},
                "ph3_koth": ph3_koth_eval,
                "ph3_king_psqt": ph3_hill,
                "ph4_std": {**ph4_std_eval, **st4},
                "trace": ag.trace,
            }

        per_seed[str(seed)] = {"separation": sep_records[-1], "arms": seed_arm_out}
        print(f"  Seed {seed} finished in {time.perf_counter() - ts:.1f}s", flush=True)

    # Aggregate summary across all 5 seeds
    print("\n" + "=" * 90, flush=True)
    print("H40 AGGREGATE 5-SEED SUMMARY (1,000 paired Standard games & 100 KOTH games per arm)", flush=True)
    print("=" * 90, flush=True)

    sep_summary = {
        "mean_dSt_koth": round(float(np.mean([r["dSt_koth"] for r in sep_records])), 4),
        "mean_dSG_koth": round(float(np.mean([r["dSG_koth"] for r in sep_records])), 4),
        "mean_dSt_spike2": round(float(np.mean([r["dSt_spike2"] for r in sep_records])), 4),
        "mean_dSG_spike2": round(float(np.mean([r["dSG_spike2"] for r in sep_records])), 4),
        "mean_dSt_spike3": round(float(np.mean([r["dSt_spike3"] for r in sep_records])), 4),
        "mean_dSG_spike3": round(float(np.mean([r["dSG_spike3"] for r in sep_records])), 4),
        "mean_dSt_flip12": round(float(np.mean([r["dSt_flip12"] for r in sep_records])), 4),
        "mean_dSG_flip12": round(float(np.mean([r["dSG_flip12"] for r in sep_records])), 4),
        "mean_SNR_St_vs_spike2": round(float(np.mean([r["SNR_t_vs_spike2"] for r in sep_records])), 2),
        "mean_SNR_SG_vs_spike2": round(float(np.mean([r["SNR_G_vs_spike2"] for r in sep_records])), 2),
        "mean_SNR_St_vs_flip12": round(float(np.mean([r["SNR_t_vs_flip12"] for r in sep_records])), 2),
        "mean_SNR_SG_vs_flip12": round(float(np.mean([r["SNR_G_vs_flip12"] for r in sep_records])), 2),
    }
    print(
        f"  THRESHOLD-FREE SEPARATION (KOTH / Fluke SNR):\n"
        f"    vs 2% Extreme Spike: Student-t SNR = {sep_summary['mean_SNR_St_vs_spike2']:.2f}x  |  "
        f"Gaussian SNR = {sep_summary['mean_SNR_SG_vs_spike2']:.2f}x\n"
        f"    vs 12% Outcome Flip: Student-t SNR = {sep_summary['mean_SNR_St_vs_flip12']:.2f}x  |  "
        f"Gaussian SNR = {sep_summary['mean_SNR_SG_vs_flip12']:.2f}x",
        flush=True,
    )
    print("-" * 90, flush=True)

    arm_summary = {}
    for name, _, _ in arm_specs:
        am = agg_metrics[name]
        st2 = pentanomial_stats(am["ph2_std_ptnml"])
        st4 = pentanomial_stats(am["ph4_std_ptnml"])
        kg = am["ph3_koth_w"] + am["ph3_koth_d"] + am["ph3_koth_l"]
        ksc = (am["ph3_koth_w"] + 0.5 * am["ph3_koth_d"]) / max(1, kg) * 100.0
        arm_summary[name] = {
            "ph2_false_switches_total": am["ph2_false_switches"],
            "ph3_detected_r1_of_5": am["ph3_detected_r1"],
            "ph3_detected_ever_of_5": am["ph3_detected_ever"],
            "ph4_recalled_h0_r1_of_5": am["ph4_recalled_h0_r1"],
            "ph4_false_switches_total": am["ph4_false_switches"],
            "mean_final_habits": round(float(np.mean(am["final_n_habits"])), 2),
            "ph2_std_1000g": st2,
            "ph3_koth_100g": {
                "wins": am["ph3_koth_w"], "draws": am["ph3_koth_d"], "losses": am["ph3_koth_l"],
                "score_pct": round(ksc, 2),
                "mean_king_hill_mg": round(float(np.mean(am["ph3_hill_surge"])), 4),
            },
            "ph4_std_retention_1000g": st4,
        }
        print(
            f"  {name:23s} | H={arm_summary[name]['mean_final_habits']:.1f} | "
            f"FalseSw(Ph2/Ph4)={am['ph2_false_switches']:2d}/{am['ph4_false_switches']:2d} | "
            f"DetR1={am['ph3_detected_r1']}/5 | RecR1={am['ph4_recalled_h0_r1']}/5 | "
            f"Ph2_Std={st2['score_pct']:5.2f}% ({st2['elo_diff']:+5.1f}±{st2['elo_err95']:4.1f}) | "
            f"Ph3_KOTH={ksc:5.1f}% | "
            f"Ph4_StdRet={st4['score_pct']:5.2f}% ({st4['elo_diff']:+5.1f}±{st4['elo_err95']:4.1f})",
            flush=True,
        )

    out = {
        "experiment": "H40_unified_student_t_switching_latent_cause",
        "equation": "L(w,c) = ((nu+1)/2) sum log(1 + z_{c,k}^2/nu) + 0.5 (w_c - w_anchor)^T Lambda_0 (w_c - w_anchor) - log pi_c",
        "config": {
            "seeds": SEEDS,
            "nu": NU,
            "obs_var": OBS_VAR,
            "constant_prior": True,
            "switch_margin_nats": 0.25,
            "std_h2h_games_per_arm": len(fens) * 2 * len(SEEDS),
            "koth_h2h_games_per_arm": 20 * len(SEEDS),
            "total_wall_s": round(time.perf_counter() - t0, 1),
        },
        "separation_summary": sep_summary,
        "arm_summary": arm_summary,
        "per_seed": per_seed,
    }
    out_path = REPO_ROOT / "results" / "exp_h40_unified_student_t_switching.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H40 results -> {out_path} (total time {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

"""
H40b: Spawned from H40 — Exact Outlier-Mixture (Contaminated Gaussian) Switching Equation
=======================================================================================
H40 showed two crystal-clear results:
  1. The Student-t damper 1/(1 + z^2/nu) beat naive Gaussian by +76 to +123 Elo under Phase-2
     fluke bursts (1,000 paired games) and beat Gaussian 4.5x on spike SNR (0.81x vs 0.18x).
  2. HOWEVER, Student-t's log(1 + z^2/nu) is still unbounded as z -> inf, so 2% extreme spikes
     (+0.154 nats) still slightly exceeded genuine KOTH (+0.125 nats), and margin=0.25 missed KOTH.

H40b tests the EXACT Bayesian generative likelihood for "normal move OR rare fluke":
    p(y_k | x_k, c) = (1 - eps) * N(y_k | mu_{c,k}, v_{c,k}) + eps * p_fluke

Its negative log predictive density (exact bounded surprise) is:
    s_mix(z^2) = -log( (1 - eps) * exp(-0.5 * z^2) + eps_floor ) + 0.5 * log(v_{c,k})

Its exact derivative wrt mu yields the Bayesian inlier posterior weight:
    omega_k = P(inlier | z_k^2) = (1 - eps)*exp(-0.5*z_k^2) / ((1 - eps)*exp(-0.5*z_k^2) + eps_floor)

Crucial mathematical property:
  - Normal / moderate rule-shift positions (z^2 ~ 1..4): full Gaussian sensitivity (~0.5*z^2)!
  - Extreme single-event fluke spikes (z^2 = 80..10^6): HARD CEILING at -log(eps_floor) (~3.0 nats),
    so 2% spikes add at most ~0.05 nats (< half of KOTH's ~0.12-0.14 nats!), pushing SNR > 2x!
  - And omega_k -> 0 exponentially fast on extreme flukes (even cleaner weight protection than Student-t)!

We compare 3 switching laws head-to-head across the EXACT same 5 seeds & 4-phase stream:
  1. OutlierMix-Switch  (eps_floor = 0.05, hard-bounded exact Bayesian mixture + inlier damper omega_k)
  2. StudentT-Switch    (nu = 4, calibrated margin = 0.09 nats)
  3. Gaussian-Switch    (nu -> inf, calibrated margin = 0.09 nats)
  4. Single-OutlierMix  (K=1 control: inlier damper omega_k, NO context switching)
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
from exp_h15_crp_habits import load_cpp_v12_crp
from exp_h16_koth_continual import king_center_psqt, play_koth_h2h
from exp_h38_uncertainty_allocation import bind_h38_cpp, build_100_opening_fens, pentanomial_stats
from exp_h40_unified_student_t_switching import (
    OBS_VAR,
    SEEDS,
    apply_fluke,
    constant_prior_diag,
    eval_std_h2h,
    gen_round_batch,
)

EPS = 0.05
EPS_FLOOR = 0.05  # hard surprise cap = -log(0.05) = 2.996 nats (~3.0 nats max per sample!)
NU = 4.0


@torch.no_grad()
def batch_all_surprises(lib_crp, bb, mt, y, w, sig, obs_var: float = OBS_VAR):
    """Exact OutlierMix (S_mix), Student-t (S_t), and Gaussian (S_G) NLPDs on the same batch."""
    n = len(y)
    sm_sum = st_sum = sg_sum = 0.0
    log1me = math.log(1.0 - EPS)
    logef = math.log(EPS_FLOOR)
    for j in range(0, n, 8192):
        phi = states12_to_v10_phi(lib_crp, bb[j:j + 8192], mt[j:j + 8192])
        yb = torch.from_numpy(y[j:j + 8192]).to(device=DEVICE)
        mu = phi @ w
        ep_v = ((phi @ sig) * phi).sum(dim=1).clamp(min=1e-6)
        tot_v = obs_var + ep_v
        z2 = ((yb - mu) ** 2) / tot_v
        half_logv = 0.5 * torch.log(tot_v)

        # Exact log-sum-exp for -log((1-eps)*exp(-0.5*z2) + eps_floor)
        a = log1me - 0.5 * z2
        b = torch.full_like(a, logef)
        lse = torch.logaddexp(a, b)
        sm = -lse + half_logv
        st = 0.5 * (NU + 1.0) * torch.log1p(z2 / NU) + half_logv
        sg = 0.5 * z2 + half_logv

        sm_sum += float(sm.sum().item())
        st_sum += float(st.sum().item())
        sg_sum += float(sg.sum().item())
    return {"S_mix": sm_sum / max(1, n), "S_t": st_sum / max(1, n), "S_G": sg_sum / max(1, n)}


@torch.no_grad()
def solve_cholesky_mode(
    lib_crp, bb, mt, y, mode: str,
    w_prev=None, sig_prev=None, w_anchor=None,
    irls_iters: int = 2, obs_var: float = OBS_VAR,
):
    """mode in ('outlier_mix', 'student_t', 'gaussian')."""
    n = len(y)
    inv_v = 1.0 / obs_var
    prior64 = constant_prior_diag(is_transfer=(w_anchor is not None))
    w_a64 = w_anchor.to(torch.float64) if w_anchor is not None else torch.zeros(F_DIM, device=DEVICE, dtype=torch.float64)
    eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
    w_cur = w_prev.clone() if w_prev is not None else None
    sig_cur = sig_prev.clone() if sig_prev is not None else None
    n_iters = irls_iters if mode != "gaussian" else 1
    mean_damper = 1.0
    log1me = math.log(1.0 - EPS)
    logef = math.log(EPS_FLOOR)

    for _ in range(n_iters):
        gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
        rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
        w_sum = 0.0
        for j in range(0, n, 16384):
            phi32 = states12_to_v10_phi(lib_crp, bb[j:j + 16384], mt[j:j + 16384])
            yb32 = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE)
            if mode != "gaussian" and w_cur is not None and sig_cur is not None:
                mu = phi32 @ w_cur
                ep_v = ((phi32 @ sig_cur) * phi32).sum(dim=1).clamp(min=1e-6)
                z2 = ((yb32 - mu) ** 2) / (obs_var + ep_v)
                if mode == "outlier_mix":
                    # Exact Bayesian posterior inlier probability P(inlier | z^2)
                    a = log1me - 0.5 * z2
                    damper = torch.sigmoid(a - logef)
                else:
                    damper = 1.0 / (1.0 + z2 / NU)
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


class MixAgent:
    def __init__(self, name: str, use_switch: bool, mode: str,
                 w0: torch.Tensor, sig0: torch.Tensor, base_buf: DualBuffer,
                 base_scores: dict, switch_margin: float = 0.085):
        self.name = name
        self.use_switch = use_switch
        self.mode = mode
        self.score_key = {"outlier_mix": "S_mix", "student_t": "S_t", "gaussian": "S_G"}[mode]
        self.base_score = base_scores[self.score_key]
        self.switch_margin = switch_margin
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
        return self.habits[self.active_h]["w"], self.habits[self.active_h]["sig"]

    def observe_and_update(self, lib_crp, bb, mt, y, dec, rd: int, tag: str):
        scores = [batch_all_surprises(lib_crp, bb, mt, y, h["w"], h["sig"])[self.score_key] for h in self.habits]
        spawned = recalled = False
        if self.use_switch:
            best_h = int(np.argmin(scores))
            if scores[best_h] > self.base_score + self.switch_margin and len(self.habits) < 6:
                self.habits[self.active_h]["frozen"] = True
                w_anc = self.habits[0]["w"].clone()
                self.habits.append({
                    "w": w_anc.clone(),
                    "sig": self.habits[0]["sig"].clone(),
                    "buf": DualBuffer(cap_all=500_000, cap_dec=400_000),
                    "frozen": False,
                    "anchor": w_anc,
                })
                self.active_h = len(self.habits) - 1
                spawned = True
            else:
                if best_h != self.active_h:
                    recalled = True
                self.active_h = best_h

        h = self.habits[self.active_h]
        mean_damper = 1.0
        if not h["frozen"]:
            h["buf"].add(bb, mt, y, dec)
            r_bb, r_mt, r_y = h["buf"].sample(min(180_000, h["buf"].a_len), dec_frac=0.72)
            h["w"], h["sig"], mean_damper = solve_cholesky_mode(
                lib_crp, r_bb, r_mt, r_y, mode=self.mode,
                w_prev=h["w"], sig_prev=h["sig"], w_anchor=h["anchor"], irls_iters=2,
            )

        self.trace.append({
            "round": rd, "phase": tag, "active_h": self.active_h, "n_habits": len(self.habits),
            "spawned": spawned, "recalled": recalled,
            "scores": [round(s, 4) for s in scores], "mean_damper": round(mean_damper, 4),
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
        ("OutlierMix-Switch", True, "outlier_mix"),
        ("StudentT-Switch", True, "student_t"),
        ("Gaussian-Switch", True, "gaussian"),
        ("Single-OutlierMix", False, "outlier_mix"),
    ]

    print("=" * 92, flush=True)
    print("H40b: Exact Outlier-Mixture Switching Equation vs Student-t vs Gaussian (5 Seeds, 4 Phases)", flush=True)
    print("      Hard-bounded surprise s_mix = -log((1-eps)*exp(-0.5*z^2) + eps_floor), margin=0.085 nats", flush=True)
    print("=" * 92, flush=True)

    sep_records = []
    agg = {
        name: {
            "ph2_false": 0, "ph3_det_r1": 0, "ph3_det_ever": 0,
            "ph4_rec_r1": 0, "ph4_false": 0, "final_h": [],
            "ph2_std_ptnml": [0, 0, 0, 0, 0], "ph4_std_ptnml": [0, 0, 0, 0, 0],
            "koth_w": 0, "koth_d": 0, "koth_l": 0,
        }
        for name, _, _ in arm_specs
    }
    per_seed = {}

    for si, seed in enumerate(SEEDS, 1):
        ts = time.perf_counter()
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"\n--- Seed {si}/{len(SEEDS)} (seed={seed}) ---", flush=True)

        # Phase 1: Clean Standard Chess bootstrap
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
            w0, sig0, _ = solve_cholesky_mode(lib_crp, r_bb, r_mt, r_y, mode="gaussian")

        # Part A: Threshold-Free Separation Probe
        p_bb, p_mt, p_y_clean, _, _ = gen_round_batch(lib_crp, w0, sig0, 0, 128, 4, 16000, seed * 1000 + 50, 0.10, 0.10, 120)
        p_y_sp2 = apply_fluke(p_y_clean, "spike2", seed * 100 + 1)
        p_y_sp3 = apply_fluke(p_y_clean, "spike3", seed * 100 + 2)
        p_y_fl12 = apply_fluke(p_y_clean, "flip12", seed * 100 + 3)
        k_bb, k_mt, k_y, _, _ = gen_round_batch(lib_crp, w0, sig0, 1, 128, 4, 16000, seed * 1000 + 51, 0.05, 0.05, 110)

        m_clean = batch_all_surprises(lib_crp, p_bb, p_mt, p_y_clean, w0, sig0)
        m_sp2 = batch_all_surprises(lib_crp, p_bb, p_mt, p_y_sp2, w0, sig0)
        m_sp3 = batch_all_surprises(lib_crp, p_bb, p_mt, p_y_sp3, w0, sig0)
        m_fl12 = batch_all_surprises(lib_crp, p_bb, p_mt, p_y_fl12, w0, sig0)
        m_koth = batch_all_surprises(lib_crp, k_bb, k_mt, k_y, w0, sig0)

        rec = {"seed": seed}
        for key in ("S_mix", "S_t", "S_G"):
            dk = m_koth[key] - m_clean[key]
            ds2 = m_sp2[key] - m_clean[key]
            ds3 = m_sp3[key] - m_clean[key]
            df = m_fl12[key] - m_clean[key]
            rec[f"d{key}_koth"] = round(dk, 4)
            rec[f"d{key}_spike2"] = round(ds2, 4)
            rec[f"d{key}_spike3"] = round(ds3, 4)
            rec[f"d{key}_flip12"] = round(df, 4)
            rec[f"SNR_{key}_vs_spike2"] = round(dk / max(1e-6, ds2), 2)
            rec[f"SNR_{key}_vs_spike3"] = round(dk / max(1e-6, ds3), 2)
            rec[f"SNR_{key}_vs_flip12"] = round(dk / max(1e-6, df), 2)
        sep_records.append(rec)
        print(
            f"  [Probe] KOTH dS: Mix=+{rec['dS_mix_koth']:.3f}, St=+{rec['dS_t_koth']:.3f}, SG=+{rec['dS_G_koth']:.3f} | "
            f"2%Spk SNR: Mix={rec['SNR_S_mix_vs_spike2']:.2f}x, St={rec['SNR_S_t_vs_spike2']:.2f}x, SG={rec['SNR_S_G_vs_spike2']:.2f}x | "
            f"12%Flp SNR: Mix={rec['SNR_S_mix_vs_flip12']:.2f}x, St={rec['SNR_S_t_vs_flip12']:.2f}x, SG={rec['SNR_S_G_vs_flip12']:.2f}x",
            flush=True,
        )

        # Part B: 4-phase continual stream (calibrated margin = 0.085 nats for ALL switchers!)
        agents = {
            name: MixAgent(name, use_sw, mode, w0, sig0, base_buf, m_clean, switch_margin=0.085)
            for name, use_sw, mode in arm_specs
        }
        timeline = [
            (4, "Ph2_Std_Spike2", 0, "spike2", 144),
            (5, "Ph2_Std_Flip12", 0, "flip12", 144),
            (6, "Ph2_Std_Spike3", 0, "spike3", 144),
            (7,  "Ph3_KOTH_1", 1, "none", 192),
            (8,  "Ph3_KOTH_2", 1, "none", 192),
            (9,  "Ph3_KOTH_3", 1, "none", 192),
            (10, "Ph3_KOTH_4", 1, "none", 192),
            (11, "Ph3_KOTH_5", 1, "none", 192),
            (12, "Ph4_StdRet_1",      0, "none",   144),
            (13, "Ph4_StdRet_Spike2", 0, "spike2", 144),
            (14, "Ph4_StdRet_3",      0, "none",   144),
        ]

        seed_arms = {}
        for name, _, _ in arm_specs:
            ag = agents[name]
            ph2_f = ph4_f = 0
            ph3_r1 = ph3_ev = ph4_r1 = False
            ph2_ev = ph3_koth = None
            for rd, tag, rv, fluke, ng in timeline:
                wp, sp = ag.current_weights()
                bb, mt, y, dec, _ = gen_round_batch(
                    lib_crp, wp, sp, rv, ng, 4, 16000, seed * 10000 + rd * 97,
                    0.05 if rv == 1 else 0.10, 0.05 if rv == 1 else 0.10, 110 if rv == 1 else 120,
                )
                y_obs = apply_fluke(y, fluke, seed * 1000 + rd * 31)
                spawned, _ = ag.observe_and_update(lib_crp, bb, mt, y_obs, dec, rd, tag)

                if tag.startswith("Ph2") and (spawned or ag.active_h != 0):
                    ph2_f += 1
                if tag == "Ph3_KOTH_1" and spawned:
                    ph3_r1 = True
                if tag.startswith("Ph3") and spawned:
                    ph3_ev = True
                if tag == "Ph4_StdRet_1" and ag.active_h == 0:
                    ph4_r1 = True
                if tag.startswith("Ph4") and spawned:
                    ph4_f += 1

                if rd == 6:
                    wn, sn = ag.current_weights()
                    ph2_ev = eval_std_h2h(lib_v10, wn, sn, w0, sig0, fens_bytes, len(fens))
                if rd == 11:
                    wn, sn = ag.current_weights()
                    ph3_koth = play_koth_h2h(lib_crp, wn, sn, w0, sig0, n_pairs=10, depth=4, node_limit=40_000)

            wf, sf = ag.current_weights()
            ph4_ev = eval_std_h2h(lib_v10, wf, sf, w0, sig0, fens_bytes, len(fens))
            st2 = pentanomial_stats(ph2_ev["ptnml"])
            st4 = pentanomial_stats(ph4_ev["ptnml"])

            am = agg[name]
            am["ph2_false"] += ph2_f
            am["ph3_det_r1"] += int(ph3_r1)
            am["ph3_det_ever"] += int(ph3_ev)
            am["ph4_rec_r1"] += int(ph4_r1)
            am["ph4_false"] += ph4_f
            am["final_h"].append(len(ag.habits))
            for k in range(5):
                am["ph2_std_ptnml"][k] += ph2_ev["ptnml"][k]
                am["ph4_std_ptnml"][k] += ph4_ev["ptnml"][k]
            am["koth_w"] += ph3_koth["wins"]
            am["koth_d"] += ph3_koth["draws"]
            am["koth_l"] += ph3_koth["losses"]

            print(
                f"    [{name:18s}] H={len(ag.habits)} | Ph2_false={ph2_f} | Ph3_detR1={int(ph3_r1)} | "
                f"Ph4_recH0={int(ph4_r1)} (f={ph4_f}) | Ph2_Std={st2['score_pct']:5.1f}% | "
                f"Ph3_KOTH={ph3_koth['score']*100:5.1f}% | Ph4_StdRet={st4['score_pct']:5.1f}%",
                flush=True,
            )
            seed_arms[name] = {
                "ph2_false": ph2_f, "ph3_det_r1": ph3_r1, "ph3_det_ever": ph3_ev,
                "ph4_rec_r1": ph4_r1, "ph4_false": ph4_f, "final_h": len(ag.habits),
                "ph2_std": {**ph2_ev, **st2}, "ph3_koth": ph3_koth, "ph4_std": {**ph4_ev, **st4},
                "trace": ag.trace,
            }

        per_seed[str(seed)] = {"separation": rec, "arms": seed_arms}
        print(f"  Seed {seed} finished in {time.perf_counter() - ts:.1f}s", flush=True)

    print("\n" + "=" * 92, flush=True)
    print("H40b AGGREGATE 5-SEED SUMMARY (1,000 paired Standard games & 100 KOTH games per arm)", flush=True)
    print("=" * 92, flush=True)
    sep_sum = {}
    for key in ("S_mix", "S_t", "S_G"):
        for suf in ("koth", "spike2", "spike3", "flip12"):
            sep_sum[f"mean_d{key}_{suf}"] = round(float(np.mean([r[f"d{key}_{suf}"] for r in sep_records])), 4)
        for suf in ("spike2", "spike3", "flip12"):
            sep_sum[f"mean_SNR_{key}_vs_{suf}"] = round(float(np.mean([r[f"SNR_{key}_vs_{suf}"] for r in sep_records])), 2)

    print(
        f"  THRESHOLD-FREE SEPARATION (KOTH / Fluke SNR):\n"
        f"    vs 2% Extreme Spike: OutlierMix = {sep_sum['mean_SNR_S_mix_vs_spike2']:.2f}x | "
        f"Student-t = {sep_sum['mean_SNR_S_t_vs_spike2']:.2f}x | Gaussian = {sep_sum['mean_SNR_S_G_vs_spike2']:.2f}x\n"
        f"    vs 3% Extreme Spike: OutlierMix = {sep_sum['mean_SNR_S_mix_vs_spike3']:.2f}x | "
        f"Student-t = {sep_sum['mean_SNR_S_t_vs_spike3']:.2f}x | Gaussian = {sep_sum['mean_SNR_S_G_vs_spike3']:.2f}x\n"
        f"    vs 12% Outcome Flip: OutlierMix = {sep_sum['mean_SNR_S_mix_vs_flip12']:.2f}x | "
        f"Student-t = {sep_sum['mean_SNR_S_t_vs_flip12']:.2f}x | Gaussian = {sep_sum['mean_SNR_S_G_vs_flip12']:.2f}x",
        flush=True,
    )
    print("-" * 92, flush=True)

    arm_sum = {}
    for name, _, _ in arm_specs:
        am = agg[name]
        st2 = pentanomial_stats(am["ph2_std_ptnml"])
        st4 = pentanomial_stats(am["ph4_std_ptnml"])
        kg = am["koth_w"] + am["koth_d"] + am["koth_l"]
        ksc = (am["koth_w"] + 0.5 * am["koth_d"]) / max(1, kg) * 100.0
        arm_sum[name] = {
            "ph2_false_total": am["ph2_false"],
            "ph3_det_r1_of_5": am["ph3_det_r1"],
            "ph3_det_ever_of_5": am["ph3_det_ever"],
            "ph4_rec_h0_r1_of_5": am["ph4_rec_r1"],
            "ph4_false_total": am["ph4_false"],
            "mean_final_habits": round(float(np.mean(am["final_h"])), 2),
            "ph2_std_1000g": st2,
            "ph3_koth_100g": {"wins": am["koth_w"], "draws": am["koth_d"], "losses": am["koth_l"], "score_pct": round(ksc, 2)},
            "ph4_std_retention_1000g": st4,
        }
        print(
            f"  {name:18s} | H={arm_sum[name]['mean_final_habits']:.1f} | "
            f"FalseSw(Ph2/Ph4)={am['ph2_false']:2d}/{am['ph4_false']:2d} | "
            f"DetR1={am['ph3_det_r1']}/5 | RecR1={am['ph4_rec_r1']}/5 | "
            f"Ph2_Std={st2['score_pct']:5.2f}% ({st2['elo_diff']:+5.1f}±{st2['elo_err95']:4.1f}) | "
            f"Ph3_KOTH={ksc:5.1f}% | "
            f"Ph4_StdRet={st4['score_pct']:5.2f}% ({st4['elo_diff']:+5.1f}±{st4['elo_err95']:4.1f})",
            flush=True,
        )

    out = {
        "experiment": "H40b_exact_outlier_mixture_switching_equation",
        "equation": "s_mix(z^2) = -log((1-eps)*exp(-0.5*z^2) + eps_floor) + 0.5*log(v); omega = P(inlier | z^2)",
        "config": {
            "seeds": SEEDS, "eps": EPS, "eps_floor": EPS_FLOOR, "nu": NU,
            "switch_margin_nats": 0.085, "total_wall_s": round(time.perf_counter() - t0, 1),
        },
        "separation_summary": sep_sum,
        "arm_summary": arm_sum,
        "per_seed": per_seed,
    }
    out_p = REPO_ROOT / "results" / "exp_h40b_outlier_mixture_switch.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H40b results -> {out_p} (total time {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

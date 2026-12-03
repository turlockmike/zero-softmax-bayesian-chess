"""
H45a: End-to-End Multi-Generation Race From Exact Zero Weights (0 -> 6.0 min, V13 HalfKP-256)
=============================================================================================
Tests whether our two H44 champions maintain (and compound!) their +120 to +141 Elo advantage
over B0_Std_MSE across MULTIPLE SELF-PLAY GENERATIONS from exact zero weights, using 100%
dimensionless, scale-invariant formulations (zero scale drift across generations!):

  1. B0_Std_MSE        : Standard TD-Leaf(0.80) + unweighted MSE + unweighted constant-prior Cholesky
  2. FC_Joint_ScaleInv : Single Unified Scale-Invariant Fisher-Contrast Equation:
       L_FC = (1/N) sum_i I(v_i) * [ (f(s_i^+) - y_i)^2
                                     + alpha * 1_ref * [(f(s_i^ref) - f(s_i^+)) - (u_i^ref - v_i)]_+^2 ]
              + 0.5 * w^T Lambda_0 w
       where I(v_i) = 1 / (1 + (v_i / sigma_v)^2)^2,  sigma_v = RMS(v_pv),  alpha = 0.75
       applied uniformly to Linear Cholesky, HalfKP SGD, and Final 1,070x1,070 Cholesky!
  3. RatFC_ScaleInv    : Single Zero-Softmax Scale-Invariant Rational-Contrast Equation:
       psi(u) = u / (1 + |u| / sigma_v)
       L_RatFC = (1/N) sum_i [ (psi(f(s_i^+)) - psi(y_i))^2
                               + alpha * 1_ref * [(psi(f(s_i^ref)) - psi(f(s_i^+)))
                                                  - (psi(u_i^ref) - psi(v_i))]_+^2 ]
       + unweighted exact 1,070x1,070 Cholesky!

Schedule (STRICTLY EQUAL wall-clock & self-play structure, 100% fresh data per generation!):
  - Stage 0 (0 -> 25s):   Linear bootstrap from exact zero weights (w=0)
  - Gen 1   (-> ~95s):    3,840 fresh d=5+q5 (28k nds) games -> train HalfKP-256 -> Checkpoint T1 (~1.6m)
  - Gen 2   (-> ~210s):   4,480 fresh d=5+q5 (32k nds) games -> train on Gen1+Gen2 -> Checkpoint T2 (~3.5m)
  - Gen 3   (-> ~360s):   4,800 fresh d=6+q5 (42k nds) games -> train on Gen2+Gen3 -> Checkpoint T3 (~6.0m)

Saves checkpoints for fastchess 1T vs 1T Stockfish 19 2400 verification and measures:
  - Same-time H2H (200g) at T1, T2, T3
  - Cross-time speedup H2H (200g): Winner(T1) vs B0(T2), Winner(T2) vs B0(T3)!
"""

import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent
sys.path.insert(0, str(EXP_DIR))

from chess_v11_nnue import DEVICE, F_DIM, HKP_IN, HalfKPResidualNNUE, extract_v11_lin_and_hkp
from exp_h38_uncertainty_allocation import build_100_opening_fens
from exp_h41_equation_ablation import (
    FP,
    I16P,
    U8P,
    U16P,
    U64P,
    RichReplayBuffer,
    h2h_v13,
    load_cpp_v13_lab,
    solve_cholesky_1070,
    sync_v13,
)
from exp_h42_fast_equation_lab import solve_cholesky_weighted_1070
from exp_h43_fisher_equation_sweep import solve_cholesky_weighted_1070_linonly


def scale_inv_fisher_weights(vpv: np.ndarray, k_tilde: float = 1.0) -> tuple[np.ndarray, float]:
    sig_v = max(0.08, float(np.sqrt(np.mean(vpv.astype(np.float64) ** 2))))
    w = (1.0 / ((1.0 + k_tilde * ((vpv / sig_v) ** 2)) ** 2)).astype(np.float32)
    return w / float(w.mean()), sig_v


def scale_inv_psi(u: torch.Tensor, sig_v: float, c_tilde: float = 1.0) -> torch.Tensor:
    inv_s = c_tilde / max(0.08, sig_v)
    return u / (1.0 + inv_s * torch.abs(u))


def gen_fresh_gen(lib, net, has_hkp, w, sig, n_batches: int, ng: int, depth: int, nlim: int, seed_base: int):
    t0 = time.perf_counter()
    sync_v13(lib, net, has_hkp, w, sig)
    cap = n_batches * ng * 145
    buf = RichReplayBuffer(cap=cap)
    max_p = ng * 150
    bb = np.zeros((max_p, 12), dtype=np.uint64); mt = np.zeros(max_p, dtype=np.uint16)
    ytd = np.zeros(max_p, dtype=np.float32); vpv = np.zeros(max_p, dtype=np.float32)
    vst = np.zeros(max_p, dtype=np.float32); zm = np.zeros(max_p, dtype=np.float32)
    rp = np.zeros(max_p, dtype=np.int16); dec = np.zeros(max_p, dtype=np.uint8)
    rbb = np.zeros((max_p, 12), dtype=np.uint64); rmt = np.zeros(max_p, dtype=np.uint16)
    rbnd = np.zeros(max_p, dtype=np.float32); rst = np.zeros(max_p, dtype=np.float32); href = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    tot_g = tot_m = tot_nds = 0
    for bi in range(n_batches):
        nw = lib.run_selfplay_batch_rich(
            ng, depth, 5, ctypes.c_uint64(nlim), 135, ctypes.c_float(0.08), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.08), ctypes.c_float(0.985), ctypes.c_float(0.80), seed_base + bi * 997, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_g += ng; tot_m += cm.value; tot_nds += int(lib.get_sp_nodes())
        buf.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])
    return buf, {"games": tot_g, "mates": tot_m, "pos": buf.n, "nodes": tot_nds, "gen_s": time.perf_counter() - t0}


def concat_buffers(bufs: list[RichReplayBuffer]) -> dict:
    def cat(attr):
        return np.concatenate([getattr(b, attr)[:b.n] for b in bufs], axis=0)
    return {
        "bb": cat("bb"), "mt": cat("mt"), "y_td": cat("y_td"), "v_pv": cat("v_pv"),
        "ref_bb": cat("ref_bb"), "ref_mt": cat("ref_mt"), "ref_bnd": cat("ref_bnd"), "has_ref": cat("has_ref"),
    }


def fit_gen_equation(lib, mode: str, pool: dict, init_net: HalfKPResidualNNUE | None, seed: int, alpha: float = 0.75):
    t0 = time.perf_counter()
    n_all = len(pool["y_td"])
    n_va = max(20_000, min(60_000, n_all // 10))
    n_tr = n_all - n_va

    bb_tr, mt_tr, y_tr, vpv_tr = pool["bb"][:n_tr], pool["mt"][:n_tr], pool["y_td"][:n_tr], pool["v_pv"][:n_tr]
    bb_va, mt_va, y_va, vpv_va = pool["bb"][n_tr:], pool["mt"][n_tr:], pool["y_td"][n_tr:], pool["v_pv"][n_tr:]

    w_fish_np, sig_v = scale_inv_fisher_weights(vpv_tr, k_tilde=1.0)
    w_chol_np = w_fish_np if mode == "fc_joint" else None

    if w_chol_np is not None:
        w_lin, _ = solve_cholesky_weighted_1070_linonly(lib, bb_tr, mt_tr, y_tr, sample_w=w_chol_np)
    else:
        w_lin, _ = solve_cholesky_1070(lib, None, False, bb_tr, mt_tr, y_tr)

    def extract_hkp_and_mu(bb_a, mt_a):
        n = len(mt_a)
        my_all = np.zeros((n, 32), dtype=np.int32)
        op_all = np.zeros((n, 32), dtype=np.int32)
        mu_all = np.zeros(n, dtype=np.float32)
        w807 = w_lin[:807]
        with torch.no_grad():
            for j in range(0, n, 16384):
                lin, _, im, io = extract_v11_lin_and_hkp(lib, bb_a[j:j + 16384], mt_a[j:j + 16384])
                mu_all[j:j + 16384] = (lin @ w807).cpu().numpy()
                my_all[j:j + 16384] = im.cpu().numpy()
                op_all[j:j + 16384] = io.cpu().numpy()
        return torch.from_numpy(my_all), torch.from_numpy(op_all), torch.from_numpy(mu_all)

    tr_my, tr_op, tr_mu = extract_hkp_and_mu(bb_tr, mt_tr)
    va_my, va_op, va_mu = extract_hkp_and_mu(bb_va, mt_va)
    if mode in ("fc_joint", "rat_fc"):
        r_my, r_op, r_mu = extract_hkp_and_mu(pool["ref_bb"][:n_tr], pool["ref_mt"][:n_tr])
        href_t = torch.from_numpy(pool["has_ref"][:n_tr].astype(np.float32))
        rbnd_t = torch.from_numpy(pool["ref_bnd"][:n_tr])
        vpv_t = torch.from_numpy(vpv_tr)
    else:
        r_my = r_op = r_mu = href_t = rbnd_t = vpv_t = None

    torch.manual_seed(seed)
    net = HalfKPResidualNNUE().to(DEVICE)
    if init_net is not None:
        net.load_state_dict(init_net.state_dict())
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 1.4e-3, "weight_decay": 4e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 1.4e-3, "weight_decay": 2e-3},
    ])
    epochs = 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    tr_y_t = torch.from_numpy(y_tr)
    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    va_mu_t = va_mu.to(DEVICE)
    w_sgd_t = torch.from_numpy(w_fish_np) if mode == "fc_joint" else None
    va_w_t = torch.from_numpy(scale_inv_fisher_weights(vpv_va, k_tilde=1.0)[0]).to(DEVICE)

    best_val = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr)
        for j in range(0, n_tr, 4096):
            idx = perm[j:j + 4096]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            yb = tr_y_t[idx].to(device=DEVICE)
            pr, _ = net(im, io)
            pred = tr_mu[idx].to(device=DEVICE) + pr

            if mode == "std":
                loss = ((pred - yb) ** 2).mean()
            elif mode == "fc_joint":
                wb = w_sgd_t[idx].to(device=DEVICE)
                loss_pv = (wb * (pred - yb) ** 2).mean()
                hm = href_t[idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = r_my[idx].to(device=DEVICE, dtype=torch.long)
                    rio = r_op[idx].to(device=DEVICE, dtype=torch.long)
                    rpr, _ = net(rim, rio)
                    pred_ref = r_mu[idx].to(device=DEVICE) + rpr
                    gap_viol = torch.relu((pred_ref - pred) - (rbnd_t[idx].to(device=DEVICE) - vpv_t[idx].to(device=DEVICE)))
                    loss_pair = (wb * hm * (gap_viol ** 2)).sum() / (wb * hm).sum().clamp(min=1.0)
                    loss = loss_pv + alpha * loss_pair
                else:
                    loss = loss_pv
            elif mode == "rat_fc":
                pf = scale_inv_psi(pred, sig_v, c_tilde=1.2)
                py = scale_inv_psi(yb, sig_v, c_tilde=1.2)
                loss_pv = ((pf - py) ** 2).mean()
                hm = href_t[idx].to(device=DEVICE)
                if hm.sum() > 0:
                    rim = r_my[idx].to(device=DEVICE, dtype=torch.long)
                    rio = r_op[idx].to(device=DEVICE, dtype=torch.long)
                    rpr, _ = net(rim, rio)
                    pred_ref = r_mu[idx].to(device=DEVICE) + rpr
                    gap_viol = torch.relu(
                        (scale_inv_psi(pred_ref, sig_v, 1.2) - pf)
                        - (scale_inv_psi(rbnd_t[idx].to(device=DEVICE), sig_v, 1.2) - scale_inv_psi(vpv_t[idx].to(device=DEVICE), sig_v, 1.2))
                    )
                    loss_pair = (hm * (gap_viol ** 2)).sum() / hm.sum().clamp(min=1.0)
                    loss = loss_pv + alpha * loss_pair
                else:
                    loss = loss_pv
            else:
                raise ValueError(mode)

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
                pv = va_mu_t[j:j + 16384] + pr
                if mode == "rat_fc":
                    se += float(((scale_inv_psi(pv, sig_v, 1.2) - scale_inv_psi(va_y_t[j:j + 16384], sig_v, 1.2)) ** 2).sum().item())
                elif mode == "fc_joint":
                    se += float((va_w_t[j:j + 16384] * ((pv - va_y_t[j:j + 16384]) ** 2)).sum().item())
                else:
                    se += float(((pv - va_y_t[j:j + 16384]) ** 2).sum().item())
        vm = se / max(1, n_va)
        if vm < best_val:
            best_val = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()
    w_fin, sig_fin = solve_cholesky_weighted_1070(lib, net, bb_tr, mt_tr, y_tr, sample_w=w_chol_np, hkp_prior=500.0)
    return net, w_fin, sig_fin, {"train_s": time.perf_counter() - t0, "sig_v": round(sig_v, 4), "val": round(best_val, 6)}


def run_multigen_arm(lib, name: str, mode: str, seed: int = 4501):
    t_start = time.perf_counter()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    lib.set_v13_flags(0, 0, 1, 0, 0)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1.0))
    lib.set_sp_config(3, 0, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    # Stage 0 (~22s): Clean linear bootstrap from EXACT zero weights!
    buf_boot = RichReplayBuffer(cap=500_000)
    w = torch.zeros(F_DIM, device=DEVICE, dtype=torch.float32)
    sig = torch.eye(F_DIM, device=DEVICE, dtype=torch.float32) * 0.01
    max_p = 256 * 150
    bb = np.zeros((max_p, 12), dtype=np.uint64); mt = np.zeros(max_p, dtype=np.uint16)
    ytd = np.zeros(max_p, dtype=np.float32); vpv = np.zeros(max_p, dtype=np.float32)
    vst = np.zeros(max_p, dtype=np.float32); zm = np.zeros(max_p, dtype=np.float32)
    rp = np.zeros(max_p, dtype=np.int16); dec = np.zeros(max_p, dtype=np.uint8)
    rbb = np.zeros((max_p, 12), dtype=np.uint64); rmt = np.zeros(max_p, dtype=np.uint16)
    rbnd = np.zeros(max_p, dtype=np.float32); rst = np.zeros(max_p, dtype=np.float32); href = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()
    tot_games = tot_nodes = 0

    for rd, (ng, sd, qd, nlim, eg, mp, tdl, esc) in enumerate([
        (256, 2, 3, 2500, 0.45, 95, 0.98, 0.25),
        (256, 2, 3, 2500, 0.40, 100, 0.95, 0.22),
        (224, 3, 4, 8000, 0.22, 115, 0.85, 0.16),
        (224, 3, 4, 8000, 0.18, 120, 0.85, 0.14),
        (192, 4, 5, 16000, 0.12, 125, 0.80, 0.12),
        (192, 4, 5, 16000, 0.10, 130, 0.80, 0.10),
        (192, 4, 5, 16000, 0.10, 130, 0.80, 0.10),
        (192, 4, 5, 16000, 0.10, 130, 0.80, 0.10),
    ], 1):
        sync_v13(lib, None, False, w, sig)
        nw = lib.run_selfplay_batch_rich(
            ng, sd, qd, ctypes.c_uint64(nlim), mp, ctypes.c_float(eg), ctypes.c_float(0.16), 5,
            ctypes.c_float(esc), ctypes.c_float(0.985), ctypes.c_float(tdl), seed * 1000 + rd * 97, max_p,
            bb.ctypes.data_as(U64P), mt.ctypes.data_as(U16P), ytd.ctypes.data_as(FP),
            vpv.ctypes.data_as(FP), vst.ctypes.data_as(FP), zm.ctypes.data_as(FP), rp.ctypes.data_as(I16P), dec.ctypes.data_as(U8P),
            rbb.ctypes.data_as(U64P), rmt.ctypes.data_as(U16P), rbnd.ctypes.data_as(FP), rst.ctypes.data_as(FP), href.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_games += ng; tot_nodes += int(lib.get_sp_nodes())
        buf_boot.add(bb[:nw], mt[:nw], ytd[:nw], vpv[:nw], vst[:nw], zm[:nw], rp[:nw], dec[:nw],
                     rbb[:nw], rmt[:nw], rbnd[:nw], rst[:nw], href[:nw])
        idx = buf_boot.sample_indices(min(180_000, buf_boot.n), dec_frac=0.72, rng=rng)
        if mode == "fc_joint" and rd >= 5:
            wf, _ = scale_inv_fisher_weights(buf_boot.v_pv[idx], k_tilde=1.0)
            w, sig = solve_cholesky_weighted_1070_linonly(lib, buf_boot.bb[idx], buf_boot.mt[idx], buf_boot.y_td[idx], sample_w=wf)
        else:
            w, sig = solve_cholesky_1070(lib, None, False, buf_boot.bb[idx], buf_boot.mt[idx], buf_boot.y_td[idx])

    # Multi-generation HalfKP-256 self-play (100% FRESH data per generation!)
    gen_specs = [
        (1, 24, 160, 5, 28000),  # ~3,840g -> T1 (~1.6 min)
        (2, 28, 160, 5, 32000),  # ~4,480g -> T2 (~3.5 min)
        (3, 30, 160, 6, 42000),  # ~4,800g -> T3 (~6.0 min)
    ]
    net = None
    has_hkp = False
    gen_bufs = []
    ckpts = {}

    for g_id, n_b, ng, dp, nlim in gen_specs:
        gb, gmeta = gen_fresh_gen(lib, net, has_hkp, w, sig, n_b, ng, dp, nlim, seed * 10000 + g_id * 1000)
        tot_games += gmeta["games"]; tot_nodes += gmeta["nodes"]
        gen_bufs.append(gb)
        # Keep strictly the 2 freshest generations (zero stale Stage-0 data!)
        pool = concat_buffers(gen_bufs[-2:])
        net, w, sig, fmeta = fit_gen_equation(lib, mode, pool, init_net=net, seed=seed + g_id * 13)
        has_hkp = True
        el = time.perf_counter() - t_start
        mg_w = [round(float((w[768 + i] - 0.5 * w[774 + i]).item()), 4) for i in range(5)]

        # Deep-copy weights & net state at this checkpoint!
        net_copy = HalfKPResidualNNUE().to(DEVICE)
        net_copy.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()})
        ck = {
            "name": f"{name}_G{g_id}",
            "net": net_copy, "w": w.detach().clone(), "sig": sig.detach().clone(),
            "meta": {
                "gen": g_id, "cum_wall_s": round(el, 1), "cum_games": tot_games,
                "cum_nodes_B": round(tot_nodes / 1e9, 3),
                "gen_pos": gmeta["pos"], "pool_pos": len(pool["y_td"]),
                "sig_v": fmeta["sig_v"], "train_s": round(fmeta["train_s"], 1),
                "hkp_norm": round(float(w[807:1063].norm().item()), 3),
                "mg_diffs": mg_w,
            },
        }
        ckpts[f"G{g_id}"] = ck
        print(
            f"  [{name:18s} G{g_id}] t={el:5.1f}s | games={tot_games:5d} | nodes={tot_nodes/1e9:5.2f}B | "
            f"sig_v={fmeta['sig_v']:.3f} | train={fmeta['train_s']:4.1f}s | ||hkp||={ck['meta']['hkp_norm']:.2f} | MG={mg_w}",
            flush=True,
        )

    return ckpts


def main():
    t_all = time.perf_counter()
    lib = load_cpp_v13_lab(EXP_DIR)
    fens = build_100_opening_fens()
    fens_bytes = ("\n".join(fens)).encode("utf-8")

    print("=" * 96, flush=True)
    print("H45a: End-to-End Multi-Generation Race From Exact Zero Weights (G1 ~1.6m -> G2 ~3.5m -> G3 ~6.0m)", flush=True)
    print("=" * 96, flush=True)

    arms = [
        ("B0_Std_MSE",        "std"),
        ("FC_Joint_ScaleInv", "fc_joint"),
        ("RatFC_ScaleInv",    "rat_fc"),
    ]
    all_ckpts = {}
    for name, mode in arms:
        print(f"\n>>> Running {name} from exact zero weights <<<", flush=True)
        all_ckpts[name] = run_multigen_arm(lib, name, mode, seed=4501)

    print("\n--- H45a Same-Generation 200-Game Paired H2H vs B0_Std_MSE (d=7+q5, 50k nodes) ---", flush=True)
    same_gen_h2h = {}
    for g in ("G1", "G2", "G3"):
        for name in ("FC_Joint_ScaleInv", "RatFC_ScaleInv"):
            r = h2h_v13(lib, all_ckpts[name][g], all_ckpts["B0_Std_MSE"][g], fens_bytes, len(fens))
            same_gen_h2h[f"{name}_{g}_vs_B0_{g}"] = r
            print(
                f"  {name:18s} {g} vs B0 {g} (200g): {r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L "
                f"| {r['score_pct']:5.2f}% | {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo "
                f"| z={r['z_score']:+5.2f} | p={r['p_value_two_sided']:.5f}",
                flush=True,
            )

    print("\n--- H45a Direct Champion Check (FC_Joint vs RatFC at G3) & Cross-Time Speedup H2H (200g) ---", flush=True)
    cross_h2h = {}
    pairs = [
        ("FC_Joint_ScaleInv", "G3", "RatFC_ScaleInv", "G3"),
        ("FC_Joint_ScaleInv", "G1", "B0_Std_MSE", "G2"),
        ("FC_Joint_ScaleInv", "G2", "B0_Std_MSE", "G3"),
        ("RatFC_ScaleInv",    "G1", "B0_Std_MSE", "G2"),
        ("RatFC_ScaleInv",    "G2", "B0_Std_MSE", "G3"),
    ]
    for a, ga, b, gb in pairs:
        r = h2h_v13(lib, all_ckpts[a][ga], all_ckpts[b][gb], fens_bytes, len(fens))
        key = f"{a}_{ga}_vs_{b}_{gb}"
        cross_h2h[key] = r
        ta = all_ckpts[a][ga]["meta"]["cum_wall_s"]
        tb = all_ckpts[b][gb]["meta"]["cum_wall_s"]
        print(
            f"  {a:18s} {ga} ({ta:5.1f}s) vs {b:14s} {gb} ({tb:5.1f}s): "
            f"{r['wins']:3d}W-{r['draws']:3d}D-{r['losses']:3d}L | {r['score_pct']:5.2f}% "
            f"| {r['elo_diff']:+6.1f} +/- {r['elo_err95']:4.1f} Elo | p={r['p_value_two_sided']:.5f}",
            flush=True,
        )

    # Save G2 and G3 checkpoints to disk for immediate UCI fastchess 1T vs 1T SF19 audit!
    ckpt_dir = EXP_DIR / "h45a_ckpts"
    ckpt_dir.mkdir(exist_ok=True)
    for name in ("B0_Std_MSE", "FC_Joint_ScaleInv", "RatFC_ScaleInv"):
        for g in ("G1", "G2", "G3"):
            ck = all_ckpts[name][g]
            torch.save({
                "nnue": ck["net"].state_dict(),
                "w": ck["w"].cpu(), "Sigma": ck["sig"].cpu(),
                "meta": ck["meta"],
            }, ckpt_dir / f"{name}_{g}.pt")

    out = {
        "experiment": "H45a_multigen_scale_inv_race",
        "arms": {nm: {g: ck["meta"] for g, ck in d.items()} for nm, d in all_ckpts.items()},
        "same_gen_h2h": same_gen_h2h,
        "cross_time_h2h": cross_h2h,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    out_p = REPO_ROOT / "results" / "exp_h45a_multigen_race.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H45a results -> {out_p} (total time {time.perf_counter() - t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

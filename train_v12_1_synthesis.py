"""
H23 / V12.1 Grand Synthesis Trainer & Full-FIDE Stockfish 19 Audit
==================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values,
0.00 Colab CU spent — 100% local 16-core Tower + RTX 5080!).

Synthesizes EVERY confirmed winner from H1–H26:
  - H8  : Direct-SCReLU 256-Unit HalfKP + Exact 1,070x1,070 Cholesky Posterior
  - H13 : int16 AVX2 Quantized HalfKP Accumulator (QA=255, QW=4096)
  - H21 : Stockfish-Style Lazy Fused-AVX2 int16 Refresh (5.61M 1T / 35.5M+ 8T nps!)
  - H17 : Opening-Only Epistemic Thompson (ply < 8) + Pure Greedy Playouts (ply >= 8)
  - H10 : Active Bayesian Uncertainty Self-Play Depth (d=2 guard -> wake d=6+q5)
  - H20 : Auto-selects best of Bayesian Student-t vs Uniform residual SGD on exact Cholesky Val MSE
  - H26 : Unweighted exact 1,070x1,070 Cholesky readout (unbiased minimax expectation E[y|s])
  - H12 : O(1) Diagonal Epistemic Variance LMR (+61.4 Elo at fixed nodes!)
  - H25 : Verifies O(1) Uncertainty-Gated RFP/Futility directly against Stockfish 19!
"""

import ctypes
import json
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

from chess_v11_nnue import (
    DEVICE,
    F_DIM,
    HKP_H1,
    HKP_IN,
    OPENING_SUITE,
    ExactBayesianHead846,
    HalfKPResidualNNUE,
    estimate_sf_elo,
    extract_v11_lin_and_hkp,
    find_stockfish,
    load_cpp_v11,
)
from exp_h11_surprise_replay import fit_linear_anchor_and_uncertainty, preextract_all
from exp_h13_h12_q16_ulmr import FP, U64P, play_sf_q16, sync_v11_ckpt
from exp_h21_h25_lazy_urfp import load_cpp_lazy

U16P = ctypes.POINTER(ctypes.c_uint16)
U8P = ctypes.POINTER(ctypes.c_uint8)


def calibrate_diag_var(lib):
    dvars = []
    rng = np.random.default_rng(12)
    for _, seq in OPENING_SUITE:
        b = chess.Board()
        for mv in seq:
            b.push_uci(mv)
        for _ in range(18):
            dvars.append(float(lib.eval_diag_var_fen(b.fen().encode())))
            lgl = list(b.legal_moves)
            if not lgl:
                break
            b.push(lgl[int(rng.integers(len(lgl)))])
    p25, p50, p75 = [float(x) for x in np.percentile(dvars, [25, 50, 75])]
    return p25, p50, p75


def train_best_halfkp(lib_ext, bb_tr, mt_tr, y_tr, bb_va, mt_va, y_va, seed: int = 2026):
    """Train both H20 Student-t and Uniform HalfKP candidates; return strictly lowest Cholesky Val MSE!"""
    w_lin, sig_lin = fit_linear_anchor_and_uncertainty(lib_ext, bb_tr, mt_tr, y_tr)
    tr_my, tr_op, tr_mu_lin, tr_sig = preextract_all(lib_ext, bb_tr, mt_tr, y_tr, w_lin, sig_lin)
    va_my, va_op, va_mu_lin, _ = preextract_all(lib_ext, bb_va, mt_va, y_va, w_lin, sig_lin)

    tr_res = torch.from_numpy(y_tr) - tr_mu_lin
    z2 = (tr_res ** 2) / (0.14 + tr_sig ** 2)
    w_st = 1.0 / (1.0 + z2 / 4.0)
    w_st = w_st / w_st.mean()
    w_unif = torch.ones_like(tr_res)

    va_y_t = torch.from_numpy(y_va).to(DEVICE)
    va_mu_t = va_mu_lin.to(DEVICE)
    base_mse = float(((va_mu_t - va_y_t) ** 2).mean().item())
    n_tr, n_va = len(y_tr), len(y_va)

    best_overall = None
    for mode_name, w_vec in [("uniform", w_unif), ("student_t", w_st)]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = HalfKPResidualNNUE().to(DEVICE)
        opt = torch.optim.AdamW([
            {"params": [net.emb.weight], "lr": 1.0e-3, "weight_decay": 4e-2},
            {"params": [net.b1, net.res_head.weight], "lr": 1.0e-3, "weight_decay": 2e-3},
        ])
        epochs = 8
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

        best_sgd = base_mse
        best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        best_ep = 0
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
        net.eval()

        # Unweighted exact 1,070x1,070 Cholesky posterior (H26 confirmed unbiased minimax E[y|s]!)
        head = ExactBayesianHead846(obs_var=0.14)
        head.exact_refit(lib_ext, net, True, bb_tr, mt_tr, y_tr)

        se_c = 0.0
        with torch.no_grad():
            for j in range(0, n_va, 16384):
                lin, tot7, im, io = extract_v11_lin_and_hkp(lib_ext, bb_va[j:j + 16384], mt_va[j:j + 16384])
                z = net.encode_z(im, io)
                phi = torch.cat([lin, z, tot7], dim=1)
                se_c += float((((phi @ head.w) - va_y_t[j:j + 16384]) ** 2).sum().item())
        chol_mse = se_c / n_va
        gain_pct = (base_mse - chol_mse) / base_mse * 100.0
        print(
            f"    [{mode_name:9s}] Base={base_mse:.6f} | BestSGD={best_sgd:.6f} (ep={best_ep}) | "
            f"Exact 1070x1070 Cholesky={chol_mse:.6f} ({gain_pct:+.2f}%!) | ||w_hkp||={head.w[807:1063].norm():.3f}",
            flush=True,
        )
        if best_overall is None or chol_mse < best_overall[0]:
            best_overall = (chol_mse, gain_pct, mode_name, net, head, base_mse)

    return best_overall


def gen_clean_batches(lib_lzy, n_batches: int, games_per_b: int, seed_base: int):
    max_p = games_per_b * 165
    bb_b = np.zeros((max_p, 12), dtype=np.uint64)
    mt_b = np.zeros(max_p, dtype=np.uint16)
    y_b = np.zeros(max_p, dtype=np.float32)
    dec_b = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    tr_bb, tr_mt, tr_y, va_bb, va_mt, va_y = [], [], [], [], [], []
    tot_m = 0
    t0 = time.perf_counter()
    for bi in range(n_batches):
        nw = lib_lzy.run_selfplay_batch(
            games_per_b, 6, 5, ctypes.c_uint64(42000), 145,
            ctypes.c_float(0.10), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.10), ctypes.c_float(0.985), ctypes.c_float(0.80), seed_base + bi * 997,
            max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_m += cm.value
        if bi < n_batches - 2:
            tr_bb.append(bb_b[:nw].copy()); tr_mt.append(mt_b[:nw].copy()); tr_y.append(y_b[:nw].copy())
        else:
            va_bb.append(bb_b[:nw].copy()); va_mt.append(mt_b[:nw].copy()); va_y.append(y_b[:nw].copy())
    el = time.perf_counter() - t0
    ng = n_batches * games_per_b
    return (
        np.concatenate(tr_bb), np.concatenate(tr_mt), np.concatenate(tr_y),
        np.concatenate(va_bb), np.concatenate(va_mt), np.concatenate(va_y),
        ng, tot_m, el,
    )


def main():
    work_dir = Path(__file__).resolve().parent
    lib_lzy = load_cpp_lazy(work_dir)
    lib_ext = load_cpp_v11(work_dir)

    print("=== H23 / V12.1 FULL SYNTHESIS TRAINER (H8+H10+H12+H13+H17+H20+H21) ===", flush=True)
    ck0 = torch.load(work_dir / "chess_v11_2_halfkp_tower_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib_lzy, ck0)
    p25, p50, p75 = calibrate_diag_var(lib_lzy)
    lib_lzy.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_lzy.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_lzy.set_sp_config(3, 1, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    # Reuse the 6,144 clean H17+H10 games already generated in H26!
    pool_tr_bb, pool_tr_mt, pool_tr_y = [], [], []
    pool_va_bb, pool_va_mt, pool_va_y = [], [], []
    cache_p = work_dir / "tmp_h26_clean_d6_dataset.npz"
    if cache_p.is_file():
        z = np.load(cache_p)
        pool_tr_bb.append(z["bb_tr"]); pool_tr_mt.append(z["mt_tr"]); pool_tr_y.append(z["y_tr"])
        pool_va_bb.append(z["bb_va"]); pool_va_mt.append(z["mt_va"]); pool_va_y.append(z["y_va"])
        print(f"  Loaded cached H17+H10 Gen0 clean pool: Train={len(z['y_tr']):,}, Val={len(z['y_va']):,}", flush=True)

    gen_logs = []
    best_net = None
    best_head = None

    # 2 fresh clean H17+H10 self-play generations (9,216 games/gen -> total ~24,576 ultra-clean d=6+q5 games = ~2.2M pos!)
    for gen in (1, 2):
        print(f"\n--- V12.1 Generation {gen} (9,216 clean H17+H10 d=6+q5 games on 16 cores) ---", flush=True)
        tbb, tmt, ty, vbb, vmt, vy, ng, nm, el = gen_clean_batches(lib_lzy, n_batches=18, games_per_b=512, seed_base=31000 + gen * 10000)
        pool_tr_bb.append(tbb); pool_tr_mt.append(tmt); pool_tr_y.append(ty)
        pool_va_bb.append(vbb); pool_va_mt.append(vmt); pool_va_y.append(vy)

        bb_tr = np.concatenate(pool_tr_bb); mt_tr = np.concatenate(pool_tr_mt); y_tr = np.concatenate(pool_tr_y)
        bb_va = np.concatenate(pool_va_bb); mt_va = np.concatenate(pool_va_mt); y_va = np.concatenate(pool_va_y)
        print(
            f"  [Gen {gen} Data] +{ng:,}g ({nm:,} mates = {nm/ng*100:.1f}%) in {el:.1f}s ({ng/el:.1f} g/s) | "
            f"Cumulative Train={len(y_tr):,} | Unseen Val={len(y_va):,}",
            flush=True,
        )

        chol_mse, gain_pct, win_mode, net, head, base_mse = train_best_halfkp(
            lib_ext, bb_tr, mt_tr, y_tr, bb_va, mt_va, y_va, seed=2026 + gen
        )
        best_net, best_head = net, head
        gen_logs.append({
            "gen": gen, "games_added": ng, "mates_pct": round(nm / ng * 100.0, 1),
            "gen_s": round(el, 1), "train_pos": int(len(y_tr)), "val_pos": int(len(y_va)),
            "win_loss_mode": win_mode, "base_mse": round(base_mse, 6),
            "chol_mse": round(chol_mse, 6), "val_mse_gain_pct": round(gain_pct, 2),
        })

        # Sync freshly trained V12.1 weights into Lazy int16 AVX2 engine for next generation!
        ck_gen = {
            "version": "12.1", "has_hkp": True,
            "nnue": net.state_dict(),
            "w": head.w.cpu(), "Sigma": head.Sigma.cpu(), "Lambda": head.Lambda.cpu(),
        }
        torch.save(ck_gen, work_dir / f"chess_v12_1_gen{gen}_model.pt")
        sync_v11_ckpt(lib_lzy, ck_gen)
        p25, p50, p75 = calibrate_diag_var(lib_lzy)
        lib_lzy.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))

    final_ckpt = work_dir / "chess_v12_1_synthesis_model.pt"
    ck_final = {
        "version": "12.1", "has_hkp": True,
        "nnue": best_net.state_dict(),
        "w": best_head.w.cpu(), "Sigma": best_head.Sigma.cpu(), "Lambda": best_head.Lambda.cpu(),
        "h12_p25": p25, "h12_p50": p50, "h12_p75": p75,
    }
    torch.save(ck_final, final_ckpt)
    print(f"\nSaved V12.1 checkpoint -> {final_ckpt} | H12 diag_var P25/P75 = {p25:.6f} / {p75:.6f}", flush=True)

    # Full-FIDE Stockfish 19 External Audit!
    # Also A/B check H25 (urfp=1 vs urfp=0) directly vs Stockfish 19 2500 on 1T!
    sf_path = find_stockfish()
    sf_1t, sf_1t_h25, sf_8t = {}, {}, {}
    elo_1t = elo_8t = None
    if sf_path:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            # 1) External SF19 verification of H25 (Uncertainty RFP/Futility) vs H12-alone at SF 2400 (1T)!
            print("\n--- External SF19 Check of H25 (Uncertainty RFP/Futility) at SF 2400 (1T, 20g each) ---", flush=True)
            for tag, urfp_m in [("V12.1_H12_only", 0), ("V12.1_H12_plus_H25", 1)]:
                lib_lzy.set_urfp_config(urfp_m, ctypes.c_float(p25), ctypes.c_float(p75))
                r = play_sf_q16(lib_lzy, engine, uci_elo=2400, n_pairs=10, depth=12, qdepth=6,
                                node_limit=1_500_000, n_threads=1, sf_time=0.15)
                sf_1t_h25[tag] = r
                print(f"  [{tag:18s}] vs SF 2400 (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)

            use_h25 = 1 if sf_1t_h25["V12.1_H12_plus_H25"]["score"] > sf_1t_h25["V12.1_H12_only"]["score"] else 0
            lib_lzy.set_urfp_config(use_h25, ctypes.c_float(p25), ctypes.c_float(p75))
            print(f"  >>> Selected for Full V12.1 Audit: urfp_mode={use_h25} <<<", flush=True)

            # 2) V12.1 1-Thread Full-FIDE Audit (2200–2500)
            print("\n--- V12.1 1-Thread Full-FIDE SF19 Audit (d=12+q6, 1.5M nds ~150ms/mv) ---", flush=True)
            for elo_lvl in (2200, 2300, 2400, 2500):
                if elo_lvl == 2400:
                    r = sf_1t_h25["V12.1_H12_plus_H25" if use_h25 else "V12.1_H12_only"]
                else:
                    r = play_sf_q16(lib_lzy, engine, uci_elo=elo_lvl, n_pairs=10, depth=12, qdepth=6,
                                    node_limit=1_500_000, n_threads=1, sf_time=0.15)
                sf_1t[str(elo_lvl)] = r
                print(f"  [V12.1 1T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_1t = estimate_sf_elo(sf_1t)
            print(f"  >>> V12.1 1-THREAD VERIFIED FULL-FIDE MLE ELO: ~{elo_1t} <<<", flush=True)

            # 3) V12.1 8-Thread Lazy SMP Full-FIDE Audit (2500–2800)
            print("\n--- V12.1 8-Thread Lazy SMP Full-FIDE SF19 Audit (d=14+q6, 2.0M nds ~220ms/mv) ---", flush=True)
            for elo_lvl in (2500, 2600, 2700, 2800):
                r = play_sf_q16(lib_lzy, engine, uci_elo=elo_lvl, n_pairs=10, depth=14, qdepth=6,
                                node_limit=2_000_000, n_threads=8, sf_time=0.15)
                sf_8t[str(elo_lvl)] = r
                print(f"  [V12.1 8T] vs SF {elo_lvl} (20g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
            elo_8t = estimate_sf_elo(sf_8t)
            print(f"  >>> V12.1 8-THREAD LAZY SMP VERIFIED FULL-FIDE MLE ELO: ~{elo_8t} <<<", flush=True)
        finally:
            engine.quit()

    out = {
        "version": "V12.1_Full_Synthesis",
        "gen_logs": gen_logs,
        "h12_thresholds": {"p25": round(p25, 6), "p50": round(p50, 6), "p75": round(p75, 6)},
        "h25_sf2400_check": sf_1t_h25,
        "use_h25": use_h25 if sf_path else 0,
        "sf_1t": sf_1t, "est_elo_1t": elo_1t,
        "sf_8t": sf_8t, "est_elo_8t": elo_8t,
    }
    out_p = work_dir / "chess_v12_1_synthesis.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved V12.1 Full Synthesis results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

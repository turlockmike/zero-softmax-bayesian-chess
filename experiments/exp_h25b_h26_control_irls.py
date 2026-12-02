"""
Experiments H25b (Rigor Control) & H26 (Bayesian Student-t Exact Cholesky IRLS)
===============================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

H25b (Honest Scientific Control for H25's +107.5 Elo!):
  Using bayes_chess_v12_lazy.dll (zero recompile needed — URFP_MODE=3 with lo=1e9 applies
  constant 0.80x RFP/Futility everywhere!):
    - const_080x       vs base_100x (40g H2H): how much is globally tighter margin?
    - urfp_bayes_both  vs const_080x (40g H2H): how much is TRUE Bayesian epistemic gating?
    - urfp_bayes_tight vs const_080x (40g H2H): selective P25 tightening vs blanket tightening!

H26 (Bayesian Student-t Iteratively Reweighted Exact Cholesky — IRLS-Bayes!):
  H20 proved Student-t precision weighting w_i = 1 / (1 + z_i^2 / nu) gave 34x better unseen
  Val MSE drop for HalfKP SGD. Does applying exact 1-step & 2-step Student-t IRLS directly to
  the closed-form Cholesky linear/last-layer solve improve unseen generalization & Elo?
    - Evaluated on a fresh, clean H17+H10 game-split dataset (10% unseen games + 40g paired H2H!).
"""

import ctypes
import json
import math
import time
from pathlib import Path

import chess
import numpy as np
import torch

from chess_v10_train import DEVICE, F_DIM as F_DIM_V10, OPENING_SUITE, states12_to_v10_phi
from chess_v11_nnue import HalfKPResidualNNUE, HKP_IN
from exp_h13_h12_q16_ulmr import FP, U64P, sync_v11_ckpt
from exp_h21_h25_lazy_urfp import load_cpp_lazy

U16P = ctypes.POINTER(ctypes.c_uint16)
U8P = ctypes.POINTER(ctypes.c_uint8)


def play_urfp_ab(lib, cfg_a, cfg_b, lo_lmr: float, hi_lmr: float,
                 n_pairs: int = 20, depth: int = 8, node_limit: int = 200000):
    """40-game paired H2H comparing two (urfp_mode, urfp_lo, urfp_hi) configs on top of H12."""
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    lib.set_ulmr_config(1, ctypes.c_float(lo_lmr), ctypes.c_float(hi_lmr))

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for a_white in (True, False):
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 300:
                is_a = (b.turn == chess.WHITE) == a_white
                m, l, h = cfg_a if is_a else cfg_b
                lib.set_urfp_config(m, ctypes.c_float(l), ctypes.c_float(h))
                lib.clear_eval_tt()
                h_arr = np.asarray(hashes, dtype=np.uint64)
                lib.search_best_move_smp(
                    b.fen().encode(), depth, 6, ctypes.c_uint64(node_limit), 1,
                    ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
                    h_arr.ctypes.data_as(U64P), len(h_arr),
                    uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
                )
                uci = uci_buf.value.decode()
                mv = chess.Move.from_uci(uci) if uci else next(iter(b.legal_moves))
                if mv not in b.legal_moves:
                    mv = next(iter(b.legal_moves))
                b.push(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))

            res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and a_white) or (res == "0-1" and not a_white):
                wins_a += 1
            else:
                losses_a += 1

    lib.set_urfp_config(0, ctypes.c_float(lo_lmr), ctypes.c_float(hi_lmr))
    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


@torch.no_grad()
def solve_weighted_cholesky_1070(lib, nnue, bb, mt, y, weights=None, obs_var: float = 0.14):
    """Exact 1,070x1,070 Cholesky solve with optional Bayesian Student-t precision weights w_i."""
    from chess_v11_nnue import F_DIM, extract_v11_lin_and_hkp
    nnue.eval()
    n = len(y)
    inv_v = 1.0 / obs_var
    gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
    rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
    w_sum = 0.0
    for j in range(0, n, 16384):
        lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
        z = nnue.encode_z(im, io)
        phi = torch.cat([lin, z, tot7], dim=1).to(torch.float64)
        yb = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
        if weights is not None:
            wb = weights[j:j + 16384].to(device=DEVICE, dtype=torch.float64)
            gram += (phi * wb.unsqueeze(1)).T @ phi
            rhs += phi.T @ (yb * wb)
            w_sum += float(wb.sum().item())
        else:
            gram += phi.T @ phi
            rhs += phi.T @ yb
            w_sum += len(yb)

    scale = max(1.0, float(w_sum) * inv_v)
    prior64 = torch.full((F_DIM,), 0.035 * scale, device=DEVICE, dtype=torch.float64)
    prior64[384:768] = 0.050 * scale
    prior64[768:774] = 1.0
    prior64[774:780] = 0.030 * scale
    prior64[780:807] = 0.002 * scale
    prior64[799:803] = 0.010 * scale
    prior64[807:1063] = 0.015 * scale
    prior64[1063:1070] = 0.5

    lam64 = torch.diag(prior64) + inv_v * gram
    L = torch.linalg.cholesky(lam64 + 1e-6 * torch.eye(F_DIM, device=DEVICE, dtype=torch.float64))
    sig64 = torch.cholesky_inverse(L)
    w64 = torch.cholesky_solve((inv_v * rhs).unsqueeze(-1), L).squeeze(-1)
    w64[1063:1070] = 0.0
    return w64.to(torch.float32), sig64.to(torch.float32)


@torch.no_grad()
def eval_1070_metrics(lib, nnue, w, sig, bb, mt, y, obs_var: float = 0.14):
    from chess_v11_nnue import extract_v11_lin_and_hkp
    nnue.eval()
    n = len(y)
    se = ae = 0.0
    w_t = torch.empty(n, dtype=torch.float32)
    for j in range(0, n, 16384):
        lin, tot7, im, io = extract_v11_lin_and_hkp(lib, bb[j:j + 16384], mt[j:j + 16384])
        z = nnue.encode_z(im, io)
        phi = torch.cat([lin, z, tot7], dim=1)
        yb = torch.from_numpy(y[j:j + 16384]).to(device=DEVICE)
        mu = phi @ w
        epv = ((phi @ sig) * phi).sum(dim=1).clamp(min=1e-6)
        err = yb - mu
        se += float((err ** 2).sum().item())
        ae += float(err.abs().sum().item())
        z2 = (err ** 2) / (obs_var + epv)
        w_t[j:j + 16384] = (1.0 / (1.0 + z2 / 4.0)).cpu()
    return se / n, ae / n, w_t


def play_weights_h2h(lib, ck_net, w_a, sig_a, w_b, sig_b, n_pairs: int = 20, depth: int = 8, node_limit: int = 180000):
    wins_a = draws = losses_a = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    w1 = np.ascontiguousarray(ck_net.emb.weight[:HKP_IN].detach().cpu().numpy(), dtype=np.float32)
    b1 = np.ascontiguousarray(ck_net.b1.detach().cpu().numpy(), dtype=np.float32)
    wa_np = np.ascontiguousarray(w_a.detach().cpu().numpy(), dtype=np.float32)
    sa_np = np.ascontiguousarray(sig_a.detach().cpu().numpy(), dtype=np.float32)
    wb_np = np.ascontiguousarray(w_b.detach().cpu().numpy(), dtype=np.float32)
    sb_np = np.ascontiguousarray(sig_b.detach().cpu().numpy(), dtype=np.float32)
    lib.set_ulmr_config(0, ctypes.c_float(0.0), ctypes.c_float(1e9))
    lib.set_urfp_config(0, ctypes.c_float(0.0), ctypes.c_float(1e9))

    for pi in range(n_pairs):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for a_white in (True, False):
            b = chess.Board()
            hashes = [lib.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 300:
                is_a = (b.turn == chess.WHITE) == a_white
                if is_a:
                    lib.set_weights_v11(w1.ctypes.data_as(FP), b1.ctypes.data_as(FP), 1, wa_np.ctypes.data_as(FP), sa_np.ctypes.data_as(FP))
                else:
                    lib.set_weights_v11(w1.ctypes.data_as(FP), b1.ctypes.data_as(FP), 1, wb_np.ctypes.data_as(FP), sb_np.ctypes.data_as(FP))
                h_arr = np.asarray(hashes, dtype=np.uint64)
                lib.search_best_move_smp(
                    b.fen().encode(), depth, 6, ctypes.c_uint64(node_limit), 1,
                    ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
                    h_arr.ctypes.data_as(U64P), len(h_arr),
                    uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
                )
                uci = uci_buf.value.decode()
                mv = chess.Move.from_uci(uci) if uci else next(iter(b.legal_moves))
                if mv not in b.legal_moves:
                    mv = next(iter(b.legal_moves))
                b.push(mv)
                hashes.append(lib.fen_hash(b.fen().encode()))

            res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and a_white) or (res == "0-1" and not a_white):
                wins_a += 1
            else:
                losses_a += 1
    g = wins_a + draws + losses_a
    sc = (wins_a + 0.5 * draws) / max(g, 1)
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    return {"wins": wins_a, "draws": draws, "losses": losses_a, "games": g, "score": round(sc, 4), "elo_diff": elo}


def main():
    work_dir = Path(__file__).resolve().parent
    lib = load_cpp_lazy(work_dir)
    ck = torch.load(work_dir / "chess_v11_2_halfkp_tower_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib, ck)

    # =========================================================================
    # EXPERIMENT H25b: Honest Control — Blanket 0.80x Margin vs Bayesian Gating
    # =========================================================================
    print("=== EXPERIMENT H25b: CONTROL — BLANKET 0.80x MARGIN VS BAYESIAN EPISTEMIC GATING ===", flush=True)
    lo, hi = 0.000052, 0.000058
    cfg_base = (0, lo, hi)
    cfg_const080 = (3, 1e9, 1e9)      # ALWAYS tightens 0.80x regardless of uncertainty!
    cfg_bayes_both = (1, lo, hi)      # 0.80x when dvar < P25, 1.25x when dvar > P75
    cfg_bayes_tight = (3, lo, hi)     # 0.80x ONLY when dvar < P25

    h25b = {}
    for label, ca, cb in [
        ("const_080x_vs_base_100x", cfg_const080, cfg_base),
        ("bayes_both_vs_const_080x", cfg_bayes_both, cfg_const080),
        ("bayes_tight_vs_const_080x", cfg_bayes_tight, cfg_const080),
    ]:
        r = play_urfp_ab(lib, ca, cb, lo, hi, n_pairs=20, depth=8, node_limit=200000)
        h25b[label] = r
        print(f"  [H25b {label:26s}] (40g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%, {r['elo_diff']:+5.1f} Elo)", flush=True)

    # =========================================================================
    # EXPERIMENT H26: Bayesian Student-t IRLS Exact 1,070x1,070 Cholesky!
    # =========================================================================
    print("\n=== EXPERIMENT H26: BAYESIAN STUDENT-t EXACT CHOLESKY (IRLS-BAYES) ===", flush=True)
    # Generate fresh clean H17 + H10 self-play games (~6,144 games = ~600k pos, 90/10 game split!)
    sync_v11_ckpt(lib, ck)
    lib.set_ulmr_config(1, ctypes.c_float(lo), ctypes.c_float(hi))
    lib.set_urfp_config(0, ctypes.c_float(lo), ctypes.c_float(hi))
    lib.set_sp_config(3, 1, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    n_batches = 12
    games_per_b = 512  # 6,144 deep clean H17+H10 games
    max_p = games_per_b * 165
    bb_b = np.zeros((max_p, 12), dtype=np.uint64)
    mt_b = np.zeros(max_p, dtype=np.uint16)
    y_b = np.zeros(max_p, dtype=np.float32)
    dec_b = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    tr_bb, tr_mt, tr_y, va_bb, va_mt, va_y = [], [], [], [], [], []
    tg0 = time.perf_counter()
    tot_m = 0
    for bi in range(n_batches):
        nw = lib.run_selfplay_batch(
            games_per_b, 6, 5, ctypes.c_uint64(42000), 145,
            ctypes.c_float(0.10), ctypes.c_float(0.12), 5,
            ctypes.c_float(0.10), ctypes.c_float(0.985), ctypes.c_float(0.80), 26000 + bi * 997,
            max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_m += cm.value
        if bi < n_batches - 2:
            tr_bb.append(bb_b[:nw].copy()); tr_mt.append(mt_b[:nw].copy()); tr_y.append(y_b[:nw].copy())
        else:
            va_bb.append(bb_b[:nw].copy()); va_mt.append(mt_b[:nw].copy()); va_y.append(y_b[:nw].copy())

    bb_tr, mt_tr, y_tr = np.concatenate(tr_bb), np.concatenate(tr_mt), np.concatenate(tr_y)
    bb_va, mt_va, y_va = np.concatenate(va_bb), np.concatenate(va_mt), np.concatenate(va_y)
    print(f"  [Clean H17+H10 Dataset] {n_batches*games_per_b:,}g ({tot_m:,} mates = {tot_m/(n_batches*games_per_b)*100:.1f}%) in {time.perf_counter()-tg0:.1f}s | Train={len(y_tr):,}, Val={len(y_va):,}", flush=True)

    # Save clean H17+H10 dataset so H24 (256 vs 512 HalfKP) reuses it immediately!
    np.savez(work_dir / "tmp_h26_clean_d6_dataset.npz",
             bb_tr=bb_tr, mt_tr=mt_tr, y_tr=y_tr, bb_va=bb_va, mt_va=mt_va, y_va=y_va)

    from chess_v11_nnue import load_cpp_v11
    lib_v11_ext = load_cpp_v11(work_dir)
    nnue = HalfKPResidualNNUE().to(DEVICE)
    nnue.load_state_dict(ck["nnue"])
    nnue.eval()

    w_std, sig_std = solve_weighted_cholesky_1070(lib_v11_ext, nnue, bb_tr, mt_tr, y_tr, weights=None)
    mse_std, mae_std, _ = eval_1070_metrics(lib_v11_ext, nnue, w_std, sig_std, bb_va, mt_va, y_va)
    _, _, w_irls1 = eval_1070_metrics(lib_v11_ext, nnue, w_std, sig_std, bb_tr, mt_tr, y_tr)
    w_irls1 = w_irls1 / w_irls1.mean()

    w_st1, sig_st1 = solve_weighted_cholesky_1070(lib_v11_ext, nnue, bb_tr, mt_tr, y_tr, weights=w_irls1)
    mse_st1, mae_st1, _ = eval_1070_metrics(lib_v11_ext, nnue, w_st1, sig_st1, bb_va, mt_va, y_va)

    _, _, w_irls2 = eval_1070_metrics(lib_v11_ext, nnue, w_st1, sig_st1, bb_tr, mt_tr, y_tr)
    w_irls2 = w_irls2 / w_irls2.mean()
    w_st2, sig_st2 = solve_weighted_cholesky_1070(lib_v11_ext, nnue, bb_tr, mt_tr, y_tr, weights=w_irls2)
    mse_st2, mae_st2, _ = eval_1070_metrics(lib_v11_ext, nnue, w_st2, sig_st2, bb_va, mt_va, y_va)

    print(f"  Standard Cholesky : Val MSE={mse_std:.6f} | Val MAE={mae_std:.5f}", flush=True)
    print(f"  Student-t IRLS-1  : Val MSE={mse_st1:.6f} ({(mse_std-mse_st1)/mse_std*100:+.2f}%) | Val MAE={mae_st1:.5f} ({(mae_std-mae_st1)/mae_std*100:+.2f}%)", flush=True)
    print(f"  Student-t IRLS-2  : Val MSE={mse_st2:.6f} ({(mse_std-mse_st2)/mse_std*100:+.2f}%) | Val MAE={mae_st2:.5f} ({(mae_std-mae_st2)/mae_std*100:+.2f}%)", flush=True)

    r_h2h = play_weights_h2h(lib, nnue, w_st1, sig_st1, w_std, sig_std, n_pairs=20, depth=8, node_limit=180000)
    print(f"  [H26 Student-t IRLS-1 vs Standard Cholesky (40g H2H)]: {r_h2h['wins']:2d}W-{r_h2h['draws']:2d}D-{r_h2h['losses']:2d}L ({r_h2h['score']*100:5.1f}%, {r_h2h['elo_diff']:+5.1f} Elo)", flush=True)

    out = {
        "h25b": h25b,
        "h26": {
            "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
            "std_mse": round(mse_std, 6), "std_mae": round(mae_std, 5),
            "irls1_mse": round(mse_st1, 6), "irls1_mae": round(mae_st1, 5),
            "irls2_mse": round(mse_st2, 6), "irls2_mae": round(mae_st2, 5),
            "h2h_irls1_vs_std": r_h2h,
        },
    }
    out_p = work_dir / "exp_h25b_h26_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H25b & H26 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

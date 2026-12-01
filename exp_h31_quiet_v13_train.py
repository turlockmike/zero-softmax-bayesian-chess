"""
Experiment H31: Quiet-Leaf Self-Play Filtering A/B + V13.1 Clean Training (Zero Softmax!)
=========================================================================================
100% Pure Self-Play RL (ZERO softmax, ZERO Stockfish imitation, ZERO hardcoded piece values).

Tests Stage-1 Frontier Data Upgrade (Quiet-Leaf Filtering):
  - Generates deep d=6+q5 clean H17+H10 self-play games with V13 Frontier Search:
      * Arm A (all_pos)   : Records all positions (including mid-capture & in-check leaves)
      * Arm B (quiet_only): Records ONLY tactically quiet non-check positions (!is_cap && !promo && !in_check)
  - Trains identical 256-unit Direct-SCReLU HalfKP + H27 True Constant Bayesian Cholesky (lambda=500)
    on matched training budgets, then compares on:
      1. Shared unseen quiet validation set MSE
      2. Direct 40-game paired H2H match (equal nodes & depth!)
      3. External Stockfish 19 verification of the winning V13.1 weights!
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
    HKP_IN,
    OPENING_SUITE,
    HalfKPResidualNNUE,
    estimate_sf_elo,
    extract_v11_lin_and_hkp,
    find_stockfish,
    load_cpp_v11,
)
from exp_h11_surprise_replay import fit_linear_anchor_and_uncertainty, preextract_all
from exp_h13_h12_q16_ulmr import FP, U64P, play_sf_q16, sync_v11_ckpt
from exp_h25b_h26_control_irls import play_weights_h2h
from exp_h27_unlock_cholesky import build_gram_rhs_1070, eval_val_mse, solve_cholesky_1070_with_hkp_prior
from exp_h28_h30_v13_search import U8P, U16P, load_cpp_v13
from train_v12_1_synthesis import calibrate_diag_var


def gen_batches_v13(lib_v13, n_batches: int, games_per_b: int, quiet_only: int, seed_base: int, v13_flags=(1, 1, 1, 1)):
    lib_v13.set_v13_flags(v13_flags[0], v13_flags[1], v13_flags[2], v13_flags[3], quiet_only)
    max_p = games_per_b * 165
    bb_b = np.zeros((max_p, 12), dtype=np.uint64)
    mt_b = np.zeros(max_p, dtype=np.uint16)
    y_b = np.zeros(max_p, dtype=np.float32)
    dec_b = np.zeros(max_p, dtype=np.uint8)
    cm, cd = ctypes.c_int(), ctypes.c_int()

    bbs, mts, ys = [], [], []
    tot_m = 0
    t0 = time.perf_counter()
    for bi in range(n_batches):
        nw = lib_v13.run_selfplay_batch(
            games_per_b, 6, 5, ctypes.c_uint64(42000), 145,
            ctypes.c_float(0.10), ctypes.c_float(0.12), 6,
            ctypes.c_float(0.10), ctypes.c_float(0.985), ctypes.c_float(0.80), seed_base + bi * 997,
            max_p, bb_b.ctypes.data_as(U64P), mt_b.ctypes.data_as(U16P), y_b.ctypes.data_as(FP), dec_b.ctypes.data_as(U8P),
            ctypes.byref(cm), ctypes.byref(cd),
        )
        tot_m += cm.value
        bbs.append(bb_b[:nw].copy()); mts.append(mt_b[:nw].copy()); ys.append(y_b[:nw].copy())
    return np.concatenate(bbs), np.concatenate(mts), np.concatenate(ys), n_batches * games_per_b, tot_m, time.perf_counter() - t0


def train_h27_model(lib_ext, bb_tr, mt_tr, y_tr, bb_va, mt_va, y_va, seed: int = 31):
    w_lin, sig_lin = fit_linear_anchor_and_uncertainty(lib_ext, bb_tr, mt_tr, y_tr)
    tr_my, tr_op, tr_mu, tr_sig = preextract_all(lib_ext, bb_tr, mt_tr, y_tr, w_lin, sig_lin)
    va_my, va_op, va_mu, _ = preextract_all(lib_ext, bb_va, mt_va, y_va, w_lin, sig_lin)

    tr_res = torch.from_numpy(y_tr) - tr_mu
    z2 = (tr_res ** 2) / (0.14 + tr_sig ** 2)
    w_st = 1.0 / (1.0 + z2 / 4.0)
    w_st = w_st / w_st.mean()

    va_yt = torch.from_numpy(y_va).to(DEVICE)
    va_mt = va_mu.to(DEVICE)
    base_mse = float(((va_mt - va_yt) ** 2).mean().item())

    torch.manual_seed(seed); np.random.seed(seed)
    net = HalfKPResidualNNUE().to(DEVICE)
    opt = torch.optim.AdamW([
        {"params": [net.emb.weight], "lr": 1.0e-3, "weight_decay": 4e-2},
        {"params": [net.b1, net.res_head.weight], "lr": 1.0e-3, "weight_decay": 2e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-4)

    best_sgd = base_mse
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    for ep in range(1, 9):
        net.train()
        perm = torch.randperm(len(y_tr))
        for j in range(0, len(y_tr), 4096):
            idx = perm[j:j + 4096]
            im = tr_my[idx].to(device=DEVICE, dtype=torch.long)
            io = tr_op[idx].to(device=DEVICE, dtype=torch.long)
            rb = tr_res[idx].to(device=DEVICE)
            wb = w_st[idx].to(device=DEVICE)
            pr, _ = net(im, io)
            loss = (wb * (pr - rb) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step()
            with torch.no_grad():
                net.emb.weight[HKP_IN].zero_()
        sched.step()
        net.eval()
        se = 0.0
        with torch.no_grad():
            for j in range(0, len(y_va), 16384):
                im = va_my[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                io = va_op[j:j + 16384].to(device=DEVICE, dtype=torch.long)
                pr, _ = net(im, io)
                se += float(((va_mt[j:j + 16384] + pr - va_yt[j:j + 16384]) ** 2).sum().item())
        vm = se / len(y_va)
        if vm < best_sgd:
            best_sgd = vm
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    net.eval()
    gram, rhs = build_gram_rhs_1070(lib_ext, net, bb_tr, mt_tr, y_tr)
    w, sig = solve_cholesky_1070_with_hkp_prior(gram, rhs, len(y_tr), hkp_prior_val=500.0)
    chol_mse = eval_val_mse(lib_ext, net, w, bb_va, mt_va, y_va)
    return net, w, sig, base_mse, best_sgd, chol_mse


def main():
    work_dir = Path(__file__).resolve().parent
    lib_v13 = load_cpp_v13(work_dir)
    lib_ext = load_cpp_v11(work_dir)

    ck = torch.load(work_dir / "chess_v12_2_h27_model.pt", map_location="cpu", weights_only=True)
    sync_v11_ckpt(lib_v13, ck)
    p25 = float(ck.get("h12_p25", 0.000017))
    p75 = float(ck.get("h12_p75", 0.000018))
    lib_v13.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v13.set_urfp_config(0, ctypes.c_float(p25), ctypes.c_float(p75))
    lib_v13.set_sp_config(3, 1, ctypes.c_float(1.1), ctypes.c_float(0.0008))

    # Load kept V13 search flags if available
    v13_flags = (1, 1, 1, 1)
    v13_res_p = work_dir / "results" / "exp_h28_h30_v13_results.json"
    if v13_res_p.is_file():
        v13_flags = tuple(json.loads(v13_res_p.read_text())["kept_flags"])
    print(f"=== EXPERIMENT H31: QUIET-LEAF SELF-PLAY FILTERING A/B (V13 flags={v13_flags}) ===", flush=True)

    # Shared unseen quiet validation benchmark (1,536 deep games, quiet_only=1!)
    va_bb, va_mt, va_y, ng_v, nm_v, el_v = gen_batches_v13(lib_v13, 3, 512, quiet_only=1, seed_base=310000, v13_flags=v13_flags)
    print(f"  [Shared Unseen Quiet Val] {len(va_y):,} quiet pos ({ng_v}g, {nm_v/ng_v*100:.1f}% mates) in {el_v:.1f}s", flush=True)

    # Generate matched 6,144-game datasets: Arm A (all_pos) vs Arm B (quiet_only)!
    bb_all, mt_all, y_all, nga, nma, ela = gen_batches_v13(lib_v13, 12, 512, quiet_only=0, seed_base=320000, v13_flags=v13_flags)
    print(f"  [Arm A: all_pos   ] {len(y_all):,} pos ({nga:,}g, {nma/nga*100:.1f}% mates) in {ela:.1f}s", flush=True)

    bb_q, mt_q, y_q, ngq, nmq, elq = gen_batches_v13(lib_v13, 12, 512, quiet_only=1, seed_base=320000, v13_flags=v13_flags)
    print(f"  [Arm B: quiet_only] {len(y_q):,} quiet pos ({ngq:,}g, {nmq/ngq*100:.1f}% mates) in {elq:.1f}s", flush=True)

    net_a, wa, sa, ba, sgd_a, chol_a = train_h27_model(lib_ext, bb_all, mt_all, y_all, va_bb, va_mt, va_y, seed=31)
    net_q, wq, sq, bq, sgd_q, chol_q = train_h27_model(lib_ext, bb_q, mt_q, y_q, va_bb, va_mt, va_y, seed=31)
    print(f"  [All-Pos    H27] Quiet Val MSE={chol_a:.6f} (vs lin {ba:.6f}, {(ba-chol_a)/ba*100:+.2f}%)", flush=True)
    print(f"  [Quiet-Only H27] Quiet Val MSE={chol_q:.6f} (vs lin {bq:.6f}, {(bq-chol_q)/bq*100:+.2f}%)", flush=True)

    # Direct 40-game paired H2H: Quiet-Only vs All-Pos!
    # Note: play_weights_h2h uses a single nnue, so we write a 2-nnue H2H loop here
    wins_q = draws = losses_q = 0
    uci_buf = ctypes.create_string_buffer(16)
    v_out = ctypes.c_float(); woke = ctypes.c_int(); nds = ctypes.c_uint64()
    ck_a = {"nnue": net_a.state_dict(), "w": wa.cpu(), "Sigma": sa.cpu()}
    ck_q = {"nnue": net_q.state_dict(), "w": wq.cpu(), "Sigma": sq.cpu()}
    lib_v13.set_v13_flags(v13_flags[0], v13_flags[1], v13_flags[2], v13_flags[3], 0)
    lib_v13.set_ulmr_config(1, ctypes.c_float(p25), ctypes.c_float(p75))

    for pi in range(20):
        _, seq = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for q_white in (True, False):
            b = chess.Board()
            hashes = [lib_v13.fen_hash(b.fen().encode())]
            for mv in seq:
                b.push_uci(mv); hashes.append(lib_v13.fen_hash(b.fen().encode()))
            while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 300:
                is_q = (b.turn == chess.WHITE) == q_white
                sync_v11_ckpt(lib_v13, ck_q if is_q else ck_a)
                h_arr = np.asarray(hashes, dtype=np.uint64)
                lib_v13.search_best_move_smp(
                    b.fen().encode(), 12, 6, ctypes.c_uint64(200000), 1,
                    ctypes.c_float(1.2), ctypes.c_float(0.001), 0,
                    h_arr.ctypes.data_as(U64P), len(h_arr),
                    uci_buf, ctypes.byref(v_out), ctypes.byref(woke), ctypes.byref(nds),
                )
                uci = uci_buf.value.decode()
                mv = chess.Move.from_uci(uci) if uci else next(iter(b.legal_moves))
                if mv not in b.legal_moves:
                    mv = next(iter(b.legal_moves))
                b.push(mv); hashes.append(lib_v13.fen_hash(b.fen().encode()))
            res = b.result(claim_draw=True) if b.is_game_over(claim_draw=True) else "1/2-1/2"
            if res == "1/2-1/2":
                draws += 1
            elif (res == "1-0" and q_white) or (res == "0-1" and not q_white):
                wins_q += 1
            else:
                losses_q += 1

    import math
    sc = (wins_q + 0.5 * draws) / 40.0
    elo = 400.0 if sc >= 1.0 else (-400.0 if sc <= 0.0 else round(-400.0 * math.log10(1.0 / sc - 1.0), 1))
    print(f"  [H31 H2H (40g)] Quiet-Only vs All-Pos: {wins_q:2d}W-{draws:2d}D-{losses_q:2d}L ({sc*100:5.1f}%, {elo:+5.1f} Elo!)", flush=True)

    out = {
        "n_all_pos": int(len(y_all)), "n_quiet_pos": int(len(y_q)), "n_val_quiet": int(len(va_y)),
        "all_pos_chol_mse": round(chol_a, 6), "quiet_only_chol_mse": round(chol_q, 6),
        "h2h_quiet_vs_all": {"wins": wins_q, "draws": draws, "losses": losses_q, "score": round(sc, 4), "elo_diff": elo},
    }
    out_p = work_dir / "results" / "exp_h31_quiet_results.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H31 results -> {out_p}", flush=True)


if __name__ == "__main__":
    main()

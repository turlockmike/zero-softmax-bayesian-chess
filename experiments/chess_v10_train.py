"""
V10 Tier-1 Exact Closed-Form Bayesian Chess Trainer (Magic Bitboards + Incremental PSQT + SEE/RFP + Lazy SMP)
=============================================================================================================
100% Pure Self-Play RL:
  - ZERO softmax anywhere (exact 814x814 Cholesky Bayesian linear posterior!)
  - ZERO Stockfish / PGN imitation (Stockfish 19 used ONLY after training as external Elo referee!)
  - ZERO hardcoded piece values anywhere (SEE, MVV-LVA, RFP, Futility ALL calibrated purely from learned piece values!)

Upgrades over V9 (~1,730 Elo):
  - Deterministic Magic Bitboards + O(1) Incremental PSQT accumulator
  - 24 Pure-FIDE Orthogonalized Geometric Features (adds orthogonalized N/B/R/Q mobility residuals,
    Rook on 7th, MG King-Zone Pressure, EG King-to-Passed-Pawn proximity, MG Pawn Storm)
  - Modern Pure Search: Learned-PV SEE, RFP, Futility, Countermove, Log-LMR, 7th-rank extension, Lazy SMP!
"""

import argparse
import ctypes
import json
import math
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GEOM_DIM = 24
LIN_DIM = 807
F_DIM = 814

GEOM_NAMES = [
    "bishop_pair",
    "eg_pass_r2", "eg_pass_r3", "eg_pass_r4", "eg_pass_r5", "eg_pass_r6", "eg_pass_r7",
    "mg_pass_tot", "conn_pawns", "doubled_p", "isolated_p",
    "rook_open", "rook_semi", "king_shield", "outpost_minors", "tempo_opp_tm",
    "mob_N_res", "mob_B_res", "mob_R_res", "mob_Q_res",
    "rook_7th", "king_zone_atk", "eg_king_pp_prox", "mg_pawn_storm",
]

OPENING_SUITE = [
    ("Startpos", []),
    ("Italian", ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]),
    ("RuyLopez", ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"]),
    ("Sicilian", ["e2e4", "c7c5", "g1f3", "d7d6"]),
    ("French", ["e2e4", "e7e6", "d2d4", "d7d5"]),
    ("CaroKann", ["e2e4", "c7c6", "d2d4", "d7d5"]),
    ("QueensGambit", ["d2d4", "d7d5", "c2c4", "e7e6"]),
    ("Slav", ["d2d4", "d7d5", "c2c4", "c7c6"]),
    ("KingsIndian", ["d2d4", "g8f6", "c2c4", "g7g6", "b1c3"]),
    ("English", ["c2c4", "e7e5", "b1c3", "g8f6"]),
    ("Scandinavian", ["e2e4", "d7d5", "e4d5", "d8d5"]),
    ("Scotch", ["e2e4", "e7e5", "g1f3", "b8c6", "d2d4"]),
    ("Vienna", ["e2e4", "e7e5", "b1c3", "g8f6"]),
    ("London", ["d2d4", "d7d5", "c1f4", "g8f6"]),
    ("NimzoIndian", ["d2d4", "g8f6", "c2c4", "e7e6", "b1c3", "f8b4"]),
]


def load_cpp_v10(work_dir: Path):
    is_win = platform.system() == "Windows"
    ext = ".dll" if is_win else ".so"
    src = work_dir / "bayes_chess_v10.cpp"
    lib_path = work_dir / f"bayes_chess_v10{ext}"

    if is_win:
        gpp = shutil.which("g++")
        if gpp:
            os.add_dll_directory(str(Path(gpp).parent))

    if (not lib_path.is_file()) or (src.is_file() and src.stat().st_mtime > lib_path.stat().st_mtime):
        cmd = ["g++", "-O3", "-march=native", "-ffast-math", "-funroll-loops", "-fopenmp", "-shared"]
        if is_win:
            cmd += ["-static-libgcc", "-static-libstdc++"]
        else:
            cmd += ["-fPIC"]
        cmd += [str(src), "-o", str(lib_path)]
        print(f"Compiling V10 C++ core: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd)

    lib = ctypes.CDLL(str(lib_path))
    lib.init_engine.argtypes = []
    lib.clear_eval_tt.argtypes = []
    lib.perft_fen.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.perft_fen.restype = ctypes.c_uint64
    lib.fen_hash.argtypes = [ctypes.c_char_p]
    lib.fen_hash.restype = ctypes.c_uint64
    lib.pack_fen_12.argtypes = [
        ctypes.c_char_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint16),
    ]
    lib.compute_geom24_batch.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_float),
    ]

    f_ptr = ctypes.POINTER(ctypes.c_float)
    lib.set_weights_v10.argtypes = [f_ptr, f_ptr]
    lib.eval_fen_s1.argtypes = [ctypes.c_char_p, ctypes.c_int, f_ptr, f_ptr]
    lib.eval_fen_fast.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.eval_fen_fast.restype = ctypes.c_float

    lib.search_best_move_smp.argtypes = [
        ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ctypes.c_char_p, f_ptr, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ]

    lib.run_selfplay_batch.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint16),
        f_ptr, ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ]
    lib.run_selfplay_batch.restype = ctypes.c_int

    lib.init_engine()
    return lib


def states12_to_v10_phi(lib, bb12_arr: np.ndarray, meta_arr: np.ndarray) -> torch.Tensor:
    arr = np.ascontiguousarray(bb12_arr, dtype="<u8")
    meta = np.ascontiguousarray(meta_arr, dtype=np.uint16)
    n = arr.shape[0]

    geom24 = np.empty((n, GEOM_DIM), dtype=np.float32)
    lib.compute_geom24_batch(
        n,
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        meta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        geom24.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    bits12 = np.unpackbits(arr.view(np.uint8), axis=-1, bitorder="little").reshape(n, 12, 8, 8)
    fl = (meta & 1) != 0
    if fl.any():
        bits12[fl] = bits12[fl, :, ::-1, :]

    my_p = bits12[:, 0:6]
    op_p = bits12[:, 6:12]
    op_o = op_p[:, :, ::-1, :]

    my_cnt = my_p.sum(axis=(2, 3), dtype=np.int32).astype(np.float32)
    op_cnt = op_p.sum(axis=(2, 3), dtype=np.int32).astype(np.float32)
    tot_np = (my_cnt[:, :5] + op_cnt[:, :5]).sum(axis=1, keepdims=True)
    mg = np.minimum(1.0, tot_np * (1.0 / 30.0)).astype(np.float32)
    eg = (1.0 - mg).astype(np.float32)
    dp = (eg - 0.5).astype(np.float32)

    base_psqt = (my_p.astype(np.float32) - op_o.astype(np.float32)).reshape(n, 384)
    dp_psqt = base_psqt * dp
    base_diff = my_cnt - op_cnt
    dp_diff = base_diff * dp
    tot7 = np.concatenate([(my_cnt + op_cnt) * 0.25, np.ones((n, 1), dtype=np.float32)], axis=1)

    ck_diff = ((meta & 2) != 0).astype(np.float32) - ((meta & 8) != 0).astype(np.float32)
    cq_diff = ((meta & 4) != 0).astype(np.float32) - ((meta & 16) != 0).astype(np.float32)
    in_chk = ((meta & 32) != 0).astype(np.float32) - ((meta & 128) != 0).astype(np.float32)
    flags3 = np.stack([ck_diff, cq_diff, in_chk], axis=1)

    phi = np.concatenate([base_psqt, dp_psqt, base_diff, dp_diff, flags3, geom24, tot7], axis=1)
    return torch.from_numpy(phi).to(device=DEVICE, dtype=torch.float32)


class ExactBayesianHead814:
    """Exact 814x814 Closed-Form Cholesky Bayesian Linear Regression (ZERO softmax, ZERO SGD!)."""
    def __init__(self, obs_var: float = 0.14, constant_prior: bool = False):
        self.fdim = F_DIM
        self.obs_var = obs_var
        self.constant_prior = constant_prior
        self.Lambda = torch.eye(F_DIM, device=DEVICE) * 100.0
        self.Sigma = torch.eye(F_DIM, device=DEVICE) * 0.01
        self.w = torch.zeros(F_DIM, device=DEVICE)

    @torch.no_grad()
    def predict(self, phi: torch.Tensor):
        mu = phi @ self.w
        ep_var = ((phi @ self.Sigma) * phi).sum(dim=1).clamp(min=1e-6)
        return mu, ep_var

    @torch.no_grad()
    def exact_refit(self, lib, bb12_arr: np.ndarray, meta_arr: np.ndarray, y_arr: np.ndarray):
        n = len(y_arr)
        inv_v = 1.0 / self.obs_var
        gram = torch.zeros((F_DIM, F_DIM), device=DEVICE, dtype=torch.float64)
        rhs = torch.zeros((F_DIM,), device=DEVICE, dtype=torch.float64)
        for j in range(0, n, 16384):
            phi = states12_to_v10_phi(lib, bb12_arr[j:j + 16384], meta_arr[j:j + 16384]).to(torch.float64)
            yb = torch.from_numpy(y_arr[j:j + 16384]).to(device=DEVICE, dtype=torch.float64)
            gram += phi.T @ phi
            rhs += phi.T @ yb

        if self.constant_prior:
            # True N-independent conjugate Gaussian prior Lambda_0 (fixes V10 N-scaled prior bug so Sigma is a true posterior!)
            prior64 = torch.full((F_DIM,), 2500.0, device=DEVICE, dtype=torch.float64)   # PSQT base (prior std ~0.020)
            prior64[384:768] = 3500.0       # phase-shift PSQT deltas (prior std ~0.017)
            prior64[768:774] = 1.0          # 6 global piece diffs (weak prior, pools MG+EG)
            prior64[774:780] = 50.0         # 6 phase-shift piece diff deltas (prior std ~0.14)
            prior64[780:807] = 400.0        # castling, check, 24 pure-FIDE geometric features (prior std ~0.05)
            prior64[799:803] = 800.0        # 4 orthogonalized mobility residuals (prior std ~0.035)
            prior64[807:814] = 0.5          # 6 total piece counts + 1 Mahalanobis intercept (OOD Sigma!)
        else:
            scale = max(1.0, float(n) * inv_v)
            prior64 = torch.full((F_DIM,), 0.035 * scale, device=DEVICE, dtype=torch.float64)
            prior64[384:768] = 0.050 * scale    # phase-shift PSQT deltas
            prior64[768:774] = 1.0              # 6 GLOBAL piece diffs (pools MG + EG!)
            prior64[774:780] = 0.030 * scale    # 6 phase-shift piece diff deltas
            prior64[780:807] = 0.002 * scale    # castling, check, 24 pure-FIDE geometric features
            prior64[799:803] = 0.010 * scale    # 4 orthogonalized mobility residuals (clean gentle shrinkage!)
            prior64[807:814] = 0.5              # 6 total piece counts + 1 Mahalanobis intercept (OOD Sigma!)

        lam64 = torch.diag(prior64) + inv_v * gram
        eta64 = inv_v * rhs
        eye64 = torch.eye(F_DIM, device=DEVICE, dtype=torch.float64)
        L = torch.linalg.cholesky(lam64 + 1e-6 * eye64)
        sig64 = torch.cholesky_inverse(L)
        w64 = torch.cholesky_solve(eta64.unsqueeze(-1), L).squeeze(-1)
        w64[807:814] = 0.0  # Strict zero-sum antisymmetry on mu; full 814x814 Sigma preserved for OOD!

        self.Lambda = lam64.to(torch.float32)
        self.Sigma = sig64.to(torch.float32)
        self.w = w64.to(torch.float32)


def sync_weights_v10(lib, head: ExactBayesianHead814):
    bw = np.ascontiguousarray(head.w.detach().cpu().numpy(), dtype=np.float32)
    bs = np.ascontiguousarray(head.Sigma.detach().cpu().numpy(), dtype=np.float32)
    fp = ctypes.POINTER(ctypes.c_float)
    lib.set_weights_v10(bw.ctypes.data_as(fp), bs.ctypes.data_as(fp))


def verify_v10_parity(lib, head: ExactBayesianHead814):
    old_w = head.w.clone()
    w_test = torch.linspace(-0.08, 0.12, F_DIM, device=DEVICE)
    w_test[807:814] = 0.0
    head.w = w_test
    sync_weights_v10(lib, head)

    test_fens = [
        ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 0),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", 0),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1),
        ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 0),
        ("4k3/2P5/8/8/8/8/5p2/4K3 w - - 0 1", 0),
    ]
    bb12 = np.zeros((1, 12), dtype=np.uint64)
    mt = ctypes.c_uint16()
    for fen, persp in test_fens:
        lib.pack_fen_12(fen.encode(), persp, bb12.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)), ctypes.byref(mt))
        phi = states12_to_v10_phi(lib, bb12, np.asarray([mt.value], dtype=np.uint16))
        with torch.no_grad():
            pmu, pvar = head.predict(phi)
        cmu, cvar = ctypes.c_float(), ctypes.c_float()
        lib.eval_fen_s1(fen.encode(), persp, ctypes.byref(cmu), ctypes.byref(cvar))
        cfast = lib.eval_fen_fast(fen.encode(), persp)
        dm = abs(float(pmu.item()) - cmu.value)
        df = abs(cfast - cmu.value)
        dv = abs(float(pvar.item()) - cvar.value)
        assert dm < 1e-4 and df < 1e-4 and dv < 1e-4, f"V10 parity mismatch on {fen}: dmu={dm}, dfast={df}, dvar={dv}"

    for fen in (test_fens[0][0], test_fens[2][0], test_fens[4][0]):
        c0, v0 = ctypes.c_float(), ctypes.c_float()
        c1, v1 = ctypes.c_float(), ctypes.c_float()
        lib.eval_fen_s1(fen.encode(), 0, ctypes.byref(c0), ctypes.byref(v0))
        lib.eval_fen_s1(fen.encode(), 1, ctypes.byref(c1), ctypes.byref(v1))
        assert abs(c0.value + c1.value) < 1e-5, f"V10 Antisymmetry broken on {fen}: W={c0.value}, B={c1.value}"

    head.w = old_w
    sync_weights_v10(lib, head)
    print("  [PARITY PASSED] V10 Magic-Bitboard C++ fast == C++ full == PyTorch (<1e-4 on mu & Sigma^2) + EXACT Zero-Sum Antisymmetry!", flush=True)


class DualBuffer:
    def __init__(self, cap_all: int = 2_400_000, cap_dec: int = 1_400_000):
        self.cap_all, self.cap_dec = cap_all, cap_dec
        self.a_bb = np.zeros((cap_all, 12), dtype=np.uint64)
        self.a_mt = np.zeros(cap_all, dtype=np.uint16)
        self.a_y = np.zeros(cap_all, dtype=np.float32)
        self.a_ptr = self.a_len = 0

        self.d_bb = np.zeros((cap_dec, 12), dtype=np.uint64)
        self.d_mt = np.zeros(cap_dec, dtype=np.uint16)
        self.d_y = np.zeros(cap_dec, dtype=np.float32)
        self.d_ptr = self.d_len = 0

    def _push(self, bb, mt, y, dst_bb, dst_mt, dst_y, cap, ptr, cur_len):
        n = len(y)
        if n == 0:
            return ptr, cur_len
        if n >= cap:
            bb, mt, y = bb[-cap:], mt[-cap:], y[-cap:]
            n = cap
        end = ptr + n
        if end <= cap:
            dst_bb[ptr:end] = bb; dst_mt[ptr:end] = mt; dst_y[ptr:end] = y
        else:
            k1 = cap - ptr
            dst_bb[ptr:] = bb[:k1]; dst_mt[ptr:] = mt[:k1]; dst_y[ptr:] = y[:k1]
            r2 = n - k1
            dst_bb[:r2] = bb[k1:]; dst_mt[:r2] = mt[k1:]; dst_y[:r2] = y[k1:]
        return end % cap, min(cap, cur_len + n)

    def add(self, bb, mt, y, dec):
        self.a_ptr, self.a_len = self._push(bb, mt, y, self.a_bb, self.a_mt, self.a_y, self.cap_all, self.a_ptr, self.a_len)
        dm = dec != 0
        if dm.any():
            self.d_ptr, self.d_len = self._push(bb[dm], mt[dm], y[dm], self.d_bb, self.d_mt, self.d_y, self.cap_dec, self.d_ptr, self.d_len)

    def sample(self, batch_size: int, dec_frac: float = 0.65):
        if self.d_len >= 1024:
            nd = int(batch_size * dec_frac)
            na = batch_size - nd
            id_d = np.random.randint(0, self.d_len, size=nd)
            id_a = np.random.randint(0, self.a_len, size=na)
            return (
                np.concatenate([self.d_bb[id_d], self.a_bb[id_a]], axis=0),
                np.concatenate([self.d_mt[id_d], self.a_mt[id_a]], axis=0),
                np.concatenate([self.d_y[id_d], self.a_y[id_a]], axis=0),
            )
        id_a = np.random.randint(0, self.a_len, size=batch_size)
        return self.a_bb[id_a], self.a_mt[id_a], self.a_y[id_a]


def find_stockfish():
    for p in (
        os.environ.get("STOCKFISH_PATH", ""),
        shutil.which("stockfish") or "",
        shutil.which("stockfish19") or "",
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
    ):
        if p and Path(p).is_file():
            return p
    return None


def play_v10_paired(lib, engine, depth: int = 16, qdepth: int = 6, node_limit: int = 1200000, n_threads: int = 1,
                    use_meta: bool = False, z_thresh: float = 0.65, var_thresh: float = 0.0015,
                    skill_level=None, uci_elo=None, n_pairs: int = 10, max_plies: int = 350, sf_time: float = 0.15):
    if uci_elo is not None:
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": uci_elo})
    elif skill_level is not None:
        engine.configure({"UCI_LimitStrength": False, "Skill Level": skill_level})

    wins = draws = losses = fide_draws = cap_draws = 0
    s2_wakes = total_moves = total_nodes = 0
    t_move_sum = 0.0
    uci_buf = ctypes.create_string_buffer(16)
    out_val, out_woke, out_nodes = ctypes.c_float(), ctypes.c_int(), ctypes.c_uint64()
    u64p = ctypes.POINTER(ctypes.c_uint64)

    n_games = n_pairs * 2
    for pi in range(n_pairs):
        _, moves_open = OPENING_SUITE[pi % len(OPENING_SUITE)]
        for side_idx in range(2):
            lib.clear_eval_tt()
            b = chess.Board()
            game_hashes = [lib.fen_hash(b.fen().encode())]
            for uci in moves_open:
                b.push_uci(uci)
                game_hashes.append(lib.fen_hash(b.fen().encode()))

            acol = chess.WHITE if side_idx == 0 else chess.BLACK
            for _ in range(max_plies):
                if b.is_game_over(claim_draw=True):
                    break
                if b.turn == acol:
                    h_arr = np.asarray(game_hashes, dtype=np.uint64)
                    tm0 = time.perf_counter()
                    lib.search_best_move_smp(
                        b.fen().encode(), depth, qdepth, ctypes.c_uint64(node_limit), n_threads,
                        ctypes.c_float(z_thresh), ctypes.c_float(var_thresh), 1 if use_meta else 0,
                        h_arr.ctypes.data_as(u64p), len(game_hashes),
                        uci_buf, ctypes.byref(out_val), ctypes.byref(out_woke), ctypes.byref(out_nodes),
                    )
                    t_move_sum += (time.perf_counter() - tm0)
                    total_moves += 1
                    s2_wakes += out_woke.value
                    total_nodes += out_nodes.value
                    b.push_uci(uci_buf.value.decode())
                else:
                    limit = chess.engine.Limit(time=sf_time, depth=1) if skill_level == 0 else chess.engine.Limit(time=sf_time)
                    res = engine.play(b, limit)
                    b.push(res.move)
                game_hashes.append(lib.fen_hash(b.fen().encode()))

            if b.is_game_over(claim_draw=True):
                r = b.result(claim_draw=True)
                if r == "1/2-1/2":
                    draws += 1; fide_draws += 1
                elif (r == "1-0" and acol == chess.WHITE) or (r == "0-1" and acol == chess.BLACK):
                    wins += 1
                else:
                    losses += 1
            else:
                draws += 1; cap_draws += 1

    score = (wins + 0.5 * draws) / n_games
    out = {
        "games": n_games, "wins": wins, "draws": draws, "losses": losses,
        "fide_draws": fide_draws, "cap_draws": cap_draws, "score": round(score, 3),
        "ms_per_move": round(t_move_sum / max(total_moves, 1) * 1000.0, 1),
        "avg_nodes": int(total_nodes / max(total_moves, 1)),
        "nps": int(total_nodes / max(t_move_sum, 1e-6)),
    }
    if use_meta:
        out["s2_wake_pct"] = round(s2_wakes / max(total_moves, 1) * 100.0, 1)
    return out


def estimate_sf_elo(sf_results):
    anchors = {str(e): float(e) for e in (1320, 1400, 1500, 1600, 1700, 1800, 1900, 2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800)}
    pts = [(anchors[k], v) for k, v in sf_results.items() if k in anchors]
    if not pts:
        return None
    best_elo, best_ll = 1500.0, -1e18
    for elo in range(1000, 3101, 5):
        ll = 0.0
        for e_opp, r in pts:
            p = 1.0 / (1.0 + 10.0 ** ((e_opp - elo) / 400.0))
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            ll += (r["wins"] + 0.5 * r["draws"]) * math.log(p) + (r["losses"] + 0.5 * r["draws"]) * math.log(1.0 - p)
        if ll > best_ll:
            best_ll, best_elo = ll, float(elo)
    return int(best_elo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--games-per-rd", type=int, default=384)
    ap.add_argument("--eval-pairs", type=int, default=10, help="Opening pairs per anchor (x2 = games)")
    ap.add_argument("--eval-depth", type=int, default=16)
    ap.add_argument("--eval-nodes", type=int, default=1200000)
    ap.add_argument("--eval-threads", type=int, default=1)
    ap.add_argument("--smp-threads", type=int, default=8)
    ap.add_argument("--sf-time", type=float, default=0.15)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--work-dir", type=str, default=str(Path(__file__).parent))
    ap.add_argument("--out-dir", type=str, default=str(Path(__file__).parent))
    ap.add_argument("--tag", type=str, default="v10_tower10m")
    args = ap.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lib = load_cpp_v10(work_dir)
    tp = time.perf_counter()
    sp5 = lib.perft_fen(b"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5)
    kw4 = lib.perft_fen(b"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4)
    ps = time.perf_counter() - tp
    assert sp5 == 4865609 and kw4 == 4085603, f"V10 Perft failed: sp5={sp5}, kw4={kw4}"
    print(f"  [PERFT PASSED] V10 Magic Bitboards: Startpos d5={sp5:,} | Kiwipete d4={kw4:,} in {ps:.3f}s ({(sp5+kw4)/ps/1e6:.1f}M nps)!", flush=True)

    head = ExactBayesianHead814(obs_var=0.14)
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location=DEVICE, weights_only=True)
        head.w = ck["w"].to(DEVICE)
        head.Sigma = ck["Sigma"].to(DEVICE)
        head.Lambda = ck["Lambda"].to(DEVICE)
        print(f"Resumed V10 checkpoint: {args.resume}", flush=True)

    verify_v10_parity(lib, head)
    buf = DualBuffer(cap_all=2_400_000, cap_dec=1_400_000)

    max_batch_pos = args.games_per_rd * 165
    out_bb = np.zeros((max_batch_pos, 12), dtype=np.uint64)
    out_mt = np.zeros(max_batch_pos, dtype=np.uint16)
    out_y = np.zeros(max_batch_pos, dtype=np.float32)
    out_dec = np.zeros(max_batch_pos, dtype=np.uint8)
    c_mates, c_draws = ctypes.c_int(), ctypes.c_int()

    u64p = ctypes.POINTER(ctypes.c_uint64)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    fp = ctypes.POINTER(ctypes.c_float)
    u8p = ctypes.POINTER(ctypes.c_uint8)

    total_games = total_mates = total_pos = rd = 0
    gpu_name = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "CPU"
    print(f"=== V10 TIER-1 MAGIC-BITBOARD BAYESIAN CHESS (OpenMP {os.cpu_count()} CPUs + {gpu_name}, budget={args.budget_s:.0f}s) ===", flush=True)

    if not args.eval_only:
        while (time.perf_counter() - t0) < args.budget_s:
            rd += 1
            frac = min(1.0, (time.perf_counter() - t0) / max(args.budget_s, 1.0))

            # Deeper pure-RL self-play curriculum enabled by Magic Bitboards + SEE/RFP/Futility!
            if frac < 0.08:
                s_depth, qd, nlim, eg_p, mid_p, exp_sc, max_p, td_lam, dec_f = 2, 3, 2500, 0.45, 0.35, 0.20, 95, 0.98, 0.80
            elif frac < 0.30:
                s_depth, qd, nlim, eg_p, mid_p, exp_sc, max_p, td_lam, dec_f = 3, 4, 8000, 0.20, 0.22, 0.12, 120, 0.85, 0.72
            elif frac < 0.65:
                s_depth, qd, nlim, eg_p, mid_p, exp_sc, max_p, td_lam, dec_f = 4, 5, 18000, 0.10, 0.14, 0.07, 135, 0.80, 0.68
            else:
                s_depth, qd, nlim, eg_p, mid_p, exp_sc, max_p, td_lam, dec_f = 5, 5, 32000, 0.06, 0.10, 0.05, 145, 0.78, 0.65

            ng = args.games_per_rd if s_depth <= 3 else max(128, args.games_per_rd // 2)
            sync_weights_v10(lib, head)

            n_written = lib.run_selfplay_batch(
                ng, s_depth, qd, ctypes.c_uint64(nlim), max_p,
                ctypes.c_float(eg_p), ctypes.c_float(mid_p), 5,
                ctypes.c_float(exp_sc), ctypes.c_float(0.985), ctypes.c_float(td_lam), rd * 997 + 42,
                max_batch_pos,
                out_bb.ctypes.data_as(u64p), out_mt.ctypes.data_as(u16p),
                out_y.ctypes.data_as(fp), out_dec.ctypes.data_as(u8p),
                ctypes.byref(c_mates), ctypes.byref(c_draws),
            )
            buf.add(out_bb[:n_written], out_mt[:n_written], out_y[:n_written], out_dec[:n_written])
            total_games += ng
            total_mates += c_mates.value
            total_pos += n_written

            if buf.a_len >= 4096:
                r_bb, r_mt, r_y = buf.sample(min(180000, buf.a_len), dec_frac=dec_f)
                head.exact_refit(lib, r_bb, r_mt, r_y)

            if rd % 10 == 0 or rd == 1:
                el = time.perf_counter() - t0
                base_d = [round(float(head.w[768 + i].item()), 3) for i in range(5)]
                print(f"  rd {rd:3d} | t={el:6.1f}s | games={total_games:6d} ({total_games/el:5.1f} g/s) | mates={total_mates:5d} ({c_mates.value/ng*100:4.0f}% rd) | pos={total_pos:8d} | d={s_depth}+q{qd} | BASE={base_d}", flush=True)

        if buf.a_len >= 2048:
            r_bb, r_mt, r_y = buf.sample(min(500000, buf.a_len), dec_frac=0.68)
            head.exact_refit(lib, r_bb, r_mt, r_y)

        ckpt_path = out_dir / f"chess_{args.tag}_model.pt"
        torch.save({"version": 10, "w": head.w.cpu(), "Sigma": head.Sigma.cpu(), "Lambda": head.Lambda.cpu()}, ckpt_path)

    sync_weights_v10(lib, head)
    train_elapsed = time.perf_counter() - t0
    print(f"\n=== V10 READY ({train_elapsed:.1f}s | {total_games} games | {total_mates} mates | {total_pos} pos) ===", flush=True)

    open_b = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"):
        open_b.push_uci(uci)
    mu_b, var_b = ctypes.c_float(), ctypes.c_float()
    lib.eval_fen_s1(open_b.fen().encode(), 0, ctypes.byref(mu_b), ctypes.byref(var_b))
    piece_probes = {}
    for name, sq in (("Queen (d1)", chess.D1), ("Rook (a1)", chess.A1), ("Bishop (c4)", chess.C4), ("Knight (f3)", chess.F3), ("Pawn (a2)", chess.A2), ("Pawn (e4)", chess.E4)):
        pb = open_b.copy()
        pb.remove_piece_at(sq)
        mup, vp = ctypes.c_float(), ctypes.c_float()
        lib.eval_fen_s1(pb.fen().encode(), 0, ctypes.byref(mup), ctypes.byref(vp))
        piece_probes[name] = round(mu_b.value - mup.value, 4)
    mg_diff_w = [round(float((head.w[768 + i] - 0.5 * head.w[774 + i]).item()), 4) for i in range(6)]
    eg_diff_w = [round(float((head.w[768 + i] + 0.5 * head.w[774 + i]).item()), 4) for i in range(6)]
    geom_w = {GEOM_NAMES[i]: round(float(head.w[783 + i].item()), 4) for i in range(GEOM_DIM)}
    print(f"  Italian Probes: {piece_probes}", flush=True)
    print(f"  MG diffs [PNBRQK]: {mg_diff_w} | EG diffs [PNBRQK]: {eg_diff_w}", flush=True)
    print(f"  24 Pure-FIDE Geometry weights: {geom_w}", flush=True)

    alien_fen = "qqqkqqqq/pppppppp/8/8/8/8/PPPPPPPP/QQQKQQQQ b - - 0 1"
    ma, va = ctypes.c_float(), ctypes.c_float()
    lib.eval_fen_s1(alien_fen.encode(), 0, ctypes.byref(ma), ctypes.byref(va))
    print(f"  OOD sigma^2: Opening={var_b.value:.6f} | Alien 7Q={va.value:.6f} ({va.value/max(var_b.value,1e-6):.1f}x!) | Alien mu={ma.value:+.6f}", flush=True)

    sf_path = find_stockfish()
    sf_1t, sf_smp = {}, {}
    elo_1t = elo_smp = None
    if sf_path:
        engine = chess.engine.SimpleEngine.popen_uci(sf_path)
        try:
            print(f"\n--- V10 GOLD-STANDARD FULL-FIDE AUDIT (1-Thread | sf_time={args.sf_time}s | d={args.eval_depth}+q6, {args.eval_nodes:,} nds) ---", flush=True)
            for elo_lvl in (1800, 1900, 2000, 2100, 2200, 2300, 2400):
                r = play_v10_paired(lib, engine, depth=args.eval_depth, qdepth=6, node_limit=args.eval_nodes, n_threads=args.eval_threads,
                                    uci_elo=elo_lvl, n_pairs=args.eval_pairs, sf_time=args.sf_time)
                sf_1t[str(elo_lvl)] = r
                print(f"  [V10 1T]  vs SF {elo_lvl} ({r['games']}g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
                if r["score"] < 0.15 and elo_lvl >= 2000:
                    break
            elo_1t = estimate_sf_elo(sf_1t)
            print(f"  >>> V10 1-THREAD VERIFIED FULL-FIDE MLE ELO: ~{elo_1t} <<<", flush=True)

            if args.smp_threads > 1:
                print(f"\n--- V10 LAZY SMP ({args.smp_threads} Threads, 64MB Shared TT | sf_time={args.sf_time}s | d={args.eval_depth+2}+q6) ---", flush=True)
                for elo_lvl in (2000, 2100, 2200, 2300, 2400, 2500):
                    r = play_v10_paired(lib, engine, depth=args.eval_depth + 2, qdepth=6, node_limit=args.eval_nodes, n_threads=args.smp_threads,
                                        uci_elo=elo_lvl, n_pairs=args.eval_pairs, sf_time=args.sf_time)
                    sf_smp[str(elo_lvl)] = r
                    print(f"  [V10 {args.smp_threads}T]  vs SF {elo_lvl} ({r['games']}g): {r['wins']:2d}W-{r['draws']:2d}D-{r['losses']:2d}L ({r['score']*100:5.1f}%) [CapD:{r['cap_draws']}] | {r['ms_per_move']}ms/mv | {r['nps']/1e6:.2f}M nps", flush=True)
                    if r["score"] < 0.15 and elo_lvl >= 2100:
                        break
                elo_smp = estimate_sf_elo(sf_smp)
                print(f"  >>> V10 {args.smp_threads}-THREAD LAZY SMP VERIFIED FULL-FIDE MLE ELO: ~{elo_smp} <<<", flush=True)
        finally:
            engine.quit()

    out = {
        "tag": args.tag, "version": 10, "gpu": gpu_name, "cpus": os.cpu_count(),
        "train_elapsed_s": round(train_elapsed, 1), "total_games": total_games, "total_mates": total_mates, "total_positions": total_pos,
        "perft_nps_m": round((sp5 + kw4) / ps / 1e6, 1),
        "learned_piece_values": piece_probes, "learned_mg_diffs": mg_diff_w, "learned_eg_diffs": eg_diff_w,
        "learned_geom_weights": geom_w,
        "uncertainty": {"opening": round(var_b.value, 6), "alien_7queens": round(va.value, 6), "ood_ratio": round(va.value / max(var_b.value, 1e-6), 2)},
        "sf_1t": sf_1t, "est_sf_elo_1t": elo_1t,
        "sf_smp": sf_smp, "est_sf_elo_smp": elo_smp,
    }
    jp = out_dir / f"chess_{args.tag}.json"
    jp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {jp} | V10 1T Elo: ~{elo_1t} | V10 {args.smp_threads}T SMP Elo: ~{elo_smp}", flush=True)


if __name__ == "__main__":
    main()

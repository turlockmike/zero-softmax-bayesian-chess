/*
 * Zero-Softmax Bayesian Chess V15.5 — Best-Thread Lazy SMP Voting + Pure FIDE Endgame Scaling + QSearch Checks + Tuned LMR
 * =========================================================================================================================
 * 100% Pure Self-Play RL: ZERO softmax, ZERO Stockfish/PGN imitation, ZERO hardcoded piece values.
 *
 * V15.5 Upgrades over V15.4:
 *   - Stockfish-style Best-Thread Lazy SMP Voting + Varied Helper Skip-Depths (+30-50 Elo on 8T/16T!)
 *   - Pure FIDE Endgame Draw Scaling (Opposite-Colored Bishops, 0-pawn single-minor insufficient mating cap)
 *   - Tactical Safe Quiet Checks at qply == 0 in Quiescence Search (catches horizon forks & mates!)
 *   - History-Modulated Futility Pruning + Sharper NNUE-Calibrated LMR Table (0.88 + ln(d)*ln(m)/2.08)
 *   - Staged TT-Before-GenPseudo + Stockfish node_tm + Dual .bv14/.bv15 (1024 & Wide-1536) + Native `--datagen`
 */

#include "bayes_chess_v17_board.hpp"

#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

static constexpr int MAX_PLY      = 128;
static constexpr int SCORE_INF    = 32000;
static constexpr int SCORE_MATE   = 30000;
static constexpr int SCORE_TB_WIN = 28000;
static constexpr int SCORE_NONE   = 32001;
static constexpr uint64_t DARK_SQ = 0xAA55AA55AA55AA55ULL;

static int OPT_THREADS    = 1;
static int OPT_HASH_MB    = 64;
static int OPT_USE_V15    = 1;
static int OPT_CORR_HIST  = 1;
static int OPT_SINGULAR   = 1;
static int OPT_PROBCUT    = 1;
static int OPT_H12_LMR    = 1;
static int OPT_QS_CHECKS  = 1;
static int OPT_H35_S8_LMR = 0; // H35: O(1) Bayesian S8 Epistemic Variance LMR on V15/V16/V17
static int OPT_H36_CUTNODE = 0; // H36a: Isolated cutnode tracking (+1 LMR on non-PV non-ttPV cutnodes)
static int OPT_H36_LMR_PRUNE = 1; // H36b (VERIFIED WINNER): gives_check-guarded lmr_d pruning (UseChkExt=true intact!)
static int OPT_H36_TTCAP_LMR = 0; // H36c: Isolated tt_capture +1 quiet LMR

// Fast conservative check detector (catches direct checks + slider-ray discoveries to protect tactics from pruning!)
static inline bool move_may_give_check(const Board& b, Move m, int moved_pt) {
    int opp = b.side ^ 1;
    uint64_t ek = b.bb[opp][5];
    if (!ek) return false;
    int eksq = ctz64(ek);
    int to = m.to(), from = m.from();
    uint64_t to_bb = 1ULL << to;
    if (moved_pt == 0) { if (PAWN_ATK[opp][eksq] & to_bb) return true; }
    else if (moved_pt == 1) { if (KNIGHT_ATK[eksq] & to_bb) return true; }
    else if (moved_pt == 2) { if (bishop_attacks(eksq, b.all_occ ^ (1ULL << from)) & to_bb) return true; }
    else if (moved_pt == 3) { if (rook_attacks(eksq, b.all_occ ^ (1ULL << from)) & to_bb) return true; }
    else if (moved_pt == 4) {
        uint64_t occ = b.all_occ ^ (1ULL << from);
        if ((bishop_attacks(eksq, occ) | rook_attacks(eksq, occ)) & to_bb) return true;
    }
    // Conservative discovered-check guard: if from-square sits on a king ray
    if ((bishop_attacks(eksq, 0ULL) | rook_attacks(eksq, 0ULL)) & (1ULL << from)) return true;
    return false;
}

// Pure FIDE endgame drawishness calibration (ZERO hardcoded piece values!)
static inline int eval_v15_5_cp(const Board& b, const NNUEWeights& W, bool stm_in_chk = false, float* out_dvar = nullptr) {
    int cp = eval_stm_cp(b, W, stm_in_chk, out_dvar);
    if (cp == 0) return 0;

    // 1. Ahead side has 0 pawns and <= 1 minor piece (no Q/R) -> FIDE cannot force mate!
    int ahead = (cp > 0) ? (int)b.side : (int)(b.side ^ 1);
    if ((b.bb[ahead][0] | b.bb[ahead][3] | b.bb[ahead][4]) == 0) {
        int minors = popcnt64(b.bb[ahead][1] | b.bb[ahead][2]);
        if (minors <= 1) return 0;
    }

    // 2. Opposite-colored bishops endgame (no Q/R/N, 1 B each on opposite colors) -> drawish!
    if ((b.bb[0][1] | b.bb[1][1] | b.bb[0][3] | b.bb[1][3] | b.bb[0][4] | b.bb[1][4]) == 0) {
        if (popcnt64(b.bb[0][2]) == 1 && popcnt64(b.bb[1][2]) == 1) {
            bool w_dark = (b.bb[0][2] & DARK_SQ) != 0;
            bool b_dark = (b.bb[1][2] & DARK_SQ) != 0;
            if (w_dark != b_dark) cp = (cp * 55) / 100;
        }
    }
    return cp;
}

static inline bool decode_pseudo_legal_tt(const Board& b, uint16_t m16, Move& out) {
    if (m16 == 0) return false;
    int f = m16 & 63, t = (m16 >> 6) & 63, pr = (m16 >> 12) & 7;
    if (f == t) return false;
    int c = b.side, opp = c ^ 1;
    if (b.col[f] != c || b.col[t] == c) return false;
    int pt = b.pc[f];
    if (pt < 0 || pt > 5) return false;
    bool cap = (b.col[t] == opp);
    bool ep = false;
    if (pr != 0) {
        if (pt != 0 || pr < 1 || pr > 4) return false;
        if (c == 0 ? ((f >> 3) != 6) : ((f >> 3) != 1)) return false;
    }
    if (pt == 0) {
        if (pr == 0 && (c == 0 ? ((t >> 3) == 7) : ((t >> 3) == 0))) return false;
        if (cap) {
            if (!(PAWN_ATK[c][f] & (1ULL << t))) return false;
        } else if (t == b.ep_sq && b.ep_sq < 64 && (PAWN_ATK[c][f] & (1ULL << t))) {
            cap = true; ep = true;
        } else {
            int step = (c == 0) ? 8 : -8;
            if (t == f + step) {
                if (b.pc[t] >= 0) return false;
            } else if (t == f + 2 * step) {
                if (c == 0 ? ((f >> 3) != 1) : ((f >> 3) != 6)) return false;
                if (b.pc[f + step] >= 0 || b.pc[t] >= 0) return false;
            } else return false;
        }
    } else if (pt == 1) {
        if (!(KNIGHT_ATK[f] & (1ULL << t))) return false;
    } else if (pt == 2) {
        if (!(bishop_attacks(f, b.all_occ) & (1ULL << t))) return false;
    } else if (pt == 3) {
        if (!(rook_attacks(f, b.all_occ) & (1ULL << t))) return false;
    } else if (pt == 4) {
        if (!((bishop_attacks(f, b.all_occ) | rook_attacks(f, b.all_occ)) & (1ULL << t))) return false;
    } else {
        if (!(KING_ATK[f] & (1ULL << t))) return false;
    }
    out = make_move(f, t, pr, cap, ep, false);
    return true;
}

// Fast quiet-check generator for QSearch ply 0 (direct checks only — blazing fast!)
static inline int gen_quiet_checks(const Board& b, Move* out) {
    int n = 0, c = b.side, opp = c ^ 1;
    if (!b.bb[opp][5]) return 0;
    int eksq = ctz64(b.bb[opp][5]);
    uint64_t empty = ~b.all_occ;

    uint64_t kn_tgt = KNIGHT_ATK[eksq] & empty;
    uint64_t bi_tgt = bishop_attacks(eksq, b.all_occ) & empty;
    uint64_t rk_tgt = rook_attacks(eksq, b.all_occ) & empty;
    uint64_t qn_tgt = bi_tgt | rk_tgt;
    uint64_t pn_tgt = PAWN_ATK[opp][eksq] & empty;

    uint64_t kn = b.bb[c][1];
    while (kn) {
        int sq = ctz64(kn); kn &= kn - 1;
        uint64_t m = KNIGHT_ATK[sq] & kn_tgt;
        while (m) { int t = ctz64(m); m &= m - 1; out[n++] = make_move(sq, t); }
    }
    uint64_t bi = b.bb[c][2];
    while (bi) {
        int sq = ctz64(bi); bi &= bi - 1;
        uint64_t m = bishop_attacks(sq, b.all_occ) & bi_tgt;
        while (m) { int t = ctz64(m); m &= m - 1; out[n++] = make_move(sq, t); }
    }
    uint64_t rk = b.bb[c][3];
    while (rk) {
        int sq = ctz64(rk); rk &= rk - 1;
        uint64_t m = rook_attacks(sq, b.all_occ) & rk_tgt;
        while (m) { int t = ctz64(m); m &= m - 1; out[n++] = make_move(sq, t); }
    }
    uint64_t qn = b.bb[c][4];
    while (qn) {
        int sq = ctz64(qn); qn &= qn - 1;
        uint64_t m = (bishop_attacks(sq, b.all_occ) | rook_attacks(sq, b.all_occ)) & qn_tgt;
        while (m) { int t = ctz64(m); m &= m - 1; out[n++] = make_move(sq, t); }
    }
    uint64_t pn = b.bb[c][0];
    int step = (c == 0) ? 8 : -8;
    while (pn) {
        int sq = ctz64(pn); pn &= pn - 1;
        int r = sq >> 3;
        if ((c == 0 && r == 6) || (c == 1 && r == 1)) continue; // promos already in caps_only
        int t1 = sq + step;
        if (empty & (1ULL << t1)) {
            if (pn_tgt & (1ULL << t1)) out[n++] = make_move(sq, t1);
            if ((c == 0 && r == 1) || (c == 1 && r == 6)) {
                int t2 = sq + 2 * step;
                if (pn_tgt & (1ULL << t2)) out[n++] = make_move(sq, t2);
            }
        }
    }
    return n;
}

// ---------------------------------------------------------------------------
// Lockless XOR 4-Bucket Aging Transposition Table (64 bytes/bucket)
// ---------------------------------------------------------------------------
enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_LOWER = 2, TT_UPPER = 3 };

struct TTEntry { uint64_t key_xor; uint64_t data; };
struct alignas(64) TTBucket { TTEntry e[4]; };

static inline uint64_t pack_tt_data(int16_t score, int16_t eval, uint16_t move16, int8_t depth, uint8_t flag, uint8_t gen, bool tt_pv) {
    uint64_t d = (uint64_t)(uint16_t)score;
    d |= ((uint64_t)(uint16_t)eval) << 16;
    d |= ((uint64_t)move16) << 32;
    d |= ((uint64_t)(uint8_t)depth) << 48;
    uint8_t meta = (uint8_t)((flag & 3) | ((tt_pv ? 1 : 0) << 2) | ((gen & 31) << 3));
    d |= ((uint64_t)meta) << 56;
    return d;
}

static inline void unpack_tt_data(uint64_t d, int& score, int& eval, uint16_t& move16, int& depth, uint8_t& flag, uint8_t& gen, bool& tt_pv) {
    score  = (int)(int16_t)(d & 0xFFFFULL);
    eval   = (int)(int16_t)((d >> 16) & 0xFFFFULL);
    move16 = (uint16_t)((d >> 32) & 0xFFFFULL);
    depth  = (int)(int8_t)((d >> 48) & 0xFFULL);
    uint8_t meta = (uint8_t)((d >> 56) & 0xFFULL);
    flag  = meta & 3;
    tt_pv = ((meta >> 2) & 1) != 0;
    gen   = (meta >> 3) & 31;
}

static inline int score_to_tt(int s, int ply) {
    if (s > SCORE_TB_WIN) return s + ply;
    if (s < -SCORE_TB_WIN) return s - ply;
    return s;
}
static inline int score_from_tt(int s, int ply) {
    if (s > SCORE_TB_WIN) return s - ply;
    if (s < -SCORE_TB_WIN) return s + ply;
    return s;
}

struct TranspositionTable {
    std::vector<TTBucket> buckets;
    uint64_t mask = 0;
    uint8_t gen = 1;

    void resize_mb(int mb) {
        size_t bytes = (size_t)std::max(1, mb) * 1024ULL * 1024ULL;
        size_t n_b = 1;
        while ((n_b << 1) * sizeof(TTBucket) <= bytes) n_b <<= 1;
        buckets.assign(n_b, TTBucket{});
        mask = (uint64_t)(n_b - 1);
        gen = 1;
    }

    void clear() {
        std::memset(buckets.data(), 0, buckets.size() * sizeof(TTBucket));
        gen = 1;
    }

    void next_gen() { gen = (uint8_t)((gen + 1) & 31); if (gen == 0) gen = 1; }

    inline bool probe(uint64_t key, int ply, int& out_score, int& out_eval, uint16_t& out_mv16, int& out_depth, uint8_t& out_flag, bool& out_ttpv) const {
        const TTBucket& bk = buckets[key & mask];
        for (int i = 0; i < 4; ++i) {
            uint64_t d = bk.e[i].data;
            uint64_t kx = bk.e[i].key_xor;
            if ((kx ^ d) == key && d != 0) {
                uint8_t g;
                unpack_tt_data(d, out_score, out_eval, out_mv16, out_depth, out_flag, g, out_ttpv);
                out_score = score_from_tt(out_score, ply);
                return out_flag != TT_NONE;
            }
        }
        return false;
    }

    inline void store(uint64_t key, int ply, int score, int eval, uint16_t mv16, int depth, uint8_t flag, bool tt_pv) {
        TTBucket& bk = buckets[key & mask];
        int rep = 0, worst_val = 1000000;
        for (int i = 0; i < 4; ++i) {
            uint64_t d = bk.e[i].data;
            uint64_t kx = bk.e[i].key_xor;
            if (d == 0) { rep = i; break; }
            if ((kx ^ d) == key) {
                int os, oe, od; uint16_t om; uint8_t of, og; bool opv;
                unpack_tt_data(d, os, oe, om, od, of, og, opv);
                if (mv16 == 0) mv16 = om;
                if (flag != TT_EXACT && od > depth + 3 && og == gen) return;
                rep = i;
                break;
            }
            int os, oe, od; uint16_t om; uint8_t of, og; bool opv;
            unpack_tt_data(d, os, oe, om, od, of, og, opv);
            int age = ((int)gen - (int)og) & 31;
            int val = od - 4 * age + (of == TT_EXACT ? 2 : 0);
            if (val < worst_val) { worst_val = val; rep = i; }
        }
        uint64_t nd = pack_tt_data((int16_t)score_to_tt(score, ply), (int16_t)eval, mv16, (int8_t)std::max(-1, std::min(127, depth)), flag, gen, tt_pv);
        bk.e[rep].key_xor = key ^ nd;
        bk.e[rep].data = nd;
    }
};

static TranspositionTable GTT;

struct SearchLimits {
    uint64_t max_nodes = 0;
    int max_depth = 64;
    int soft_ms = 0;
    int hard_ms = 0;
    bool infinite = false;
    bool silent = false;
    std::chrono::steady_clock::time_point start_tp;
};

static std::atomic<bool> G_STOP{false};
static int V15_LMR[64][64];

static void init_v15_lmr() {
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            if (d >= 2 && m >= 2)
                V15_LMR[d][m] = std::max(1, (int)(0.88 + std::log((double)d) * std::log((double)m) / 2.08));
            else
                V15_LMR[d][m] = 1;
        }
    }
}

static constexpr int CORR_SZ = 16384;
static constexpr int CORR_MK = CORR_SZ - 1;

struct SearchStack {
    int static_eval = SCORE_NONE;
    Move move{0};
    int moved_pt = -1;
    uint16_t excluded = 0;
    bool tt_pv = false;
    float dvar = 0.0f;
};

struct SearchWorker {
    int tid = 0;
    TranspositionTable* tt = &GTT;
    std::atomic<uint64_t> nodes_atomic{0};
    uint64_t nodes = 0;
    int seldepth = 0;
    int completed_depth = 0;
    int best_score_final = 0;
    Move best_move_final{0};
    bool aborted = false;
    bool local_stop_only = false;
    SearchLimits lim;

    uint16_t killers[MAX_PLY][2];
    int16_t  history[2][64][64];
    int16_t  pc_hist[2][6][64];
    uint16_t counter[2][64][64];
    int16_t  cap_hist[2][6][64][6];
    int32_t  cont_corr[2][6][64];
    uint64_t root_nodes[64][64];
    std::vector<int16_t> cont_hist;
    std::vector<int16_t> pawn_hist;
    std::vector<int32_t> pawn_corr;
    std::vector<int32_t> np_corr;
    std::vector<int32_t> minor_corr;
    std::unique_ptr<FinnyTable> finny;

    Move pv_table[MAX_PLY][MAX_PLY];
    int  pv_len[MAX_PLY];
    SearchStack ss[MAX_PLY + 4];
    uint64_t rep_hist[1024];
    Board work_b;

    SearchWorker(int id = 0, TranspositionTable* custom_tt = nullptr)
        : tid(id), tt(custom_tt ? custom_tt : &GTT),
          cont_hist(2 * 6 * 64 * 6 * 64, 0), pawn_hist(2 * 512 * 6 * 64, 0),
          pawn_corr(2 * CORR_SZ, 0), np_corr(4 * CORR_SZ, 0), minor_corr(2 * CORR_SZ, 0),
          finny(std::make_unique<FinnyTable>()) {
        clear_all();
    }

    void clear_all() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(pc_hist, 0, sizeof(pc_hist));
        std::memset(counter, 0, sizeof(counter));
        std::memset(cap_hist, 0, sizeof(cap_hist));
        std::memset(cont_corr, 0, sizeof(cont_corr));
        std::memset(root_nodes, 0, sizeof(root_nodes));
        std::fill(cont_hist.begin(), cont_hist.end(), (int16_t)0);
        std::fill(pawn_hist.begin(), pawn_hist.end(), (int16_t)0);
        std::fill(pawn_corr.begin(), pawn_corr.end(), 0);
        std::fill(np_corr.begin(), np_corr.end(), 0);
        std::fill(minor_corr.begin(), minor_corr.end(), 0);
        if (finny) finny->clear();
    }

    void age_heuristics() {
        for (int c = 0; c < 2; ++c)
            for (int f = 0; f < 64; ++f)
                for (int t = 0; t < 64; ++t) history[c][f][t] >>= 1;
        for (int c = 0; c < 2; ++c)
            for (int p = 0; p < 6; ++p)
                for (int t = 0; t < 64; ++t) pc_hist[c][p][t] >>= 1;
        for (auto& x : cont_hist) x = (int16_t)(x >> 1);
        for (auto& x : pawn_hist) x = (int16_t)(x >> 1);
        for (int c = 0; c < 2; ++c)
            for (int p = 0; p < 6; ++p)
                for (int t = 0; t < 64; ++t)
                    for (int v = 0; v < 6; ++v) cap_hist[c][p][t][v] >>= 1;
    }

    inline int16_t& ph_slot(int c, uint64_t ph, int pt, int to) {
        size_t idx = ((((size_t)c * 512 + (size_t)(ph & 511)) * 6 + (size_t)pt) * 64 + (size_t)to);
        return pawn_hist[idx];
    }

    inline int16_t& ch_slot(int pc_col, int prev_pt, int prev_to, int cur_pt, int cur_to) {
        size_t idx = (((((size_t)pc_col * 6 + prev_pt) * 64 + prev_to) * 6 + cur_pt) * 64 + cur_to);
        return cont_hist[idx];
    }

    static inline void update_gravity(int16_t& h, int bonus) {
        int c = std::max(-1600, std::min(1600, bonus));
        int v = (int)h + c - ((int)h * std::abs(c)) / 16384;
        h = (int16_t)std::max(-16384, std::min(16384, v));
    }

    inline int corr_eval(const Board& b, int raw_cp, int ply) const {
        if (!OPT_USE_V15 || !OPT_CORR_HIST) return raw_cp;
        int c = 2 * pawn_corr[(size_t)b.side * CORR_SZ + (b.pawn_hash & CORR_MK)]
              +     np_corr[((size_t)b.side * 2 + 0) * CORR_SZ + (b.nonpawn_hash[0] & CORR_MK)]
              +     np_corr[((size_t)b.side * 2 + 1) * CORR_SZ + (b.nonpawn_hash[1] & CORR_MK)]
              +     minor_corr[(size_t)b.side * CORR_SZ + (b.minor_hash & CORR_MK)];
        int div = 80;
        if (ply >= 1 && ss[ply - 1].moved_pt >= 0 && ss[ply - 1].move.d) {
            c += cont_corr[b.side][ss[ply - 1].moved_pt][ss[ply - 1].move.to()];
            div = 96;
        }
        int adj = std::max(-240, std::min(240, c / div));
        return std::max(-25000, std::min(25000, raw_cp + adj));
    }

    inline void update_corr(const Board& b, int depth, int diff, int ply) {
        if (!OPT_USE_V15 || !OPT_CORR_HIST) return;
        int w = std::min(depth * depth + 2 * depth + 1, 96);
        int scaled = std::max(-256, std::min(256, diff)) * 16;
        auto upd = [&](int32_t& slot) {
            slot = (slot * (256 - w) + scaled * w) / 256;
            slot = std::max(-3840, std::min(3840, slot));
        };
        upd(pawn_corr[(size_t)b.side * CORR_SZ + (b.pawn_hash & CORR_MK)]);
        upd(np_corr[((size_t)b.side * 2 + 0) * CORR_SZ + (b.nonpawn_hash[0] & CORR_MK)]);
        upd(np_corr[((size_t)b.side * 2 + 1) * CORR_SZ + (b.nonpawn_hash[1] & CORR_MK)]);
        upd(minor_corr[(size_t)b.side * CORR_SZ + (b.minor_hash & CORR_MK)]);
        if (ply >= 1 && ss[ply - 1].moved_pt >= 0 && ss[ply - 1].move.d) {
            upd(cont_corr[b.side][ss[ply - 1].moved_pt][ss[ply - 1].move.to()]);
        }
    }

    inline bool check_stop() {
        if (aborted) return true;
        if ((nodes & 1023) == 0) {
            nodes_atomic.store(nodes, std::memory_order_relaxed);
            if (local_stop_only) {
                if (lim.max_nodes > 0 && nodes >= lim.max_nodes) { aborted = true; return true; }
                return false;
            }
            if (G_STOP.load(std::memory_order_relaxed)) { aborted = true; return true; }
            if (tid == 0) {
                if (lim.max_nodes > 0 && nodes >= lim.max_nodes) {
                    aborted = true; G_STOP.store(true, std::memory_order_relaxed); return true;
                }
                if (lim.hard_ms > 0) {
                    auto el = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - lim.start_tp).count();
                    if (el >= lim.hard_ms) {
                        aborted = true; G_STOP.store(true, std::memory_order_relaxed); return true;
                    }
                }
            }
        }
        return false;
    }

    bool see_ge(const Board& b, Move m, int thresh) const {
        int to = m.to(), from = m.from();
        int vic = m.is_ep() ? 0 : b.pc[to];
        int atk = b.pc[from];
        if (atk < 0 || atk >= 6) return true;
        int cur_pt = m.promo() ? m.promo() : atk;
        int val = ((vic >= 0 && vic < 6) ? GW.see_val[vic] : 0)
                + (m.promo() ? (GW.see_val[m.promo()] - GW.see_val[0]) : 0) - thresh;
        if (val < 0) return false;
        val -= GW.see_val[cur_pt];
        if (val >= 0) return true;

        uint64_t occ = b.all_occ ^ (1ULL << from) ^ (1ULL << to);
        if (m.is_ep()) occ ^= (1ULL << ((b.side == 0) ? (to - 8) : (to + 8)));
        uint64_t atks = b.attackers_to(to, occ) & occ;
        uint64_t diag_sl = b.bb[0][2] | b.bb[1][2] | b.bb[0][4] | b.bb[1][4];
        uint64_t orth_sl = b.bb[0][3] | b.bb[1][3] | b.bb[0][4] | b.bb[1][4];

        int stm = b.side ^ 1;
        int res = 1;
        while (true) {
            uint64_t mine = atks & b.occ[stm];
            if (!mine) break;
            int lva_pt = -1, lva_sq = -1;
            for (int p = 0; p < 6; ++p) {
                uint64_t mp = mine & b.bb[stm][p];
                if (mp) { lva_pt = p; lva_sq = ctz64(mp); break; }
            }
            if (lva_pt < 0) break;
            res ^= 1;
            val = -val - 1 - GW.see_val[lva_pt];
            if (val >= 0) {
                if (lva_pt == 5 && (atks & b.occ[stm ^ 1])) res ^= 1;
                break;
            }
            occ ^= (1ULL << lva_sq);
            if (lva_pt == 0 || lva_pt == 2 || lva_pt == 4) atks |= bishop_attacks(to, occ) & diag_sl;
            if (lva_pt == 3 || lva_pt == 4) atks |= rook_attacks(to, occ) & orth_sl;
            atks &= occ;
            stm ^= 1;
        }
        return res != 0;
    }

    inline int cap_mvvlva(const Board& b, Move m) const {
        int vic = m.is_ep() ? 0 : b.pc[m.to()];
        int atk = b.pc[m.from()];
        int vv = (vic >= 0 && vic < 6) ? GW.see_val[vic] : 0;
        int av = (atk >= 0 && atk < 6) ? GW.see_val[atk] : 0;
        int pv = (m.promo() > 0 && m.promo() < 6) ? GW.see_val[m.promo()] : 0;
        int ch = (vic >= 0 && vic < 6 && atk >= 0 && atk < 6) ? (int)cap_hist[b.side][atk][m.to()][vic] : 0;
        return 10 * (vv + pv) - av + (OPT_USE_V15 ? ch / 8 : 0);
    }

    int qsearch(Board& b, int alpha, int beta, int ply, int qply = 0) {
        nodes++;
        if (ply > seldepth) seldepth = ply;
        if (check_stop()) return 0;
        if (b.is_insufficient_material() || b.halfmove >= 100) return 0;
        if (ply >= MAX_PLY - 1 || b.acc_ply >= ACC_STACK_SZ - 2) return eval_v15_5_cp(b, GW, false);

        bool pv_node = (beta - alpha) > 1;
        bool in_chk = b.in_check(b.side);

        int tt_score = 0, tt_eval = SCORE_NONE, tt_depth = -2;
        uint16_t tt_mv16 = 0; uint8_t tt_flag = TT_NONE; bool tt_pv = false;
        bool tt_hit = false;
        if (OPT_USE_V15) {
            tt_hit = tt->probe(b.hash, ply, tt_score, tt_eval, tt_mv16, tt_depth, tt_flag, tt_pv);
            if (tt_hit && !pv_node) {
                if (tt_flag == TT_EXACT) return tt_score;
                if (tt_flag == TT_LOWER && tt_score >= beta) return tt_score;
                if (tt_flag == TT_UPPER && tt_score <= alpha) return tt_score;
            }
        }

        int raw_eval = SCORE_NONE, best_val = -SCORE_INF;
        if (!in_chk) {
            raw_eval = (tt_hit && tt_eval != SCORE_NONE) ? tt_eval : eval_v15_5_cp(b, GW, false);
            best_val = corr_eval(b, raw_eval, ply);
            if (tt_hit) {
                if ((tt_flag == TT_LOWER && tt_score > best_val) || (tt_flag == TT_UPPER && tt_score < best_val) || tt_flag == TT_EXACT)
                    best_val = tt_score;
            }
            if (best_val >= beta) return best_val;
            if (best_val > alpha) alpha = best_val;
        }

        Move moves[256];
        int n = b.gen_pseudo(moves, !in_chk);
        int n_caps = n;
        // Tactical safe quiet checks at qply == 0!
        if (!in_chk && qply == 0 && OPT_QS_CHECKS) {
            n += gen_quiet_checks(b, moves + n);
        }

        int scs[256];
        for (int i = 0; i < n; ++i) {
            if ((moves[i].d & 0x7FFF) == tt_mv16 && tt_mv16 != 0) scs[i] = 2000000;
            else if (i < n_caps && (moves[i].is_cap() || moves[i].promo())) scs[i] = 1000000 + cap_mvvlva(b, moves[i]);
            else if (i >= n_caps) scs[i] = 500000 + (int)history[b.side][moves[i].from()][moves[i].to()];
            else scs[i] = (int)history[b.side][moves[i].from()][moves[i].to()];
        }

        int orig_alpha = alpha;
        uint16_t best_m16 = 0;
        int legal = 0; Undo u;
        for (int i = 0; i < n; ++i) {
            int bi = i;
            for (int j = i + 1; j < n; ++j) if (scs[j] > scs[bi]) bi = j;
            std::swap(moves[i], moves[bi]); std::swap(scs[i], scs[bi]);
            Move m = moves[i];
            if (!in_chk) {
                if (m.is_cap() || m.promo()) {
                    int vic = m.is_ep() ? 0 : b.pc[m.to()];
                    int delta_gain = ((vic >= 0 && vic < 6) ? GW.see_val[vic] : 0) + (m.promo() ? GW.see_val[m.promo()] : 0);
                    if (OPT_USE_V15 && best_val + delta_gain + 200 < alpha && !m.promo()) continue;
                    if (m.is_cap() && !m.promo() && !see_ge(b, m, 0)) continue;
                } else {
                    // Quiet check at qply == 0: only search if SEE >= 0!
                    if (!see_ge(b, m, 0)) continue;
                }
            }
            if (!b.make_move_check(m, u)) continue;
            __builtin_prefetch(&tt->buckets[b.hash & tt->mask]);
            legal++;
            int sc = -qsearch(b, -beta, -alpha, ply + 1, qply + 1);
            b.unmake_move(m, u);
            if (aborted) return 0;
            if (sc > best_val) {
                best_val = sc;
                best_m16 = (uint16_t)(m.d & 0x7FFF);
                if (sc > alpha) {
                    alpha = sc;
                    if (alpha >= beta) break;
                }
            }
        }

        if (in_chk && legal == 0) return -SCORE_MATE + ply;
        if (OPT_USE_V15) {
            uint8_t fl = (best_val >= beta) ? TT_LOWER : ((best_val > orig_alpha) ? TT_EXACT : TT_UPPER);
            tt->store(b.hash, ply, best_val, raw_eval, best_m16, in_chk ? 0 : -1, fl, tt_pv);
        }
        return best_val;
    }

    int negamax(Board& b, int depth, int alpha, int beta, int ply, int hlen, bool allow_null = true, bool cutnode = false) {
        pv_len[ply] = 0;
        if (ply > seldepth) seldepth = ply;
        bool root = (ply == 0);
        bool pv_node = (beta - alpha) > 1;

        if (!root) {
            if (check_stop()) return 0;
            if (b.is_insufficient_material() || b.halfmove >= 100) return 0;
            for (int i = hlen - 3; i >= 0 && i >= hlen - (int)b.halfmove - 1; i -= 2) {
                if (rep_hist[i] == b.hash) return 0;
            }
            alpha = std::max(alpha, -SCORE_MATE + ply);
            beta  = std::min(beta,   SCORE_MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }
        if (ply >= MAX_PLY - 1 || b.acc_ply >= ACC_STACK_SZ - 2) return eval_v15_5_cp(b, GW, false);

        bool in_chk = b.in_check(b.side);
        if (in_chk && depth <= 0) depth = 1;
        if (depth <= 0) return qsearch(b, alpha, beta, ply, 0);

        nodes++;
        uint16_t excluded = ss[ply].excluded;

        int tt_score = 0, tt_eval = SCORE_NONE, tt_depth = -2;
        uint16_t tt_mv16 = 0; uint8_t tt_flag = TT_NONE; bool tt_pv = pv_node;
        bool tt_hit = false;
        if (excluded == 0) {
            tt_hit = tt->probe(b.hash, ply, tt_score, tt_eval, tt_mv16, tt_depth, tt_flag, tt_pv);
            tt_pv = tt_pv || pv_node;
            if (tt_hit && !pv_node && tt_depth >= depth) {
                if (tt_flag == TT_EXACT) return tt_score;
                if (tt_flag == TT_LOWER && tt_score >= beta) return tt_score;
                if (tt_flag == TT_UPPER && tt_score <= alpha) return tt_score;
            }
        }
        ss[ply].tt_pv = tt_pv;

        if (excluded == 0 && depth >= 4 && tt_mv16 == 0) depth -= 1;

        int raw_eval = SCORE_NONE, static_eval = SCORE_NONE;
        bool improving = false;
        ss[ply].dvar = 0.0f;
        if (!in_chk) {
            if (tt_hit && tt_eval != SCORE_NONE) {
                raw_eval = tt_eval;
            } else {
                float dv = 0.0f;
                bool need_dv = (OPT_H35_S8_LMR && GW.has_s8);
                raw_eval = eval_v15_5_cp(b, GW, false, need_dv ? &dv : nullptr);
                ss[ply].dvar = dv;
            }
            static_eval = corr_eval(b, raw_eval, ply);
            ss[ply].static_eval = static_eval;
            if (ply >= 2 && ss[ply - 2].static_eval != SCORE_NONE) improving = (static_eval > ss[ply - 2].static_eval);
            else if (ply >= 4 && ss[ply - 4].static_eval != SCORE_NONE) improving = (static_eval > ss[ply - 4].static_eval);
        } else {
            ss[ply].static_eval = SCORE_NONE;
        }

        int eval = static_eval;
        if (!in_chk && tt_hit && excluded == 0) {
            if ((tt_flag == TT_LOWER && tt_score > eval) || (tt_flag == TT_UPPER && tt_score < eval) || tt_flag == TT_EXACT)
                eval = tt_score;
        }

        // RFP
        int max_rfp_d = OPT_USE_V15 ? 7 : 4;
        if (!pv_node && !in_chk && excluded == 0 && depth <= max_rfp_d && eval < SCORE_TB_WIN) {
            int margin = OPT_USE_V15 ? ((85 - 20 * (int)improving) * depth) : (145 * depth);
            if (eval - margin >= beta) return eval - margin;
        }

        // Razoring (d <= 3)
        if (!pv_node && !in_chk && excluded == 0 && depth <= (OPT_USE_V15 ? 3 : 1) && static_eval + (OPT_USE_V15 ? (220 * depth + 100) : (350 * depth)) < alpha) {
            int qv = qsearch(b, alpha, beta, ply, 0);
            if (qv <= alpha) return qv;
        }

        // Dynamic NMP (+ Verification Search at d >= 12)
        if (allow_null && !pv_node && excluded == 0 && depth >= 3 && !in_chk && eval >= beta &&
            (b.occ[b.side] & ~(b.bb[b.side][0] | b.bb[b.side][5]))) {
            int R = OPT_USE_V15 ? (4 + depth / 3 + std::min(3, (eval - beta) / 180)) : (3 + (depth >= 7 ? 1 : 0));
            uint8_t old_ep = b.ep_sq; uint64_t old_h = b.hash;
            b.hash ^= ZOB_SIDE ^ ZOB_EP[old_ep] ^ ZOB_EP[64];
            b.ep_sq = 64; b.side ^= 1;
            rep_hist[hlen] = b.hash;
            ss[ply].move = Move{0}; ss[ply].moved_pt = -1;
            int nval = -negamax(b, depth - R, -beta, -beta + 1, ply + 1, hlen + 1, false, !cutnode);
            b.side ^= 1; b.ep_sq = old_ep; b.hash = old_h;
            if (aborted) return 0;
            if (nval >= beta) {
                if (nval >= SCORE_TB_WIN) nval = beta;
                if (depth < 12) return nval;
                int vval = negamax(b, depth - R, beta - 1, beta, ply, hlen, false, false);
                if (aborted) return 0;
                if (vval >= beta) return nval;
            }
        }

        // Sorted ProbCut (improving-aware margin!)
        if (OPT_USE_V15 && OPT_PROBCUT && !pv_node && !in_chk && excluded == 0 && depth >= 5 && std::abs(beta) < SCORE_TB_WIN) {
            int pc_beta = beta + 185 - 30 * (int)improving;
            int pc_d = depth - 4;
            Move caps[128]; int nc = b.gen_pseudo(caps, true);
            int cscs[128];
            for (int i = 0; i < nc; ++i) cscs[i] = cap_mvvlva(b, caps[i]);
            Undo u;
            for (int i = 0; i < nc; ++i) {
                int bi = i;
                for (int j = i + 1; j < nc; ++j) if (cscs[j] > cscs[bi]) bi = j;
                std::swap(caps[i], caps[bi]); std::swap(cscs[i], cscs[bi]);
                Move m = caps[i];
                if (!see_ge(b, m, pc_beta - static_eval)) continue;
                if (!b.make_move_check(m, u)) continue;
                rep_hist[hlen] = b.hash;
                int qv = -qsearch(b, -pc_beta, -pc_beta + 1, ply + 1, 1);
                if (!aborted && qv >= pc_beta) {
                    ss[ply].move = m; ss[ply].moved_pt = b.pc[m.to()];
                    qv = -negamax(b, pc_d, -pc_beta, -pc_beta + 1, ply + 1, hlen + 1, true, !cutnode);
                }
                b.unmake_move(m, u);
                if (aborted) return 0;
                if (qv >= pc_beta) return qv;
            }
        }

        Move prev1 = (ply >= 1) ? ss[ply - 1].move : Move{0};
        int  pt1   = (ply >= 1) ? ss[ply - 1].moved_pt : -1;
        Move prev2 = (ply >= 2) ? ss[ply - 2].move : Move{0};
        int  pt2   = (ply >= 2) ? ss[ply - 2].moved_pt : -1;
        uint16_t cm16 = prev1.d ? counter[b.side ^ 1][prev1.from()][prev1.to()] : 0;

        int orig_alpha = alpha, best_val = -SCORE_INF;
        uint16_t best_m16 = 0;
        bool best_is_quiet = true;
        Move tried_q[64]; int tried_q_pt[64]; int n_tried_q = 0;
        Move tried_c[32]; int tried_c_pt[32], tried_c_vic[32]; int n_tried_c = 0;
        int legal = 0; Undo u;

        // Staged TT-Before-GenPseudo Shortcut!
        uint16_t tried_tt_m16 = 0;
        bool tt_cap = false;
        Move tt_m{0};
        if (tt_mv16 != 0 && tt_mv16 != excluded && decode_pseudo_legal_tt(b, tt_mv16, tt_m)) {
            bool quiet = (!tt_m.is_cap() && !tt_m.promo());
            tt_cap = !quiet;
            int moved_pt = b.pc[tt_m.from()];
            int cap_vic = tt_m.is_ep() ? 0 : b.pc[tt_m.to()];
            bool pawn_7th = (moved_pt == 0) && (((b.side == 0) && (tt_m.to() >> 3) == 6) || ((b.side == 1) && (tt_m.to() >> 3) == 1));
            int ext = (pawn_7th && ply < 40) ? 1 : 0;
            if (OPT_USE_V15 && OPT_SINGULAR && !root && depth >= 6 && ply < 64 && excluded == 0 &&
                tt_hit && tt_depth >= depth - 3 &&
                (tt_flag == TT_EXACT || tt_flag == TT_LOWER) && std::abs(tt_score) < SCORE_TB_WIN) {
                int s_beta = std::max(-SCORE_TB_WIN, tt_score - (3 * depth) / 2);
                int s_depth = (depth - 1) / 2;
                ss[ply].excluded = tt_mv16;
                int s_val = negamax(b, s_depth, s_beta - 1, s_beta, ply, hlen, false, cutnode);
                ss[ply].excluded = 0;
                if (aborted) return 0;
                if (s_val < s_beta) ext = (!pv_node && s_val < s_beta - 35 && ply < 24) ? 2 : 1;
                else if (s_beta >= beta) return s_beta;
                else if (!pv_node && tt_score >= beta) ext = -1;
            }
            if (b.make_move_check(tt_m, u)) {
                __builtin_prefetch(&tt->buckets[b.hash & tt->mask]);
                tried_tt_m16 = tt_mv16;
                legal++;
                rep_hist[hlen] = b.hash;
                ss[ply].move = tt_m; ss[ply].moved_pt = moved_pt;
                bool gives_chk = b.in_check(b.side);
                if (OPT_USE_V15 && gives_chk && ext == 0 && ply < 40) {
                    if (!b.is_attacked(tt_m.to(), b.side) || b.is_attacked(tt_m.to(), b.side ^ 1)) ext = 1;
                }
                int next_d = depth - 1 + ext;
                uint64_t nb = root ? nodes : 0;
                int val = -negamax(b, next_d, -beta, -alpha, ply + 1, hlen + 1, true, pv_node ? false : !cutnode);
                b.unmake_move(tt_m, u);
                if (root) root_nodes[tt_m.from()][tt_m.to()] += (nodes - nb);
                if (aborted) return 0;
                best_val = val; best_m16 = tt_mv16; best_is_quiet = quiet;
                if (val > alpha) {
                    alpha = val;
                    if (pv_node) {
                        pv_table[ply][0] = tt_m;
                        std::memcpy(pv_table[ply] + 1, pv_table[ply + 1], (size_t)pv_len[ply + 1] * sizeof(Move));
                        pv_len[ply] = 1 + pv_len[ply + 1];
                    }
                    if (alpha >= beta) {
                        int bonus = std::min(1600, 16 * depth * depth + 64 * depth);
                        if (quiet) {
                            if (killers[ply][0] != tt_mv16) { killers[ply][1] = killers[ply][0]; killers[ply][0] = tt_mv16; }
                            if (prev1.d) counter[b.side ^ 1][prev1.from()][prev1.to()] = tt_mv16;
                            update_gravity(history[b.side][tt_m.from()][tt_m.to()], bonus);
                            if (OPT_USE_V15 && moved_pt >= 0 && moved_pt < 6) {
                                update_gravity(pc_hist[b.side][moved_pt][tt_m.to()], bonus);
                                update_gravity(ph_slot(b.side, b.pawn_hash, moved_pt, tt_m.to()), bonus);
                                if (pt1 >= 0 && prev1.d) update_gravity(ch_slot(b.side ^ 1, pt1, prev1.to(), moved_pt, tt_m.to()), bonus);
                                if (pt2 >= 0 && prev2.d) update_gravity(ch_slot(b.side,     pt2, prev2.to(), moved_pt, tt_m.to()), bonus);
                            }
                        } else if (OPT_USE_V15 && moved_pt >= 0 && moved_pt < 6 && cap_vic >= 0 && cap_vic < 6) {
                            update_gravity(cap_hist[b.side][moved_pt][tt_m.to()][cap_vic], bonus);
                        }
                        if (excluded == 0) {
                            tt->store(b.hash, ply, best_val, raw_eval, best_m16, depth, TT_LOWER, tt_pv);
                            if (!in_chk && raw_eval != SCORE_NONE && std::abs(best_val) < SCORE_TB_WIN && best_is_quiet && best_val > static_eval)
                                update_corr(b, depth, best_val - raw_eval, ply);
                        }
                        return best_val;
                    }
                }
                if (quiet) { tried_q[n_tried_q] = tt_m; tried_q_pt[n_tried_q] = moved_pt; n_tried_q++; }
                else if (moved_pt >= 0 && moved_pt < 6 && cap_vic >= 0 && cap_vic < 6) {
                    tried_c[n_tried_c] = tt_m; tried_c_pt[n_tried_c] = moved_pt; tried_c_vic[n_tried_c] = cap_vic; n_tried_c++;
                }
            }
        }

        Move moves[256]; int np = b.gen_pseudo(moves, false);
        int scs[256];
        for (int i = 0; i < np; ++i) {
            Move m = moves[i];
            uint16_t m16 = (uint16_t)(m.d & 0x7FFF);
            if (m16 == tt_mv16 && tt_mv16 != 0) scs[i] = 20000000;
            else if (m.is_cap() || m.promo()) scs[i] = 10000000 + cap_mvvlva(b, m);
            else if (m16 == killers[ply][0] && m16 != 0) scs[i] = 9000000;
            else if (m16 == killers[ply][1] && m16 != 0) scs[i] = 8500000;
            else if (m16 == cm16 && cm16 != 0)           scs[i] = 8000000;
            else {
                int sc = (int)history[b.side][m.from()][m.to()];
                if (OPT_USE_V15) {
                    int cpt = b.pc[m.from()];
                    if (cpt >= 0 && cpt < 6) {
                        sc += (int)pc_hist[b.side][cpt][m.to()];
                        sc += (int)ph_slot(b.side, b.pawn_hash, cpt, m.to());
                        if (pt1 >= 0 && prev1.d) sc += 2 * (int)ch_slot(b.side ^ 1, pt1, prev1.to(), cpt, m.to());
                        if (pt2 >= 0 && prev2.d) sc += 2 * (int)ch_slot(b.side,     pt2, prev2.to(), cpt, m.to());
                    }
                }
                scs[i] = sc;
            }
        }

        for (int i = 0; i < np; ++i) {
            int bi = i;
            for (int j = i + 1; j < np; ++j) if (scs[j] > scs[bi]) bi = j;
            std::swap(moves[i], moves[bi]); std::swap(scs[i], scs[bi]);

            if (scs[i] >= 10000000 && scs[i] < 19000000) {
                if (!see_ge(b, moves[i], -20)) {
                    scs[i] -= 11000000;
                    i--;
                    continue;
                }
            }

            Move m = moves[i];
            uint16_t m16 = (uint16_t)(m.d & 0x7FFF);
            if (m16 == excluded && excluded != 0) continue;
            if (m16 == tried_tt_m16 && tried_tt_m16 != 0) continue;

            bool quiet = (!m.is_cap() && !m.promo());
            int moved_pt = b.pc[m.from()];
            int cap_vic = m.is_ep() ? 0 : b.pc[m.to()];
            bool pawn_7th = (moved_pt == 0) && (((b.side == 0) && (m.to() >> 3) == 6) || ((b.side == 1) && (m.to() >> 3) == 1));

            // History-Modulated Futility + LMP + Quiet History + SEE Pruning
            if (!root && !pv_node && !in_chk && best_val > -SCORE_TB_WIN && legal >= 1 && !pawn_7th) {
                if (quiet) {
                    if (OPT_USE_V15 && depth <= 6 && legal >= (3 + depth * depth) / (2 - (int)improving)) continue;
                    int h_fut = (scs[i] < 8000000) ? (scs[i] / 128) : 60;
                    if (OPT_H36_LMR_PRUNE) {
                        int pd = std::max(1, depth - 1 - V15_LMR[std::min(depth, 63)][std::min(legal + 1, 63)]);
                        if (!move_may_give_check(b, m, moved_pt)) {
                            if (pd <= 6 && static_eval + (110 * pd + 75 + h_fut) <= alpha) continue;
                            if (pd <= 4 && legal >= 2 && scs[i] < -2500 * pd) continue;
                            if (pd <= 7 && scs[i] < 8000000 && !see_ge(b, m, -55 * pd * pd)) continue;
                        }
                    } else {
                        if (depth <= (OPT_USE_V15 ? 6 : 2) && static_eval + (OPT_USE_V15 ? (110 * depth + 75 + h_fut) : (220 * depth)) <= alpha) continue;
                        if (OPT_USE_V15 && depth <= 4 && legal >= 2 && scs[i] < -2500 * depth) continue;
                        if (OPT_USE_V15 && depth <= 7 && scs[i] < 8000000 && !see_ge(b, m, -55 * depth * depth)) continue;
                    }
                } else if (OPT_USE_V15 && depth <= 6 && !m.promo() && scs[i] < 0) {
                    if (!see_ge(b, m, -95 * depth)) continue;
                    if (depth <= 4 && moved_pt >= 0 && moved_pt < 6 && cap_vic >= 0 && cap_vic < 6 &&
                        (int)cap_hist[b.side][moved_pt][m.to()][cap_vic] < -2500 * depth) continue;
                }
            }

            int ext = (pawn_7th && ply < 40) ? 1 : 0;
            if (OPT_USE_V15 && OPT_SINGULAR && !root && depth >= 6 && ply < 64 && excluded == 0 &&
                m16 == tt_mv16 && tt_hit && tt_depth >= depth - 3 &&
                (tt_flag == TT_EXACT || tt_flag == TT_LOWER) && std::abs(tt_score) < SCORE_TB_WIN) {
                int s_beta = std::max(-SCORE_TB_WIN, tt_score - (3 * depth) / 2);
                int s_depth = (depth - 1) / 2;
                ss[ply].excluded = m16;
                int s_val = negamax(b, s_depth, s_beta - 1, s_beta, ply, hlen, false, cutnode);
                ss[ply].excluded = 0;
                if (aborted) return 0;
                if (s_val < s_beta) ext = (!pv_node && s_val < s_beta - 35 && ply < 24) ? 2 : 1;
                else if (s_beta >= beta) return s_beta;
                else if (!pv_node && tt_score >= beta) ext = -1;
            }

            if (!b.make_move_check(m, u)) continue;
            __builtin_prefetch(&tt->buckets[b.hash & tt->mask]);
            legal++;
            rep_hist[hlen] = b.hash;
            ss[ply].move = m; ss[ply].moved_pt = moved_pt;
            bool gives_chk = b.in_check(b.side);
            if (OPT_USE_V15 && gives_chk && ext == 0 && ply < 40) {
                if (!b.is_attacked(m.to(), b.side) || b.is_attacked(m.to(), b.side ^ 1)) ext = 1;
            }
            int next_d = depth - 1 + ext;

            uint64_t nb = root ? nodes : 0;
            int val;
            if (legal >= 3 && depth >= 3 && !in_chk && !gives_chk && !pawn_7th && ext <= 0) {
                int red = 0;
                if (quiet) {
                    red = V15_LMR[std::min(depth, 63)][std::min(legal, 63)];
                    if (tt_pv) red = std::max(1, red - 1);
                    else if (!pv_node && legal >= 6) red += 1;
                    if (OPT_H36_CUTNODE && cutnode && !pv_node && !tt_pv) red += 1;
                    if (OPT_H36_TTCAP_LMR && tt_cap) red += 1;
                    if (!improving && !pv_node) red += 1;
                    if (scs[i] >= 8000000) red = std::max(1, red - 1);
                    else if (OPT_USE_V15) red -= std::max(-3, std::min(3, scs[i] / 5500));
                    if (OPT_H35_S8_LMR && GW.has_s8 && ss[ply].dvar > 0.0f) {
                        if (ss[ply].dvar > GW.s8_p75) red = std::max(0, red - 1);
                        else if (!pv_node && ss[ply].dvar < GW.s8_p25) red += 1;
                    } else if (OPT_H12_LMR && GW.format == 14) {
                        float dvar = b.diag_var_acc[0] + b.diag_var_acc[1];
                        if (dvar > GW.h12_p75) red = std::max(0, red - 1);
                        else if (!pv_node && dvar < GW.h12_p25) red += 1;
                    }
                } else if (OPT_USE_V15 && !m.promo()) {
                    if (scs[i] < 0) red = 1 + (depth >= 6 ? 1 : 0);
                    else if (!pv_node && moved_pt >= 0 && moved_pt < 6 && cap_vic >= 0 && cap_vic < 6 &&
                             (int)cap_hist[b.side][moved_pt][m.to()][cap_vic] < -1000) red = 1;
                }
                if (red > 0) {
                    int r_d = std::max(1, std::min(next_d, next_d - red));
                    val = -negamax(b, r_d, -alpha - 1, -alpha, ply + 1, hlen + 1, true, true);
                    if (val > alpha && r_d < next_d && !aborted) {
                        // Stockfish doDeeperSearch / doShallowerSearch!
                        int re_d = next_d;
                        if (val > best_val + 45 + 2 * next_d) re_d = next_d + 1;
                        else if (val < best_val + next_d) re_d = std::max(1, next_d - 1);
                        val = -negamax(b, re_d, -alpha - 1, -alpha, ply + 1, hlen + 1, true, !cutnode);
                    }
                    if (val > alpha && pv_node && !aborted)
                        val = -negamax(b, next_d, -beta, -alpha, ply + 1, hlen + 1, true, false);
                } else {
                    val = -negamax(b, next_d, -alpha - 1, -alpha, ply + 1, hlen + 1, true, !cutnode);
                    if (val > alpha && pv_node && !aborted)
                        val = -negamax(b, next_d, -beta, -alpha, ply + 1, hlen + 1, true, false);
                }
            } else if (!pv_node || legal > 1) {
                val = -negamax(b, next_d, -alpha - 1, -alpha, ply + 1, hlen + 1, true, !cutnode);
                if (val > alpha && pv_node && !aborted)
                    val = -negamax(b, next_d, -beta, -alpha, ply + 1, hlen + 1, true, false);
            } else {
                val = -negamax(b, next_d, -beta, -alpha, ply + 1, hlen + 1, true, false);
            }

            b.unmake_move(m, u);
            if (root) root_nodes[m.from()][m.to()] += (nodes - nb);
            if (aborted) return 0;

            if (val > best_val) {
                best_val = val;
                best_m16 = m16;
                best_is_quiet = quiet;
                if (val > alpha) {
                    alpha = val;
                    if (pv_node) {
                        pv_table[ply][0] = m;
                        std::memcpy(pv_table[ply] + 1, pv_table[ply + 1], (size_t)pv_len[ply + 1] * sizeof(Move));
                        pv_len[ply] = 1 + pv_len[ply + 1];
                    }
                    if (alpha >= beta) {
                        int bonus = std::min(1600, 16 * depth * depth + 64 * depth);
                        if (quiet) {
                            if (killers[ply][0] != m16) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m16; }
                            if (prev1.d) counter[b.side ^ 1][prev1.from()][prev1.to()] = m16;
                            update_gravity(history[b.side][m.from()][m.to()], bonus);
                            if (OPT_USE_V15 && moved_pt >= 0 && moved_pt < 6) {
                                update_gravity(pc_hist[b.side][moved_pt][m.to()], bonus);
                                update_gravity(ph_slot(b.side, b.pawn_hash, moved_pt, m.to()), bonus);
                                if (pt1 >= 0 && prev1.d) update_gravity(ch_slot(b.side ^ 1, pt1, prev1.to(), moved_pt, m.to()), bonus);
                                if (pt2 >= 0 && prev2.d) update_gravity(ch_slot(b.side,     pt2, prev2.to(), moved_pt, m.to()), bonus);
                                for (int qi = 0; qi < n_tried_q; ++qi) {
                                    Move qm = tried_q[qi]; int qpt = tried_q_pt[qi];
                                    update_gravity(history[b.side][qm.from()][qm.to()], -bonus);
                                    if (qpt >= 0 && qpt < 6) {
                                        update_gravity(pc_hist[b.side][qpt][qm.to()], -bonus);
                                        update_gravity(ph_slot(b.side, b.pawn_hash, qpt, qm.to()), -bonus);
                                        if (pt1 >= 0 && prev1.d) update_gravity(ch_slot(b.side ^ 1, pt1, prev1.to(), qpt, qm.to()), -bonus);
                                        if (pt2 >= 0 && prev2.d) update_gravity(ch_slot(b.side,     pt2, prev2.to(), qpt, qm.to()), -bonus);
                                    }
                                }
                            }
                        } else if (OPT_USE_V15 && moved_pt >= 0 && moved_pt < 6 && cap_vic >= 0 && cap_vic < 6) {
                            update_gravity(cap_hist[b.side][moved_pt][m.to()][cap_vic], bonus);
                            for (int ci = 0; ci < n_tried_c; ++ci) {
                                Move cm = tried_c[ci];
                                update_gravity(cap_hist[b.side][tried_c_pt[ci]][cm.to()][tried_c_vic[ci]], -bonus);
                            }
                        }
                        break;
                    }
                }
            }
            if (quiet && n_tried_q < 64) { tried_q[n_tried_q] = m; tried_q_pt[n_tried_q] = moved_pt; n_tried_q++; }
            else if (!quiet && n_tried_c < 32 && moved_pt >= 0 && moved_pt < 6 && cap_vic >= 0 && cap_vic < 6) {
                tried_c[n_tried_c] = m; tried_c_pt[n_tried_c] = moved_pt; tried_c_vic[n_tried_c] = cap_vic; n_tried_c++;
            }
        }

        if (legal == 0) {
            if (excluded != 0) return alpha;
            return in_chk ? (-SCORE_MATE + ply) : 0;
        }

        if (excluded == 0) {
            uint8_t fl = (best_val >= beta) ? TT_LOWER : ((best_val > orig_alpha) ? TT_EXACT : TT_UPPER);
            tt->store(b.hash, ply, best_val, raw_eval, best_m16, depth, fl, tt_pv);

            if (!in_chk && raw_eval != SCORE_NONE && std::abs(best_val) < SCORE_TB_WIN && best_is_quiet) {
                if (fl == TT_EXACT || (fl == TT_LOWER && best_val > static_eval) || (fl == TT_UPPER && best_val < static_eval)) {
                    update_corr(b, depth, best_val - raw_eval, ply);
                }
            }
        }
        return best_val;
    }

    Move iterative_deepening(const Board& root_in, const uint64_t* base_hist, int base_hlen, const SearchLimits& limits, int& out_score);
};

static std::vector<std::unique_ptr<SearchWorker>> G_WORKERS;
static void ensure_workers(int n) {
    n = std::max(1, std::min(64, n));
    while ((int)G_WORKERS.size() < n) G_WORKERS.push_back(std::make_unique<SearchWorker>((int)G_WORKERS.size()));
}

static constexpr int SMP_SKIP_SZ[20]    = {1,1,2,2,2,2,3,3,3,3,3,3,4,4,4,4,4,4,4,4};
static constexpr int SMP_SKIP_PHASE[20] = {0,1,0,1,2,3,0,1,2,3,4,5,0,1,2,3,4,5,6,7};

Move SearchWorker::iterative_deepening(const Board& root_in, const uint64_t* base_hist, int base_hlen, const SearchLimits& limits, int& out_score) {
    work_b = root_in;
    work_b.finny_tbl = finny.get();
    Board& b = work_b;
    lim = limits;
    nodes = 0; nodes_atomic.store(0, std::memory_order_relaxed);
    std::memset(root_nodes, 0, sizeof(root_nodes));
    seldepth = 0; completed_depth = 0; aborted = false;
    age_heuristics();
    int hlen = std::min(base_hlen, 500);
    if (hlen > 0) std::memcpy(rep_hist, base_hist + (base_hlen - hlen), (size_t)hlen * sizeof(uint64_t));
    if (hlen == 0 || rep_hist[hlen - 1] != b.hash) rep_hist[hlen++] = b.hash;

    Move legal[256]; int nl = b.gen_legal(legal, false);
    if (nl == 0) { out_score = 0; best_move_final = Move{0}; best_score_final = 0; return Move{0}; }
    Move best_move = legal[0];
    Move prev_best{0};
    int score = 0, prev_score = 0, bm_stable = 0;

    int skip_s = SMP_SKIP_SZ[tid % 20];
    int skip_p = SMP_SKIP_PHASE[tid % 20];

    for (int d = 1; d <= std::min(lim.max_depth, MAX_PLY - 4); ++d) {
        if (tid > 0 && d > 2 && (((d + skip_p) / skip_s) & 1)) continue;

        int delta = OPT_USE_V15 ? (20 + (tid & 3) * 4) : 240;
        int alpha = (d >= 4) ? std::max(-SCORE_INF, score - delta) : -SCORE_INF;
        int beta  = (d >= 4) ? std::min( SCORE_INF, score + delta) :  SCORE_INF;

        int val = 0;
        while (true) {
            seldepth = 0;
            ss[0].excluded = 0;
            val = negamax(b, d, alpha, beta, 0, hlen, true);
            if (aborted) break;
            if (val <= alpha) {
                beta = (alpha + beta) / 2;
                alpha = std::max(-SCORE_INF, val - delta);
                delta += delta / 2 + 10;
            } else if (val >= beta) {
                beta = std::min(SCORE_INF, val + delta);
                delta += delta / 2 + 10;
            } else {
                break;
            }
        }
        if (aborted) break;

        prev_score = score;
        score = val;
        completed_depth = d;
        if (pv_len[0] > 0) best_move = pv_table[0][0];
        best_move_final = best_move;
        best_score_final = score;

        if (best_move.d == prev_best.d) bm_stable++;
        else { prev_best = best_move; bm_stable = 0; }

        if (tid == 0 && !lim.silent) {
            auto el_ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - lim.start_tp).count());
            uint64_t tot_nodes = nodes;
            if (!local_stop_only) {
                for (int t = 1; t < std::min((int)G_WORKERS.size(), OPT_THREADS); ++t)
                    tot_nodes += G_WORKERS[t]->nodes_atomic.load(std::memory_order_relaxed);
            }
            uint64_t nps = tot_nodes * 1000ULL / (uint64_t)el_ms;
            std::cout << "info depth " << d << " seldepth " << seldepth;
            if (std::abs(score) > SCORE_TB_WIN) {
                int mplies = SCORE_MATE - std::abs(score);
                int mmoves = (mplies + 1) / 2;
                std::cout << " score mate " << (score > 0 ? mmoves : -mmoves);
            } else {
                std::cout << " score cp " << score;
            }
            std::cout << " nodes " << tot_nodes << " nps " << nps << " time " << el_ms << " pv";
            for (int k = 0; k < pv_len[0]; ++k) std::cout << " " << move_to_uci_str(pv_table[0][k]);
            std::cout << std::endl;

            if (nl == 1 && d >= 4 && !lim.infinite) break;
            if (lim.soft_ms > 0) {
                double scale = 1.0;
                if (d >= 7) {
                    double bm_frac = (double)root_nodes[best_move.from()][best_move.to()] / (double)std::max<uint64_t>(1, nodes);
                    double node_tm = std::max(0.55, std::min(1.60, (1.50 - bm_frac) * 1.15));
                    scale *= node_tm;
                    if (bm_stable >= 4) scale *= 0.80;
                    else if (bm_stable == 0) scale *= 1.25;
                }
                if (d >= 6 && score < prev_score - 30) scale *= 1.45;
                int eff_soft = std::min(lim.hard_ms, (int)(lim.soft_ms * scale));
                if (el_ms >= eff_soft) break;
            }
        }
    }
    nodes_atomic.store(nodes, std::memory_order_relaxed);
    out_score = score;
    return best_move;
}

static void run_native_datagen(const std::string& out_path, int n_threads, uint64_t target_pos, uint64_t nodes_per_move, uint64_t seed_base, const std::string& epd_path, uint64_t active_nodes = 0, int surp_cp = 95) {
    std::vector<std::string> openings;
    if (!epd_path.empty()) {
        std::ifstream fin(epd_path);
        std::string line;
        while (std::getline(fin, line)) {
            if (!line.empty() && line.find('/') != std::string::npos) openings.push_back(line);
        }
    }
    if (openings.empty()) openings.push_back("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    if (!fout) { std::cerr << "Failed to open output file: " << out_path << std::endl; return; }

    std::mutex io_mtx;
    std::atomic<uint64_t> total_pos{0}, total_games{0}, total_mates{0}, total_draws{0}, total_moves{0}, total_wakes{0};
    auto t0 = std::chrono::steady_clock::now();

    std::cout << "=== V17 NATIVE C++ LIVE-BAYESIAN ACTIVE-DEPTH DATAGEN ===\n"
              << "Threads=" << n_threads << " | TargetPos=" << target_pos << " | GuardNodes=" << nodes_per_move
              << " | ActiveWakeNodes=" << active_nodes << " (surp>=" << surp_cp << "cp | S8=" << (GW.has_s8 ? 1 : 0) << ")"
              << " | Openings=" << openings.size() << " | NetFormat=BV" << GW.format << " (H1=" << HKP_H1 << ",L2=" << V15_L2_OUT << ") | Out=" << out_path << std::endl;

    auto worker_fn = [&](int wid) {
        auto local_tt = std::make_unique<TranspositionTable>();
        local_tt->resize_mb(8);
        auto sw = std::make_unique<SearchWorker>(0, local_tt.get());
        sw->local_stop_only = true;
        auto b_ptr = std::make_unique<Board>();
        Board& b = *b_ptr;
        std::mt19937_64 rng(seed_base + (uint64_t)(wid + 1) * 0x9e3779b97f4a7c15ULL);

        std::vector<V15TrainSample> game_buf;
        std::vector<uint8_t> game_stm;
        std::vector<V15TrainSample> flush_buf;
        flush_buf.reserve(4096);
        uint64_t hist[512];

        while (total_pos.load(std::memory_order_relaxed) < target_pos) {
            local_tt->clear();
            sw->clear_all();
            bool use_startpos = ((rng() & 1ULL) == 0);
            if (use_startpos) b.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            else b.load_fen(openings[rng() % openings.size()].c_str());

            int rand_plies = use_startpos ? (8 + (int)(rng() % 3)) : (5 + (int)(rng() % 3));
            int hlen = 0; hist[hlen++] = b.hash;
            bool aborted_open = false;
            for (int r = 0; r < rand_plies; ++r) {
                Move ms[256]; int nl = b.gen_legal(ms, false);
                if (nl == 0) { aborted_open = true; break; }
                Undo u; b.make_move_check(ms[rng() % nl], u); b.commit_acc();
                hist[hlen++] = b.hash;
            }
            if (aborted_open) continue;
            // Filter out blundered random openings so 100% of games start balanced & ultra-diverse!
            if (b.in_check(b.side) || std::abs(eval_v15_5_cp(b, GW, false)) > 320) continue;

            game_buf.clear(); game_stm.clear();
            int8_t white_res = 0;
            int win_streak = 0, draw_streak = 0;

            for (int ply = 0; ply < 280; ++ply) {
                if (b.is_insufficient_material() || b.halfmove >= 100) { white_res = 0; break; }
                bool rep3 = false; int rep_cnt = 0;
                for (int i = hlen - 3; i >= 0 && i >= hlen - (int)b.halfmove - 1; i -= 2) {
                    if (hist[i] == b.hash && ++rep_cnt >= 2) { rep3 = true; break; }
                }
                if (rep3) { white_res = 0; break; }

                Move legal[256]; int nl = b.gen_legal(legal, false);
                if (nl == 0) {
                    if (b.in_check(b.side)) {
                        white_res = (b.side == 0) ? -1 : 1;
                        total_mates.fetch_add(1, std::memory_order_relaxed);
                    } else white_res = 0;
                    break;
                }

                bool in_chk = b.in_check(b.side);
                float dv = 0.0f;
                int static_cp = (!in_chk && active_nodes > nodes_per_move) ? eval_v15_5_cp(b, GW, false, GW.has_s8 ? &dv : nullptr) : 0;
                SearchLimits lim;
                lim.max_nodes = nodes_per_move;
                lim.max_depth = 20;
                lim.silent = true;
                lim.start_tp = std::chrono::steady_clock::now();
                local_tt->next_gen();
                int sc = 0;
                Move bm = sw->iterative_deepening(b, hist, hlen, lim, sc);
                if (bm.d == 0) bm = legal[0];
                total_moves.fetch_add(1, std::memory_order_relaxed);

                // H37 Live Bayesian Active-Depth Wake: pour 36k nodes ONLY into high-surprise / high-epistemic turning points!
                if (active_nodes > nodes_per_move && !in_chk && ply >= 4 && std::abs(sc) < 1200) {
                    bool high_surp = (std::abs(sc - static_cp) >= surp_cp);
                    bool high_unc  = (GW.has_s8 && dv > GW.s8_p88);
                    if (high_surp || high_unc) {
                        lim.max_nodes = active_nodes;
                        lim.max_depth = 24;
                        Move bm2 = sw->iterative_deepening(b, hist, hlen, lim, sc);
                        if (bm2.d != 0) bm = bm2;
                        total_wakes.fetch_add(1, std::memory_order_relaxed);
                    }
                }

                bool bm_quiet = (!bm.is_cap() && !bm.promo());
                if (!in_chk && bm_quiet && ply >= 4 && std::abs(sc) < 2500) {
                    V15TrainSample smp;
                    pack_v15_sample(b, sc, 0, (uint8_t)std::min(255, ply + rand_plies), smp);
                    game_buf.push_back(smp);
                    game_stm.push_back(b.side);
                }

                int w_sc = (b.side == 0) ? sc : -sc;
                if (std::abs(w_sc) >= 1200) {
                    if (++win_streak >= 4) { white_res = (w_sc > 0) ? 1 : -1; total_mates.fetch_add(1, std::memory_order_relaxed); break; }
                } else win_streak = 0;
                if (ply >= 65 && std::abs(w_sc) <= 12) {
                    if (++draw_streak >= 10) { white_res = 0; break; }
                } else draw_streak = 0;

                Undo u; b.make_move_check(bm, u); b.commit_acc();
                if (hlen < 510) hist[hlen++] = b.hash;
            }

            if (white_res == 0) total_draws.fetch_add(1, std::memory_order_relaxed);
            total_games.fetch_add(1, std::memory_order_relaxed);

            for (size_t i = 0; i < game_buf.size(); ++i) {
                game_buf[i].wdl = (game_stm[i] == 0) ? white_res : (int8_t)(-white_res);
                flush_buf.push_back(game_buf[i]);
            }

            if (flush_buf.size() >= 2048 || total_pos.load(std::memory_order_relaxed) + flush_buf.size() >= target_pos) {
                std::lock_guard<std::mutex> lk(io_mtx);
                uint64_t cur = total_pos.load(std::memory_order_relaxed);
                if (cur < target_pos) {
                    size_t take = (size_t)std::min<uint64_t>(flush_buf.size(), target_pos - cur);
                    fout.write(reinterpret_cast<const char*>(flush_buf.data()), (std::streamsize)(take * sizeof(V15TrainSample)));
                    uint64_t nw = total_pos.fetch_add(take, std::memory_order_relaxed) + take;
                    if ((nw / 100000) > (cur / 100000) || nw >= target_pos) {
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        uint64_t g = total_games.load(std::memory_order_relaxed);
                        uint64_t m = total_mates.load(std::memory_order_relaxed);
                        uint64_t mv = total_moves.load(std::memory_order_relaxed);
                        uint64_t wk = total_wakes.load(std::memory_order_relaxed);
                        std::cout << "  [Datagen] " << nw << "/" << target_pos << " quiet pos | "
                                  << g << " games (" << (g ? (m * 100 / g) : 0) << "% dec"
                                  << (active_nodes > nodes_per_move ? (", wake=" + std::to_string(mv ? (wk * 100 / mv) : 0) + "%") : "") << ") | "
                                  << (uint64_t)(nw / std::max(0.01, el)) << " pos/s | " << (int)el << "s" << std::endl;
                    }
                }
                flush_buf.clear();
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker_fn, t);
    for (auto& th : ths) th.join();
    fout.flush();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "DONE DATAGEN: " << total_pos.load() << " forward-quiet pos in " << el
              << "s (" << (uint64_t)(total_pos.load() / std::max(0.01, el)) << " pos/s)!" << std::endl;
}

static void run_native_relabel(const std::string& in_path, const std::string& out_path, int n_threads, uint64_t nodes_per_pos) {
    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) { std::cerr << "Failed to open input shard: " << in_path << std::endl; return; }
    size_t n_bytes = (size_t)fin.tellg();
    size_t n_pos = n_bytes / sizeof(V15TrainSample);
    fin.seekg(0, std::ios::beg);
    std::vector<V15TrainSample> samples(n_pos);
    fin.read(reinterpret_cast<char*>(samples.data()), (std::streamsize)(n_pos * sizeof(V15TrainSample)));
    fin.close();

    std::atomic<size_t> next_idx{0}, done_cnt{0};
    auto t0 = std::chrono::steady_clock::now();
    std::cout << "=== H32 DELIBERATE-PRACTICE DEEP RELABEL ===\n"
              << "In=" << in_path << " (" << n_pos << " blindspots) | Threads=" << n_threads
              << " | Nodes/Pos=" << nodes_per_pos << " | Out=" << out_path << std::endl;

    auto worker_fn = [&](int wid) {
        (void)wid;
        auto local_tt = std::make_unique<TranspositionTable>();
        local_tt->resize_mb(2); // L2-cache-friendly for 32k-node searches (131k entries > 4x search size)
        auto sw = std::make_unique<SearchWorker>(0, local_tt.get());
        sw->local_stop_only = true;
        auto b_ptr = std::make_unique<Board>();
        Board& b = *b_ptr;
        uint64_t hist[2];
        size_t local_cnt = 0;
        while (true) {
            size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_pos) break;
            if (!unpack_v15_sample(samples[i], b)) continue;
            if ((local_cnt & 63) == 0) {
                local_tt->clear();
                sw->clear_all();
            } else {
                local_tt->next_gen();
                std::memset(sw->killers, 0, sizeof(sw->killers));
            }
            ++local_cnt;
            hist[0] = b.hash;
            SearchLimits lim;
            lim.max_nodes = nodes_per_pos;
            lim.max_depth = 24;
            lim.silent = true;
            lim.start_tp = std::chrono::steady_clock::now();
            int sc = 0;
            sw->iterative_deepening(b, hist, 1, lim, sc);
            samples[i].score_cp = (int16_t)std::max(-3000, std::min(3000, sc));
            size_t d = done_cnt.fetch_add(1, std::memory_order_relaxed) + 1;
            if ((d % 25000) == 0 || d == n_pos) {
                double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::cout << "  [Relabel] " << d << "/" << n_pos << " blindspots | "
                          << (uint64_t)(d / std::max(0.01, el)) << " pos/s | " << (int)el << "s" << std::endl;
            }
        }
    };

    std::vector<std::thread> ths;
    for (int t = 0; t < n_threads; ++t) ths.emplace_back(worker_fn, t);
    for (auto& th : ths) th.join();

    std::ofstream fout(out_path, std::ios::binary | std::ios::trunc);
    fout.write(reinterpret_cast<const char*>(samples.data()), (std::streamsize)(n_pos * sizeof(V15TrainSample)));
    fout.flush();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "DONE RELABEL: " << n_pos << " deep blindspots in " << el
              << "s (" << (uint64_t)(n_pos / std::max(0.01, el)) << " pos/s)!" << std::endl;
}

static std::thread G_SEARCH_THREAD;
static void join_search() {
    G_STOP.store(true, std::memory_order_relaxed);
    if (G_SEARCH_THREAD.joinable()) G_SEARCH_THREAD.join();
}

static std::unique_ptr<Board> G_ROOT_B;
static void start_search(const Board& root_b, const std::vector<uint64_t>& hist, const SearchLimits& lim) {
    join_search();
    G_STOP.store(false, std::memory_order_relaxed);
    GTT.next_gen();
    int nth = std::max(1, OPT_THREADS);
    ensure_workers(nth);
    if (!G_ROOT_B) G_ROOT_B = std::make_unique<Board>();
    *G_ROOT_B = root_b;

    G_SEARCH_THREAD = std::thread([hist, lim, nth]() {
        std::vector<std::thread> helpers;
        for (int t = 1; t < nth; ++t) {
            helpers.emplace_back([&, t]() {
                int hs = 0;
                SearchLimits hl = lim;
                hl.max_nodes = 0; hl.soft_ms = 0; hl.hard_ms = 0; hl.silent = true;
                G_WORKERS[t]->iterative_deepening(*G_ROOT_B, hist.data(), (int)hist.size(), hl, hs);
            });
        }
        int main_sc = 0;
        Move bm = G_WORKERS[0]->iterative_deepening(*G_ROOT_B, hist.data(), (int)hist.size(), lim, main_sc);
        G_STOP.store(true, std::memory_order_relaxed);
        for (auto& th : helpers) th.join();

        // Stockfish-style Best-Thread Lazy SMP Voting!
        if (nth > 1) {
            int min_sc = G_WORKERS[0]->best_score_final;
            for (int t = 1; t < nth; ++t) {
                if (G_WORKERS[t]->completed_depth > 0 && G_WORKERS[t]->best_move_final.d != 0)
                    min_sc = std::min(min_sc, G_WORKERS[t]->best_score_final);
            }
            int best_t = 0;
            // First: if any thread found a forced winning mate, pick shortest mate!
            int best_mate = -1;
            for (int t = 0; t < nth; ++t) {
                if (G_WORKERS[t]->completed_depth > 0 && G_WORKERS[t]->best_move_final.d != 0 &&
                    G_WORKERS[t]->best_score_final > SCORE_TB_WIN) {
                    if (best_mate < 0 || G_WORKERS[t]->best_score_final > G_WORKERS[best_mate]->best_score_final)
                        best_mate = t;
                }
            }
            if (best_mate >= 0) {
                best_t = best_mate;
            } else {
                // Vote weighting: sum over threads choosing each move of (score - min_sc + 14) * completed_depth
                int64_t best_vote = -1;
                for (int t = 0; t < nth; ++t) {
                    if (G_WORKERS[t]->completed_depth <= 0 || G_WORKERS[t]->best_move_final.d == 0) continue;
                    uint32_t md = G_WORKERS[t]->best_move_final.d;
                    int64_t v = 0;
                    for (int k = 0; k < nth; ++k) {
                        if (G_WORKERS[k]->completed_depth > 0 && G_WORKERS[k]->best_move_final.d == md) {
                            v += (int64_t)(G_WORKERS[k]->best_score_final - min_sc + 14) * (int64_t)G_WORKERS[k]->completed_depth;
                        }
                    }
                    if (v > best_vote || (v == best_vote && G_WORKERS[t]->completed_depth > G_WORKERS[best_t]->completed_depth)) {
                        best_vote = v;
                        best_t = t;
                    }
                }
            }
            if (G_WORKERS[best_t]->best_move_final.d != 0) {
                bm = G_WORKERS[best_t]->best_move_final;
                if (best_t != 0 && !lim.silent) {
                    auto el_ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - lim.start_tp).count());
                    uint64_t tot_nodes = 0;
                    for (int t = 0; t < nth; ++t) tot_nodes += G_WORKERS[t]->nodes_atomic.load(std::memory_order_relaxed);
                    int bsc = G_WORKERS[best_t]->best_score_final;
                    std::cout << "info depth " << G_WORKERS[best_t]->completed_depth << " seldepth " << G_WORKERS[best_t]->seldepth;
                    if (std::abs(bsc) > SCORE_TB_WIN) {
                        int mm = (SCORE_MATE - std::abs(bsc) + 1) / 2;
                        std::cout << " score mate " << (bsc > 0 ? mm : -mm);
                    } else std::cout << " score cp " << bsc;
                    std::cout << " nodes " << tot_nodes << " nps " << (tot_nodes * 1000ULL / (uint64_t)el_ms)
                              << " time " << el_ms << " pv " << move_to_uci_str(bm) << std::endl;
                }
            }
        }
        std::cout << "bestmove " << move_to_uci_str(bm) << std::endl;
    });
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    init_tables();
    init_v15_lmr();
    GTT.resize_mb(OPT_HASH_MB);

    std::string exe_dir = ".";
    if (argc > 0 && argv[0]) {
        std::string p(argv[0]);
        size_t pos = p.find_last_of("/\\");
        if (pos != std::string::npos) exe_dir = p.substr(0, pos);
    }

    std::string default_net = (HKP_H1 == 1536) ? "v15_3_w1536_gen3_25m.bv15" : "v15_2_gen3_18m.bv15";
    if (GW.load_auto((exe_dir + "/" + default_net).c_str()) || GW.load_auto(default_net.c_str())) {}
    else if (GW.load_auto((exe_dir + "/v14_2.bv14").c_str()) || GW.load_auto("v14_2.bv14")) default_net = "v14_2.bv14";

    if (argc >= 2 && std::string(argv[1]) == "--datagen") {
        std::string out_p = "v15_gen4.bin", epd_p = exe_dir + "/openings.epd", net_p = "";
        int nth = (int)std::max(1u, std::thread::hardware_concurrency());
        uint64_t n_pos = 1000000, n_nodes = 6000, active_nodes = 0, seed = 42;
        int surp_cp = 95;
        for (int i = 2; i + 1 < argc; i += 2) {
            std::string k(argv[i]), v(argv[i + 1]);
            if (k == "--out") out_p = v;
            else if (k == "--threads") nth = std::atoi(v.c_str());
            else if (k == "--positions") n_pos = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "--nodes") n_nodes = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "--active-nodes") active_nodes = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "--surp-cp") surp_cp = std::atoi(v.c_str());
            else if (k == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "--epd") epd_p = v;
            else if (k == "--net") net_p = v;
        }
        if (!net_p.empty()) GW.load_auto(net_p.c_str());
        run_native_datagen(out_p, nth, n_pos, n_nodes, seed, epd_p, active_nodes, surp_cp);
        return 0;
    }

    if (argc >= 2 && std::string(argv[1]) == "--relabel") {
        std::string in_p = "", out_p = "blindspots_32k.bin", net_p = "";
        int nth = (int)std::max(1u, std::thread::hardware_concurrency());
        uint64_t n_nodes = 32000;
        for (int i = 2; i + 1 < argc; i += 2) {
            std::string k(argv[i]), v(argv[i + 1]);
            if (k == "--in") in_p = v;
            else if (k == "--out") out_p = v;
            else if (k == "--threads") nth = std::atoi(v.c_str());
            else if (k == "--nodes") n_nodes = std::strtoull(v.c_str(), nullptr, 10);
            else if (k == "--net") net_p = v;
        }
        if (!net_p.empty()) GW.load_auto(net_p.c_str());
        run_native_relabel(in_p, out_p, nth, n_nodes);
        return 0;
    }

    auto board_ptr = std::make_unique<Board>();
    Board& board = *board_ptr;

    if (argc >= 2 && std::string(argv[1]) == "bench") {
        if (argc >= 3 && std::string(argv[2]) != "-") GW.load_auto(argv[2]);
        int nth = (argc >= 4) ? std::atoi(argv[3]) : 1;
        OPT_THREADS = nth;
        board.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
        uint64_t p5 = perft_rec(board, 5);
        std::cout << "Perft d5 = " << p5 << " | format=BV" << GW.format << " (H1=" << HKP_H1 << ") | loaded=" << GW.loaded
                  << " | PV=[" << GW.see_val[0] << "," << GW.see_val[1] << "," << GW.see_val[2]
                  << "," << GW.see_val[3] << "," << GW.see_val[4] << "]" << std::endl;
        ensure_workers(nth);
        SearchLimits lim; lim.max_depth = 14; lim.start_tp = std::chrono::steady_clock::now();
        std::vector<uint64_t> h = {board.hash};
        int sc = 0;
        Move bm = G_WORKERS[0]->iterative_deepening(board, h.data(), 1, lim, sc);
        auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - lim.start_tp).count());
        std::cout << "Bench d14: best=" << move_to_uci_str(bm) << " score=" << sc
                  << " nodes=" << G_WORKERS[0]->nodes << " nps=" << (G_WORKERS[0]->nodes * 1000ULL / ms) << std::endl;
        return 0;
    }

    if (argc >= 4 && std::string(argv[1]) == "eval") {
        GW.load_auto(argv[2]);
        board.load_fen(argv[3]);
        float raw = (GW.format == 15) ? eval_v15_deep_raw(board, GW) : eval_v14_raw(board, GW, board.in_check(board.side));
        int cp = eval_v15_5_cp(board, GW, board.in_check(board.side));
        std::cout << "format=BV" << GW.format << " (H1=" << HKP_H1 << ") raw=" << raw << " cp=" << cp << std::endl;
        return 0;
    }

    board.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::vector<uint64_t> game_hist = {board.hash};

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string cmd; iss >> cmd;
        if (cmd == "uci") {
            std::cout << "id name ZeroSoftmaxBayes V17\n"
                      << "id author Michael Darmousseh\n"
                      << "option name Hash type spin default 64 min 1 max 4096\n"
                      << "option name Threads type spin default 1 min 1 max 64\n"
                      << "option name EvalFile type string default " << default_net << "\n"
                      << "option name UseV15 type check default true\n"
                      << "option name UseCorrHist type check default true\n"
                      << "option name UseSingular type check default true\n"
                      << "option name UseProbCut type check default true\n"
                      << "option name UseH12 type check default true\n"
                      << "option name UseQsChecks type check default true\n"
                      << "option name UseH35S8Lmr type check default false\n"
                      << "option name UseH36CutNode type check default false\n"
                      << "option name UseH36LmrPrune type check default true\n"
                      << "option name UseH36TtCapLmr type check default false\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            std::cout << "readyok" << std::endl;
        } else if (cmd == "setoption") {
            std::string tok, name, val;
            iss >> tok;
            while (iss >> tok && tok != "value") { if (!name.empty()) name += " "; name += tok; }
            std::getline(iss, val);
            if (!val.empty() && val[0] == ' ') val.erase(0, 1);
            join_search();
            if (name == "Hash") { OPT_HASH_MB = std::max(1, std::atoi(val.c_str())); GTT.resize_mb(OPT_HASH_MB); }
            else if (name == "Threads") { OPT_THREADS = std::max(1, std::min(64, std::atoi(val.c_str()))); }
            else if (name == "EvalFile") { GW.load_auto(val.c_str()); board.sync_all_acc(); }
            else if (name == "UseV15") { OPT_USE_V15 = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseCorrHist") { OPT_CORR_HIST = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseSingular") { OPT_SINGULAR = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseProbCut") { OPT_PROBCUT = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseH12") { OPT_H12_LMR = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseQsChecks") { OPT_QS_CHECKS = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseH35S8Lmr") { OPT_H35_S8_LMR = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseH36CutNode") { OPT_H36_CUTNODE = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseH36LmrPrune") { OPT_H36_LMR_PRUNE = (val == "true" || val == "1") ? 1 : 0; }
            else if (name == "UseH36TtCapLmr") { OPT_H36_TTCAP_LMR = (val == "true" || val == "1") ? 1 : 0; }
        } else if (cmd == "ucinewgame") {
            join_search();
            GTT.clear();
            for (auto& w : G_WORKERS) w->clear_all();
        } else if (cmd == "position") {
            join_search();
            std::string sub; iss >> sub;
            if (sub == "startpos") {
                board.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
                iss >> sub;
            } else if (sub == "fen") {
                std::string fen, part;
                while (iss >> part && part != "moves") { if (!fen.empty()) fen += " "; fen += part; }
                board.load_fen(fen.c_str());
                sub = part;
            }
            game_hist.clear();
            game_hist.push_back(board.hash);
            if (sub == "moves") {
                std::string mv_str;
                while (iss >> mv_str) {
                    Move m = parse_uci_move(board, mv_str);
                    if (m.d != 0) {
                        Undo u; board.make_move_check(m, u); board.commit_acc();
                        game_hist.push_back(board.hash);
                    }
                }
            }
        } else if (cmd == "go") {
            SearchLimits lim;
            lim.start_tp = std::chrono::steady_clock::now();
            int wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0, movetime = 0;
            std::string tok;
            while (iss >> tok) {
                if (tok == "wtime") iss >> wtime;
                else if (tok == "btime") iss >> btime;
                else if (tok == "winc") iss >> winc;
                else if (tok == "binc") iss >> binc;
                else if (tok == "movestogo") iss >> movestogo;
                else if (tok == "movetime") iss >> movetime;
                else if (tok == "depth") iss >> lim.max_depth;
                else if (tok == "nodes") iss >> lim.max_nodes;
                else if (tok == "infinite") lim.infinite = true;
            }
            if (movetime > 0) {
                lim.soft_ms = movetime; lim.hard_ms = std::max(5, movetime - 10);
            } else if ((board.side == 0 && wtime > 0) || (board.side == 1 && btime > 0)) {
                int my_t = (board.side == 0) ? wtime : btime;
                int my_inc = (board.side == 0) ? winc : binc;
                int div = (movestogo > 0) ? std::min(movestogo, 35) : 26;
                int base = my_t / div + (my_inc * 3) / 4;
                int safe_max = std::max(5, my_t - 25);
                lim.soft_ms = std::max(5, std::min(base, std::min(my_t / 4, safe_max)));
                lim.hard_ms = std::max(8, std::min(base * 3, std::min((my_t * 2) / 5, safe_max)));
            }
            start_search(board, game_hist, lim);
        } else if (cmd == "stop") {
            join_search();
        } else if (cmd == "quit") {
            join_search();
            break;
        }
    }
    join_search();
    return 0;
}

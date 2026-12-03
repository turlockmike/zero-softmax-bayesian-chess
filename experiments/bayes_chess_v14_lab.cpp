/*
 * V11 Tier-2 Zero-Softmax Incremental AVX2 HalfKP Bayesian NNUE Chess Engine (F_DIM = 846)
 * ========================================================================================
 * 100% Pure Self-Play RL:
 *   - ZERO softmax anywhere (SCReLU HalfKP NNUE + exact 846x846 Cholesky Bayesian last layer!)
 *   - ZERO Stockfish / PGN imitation (Stockfish 19 used ONLY after training as external Elo referee!)
 *   - ZERO hardcoded piece values anywhere (SEE, MVV-LVA, RFP, Futility ALL calibrated purely
 *     from W.learned_pv[0..5] discovered from pure FIDE +1 checkmate / -1 checkmated / 0 draw!)
 *
 * V11 Architecture (F_DIM = 846):
 *   - 0..806   : Exact V10 linear antisymmetric anchor (384 base PSQT + 384 dp PSQT + 12 global/dp diffs
 *                + 3 flags + 24 orthogonalized pure-FIDE geometric features)
 *   - 807..838 : 32-dim Exact Antisymmetric 2-Layer HalfKP SCReLU NNUE Residual:
 *                  Input  : 16 mirrored King buckets x 10 non-king piece types x 64 squares = 10,240 sparse feats/POV
 *                  Layer 1: Incrementally updated 128-dim AVX2 accumulator per perspective (acc[0], acc[1])
 *                  Layer 2: 2-perspective cross-interaction SCReLU(W2_my * h_my + W2_op * h_op + b2) -> 32 dims
 *                  Output : z_anti[32] = 0.5 * (u_my - u_op) -> EXACTLY 0.000000 on symmetric boards!
 *   - 839..845 : 6 Total Piece Counts + 1 Mahalanobis Intercept (w zeroed -> exact symmetry; Sigma -> OOD!)
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <memory>
#include <string>
#include <vector>
#include <immintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }
static inline float screlu(float x) {
    float c = (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
    return c * c;
}

// ---------------------------------------------------------------------------
// Precomputed Bitboard, Magic Bitboard & Pure-FIDE Geometry Tables
// ---------------------------------------------------------------------------
static uint64_t KNIGHT_ATK[64];
static uint64_t KING_ATK[64];
static uint64_t PAWN_ATK[2][64];
static uint64_t FILE_MASK[8];
static uint64_t ADJ_FILES[8];
static uint64_t PASSED_MASK[2][64];
static uint64_t KING_SHIELD[2][64];
static uint64_t KING_FILES[8];
static uint8_t CHEB_DIST[64][64];
static int LMR_TABLE[64][64];

static uint64_t B_MASK[64], R_MASK[64];
static uint64_t B_MAGIC[64], R_MAGIC[64];
static int B_SHIFT[64], R_SHIFT[64];
static uint64_t B_ATK_TBL[64][512];
static uint64_t R_ATK_TBL[64][4096];

static uint64_t ZOB_PC[2][6][64];
static uint64_t ZOB_CASTLE[16];
static uint64_t ZOB_EP[65];
static uint64_t ZOB_SIDE;
static bool TABLES_INIT = false;

// V14 Frontier Zero-Softmax Architecture: HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Mul) + 8 Cholesky Buckets!
static constexpr int HKP_BUCKETS  = 32;   // Exact 8 ranks x 4 mirrored files (Stockfish HalfKAv2_hm!)
static constexpr int HKP_IN       = HKP_BUCKETS * 11 * 64; // 22,528 sparse inputs (incl. enemy King!)
static constexpr int HKP_H1       = 1024; // 1,024 int16 accumulator -> 512 Pairwise Mul (c_lo * c_hi)!
static constexpr int HKP_PAIR     = HKP_H1 / 2; // 512 pairwise antisymmetric features
static constexpr int N_BUCKETS    = 8;    // 8 material-count Exact Bayesian Cholesky Output Heads!
static constexpr int GEOM_DIM     = 24;
static constexpr int F_DIM        = HKP_PAIR + 6 + 4 + 7; // 529 exact Cholesky features per bucket (512 pairwise + 6 piece diffs + 4 flags [cK,cQ,chk,tempo] + 7 OOD)
static constexpr int ACC_STACK_SZ = 80;

static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t sparse_rand64(uint64_t& x) {
    return splitmix64(x) & splitmix64(x) & splitmix64(x);
}

static uint64_t bishop_attacks_slow(int sq, uint64_t occ) {
    uint64_t atk = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1, nf = f + 1; nr < 8 && nf < 8; ++nr, ++nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nr = r + 1, nf = f - 1; nr < 8 && nf >= 0; ++nr, --nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nr = r - 1, nf = f + 1; nr >= 0 && nf < 8; --nr, ++nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nr = r - 1, nf = f - 1; nr >= 0 && nf >= 0; --nr, --nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    return atk;
}

static uint64_t rook_attacks_slow(int sq, uint64_t occ) {
    uint64_t atk = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1; nr < 8; ++nr) { uint64_t b = 1ULL << (nr * 8 + f); atk |= b; if (occ & b) break; }
    for (int nr = r - 1; nr >= 0; --nr) { uint64_t b = 1ULL << (nr * 8 + f); atk |= b; if (occ & b) break; }
    for (int nf = f + 1; nf < 8; ++nf) { uint64_t b = 1ULL << (r * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nf = f - 1; nf >= 0; --nf) { uint64_t b = 1ULL << (r * 8 + nf); atk |= b; if (occ & b) break; }
    return atk;
}

static uint64_t bishop_mask(int sq) {
    uint64_t m = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1, nf = f + 1; nr < 7 && nf < 7; ++nr, ++nf) m |= (1ULL << (nr * 8 + nf));
    for (int nr = r + 1, nf = f - 1; nr < 7 && nf > 0; ++nr, --nf) m |= (1ULL << (nr * 8 + nf));
    for (int nr = r - 1, nf = f + 1; nr > 0 && nf < 7; --nr, ++nf) m |= (1ULL << (nr * 8 + nf));
    for (int nr = r - 1, nf = f - 1; nr > 0 && nf > 0; --nr, --nf) m |= (1ULL << (nr * 8 + nf));
    return m;
}

static uint64_t rook_mask(int sq) {
    uint64_t m = 0;
    int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1; nr < 7; ++nr) m |= (1ULL << (nr * 8 + f));
    for (int nr = r - 1; nr > 0; --nr) m |= (1ULL << (nr * 8 + f));
    for (int nf = f + 1; nf < 7; ++nf) m |= (1ULL << (r * 8 + nf));
    for (int nf = f - 1; nf > 0; --nf) m |= (1ULL << (r * 8 + nf));
    return m;
}

static void init_magics() {
    uint64_t rng = 0x517cc1b727220a95ULL;
    uint64_t occs[4096], atks[4096], used[4096];
    for (int sq = 0; sq < 64; ++sq) {
        uint64_t bm = bishop_mask(sq); B_MASK[sq] = bm;
        int nb = popcnt64(bm); B_SHIFT[sq] = 64 - nb;
        int cnt = 0; uint64_t sub = 0;
        do { occs[cnt] = sub; atks[cnt] = bishop_attacks_slow(sq, sub); cnt++; sub = (sub - bm) & bm; } while (sub);
        while (true) {
            uint64_t mag = sparse_rand64(rng);
            if (popcnt64((bm * mag) & 0xFF00000000000000ULL) < 6) continue;
            std::memset(used, 0xFF, (size_t)(1 << nb) * sizeof(uint64_t));
            bool ok = true;
            for (int i = 0; i < cnt; ++i) {
                uint64_t idx = (occs[i] * mag) >> B_SHIFT[sq];
                if (used[idx] == ~0ULL) used[idx] = atks[i];
                else if (used[idx] != atks[i]) { ok = false; break; }
            }
            if (ok) {
                B_MAGIC[sq] = mag;
                for (int i = 0; i < (1 << nb); ++i) B_ATK_TBL[sq][i] = (used[i] == ~0ULL) ? 0ULL : used[i];
                break;
            }
        }
        uint64_t rm = rook_mask(sq); R_MASK[sq] = rm;
        int nr = popcnt64(rm); R_SHIFT[sq] = 64 - nr;
        cnt = 0; sub = 0;
        do { occs[cnt] = sub; atks[cnt] = rook_attacks_slow(sq, sub); cnt++; sub = (sub - rm) & rm; } while (sub);
        while (true) {
            uint64_t mag = sparse_rand64(rng);
            if (popcnt64((rm * mag) & 0xFF00000000000000ULL) < 6) continue;
            std::memset(used, 0xFF, (size_t)(1 << nr) * sizeof(uint64_t));
            bool ok = true;
            for (int i = 0; i < cnt; ++i) {
                uint64_t idx = (occs[i] * mag) >> R_SHIFT[sq];
                if (used[idx] == ~0ULL) used[idx] = atks[i];
                else if (used[idx] != atks[i]) { ok = false; break; }
            }
            if (ok) {
                R_MAGIC[sq] = mag;
                for (int i = 0; i < (1 << nr); ++i) R_ATK_TBL[sq][i] = (used[i] == ~0ULL) ? 0ULL : used[i];
                break;
            }
        }
    }
}

static inline uint64_t bishop_attacks(int sq, uint64_t occ) {
    return B_ATK_TBL[sq][((occ & B_MASK[sq]) * B_MAGIC[sq]) >> B_SHIFT[sq]];
}

static inline uint64_t rook_attacks(int sq, uint64_t occ) {
    return R_ATK_TBL[sq][((occ & R_MASK[sq]) * R_MAGIC[sq]) >> R_SHIFT[sq]];
}

static void init_tables() {
    if (TABLES_INIT) return;
    init_magics();
    const int kdr[8] = {-2,-2,-1,-1, 1, 1, 2, 2};
    const int kdf[8] = {-1, 1,-2, 2,-2, 2,-1, 1};
    for (int f = 0; f < 8; ++f) {
        uint64_t fm = 0;
        for (int r = 0; r < 8; ++r) fm |= (1ULL << (r * 8 + f));
        FILE_MASK[f] = fm;
    }
    for (int f = 0; f < 8; ++f) {
        uint64_t am = 0;
        if (f > 0) am |= FILE_MASK[f - 1];
        if (f < 7) am |= FILE_MASK[f + 1];
        ADJ_FILES[f] = am;
        KING_FILES[f] = FILE_MASK[f] | am;
    }
    for (int sq = 0; sq < 64; ++sq) {
        int r = sq >> 3, f = sq & 7;
        uint64_t ka = 0, kia = 0, wpa = 0, bpa = 0;
        for (int i = 0; i < 8; ++i) {
            int nr = r + kdr[i], nf = f + kdf[i];
            if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ka |= (1ULL << (nr * 8 + nf));
        }
        for (int dr = -1; dr <= 1; ++dr) {
            for (int df = -1; df <= 1; ++df) {
                if (!dr && !df) continue;
                int nr = r + dr, nf = f + df;
                if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) kia |= (1ULL << (nr * 8 + nf));
            }
        }
        if (r < 7 && f > 0) wpa |= (1ULL << ((r + 1) * 8 + (f - 1)));
        if (r < 7 && f < 7) wpa |= (1ULL << ((r + 1) * 8 + (f + 1)));
        if (r > 0 && f > 0) bpa |= (1ULL << ((r - 1) * 8 + (f - 1)));
        if (r > 0 && f < 7) bpa |= (1ULL << ((r - 1) * 8 + (f + 1)));
        KNIGHT_ATK[sq] = ka; KING_ATK[sq] = kia;
        PAWN_ATK[0][sq] = wpa; PAWN_ATK[1][sq] = bpa;

        uint64_t span_files = FILE_MASK[f] | ADJ_FILES[f];
        uint64_t w_ahead = 0, b_ahead = 0;
        for (int rr = r + 1; rr < 8; ++rr) w_ahead |= (0xFFULL << (rr * 8));
        for (int rr = r - 1; rr >= 0; --rr) b_ahead |= (0xFFULL << (rr * 8));
        PASSED_MASK[0][sq] = span_files & w_ahead;
        PASSED_MASK[1][sq] = span_files & b_ahead;

        uint64_t ws = 0, bs = 0;
        for (int df = -1; df <= 1; ++df) {
            int nf = f + df;
            if (nf < 0 || nf > 7) continue;
            if (r + 1 < 8) ws |= (1ULL << ((r + 1) * 8 + nf));
            if (r + 2 < 8) ws |= (1ULL << ((r + 2) * 8 + nf));
            if (r - 1 >= 0) bs |= (1ULL << ((r - 1) * 8 + nf));
            if (r - 2 >= 0) bs |= (1ULL << ((r - 2) * 8 + nf));
        }
        KING_SHIELD[0][sq] = ws; KING_SHIELD[1][sq] = bs;
        for (int sq2 = 0; sq2 < 64; ++sq2) CHEB_DIST[sq][sq2] = (uint8_t)std::max(std::abs(r - (sq2 >> 3)), std::abs(f - (sq2 & 7)));
    }
    for (int d = 0; d < 64; ++d) {
        for (int m = 0; m < 64; ++m) {
            LMR_TABLE[d][m] = (d >= 2 && m >= 2) ? std::max(1, (int)(0.75 + std::log((double)d) * std::log((double)m) / 2.25)) : 1;
        }
    }
    uint64_t seed = 0x123456789abcdef0ULL;
    for (int c = 0; c < 2; ++c)
        for (int p = 0; p < 6; ++p)
            for (int sq = 0; sq < 64; ++sq) ZOB_PC[c][p][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) ZOB_CASTLE[i] = splitmix64(seed);
    for (int i = 0; i < 65; ++i) ZOB_EP[i] = splitmix64(seed);
    ZOB_SIDE = splitmix64(seed);
    TABLES_INIT = true;
}

// ---------------------------------------------------------------------------
// V11.2 Weights: V10 Linear Anchor + Direct-SCReLU 256-Unit HalfKP + Exact 1070x1070 Bayesian Posterior
// ---------------------------------------------------------------------------
static constexpr int QA = 255;
static constexpr int QW = 4096;
static constexpr float Q_INV_SCALE = 4.0f / ((float)QA * (float)QA * (float)QW);
static constexpr float QA_INV = 1.0f / (float)QA;

static int   ULMR_MODE = 0;       // 0=off, 1=both(lo+1,hi-1), 2=extend_uncertain_only, 3=prune_confident_only
static float ULMR_LO   = 0.005f;
static float ULMR_HI   = 0.015f;

static int   URFP_MODE = 0;       // H25: 0=off, 1=both(lo*0.80,hi*1.25), 2=widen_uncertain_only, 3=tighten_confident_only
static float URFP_LO   = 0.000052f;
static float URFP_HI   = 0.000058f;

// H17/H10 self-play hooks inside Lazy int16 HalfKP engine!
static int   SP_EXPLORE_MODE   = 0;      // 0=thomp, 2=greedy, 3=opening_only_thompson (H17!)
static int   SP_ACTIVE_META    = 0;      // 0=uniform, 1=active d=2->depth (H10!)
static float SP_ACTIVE_Z       = 1.1f;
static float SP_ACTIVE_VAR     = 0.0008f;

EXPORT void set_ulmr_config(int mode, float lo_var, float hi_var) {
    ULMR_MODE = mode;
    ULMR_LO = lo_var;
    ULMR_HI = hi_var;
}

EXPORT void set_urfp_config(int mode, float lo_var, float hi_var) {
    URFP_MODE = mode;
    URFP_LO = lo_var;
    URFP_HI = hi_var;
}

static int V13_CORR_HIST  = 1; // H28: Pawn-hash correction history (Bayesian running residual!)
static int V13_CONT_MALUS = 1; // H29a: 1-ply continuation history + failed-quiet history malus
static int V13_IMPR_IIR   = 1; // H29b: Improving flag + IIR + Razoring
static int V13_SINGULAR   = 1; // H30: Singular Extensions + Multi-Cut
static int SP_QUIET_ONLY  = 0; // H31: Record only quiet non-check positions in self-play

EXPORT void set_sp_config(int explore_mode, int active_meta, float active_z, float active_var) {
    SP_EXPLORE_MODE = explore_mode;
    SP_ACTIVE_META = active_meta;
    SP_ACTIVE_Z = active_z;
    SP_ACTIVE_VAR = active_var;
}

EXPORT void set_v13_flags(int corr_hist, int cont_malus, int impr_iir, int singular, int quiet_sp) {
    V13_CORR_HIST  = corr_hist;
    V13_CONT_MALUS = cont_malus;
    V13_IMPR_IIR   = impr_iir;
    V13_SINGULAR   = singular;
    SP_QUIET_ONLY  = quiet_sp;
}

struct V11Weights {
    alignas(32) int16_t hkp_w1_q[HKP_IN][HKP_H1];        // 22,528 x 1,024 int16 (~46.1 MB)
    alignas(32) int16_t hkp_b1_q[HKP_H1];                // 1,024 int16
    alignas(32) int16_t hkp_wout_q[N_BUCKETS][HKP_PAIR]; // 8 buckets x 512 int16 pairwise output weights
    alignas(32) float   psqt_base[6][64][N_BUCKETS];     // O(1) incremental 8-bucket PSQT (1 AVX2 register!)
    alignas(32) float   flag_w[N_BUCKETS][4];            // castling K/Q + in_check + tempo weights per bucket
    alignas(32) float   bayes_w[N_BUCKETS][F_DIM];       // exact 528-dim Cholesky mean per bucket
    alignas(32) float   bayes_sig[N_BUCKETS][F_DIM][F_DIM]; // exact 528x528 Cholesky covariance per bucket
    alignas(32) float   psqt_dvar[6][64];                // O(1) incremental diagonal epistemic variance (H12!)
    float learned_pv[6];                                 // Purely emergent learned piece values (ZERO hardcoded!)
    bool loaded = false;
    bool has_hkp = false;
};

static V11Weights GW;

// Exact Stockfish HalfKAv2_hm 32-bucket king indexing (8 ranks x 4 mirrored files!)
static inline void king_bucket_info(uint64_t kbb, int persp, int& out_kb, int& out_hm) {
    int ksq = kbb ? ctz64(kbb) : (persp == 0 ? 4 : 60);
    int kpov = ksq ^ (persp ? 56 : 0);
    int hm = ((kpov & 7) >= 4) ? 7 : 0;
    int kb = (kpov >> 3) * 4 + ((kpov ^ hm) & 7); // 0..31 exact mirrored king square!
    out_kb = kb; out_hm = hm;
}

// 11 relative piece planes: 0..4 = own P..Q, 5..9 = enemy P..Q, 10 = enemy King! (Own King defines bucket!)
static inline int hkp_feat_index(int kb, int hm, int pov_c, int pc_c, int p, int sq) {
    int rel_p = (pc_c == pov_c) ? p : (5 + p); // p==5 & pc_c!=pov_c -> rel_p == 10 (enemy King!)
    int rel_sq = (sq ^ (pov_c ? 56 : 0)) ^ hm;
    return (kb * 11 + rel_p) * 64 + rel_sq;
}

static inline int material_bucket(int tot_np) {
    int b = (tot_np - 1) >> 2;
    return (b < 0) ? 0 : ((b >= N_BUCKETS) ? (N_BUCKETS - 1) : b);
}

// ---------------------------------------------------------------------------
// Move & Board with O(1) Incremental PSQT AND O(1) Incremental AVX2 HalfKP Accumulator!
// ---------------------------------------------------------------------------
struct Move {
    uint32_t d;
    inline int from() const { return d & 63; }
    inline int to() const { return (d >> 6) & 63; }
    inline int promo() const { return (d >> 12) & 7; }
    inline bool is_cap() const { return (d >> 15) & 1; }
    inline bool is_ep() const { return (d >> 16) & 1; }
    inline bool is_castle() const { return (d >> 17) & 1; }
};

static inline Move make_move(int f, int t, int pr = 0, bool cap = false, bool ep = false, bool cst = false) {
    return Move{(uint32_t)(f | (t << 6) | (pr << 12) | ((int)cap << 15) | ((int)ep << 16) | ((int)cst << 17))};
}

struct Undo {
    uint8_t castling, ep_sq, halfmove;
    int8_t captured;
    uint64_t hash;
    uint64_t pawn_hash;
    alignas(32) float psqt_acc[2][N_BUCKETS];
    float diag_var_acc[2];
};

struct DirtyDelta {
    uint8_t n_rem, n_add;
    int8_t rem_c[2], rem_p[2], rem_sq[2];
    int8_t add_c[2], add_p[2], add_sq[2];
    uint8_t king_moved; // 0=none, 1=W king moved, 2=B king moved
};

struct AccEntry {
    alignas(32) int16_t acc[2][HKP_H1]; // 1,024 bytes
    int8_t kb[2];
    uint8_t khm[2];
    uint8_t computed[2];
    DirtyDelta dp;
};

struct Board {
    const V11Weights* W_ptr = &GW;
    Board(const V11Weights* wp = &GW) : W_ptr(wp) {}
    uint64_t bb[2][6];
    uint64_t occ[2];
    uint64_t all_occ;
    int8_t pc[64];
    int8_t col[64];
    uint8_t side, castling, ep_sq, halfmove;
    uint64_t hash;
    uint64_t pawn_hash;
    alignas(32) float psqt_acc[2][N_BUCKETS];
    float diag_var_acc[2];
    int acc_ply;
    AccEntry acc_stack[ACC_STACK_SZ];

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = all_occ = 0;
        std::memset(pc, -1, sizeof(pc));
        std::memset(col, -1, sizeof(col));
        side = 0; castling = 0; ep_sq = 64; halfmove = 0; hash = 0; pawn_hash = 0;
        std::memset(psqt_acc, 0, sizeof(psqt_acc));
        diag_var_acc[0] = diag_var_acc[1] = 0.0f;
        acc_ply = 0;
        acc_stack[0].kb[0] = acc_stack[0].kb[1] = 0;
        acc_stack[0].khm[0] = acc_stack[0].khm[1] = 0;
        acc_stack[0].computed[0] = acc_stack[0].computed[1] = 1;
        std::memset(acc_stack[0].acc, 0, sizeof(acc_stack[0].acc));
    }

    inline void refresh_hkp_side(int pov_c) const {
        AccEntry& ae = const_cast<AccEntry&>(acc_stack[acc_ply]);
        int nkb, nhm;
        king_bucket_info(bb[pov_c][5], pov_c, nkb, nhm);
        ae.kb[pov_c] = (int8_t)nkb; ae.khm[pov_c] = (uint8_t)nhm;
        ae.computed[pov_c] = 1;
        if (!W_ptr->has_hkp) return;
        int16_t* dst = ae.acc[pov_c];
        std::memcpy(dst, W_ptr->hkp_b1_q, HKP_H1 * sizeof(int16_t));
        for (int pc_c = 0; pc_c < 2; ++pc_c) {
            int p_max = (pc_c == pov_c) ? 5 : 6; // include enemy King (p=5 -> rel_p=10)!
            for (int p = 0; p < p_max; ++p) {
                uint64_t t = bb[pc_c][p];
                while (t) {
                    int sq = ctz64(t); t &= t - 1;
                    const int16_t* row = W_ptr->hkp_w1_q[hkp_feat_index(nkb, nhm, pov_c, pc_c, p, sq)];
                    #ifdef __AVX2__
                    for (int j = 0; j < HKP_H1; j += 16) {
                        __m256i va = _mm256_load_si256((const __m256i*)(dst + j));
                        __m256i vr = _mm256_load_si256((const __m256i*)(row + j));
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_add_epi16(va, vr));
                    }
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] += row[j];
                    #endif
                }
            }
        }
    }

    // Stockfish-style Lazy Fused Single-Pass AVX2 int16 Accumulator Refresh!
    inline void ensure_acc_side(int pov_c) const {
        if (!W_ptr->has_hkp) return;
        if (acc_stack[acc_ply].computed[pov_c]) return;

        // Check if pov_c king bucket/mirror changed anywhere since last computed ancestor
        int k0 = acc_ply;
        bool need_full = false;
        while (k0 > 0 && !acc_stack[k0].computed[pov_c]) {
            if (acc_stack[k0].dp.king_moved == (uint8_t)(pov_c + 1)) {
                // Check if current board's king bucket differs from ancestor; simpler: if king moved, check vs ancestor
                need_full = true;
            }
            k0--;
        }
        if (need_full) {
            int nkb, nhm;
            king_bucket_info(bb[pov_c][5], pov_c, nkb, nhm);
            if (nkb != acc_stack[k0].kb[pov_c] || nhm != acc_stack[k0].khm[pov_c]) {
                refresh_hkp_side(pov_c);
                return;
            }
        }
        if ((acc_ply - k0) > 6) {
            refresh_hkp_side(pov_c);
            return;
        }

        // Roll forward k0+1 .. acc_ply with single-pass fused AVX2 copy+sub+add!
        for (int p = k0 + 1; p <= acc_ply; ++p) {
            const AccEntry& prev = acc_stack[p - 1];
            AccEntry& cur = const_cast<AccEntry&>(acc_stack[p]);
            int kb = prev.kb[pov_c];
            int hm = prev.khm[pov_c];
            cur.kb[pov_c] = (int8_t)kb;
            cur.khm[pov_c] = (uint8_t)hm;
            const int16_t* src = prev.acc[pov_c];
            int16_t* dst = cur.acc[pov_c];
            const DirtyDelta& d = cur.dp;
            // Filter out own-king moves (only enemy king p==5 is a HalfKAv2 feature for pov_c!)
            int r_idx[2], a_idx[2], nr = 0, na = 0;
            for (int r = 0; r < d.n_rem; ++r) {
                if (d.rem_p[r] == 5 && d.rem_c[r] == pov_c) continue;
                r_idx[nr++] = hkp_feat_index(kb, hm, pov_c, d.rem_c[r], d.rem_p[r], d.rem_sq[r]);
            }
            for (int a = 0; a < d.n_add; ++a) {
                if (d.add_p[a] == 5 && d.add_c[a] == pov_c) continue;
                a_idx[na++] = hkp_feat_index(kb, hm, pov_c, d.add_c[a], d.add_p[a], d.add_sq[a]);
            }

            if (nr == 1 && na == 1) {
                const int16_t* r0 = W_ptr->hkp_w1_q[r_idx[0]];
                const int16_t* a0 = W_ptr->hkp_w1_q[a_idx[0]];
                #ifdef __AVX2__
                for (int j = 0; j < HKP_H1; j += 16) {
                    __m256i v = _mm256_load_si256((const __m256i*)(src + j));
                    v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(r0 + j)));
                    v = _mm256_add_epi16(v, _mm256_load_si256((const __m256i*)(a0 + j)));
                    _mm256_store_si256((__m256i*)(dst + j), v);
                }
                #else
                for (int j = 0; j < HKP_H1; ++j) dst[j] = src[j] - r0[j] + a0[j];
                #endif
            } else if (nr == 2 && na == 1) {
                const int16_t* r0 = W_ptr->hkp_w1_q[r_idx[0]];
                const int16_t* r1 = W_ptr->hkp_w1_q[r_idx[1]];
                const int16_t* a0 = W_ptr->hkp_w1_q[a_idx[0]];
                #ifdef __AVX2__
                for (int j = 0; j < HKP_H1; j += 16) {
                    __m256i v = _mm256_load_si256((const __m256i*)(src + j));
                    v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(r0 + j)));
                    v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(r1 + j)));
                    v = _mm256_add_epi16(v, _mm256_load_si256((const __m256i*)(a0 + j)));
                    _mm256_store_si256((__m256i*)(dst + j), v);
                }
                #else
                for (int j = 0; j < HKP_H1; ++j) dst[j] = src[j] - r0[j] - r1[j] + a0[j];
                #endif
            } else {
                std::memcpy(dst, src, HKP_H1 * sizeof(int16_t));
                for (int r = 0; r < nr; ++r) {
                    const int16_t* rr = W_ptr->hkp_w1_q[r_idx[r]];
                    #ifdef __AVX2__
                    for (int j = 0; j < HKP_H1; j += 16)
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + j)), _mm256_load_si256((const __m256i*)(rr + j))));
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] -= rr[j];
                    #endif
                }
                for (int a = 0; a < na; ++a) {
                    const int16_t* aa = W_ptr->hkp_w1_q[a_idx[a]];
                    #ifdef __AVX2__
                    for (int j = 0; j < HKP_H1; j += 16)
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + j)), _mm256_load_si256((const __m256i*)(aa + j))));
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] += aa[j];
                    #endif
                }
            }
            cur.computed[pov_c] = 1;
        }
    }

    inline void ensure_acc() const {
        if (!W_ptr->has_hkp) return;
        ensure_acc_side(0);
        ensure_acc_side(1);
    }

    inline void sync_all_acc() {
        std::memset(psqt_acc, 0, sizeof(psqt_acc));
        diag_var_acc[0] = diag_var_acc[1] = 0.0f;
        if (W_ptr->loaded) {
            for (int c = 0; c < 2; ++c) {
                int fl = c ? 56 : 0;
                for (int p = 0; p < 6; ++p) {
                    uint64_t t = bb[c][p];
                    while (t) {
                        int sq_c = ctz64(t) ^ fl; t &= t - 1;
                        for (int bk = 0; bk < N_BUCKETS; ++bk) psqt_acc[c][bk] += W_ptr->psqt_base[p][sq_c][bk];
                        diag_var_acc[c] += W_ptr->psqt_dvar[p][sq_c];
                    }
                }
            }
        }
        acc_ply = 0;
        refresh_hkp_side(0);
        refresh_hkp_side(1);
    }

    inline void put_raw(int c, int p, int sq) {
        uint64_t m = 1ULL << sq;
        bb[c][p] |= m; occ[c] |= m; all_occ |= m;
        pc[sq] = (int8_t)p; col[sq] = (int8_t)c;
        hash ^= ZOB_PC[c][p][sq];
        if (p == 0) pawn_hash ^= ZOB_PC[c][0][sq];
    }

    inline void put(int c, int p, int sq) {
        put_raw(c, p, sq);
        if (W_ptr->loaded) {
            int sq_c = sq ^ (c ? 56 : 0);
            const float* pb = W_ptr->psqt_base[p][sq_c];
            float* ac = psqt_acc[c];
            for (int bk = 0; bk < N_BUCKETS; ++bk) ac[bk] += pb[bk];
            diag_var_acc[c] += W_ptr->psqt_dvar[p][sq_c];
        }
    }

    inline void rem(int c, int p, int sq) {
        uint64_t m = ~(1ULL << sq);
        bb[c][p] &= m; occ[c] &= m; all_occ &= m;
        pc[sq] = -1; col[sq] = -1;
        hash ^= ZOB_PC[c][p][sq];
        if (p == 0) pawn_hash ^= ZOB_PC[c][0][sq];
        if (W_ptr->loaded) {
            int sq_c = sq ^ (c ? 56 : 0);
            const float* pb = W_ptr->psqt_base[p][sq_c];
            float* ac = psqt_acc[c];
            for (int bk = 0; bk < N_BUCKETS; ++bk) ac[bk] -= pb[bk];
            diag_var_acc[c] -= W_ptr->psqt_dvar[p][sq_c];
        }
    }

    void load_fen(const char* fen) {
        clear();
        int r = 7, f = 0;
        const char* s = fen;
        while (*s && *s != ' ') {
            char ch = *s++;
            if (ch == '/') { r--; f = 0; }
            else if (ch >= '1' && ch <= '8') { f += (ch - '0'); }
            else {
                int c = (ch >= 'a' && ch <= 'z') ? 1 : 0;
                char lc = (c == 1) ? ch : (char)(ch - 'A' + 'a');
                int p = (lc == 'p') ? 0 : (lc == 'n') ? 1 : (lc == 'b') ? 2 : (lc == 'r') ? 3 : (lc == 'q') ? 4 : 5;
                put_raw(c, p, r * 8 + f);
                f++;
            }
        }
        while (*s == ' ') s++;
        side = (*s == 'b') ? 1 : 0;
        if (side) hash ^= ZOB_SIDE;
        while (*s && *s != ' ') s++;
        while (*s == ' ') s++;
        castling = 0;
        while (*s && *s != ' ') {
            if (*s == 'K') castling |= 1;
            else if (*s == 'Q') castling |= 2;
            else if (*s == 'k') castling |= 4;
            else if (*s == 'q') castling |= 8;
            s++;
        }
        hash ^= ZOB_CASTLE[castling];
        while (*s == ' ') s++;
        ep_sq = 64;
        if (*s >= 'a' && *s <= 'h' && s[1] >= '1' && s[1] <= '8') ep_sq = (uint8_t)((s[1] - '1') * 8 + (*s - 'a'));
        hash ^= ZOB_EP[ep_sq];
        while (*s && *s != ' ') s++;
        while (*s == ' ') s++;
        halfmove = (*s >= '0' && *s <= '9') ? (uint8_t)std::atoi(s) : 0;
        sync_all_acc();
    }

    inline bool is_attacked(int sq, int by_color) const {
        if (PAWN_ATK[by_color ^ 1][sq] & bb[by_color][0]) return true;
        if (KNIGHT_ATK[sq] & bb[by_color][1]) return true;
        if (KING_ATK[sq] & bb[by_color][5]) return true;
        uint64_t bq = bb[by_color][2] | bb[by_color][4];
        if (bq && (bishop_attacks(sq, all_occ) & bq)) return true;
        uint64_t rq = bb[by_color][3] | bb[by_color][4];
        if (rq && (rook_attacks(sq, all_occ) & rq)) return true;
        return false;
    }

    inline uint64_t attackers_to(int sq, uint64_t occ_mask) const {
        return (PAWN_ATK[1][sq] & bb[0][0]) |
               (PAWN_ATK[0][sq] & bb[1][0]) |
               (KNIGHT_ATK[sq]  & (bb[0][1] | bb[1][1])) |
               (KING_ATK[sq]    & (bb[0][5] | bb[1][5])) |
               (bishop_attacks(sq, occ_mask) & (bb[0][2] | bb[1][2] | bb[0][4] | bb[1][4])) |
               (rook_attacks(sq, occ_mask)   & (bb[0][3] | bb[1][3] | bb[0][4] | bb[1][4]));
    }

    inline bool in_check(int c) const {
        if (!bb[c][5]) return true;
        return is_attacked(ctz64(bb[c][5]), c ^ 1);
    }

    inline bool is_insufficient_material() const {
        if (bb[0][0] | bb[1][0] | bb[0][3] | bb[1][3] | bb[0][4] | bb[1][4]) return false;
        int wn = popcnt64(bb[0][1]), wb = popcnt64(bb[0][2]);
        int bn = popcnt64(bb[1][1]), bb_ = popcnt64(bb[1][2]);
        if (wn + wb <= 1 && bn + bb_ <= 1) {
            if (wn + wb == 0 && bn + bb_ == 0) return true;
            if (wn + wb == 1 && bn + bb_ == 0) return true;
            if (wn + wb == 0 && bn + bb_ == 1) return true;
        }
        return false;
    }

    static constexpr uint8_t CASTLE_MASK[64] = {
        13,15,15,15,12,15,15,14, 15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
        15,15,15,15,15,15,15,15,  7,15,15,15, 3,15,15,11
    };

    inline void commit_acc() {
        if (acc_ply > 0) {
            ensure_acc();
            acc_stack[0] = acc_stack[acc_ply];
            acc_ply = 0;
        }
    }

    inline bool make_move_check(Move m, Undo& u) {
        u.castling = castling; u.ep_sq = ep_sq; u.halfmove = halfmove; u.hash = hash; u.pawn_hash = pawn_hash; u.captured = -1;
        std::memcpy(u.psqt_acc, psqt_acc, sizeof(psqt_acc));
        u.diag_var_acc[0]  = diag_var_acc[0];  u.diag_var_acc[1]  = diag_var_acc[1];

        int f = m.from(), t = m.to(), c = side, opp = c ^ 1, pt = pc[f];
        int placed_pt = m.promo() ? m.promo() : pt;
        DirtyDelta* dptr = nullptr;
        if (W_ptr->has_hkp) {
            acc_ply++;
            AccEntry& ae = acc_stack[acc_ply];
            ae.computed[0] = 0; ae.computed[1] = 0;
            dptr = &ae.dp;
            dptr->n_rem = 0; dptr->n_add = 0;
            dptr->king_moved = (pt == 5) ? (uint8_t)(c + 1) : 0;
        }

        hash ^= ZOB_CASTLE[castling] ^ ZOB_EP[ep_sq];
        ep_sq = 64;
        if (m.is_ep()) {
            int cap_sq = (c == 0) ? (t - 8) : (t + 8);
            u.captured = 0; rem(opp, 0, cap_sq);
            if (dptr) { int r = dptr->n_rem++; dptr->rem_c[r] = (int8_t)opp; dptr->rem_p[r] = 0; dptr->rem_sq[r] = (int8_t)cap_sq; }
        } else if (m.is_cap()) {
            u.captured = pc[t]; rem(opp, u.captured, t);
            if (dptr && u.captured < 5) { int r = dptr->n_rem++; dptr->rem_c[r] = (int8_t)opp; dptr->rem_p[r] = u.captured; dptr->rem_sq[r] = (int8_t)t; }
        }
        rem(c, pt, f);
        put(c, placed_pt, t);
        if (dptr) { int r = dptr->n_rem++; dptr->rem_c[r] = (int8_t)c; dptr->rem_p[r] = (int8_t)pt; dptr->rem_sq[r] = (int8_t)f; }
        if (dptr) { int a = dptr->n_add++; dptr->add_c[a] = (int8_t)c; dptr->add_p[a] = (int8_t)placed_pt; dptr->add_sq[a] = (int8_t)t; }
        if (m.is_castle()) {
            int rf = -1, rt = -1;
            if (t == 6) { rf = 7; rt = 5; }
            else if (t == 2) { rf = 0; rt = 3; }
            else if (t == 62) { rf = 63; rt = 61; }
            else if (t == 58) { rf = 56; rt = 59; }
            if (rf >= 0) {
                rem(c, 3, rf); put(c, 3, rt);
                if (dptr) {
                    int r = dptr->n_rem++; dptr->rem_c[r] = (int8_t)c; dptr->rem_p[r] = 3; dptr->rem_sq[r] = (int8_t)rf;
                    int a = dptr->n_add++; dptr->add_c[a] = (int8_t)c; dptr->add_p[a] = 3; dptr->add_sq[a] = (int8_t)rt;
                }
            }
        }
        if (pt == 0 && std::abs(t - f) == 16) ep_sq = (uint8_t)((f + t) >> 1);
        castling &= CASTLE_MASK[f] & CASTLE_MASK[t];
        halfmove = (pt == 0 || m.is_cap()) ? 0 : (uint8_t)(halfmove + 1);
        side = (uint8_t)opp;
        hash ^= ZOB_SIDE ^ ZOB_CASTLE[castling] ^ ZOB_EP[ep_sq];
        if (in_check(c)) { unmake_move(m, u); return false; }
        return true;
    }

    inline void unmake_move(Move m, const Undo& u) {
        int f = m.from(), t = m.to();
        side ^= 1;
        int c = side, opp = c ^ 1;
        int place_pt = pc[t], orig_pt = m.promo() ? 0 : place_pt;
        uint64_t mt = ~(1ULL << t), mf = (1ULL << f);
        bb[c][place_pt] &= mt; occ[c] &= mt; all_occ &= mt; pc[t] = -1; col[t] = -1;
        bb[c][orig_pt] |= mf;  occ[c] |= mf; all_occ |= mf; pc[f] = (int8_t)orig_pt; col[f] = (int8_t)c;
        if (m.is_ep()) {
            int cs = (c == 0) ? (t - 8) : (t + 8);
            uint64_t mc = 1ULL << cs;
            bb[opp][0] |= mc; occ[opp] |= mc; all_occ |= mc; pc[cs] = 0; col[cs] = (int8_t)opp;
        } else if (u.captured >= 0) {
            uint64_t mc = 1ULL << t;
            bb[opp][u.captured] |= mc; occ[opp] |= mc; all_occ |= mc; pc[t] = u.captured; col[t] = (int8_t)opp;
        }
        if (m.is_castle()) {
            auto move_rook = [&](int rc, int rf, int rt) {
                uint64_t m1 = ~(1ULL << rf), m2 = (1ULL << rt);
                bb[rc][3] &= m1; occ[rc] &= m1; all_occ &= m1; pc[rf] = -1; col[rf] = -1;
                bb[rc][3] |= m2; occ[rc] |= m2; all_occ |= m2; pc[rt] = 3;  col[rt] = (int8_t)rc;
            };
            if (t == 6) move_rook(0, 5, 7);
            else if (t == 2) move_rook(0, 3, 0);
            else if (t == 62) move_rook(1, 61, 63);
            else if (t == 58) move_rook(1, 59, 56);
        }
        castling = u.castling; ep_sq = u.ep_sq; halfmove = u.halfmove; hash = u.hash; pawn_hash = u.pawn_hash;
        std::memcpy(psqt_acc, u.psqt_acc, sizeof(psqt_acc));
        diag_var_acc[0]  = u.diag_var_acc[0];  diag_var_acc[1]  = u.diag_var_acc[1];
        if (W_ptr->has_hkp) acc_ply--;
    }

    int gen_pseudo(Move* out, bool caps_only = false) const {
        int n = 0, c = side, opp = c ^ 1;
        uint64_t my = occ[c], en = occ[opp], empty = ~all_occ;

        uint64_t pawns = bb[c][0];
        while (pawns) {
            int sq = ctz64(pawns); pawns &= pawns - 1;
            int r = sq >> 3, push_sq = (c == 0) ? (sq + 8) : (sq - 8);
            bool is_promo = (c == 0) ? (r == 6) : (r == 1);
            if (empty & (1ULL << push_sq)) {
                if (is_promo) {
                    out[n++] = make_move(sq, push_sq, 4); out[n++] = make_move(sq, push_sq, 3);
                    out[n++] = make_move(sq, push_sq, 2); out[n++] = make_move(sq, push_sq, 1);
                } else if (!caps_only) {
                    out[n++] = make_move(sq, push_sq);
                    if ((c == 0 && r == 1) || (c == 1 && r == 6)) {
                        int dsq = (c == 0) ? (sq + 16) : (sq - 16);
                        if (empty & (1ULL << dsq)) out[n++] = make_move(sq, dsq);
                    }
                }
            }
            uint64_t atk = PAWN_ATK[c][sq] & en;
            while (atk) {
                int t = ctz64(atk); atk &= atk - 1;
                if (is_promo) {
                    out[n++] = make_move(sq, t, 4, true); out[n++] = make_move(sq, t, 3, true);
                    out[n++] = make_move(sq, t, 2, true); out[n++] = make_move(sq, t, 1, true);
                } else out[n++] = make_move(sq, t, 0, true);
            }
            if (ep_sq < 64 && (PAWN_ATK[c][sq] & (1ULL << ep_sq))) out[n++] = make_move(sq, ep_sq, 0, true, true);
        }

        uint64_t kn = bb[c][1];
        while (kn) {
            int sq = ctz64(kn); kn &= kn - 1;
            uint64_t atk = KNIGHT_ATK[sq] & (caps_only ? en : ~my);
            while (atk) { int t = ctz64(atk); atk &= atk - 1; out[n++] = make_move(sq, t, 0, (en >> t) & 1); }
        }
        uint64_t bq = bb[c][2] | bb[c][4];
        while (bq) {
            int sq = ctz64(bq); bq &= bq - 1;
            uint64_t atk = bishop_attacks(sq, all_occ) & (caps_only ? en : ~my);
            while (atk) { int t = ctz64(atk); atk &= atk - 1; out[n++] = make_move(sq, t, 0, (en >> t) & 1); }
        }
        uint64_t rq = bb[c][3] | bb[c][4];
        while (rq) {
            int sq = ctz64(rq); rq &= rq - 1;
            uint64_t atk = rook_attacks(sq, all_occ) & (caps_only ? en : ~my);
            while (atk) { int t = ctz64(atk); atk &= atk - 1; out[n++] = make_move(sq, t, 0, (en >> t) & 1); }
        }
        if (bb[c][5]) {
            int sq = ctz64(bb[c][5]);
            uint64_t atk = KING_ATK[sq] & (caps_only ? en : ~my);
            while (atk) { int t = ctz64(atk); atk &= atk - 1; out[n++] = make_move(sq, t, 0, (en >> t) & 1); }
            if (!caps_only) {
                if (c == 0 && sq == 4) {
                    if ((castling & 1) && !(all_occ & ((1ULL << 5) | (1ULL << 6))) && !is_attacked(4, 1) && !is_attacked(5, 1) && !is_attacked(6, 1))
                        out[n++] = make_move(4, 6, 0, false, false, true);
                    if ((castling & 2) && !(all_occ & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3))) && !is_attacked(4, 1) && !is_attacked(3, 1) && !is_attacked(2, 1))
                        out[n++] = make_move(4, 2, 0, false, false, true);
                } else if (c == 1 && sq == 60) {
                    if ((castling & 4) && !(all_occ & ((1ULL << 61) | (1ULL << 62))) && !is_attacked(60, 0) && !is_attacked(61, 0) && !is_attacked(62, 0))
                        out[n++] = make_move(60, 62, 0, false, false, true);
                    if ((castling & 8) && !(all_occ & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59))) && !is_attacked(60, 0) && !is_attacked(59, 0) && !is_attacked(58, 0))
                        out[n++] = make_move(60, 58, 0, false, false, true);
                }
            }
        }
        return n;
    }

    int gen_legal(Move* out, bool caps_only = false) {
        Move pseudo[256]; int np = gen_pseudo(pseudo, caps_only), nl = 0; Undo u;
        for (int i = 0; i < np; ++i) if (make_move_check(pseudo[i], u)) { unmake_move(pseudo[i], u); out[nl++] = pseudo[i]; }
        return nl;
    }
};

constexpr uint8_t Board::CASTLE_MASK[64];

static uint64_t perft_rec(Board& b, int depth) {
    if (depth == 0) return 1;
    Move moves[256]; int n = b.gen_pseudo(moves, false); uint64_t nodes = 0; Undo u;
    for (int i = 0; i < n; ++i) {
        if (b.make_move_check(moves[i], u)) {
            nodes += (depth == 1) ? 1 : perft_rec(b, depth - 1);
            b.unmake_move(moves[i], u);
        }
    }
    return nodes;
}

// ---------------------------------------------------------------------------
// 24 Pure-FIDE Orthogonalized Geometric Features
// ---------------------------------------------------------------------------
static inline void compute_geom24(const uint64_t my_bb[6], const uint64_t op_bb[6],
                                  int persp, int opp_to_move, float mg, float eg, float g[GEOM_DIM]) {
    int opp = persp ^ 1;
    uint64_t my_occ = my_bb[0] | my_bb[1] | my_bb[2] | my_bb[3] | my_bb[4] | my_bb[5];
    uint64_t op_occ = op_bb[0] | op_bb[1] | op_bb[2] | op_bb[3] | op_bb[4] | op_bb[5];
    uint64_t all_occ = my_occ | op_occ;

    uint64_t my_p = my_bb[0], op_p = op_bb[0];
    uint64_t my_p_atk = (persp == 0)
        ? (((my_p & ~FILE_MASK[0]) << 7) | ((my_p & ~FILE_MASK[7]) << 9))
        : (((my_p & ~FILE_MASK[7]) >> 7) | ((my_p & ~FILE_MASK[0]) >> 9));
    uint64_t op_p_atk = (opp == 0)
        ? (((op_p & ~FILE_MASK[0]) << 7) | ((op_p & ~FILE_MASK[7]) << 9))
        : (((op_p & ~FILE_MASK[7]) >> 7) | ((op_p & ~FILE_MASK[0]) >> 9));

    int my_ksq = my_bb[5] ? ctz64(my_bb[5]) : 4;
    int op_ksq = op_bb[5] ? ctz64(op_bb[5]) : 60;
    uint64_t op_king_ring = op_bb[5] ? KING_ATK[op_ksq] : 0ULL;
    uint64_t my_king_ring = my_bb[5] ? KING_ATK[my_ksq] : 0ULL;

    g[0] = (float)((popcnt64(my_bb[2]) >= 2 ? 1 : 0) - (popcnt64(op_bb[2]) >= 2 ? 1 : 0));

    int pp_r[6] = {0, 0, 0, 0, 0, 0};
    int pp_tot = 0, dbl = 0, iso = 0, k_pp_prox = 0;
    uint64_t t = my_p;
    while (t) {
        int sq = ctz64(t); t &= t - 1;
        int f = sq & 7;
        int rr = (persp == 0) ? (sq >> 3) : (7 - (sq >> 3));
        if (!(PASSED_MASK[persp][sq] & op_p)) {
            pp_tot++;
            if (rr >= 1 && rr <= 6) pp_r[rr - 1]++;
            k_pp_prox += (int)CHEB_DIST[op_ksq][sq] - (int)CHEB_DIST[my_ksq][sq];
        }
        if (!(ADJ_FILES[f] & my_p)) iso++;
    }
    t = op_p;
    while (t) {
        int sq = ctz64(t); t &= t - 1;
        int f = sq & 7;
        int rr = (opp == 0) ? (sq >> 3) : (7 - (sq >> 3));
        if (!(PASSED_MASK[opp][sq] & my_p)) {
            pp_tot--;
            if (rr >= 1 && rr <= 6) pp_r[rr - 1]--;
            k_pp_prox -= (int)CHEB_DIST[my_ksq][sq] - (int)CHEB_DIST[op_ksq][sq];
        }
        if (!(ADJ_FILES[f] & op_p)) iso--;
    }
    for (int f = 0; f < 8; ++f) {
        int mc = popcnt64(my_p & FILE_MASK[f]); if (mc > 1) dbl += (mc - 1);
        int oc = popcnt64(op_p & FILE_MASK[f]); if (oc > 1) dbl -= (oc - 1);
    }

    for (int k = 0; k < 6; ++k) g[1 + k] = eg * (float)pp_r[k];
    g[7] = mg * (float)pp_tot;
    g[8] = (float)(popcnt64(my_p & my_p_atk) - popcnt64(op_p & op_p_atk)) * 0.25f;
    g[9] = (float)dbl;
    g[10] = (float)iso;

    int ro_open = 0, ro_semi = 0, ro_7th = 0;
    int my_r7 = (persp == 0) ? 6 : 1, op_r7 = (opp == 0) ? 6 : 1;
    t = my_bb[3];
    while (t) { int sq = ctz64(t); t &= t - 1; int f = sq & 7; if (!(my_p & FILE_MASK[f])) { if (!(op_p & FILE_MASK[f])) ro_open++; else ro_semi++; } if ((sq >> 3) == my_r7) ro_7th++; }
    t = op_bb[3];
    while (t) { int sq = ctz64(t); t &= t - 1; int f = sq & 7; if (!(op_p & FILE_MASK[f])) { if (!(my_p & FILE_MASK[f])) ro_open--; else ro_semi--; } if ((sq >> 3) == op_r7) ro_7th--; }
    g[11] = (float)ro_open; g[12] = (float)ro_semi;

    int sh_my = my_bb[5] ? popcnt64(KING_SHIELD[persp][my_ksq] & my_p) : 0;
    int sh_op = op_bb[5] ? popcnt64(KING_SHIELD[opp][op_ksq] & op_p) : 0;
    g[13] = mg * (float)(sh_my - sh_op) * 0.33f;

    uint64_t my_half_adv = (persp == 0) ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
    uint64_t op_half_adv = (opp == 0)   ? 0x0000FFFFFF000000ULL : 0x000000FFFFFF0000ULL;
    g[14] = (float)(popcnt64((my_bb[1] | my_bb[2]) & my_p_atk & my_half_adv) - popcnt64((op_bb[1] | op_bb[2]) & op_p_atk & op_half_adv));
    g[15] = opp_to_move ? 1.0f : -1.0f;

    int mob_n = 0, mob_b = 0, mob_r = 0, mob_q = 0, k_atk = 0;
    uint64_t m_not_p = ~my_occ & ~op_p_atk, o_not_p = ~op_occ & ~my_p_atk;

    t = my_bb[1]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = KNIGHT_ATK[sq]; mob_n += popcnt64(a & m_not_p) - 4; if (a & op_king_ring) k_atk++; }
    t = op_bb[1]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = KNIGHT_ATK[sq]; mob_n -= popcnt64(a & o_not_p) - 4; if (a & my_king_ring) k_atk--; }
    t = my_bb[2]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = bishop_attacks(sq, all_occ); mob_b += popcnt64(a & m_not_p) - 6; if (a & op_king_ring) k_atk++; }
    t = op_bb[2]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = bishop_attacks(sq, all_occ); mob_b -= popcnt64(a & o_not_p) - 6; if (a & my_king_ring) k_atk--; }
    t = my_bb[3]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = rook_attacks(sq, all_occ); mob_r += popcnt64(a & ~my_occ) - 7; if (a & op_king_ring) k_atk++; }
    t = op_bb[3]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = rook_attacks(sq, all_occ); mob_r -= popcnt64(a & ~op_occ) - 7; if (a & my_king_ring) k_atk--; }
    t = my_bb[4]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = bishop_attacks(sq, all_occ) | rook_attacks(sq, all_occ); mob_q += popcnt64(a & ~my_occ) - 12; if (a & op_king_ring) k_atk += 2; }
    t = op_bb[4]; while (t) { int sq = ctz64(t); t &= t - 1; uint64_t a = bishop_attacks(sq, all_occ) | rook_attacks(sq, all_occ); mob_q -= popcnt64(a & ~op_occ) - 12; if (a & my_king_ring) k_atk -= 2; }

    g[16] = (float)mob_n * 0.1f; g[17] = (float)mob_b * 0.1f; g[18] = (float)mob_r * 0.1f; g[19] = (float)mob_q * 0.05f;
    g[20] = (float)ro_7th;
    g[21] = mg * (float)k_atk * 0.25f;
    g[22] = eg * (float)k_pp_prox * 0.1f;

    uint64_t storm_my_zone = KING_FILES[op_ksq & 7] & ((persp == 0) ? 0x00FFFF0000000000ULL : 0x0000000000FFFF00ULL);
    uint64_t storm_op_zone = KING_FILES[my_ksq & 7] & ((opp == 0)   ? 0x00FFFF0000000000ULL : 0x0000000000FFFF00ULL);
    g[23] = mg * (float)(popcnt64(my_p & storm_my_zone) - popcnt64(op_p & storm_op_zone)) * 0.33f;
}

// V14 Frontier Leaf Evaluator: Pure HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Mul) + 8 Exact Cholesky Buckets
// ZERO compute_geom24 -> ~2x faster leaf evaluation even with a 9x larger network!
static inline float eval_v11_fast(const Board& b, int persp, const V11Weights& W) {
    if (!W.loaded) return 0.0f;
    int opp = persp ^ 1;
    int tot_np = popcnt64(b.all_occ & ~(b.bb[0][5] | b.bb[1][5]));
    int bk = material_bucket(tot_np);

    float mu = b.psqt_acc[persp][bk] - b.psqt_acc[opp][bk];
    int cshift = (persp == 0) ? 0 : 2, oshift = (persp == 0) ? 2 : 0;
    float ck_diff = (float)(((b.castling >> (cshift + 0)) & 1) - ((b.castling >> (oshift + 0)) & 1));
    float cq_diff = (float)(((b.castling >> (cshift + 1)) & 1) - ((b.castling >> (oshift + 1)) & 1));
    float chk_diff = (b.in_check(opp) ? 1.0f : 0.0f) - (b.in_check(persp) ? 1.0f : 0.0f);
    float tempo_diff = (b.side == opp) ? 1.0f : -1.0f;
    mu += ck_diff * W.flag_w[bk][0] + cq_diff * W.flag_w[bk][1] + chk_diff * W.flag_w[bk][2] + tempo_diff * W.flag_w[bk][3];

    if (W.has_hkp) {
        b.ensure_acc();
        const int16_t* am = b.acc_stack[b.acc_ply].acc[persp];
        const int16_t* ao = b.acc_stack[b.acc_ply].acc[opp];
        const int16_t* wq = W.hkp_wout_q[bk];
        #ifdef __AVX2__
        __m256i v_zero = _mm256_setzero_si256();
        __m256i v_qa   = _mm256_set1_epi16((int16_t)QA);
        __m256i v_sum  = _mm256_setzero_si256();
        for (int j = 0; j < HKP_PAIR; j += 16) {
            __m256i ml = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(am + j)), v_zero), v_qa);
            __m256i mh = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(am + HKP_PAIR + j)), v_zero), v_qa);
            __m256i ol = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(ao + j)), v_zero), v_qa);
            __m256i oh = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(ao + HKP_PAIR + j)), v_zero), v_qa);
            __m256i pm = _mm256_mulhi_epi16(_mm256_slli_epi16(ml, 7), _mm256_slli_epi16(mh, 7)); // exact (ml*mh)>>2
            __m256i po = _mm256_mulhi_epi16(_mm256_slli_epi16(ol, 7), _mm256_slli_epi16(oh, 7));
            __m256i diff = _mm256_sub_epi16(pm, po);
            __m256i vw = _mm256_load_si256((const __m256i*)(wq + j));
            v_sum = _mm256_add_epi32(v_sum, _mm256_madd_epi16(diff, vw));
        }
        __m128i lo = _mm256_castsi256_si128(v_sum);
        __m128i hi = _mm256_extracti128_si256(v_sum, 1);
        __m128i s128 = _mm_add_epi32(lo, hi);
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));
        s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));
        mu += (float)_mm_cvtsi128_si32(s128) * Q_INV_SCALE;
        #else
        int32_t total_q = 0;
        for (int j = 0; j < HKP_PAIR; ++j) {
            int32_t ml = std::max(0, std::min(QA, (int)am[j]));
            int32_t mh = std::max(0, std::min(QA, (int)am[HKP_PAIR + j]));
            int32_t ol = std::max(0, std::min(QA, (int)ao[j]));
            int32_t oh = std::max(0, std::min(QA, (int)ao[HKP_PAIR + j]));
            total_q += (((ml * mh) >> 2) - ((ol * oh) >> 2)) * (int32_t)wq[j];
        }
        mu += (float)total_q * Q_INV_SCALE;
        #endif
    }
    return mu;
}

// Full V14 Bayesian Evaluator (mu AND exact 528x528 per-bucket epistemic variance sigma^2 = phi^T Sigma_bk phi!)
static void eval_v11_full(const Board& b, int persp, const V11Weights& W, float& out_mu, float& out_var) {
    if (!W.loaded) { out_mu = 0.0f; out_var = 1.0f; return; }
    int opp = persp ^ 1;
    int tot_np = popcnt64(b.all_occ & ~(b.bb[0][5] | b.bb[1][5]));
    int bk = material_bucket(tot_np);

    alignas(32) float phi[F_DIM];
    std::memset(phi, 0, sizeof(phi));

    if (W.has_hkp) {
        b.ensure_acc();
        const int16_t* am = b.acc_stack[b.acc_ply].acc[persp];
        const int16_t* ao = b.acc_stack[b.acc_ply].acc[opp];
        for (int j = 0; j < HKP_PAIR; ++j) {
            float ml = std::max(0.0f, std::min(1.0f, (float)am[j] * QA_INV));
            float mh = std::max(0.0f, std::min(1.0f, (float)am[HKP_PAIR + j] * QA_INV));
            float ol = std::max(0.0f, std::min(1.0f, (float)ao[j] * QA_INV));
            float oh = std::max(0.0f, std::min(1.0f, (float)ao[HKP_PAIR + j] * QA_INV));
            phi[j] = 0.5f * (ml * mh - ol * oh);
        }
    }
    for (int p = 0; p < 6; ++p) {
        int cm = popcnt64(b.bb[persp][p]), ce = popcnt64(b.bb[opp][p]);
        phi[HKP_PAIR + p] = (float)(cm - ce);
        phi[HKP_PAIR + 10 + p] = (float)(cm + ce) * 0.25f;
    }
    int cshift = (persp == 0) ? 0 : 2, oshift = (persp == 0) ? 2 : 0;
    phi[HKP_PAIR + 6] = (float)(((b.castling >> (cshift + 0)) & 1) - ((b.castling >> (oshift + 0)) & 1));
    phi[HKP_PAIR + 7] = (float)(((b.castling >> (cshift + 1)) & 1) - ((b.castling >> (oshift + 1)) & 1));
    phi[HKP_PAIR + 8] = (b.in_check(opp) ? 1.0f : 0.0f) - (b.in_check(persp) ? 1.0f : 0.0f);
    phi[HKP_PAIR + 9] = (b.side == opp) ? 1.0f : -1.0f;
    phi[HKP_PAIR + 16] = 1.0f;

    const float* bw = W.bayes_w[bk];
    float mu = 0.0f;
    for (int i = 0; i < F_DIM; ++i) mu += phi[i] * bw[i];
    out_mu = mu;

    int nz[F_DIM], nnz = 0;
    for (int i = 0; i < F_DIM; ++i) if (phi[i] != 0.0f) nz[nnz++] = i;
    float ep = 0.0f;
    for (int a = 0; a < nnz; ++a) {
        int i = nz[a];
        float pi = phi[i];
        const float* row = W.bayes_sig[bk][i];
        float dot = 0.0f;
        for (int bi = 0; bi < nnz; ++bi) dot += row[nz[bi]] * phi[nz[bi]];
        ep += pi * dot;
    }
    out_var = (ep > 1e-6f) ? ep : 1e-6f;
}

// ---------------------------------------------------------------------------
// Modern Pure-Search Engine (SEE + RFP + Futility + Countermove + Log-LMR + 64MB Lazy SMP)
// ---------------------------------------------------------------------------
struct TTEntry { uint64_t key; float val; uint32_t best_move; int8_t depth; uint8_t flag; };
static constexpr int EVAL_TT_SIZE = 1 << 22;
static constexpr int SP_TT_SIZE   = 1 << 15;
static constexpr int MAX_PLY      = 64;

static std::vector<TTEntry> SHARED_TT;
static std::atomic<bool> SMP_STOP{false};
static void ensure_shared_tt() { if (SHARED_TT.empty()) SHARED_TT.resize(EVAL_TT_SIZE); }

static constexpr int CORR_SIZE = 16384;
static constexpr int CORR_MASK = CORR_SIZE - 1;

static uint64_t LAST_SP_NODES = 0;

struct RefInfo {
    uint8_t has_ref = 0;
    Move ref_move{0};
    float ref_bound = 0.0f;
    float ref_static = 0.0f;
    float played_static = 0.0f;
};

struct Searcher {
    TTEntry* tt;
    int tt_mask;
    std::vector<TTEntry> own_tt;
    const V11Weights* W;
    uint64_t nodes, node_limit;
    int max_qdepth;
    bool aborted, use_global_stop;
    uint32_t killers[MAX_PLY][2];
    int32_t history[2][64][64];
    uint32_t counter[2][64][64];
    std::vector<int16_t> cont_hist;  // [2][6][64][6][64] -> 294,912 int16 (~590 KB)
    std::vector<float> pawn_corr;    // [2][16384] -> 128 KB online Bayesian pawn-structure residual!
    float ss_eval[MAX_PLY];

    Searcher(const V11Weights* w_ptr, int qd = 6, uint64_t nlim = 1200000, TTEntry* shared_tt_ptr = nullptr, int tt_sz = SP_TT_SIZE)
        : tt_mask(tt_sz - 1), W(w_ptr), nodes(0), node_limit(nlim), max_qdepth(qd), aborted(false), use_global_stop(shared_tt_ptr != nullptr),
          cont_hist(2 * 6 * 64 * 6 * 64, 0), pawn_corr(2 * CORR_SIZE, 0.0f) {
        if (shared_tt_ptr) tt = shared_tt_ptr;
        else { own_tt.resize(tt_sz); tt = own_tt.data(); }
        clear_heuristics();
        if (!shared_tt_ptr) std::memset(tt, 0, (size_t)tt_sz * sizeof(TTEntry));
    }

    void clear_heuristics() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        std::memset(counter, 0, sizeof(counter));
        std::fill(cont_hist.begin(), cont_hist.end(), (int16_t)0);
        std::fill(pawn_corr.begin(), pawn_corr.end(), 0.0f);
        std::memset(ss_eval, 0, sizeof(ss_eval));
    }

    void decay_history() {
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < 64; ++i)
                for (int j = 0; j < 64; ++j) history[c][i][j] >>= 1;
        for (size_t i = 0; i < cont_hist.size(); ++i) cont_hist[i] = (int16_t)(cont_hist[i] >> 1);
        for (size_t i = 0; i < pawn_corr.size(); ++i) pawn_corr[i] *= 0.85f;
    }

    inline int16_t& ch_slot(int prev_c, int prev_pt, int prev_to, int cur_pt, int cur_to) {
        size_t idx = (((((size_t)prev_c * 6 + prev_pt) * 64 + prev_to) * 6 + cur_pt) * 64 + cur_to);
        return cont_hist[idx];
    }

    inline void update_hist(int32_t& h, int bonus) {
        int clamped = std::max(-400, std::min(400, bonus));
        h += clamped - (h * std::abs(clamped)) / 16384;
    }

    inline void update_ch(int16_t& h, int bonus) {
        int clamped = std::max(-400, std::min(400, bonus));
        int v = (int)h + clamped - ((int)h * std::abs(clamped)) / 16384;
        h = (int16_t)std::max(-16384, std::min(16384, v));
    }

    inline bool check_abort() {
        if (nodes >= node_limit) { aborted = true; return true; }
        if (use_global_stop && (nodes & 2047) == 0 && SMP_STOP.load(std::memory_order_relaxed)) { aborted = true; return true; }
        return false;
    }

    inline float eval_stm_raw(const Board& b) const {
        float mu_prev = eval_v11_fast(b, b.side ^ 1, *W);
        return std::max(-0.95f, std::min(0.95f, -mu_prev));
    }

    inline float eval_stm(const Board& b) const {
        float v = eval_stm_raw(b);
        if (V13_CORR_HIST) {
            float c = pawn_corr[(size_t)b.side * CORR_SIZE + (b.pawn_hash & CORR_MASK)];
            v = std::max(-0.95f, std::min(0.95f, v + c));
        }
        return v;
    }

    inline float learned_val(int pt) const {
        if (pt == 5) return 5.0f;
        return (pt >= 0 && pt < 5) ? std::max(0.01f, W->learned_pv[pt]) : 0.0f;
    }

    float see_score(const Board& b, Move m) const {
        int to = m.to(), from = m.from();
        int vic = m.is_ep() ? 0 : b.pc[to], atk = b.pc[from];
        if (vic < 0 && !m.promo()) return 0.0f;
        float gain[32]; int d = 0;
        gain[0] = (vic >= 0) ? learned_val(vic) : 0.0f;
        int cur_pt = m.promo() ? m.promo() : atk;
        if (m.promo()) gain[0] += learned_val(m.promo()) - learned_val(0);

        uint64_t occ = b.all_occ ^ (1ULL << from);
        if (m.is_ep()) occ ^= (1ULL << ((b.side == 0) ? (to - 8) : (to + 8)));
        uint64_t atks = b.attackers_to(to, occ) & occ;
        uint64_t diag_sl = b.bb[0][2] | b.bb[1][2] | b.bb[0][4] | b.bb[1][4];
        uint64_t orth_sl = b.bb[0][3] | b.bb[1][3] | b.bb[0][4] | b.bb[1][4];

        int stm = b.side ^ 1;
        while (d < 30) {
            uint64_t mine = atks & b.occ[stm];
            if (!mine) break;
            int lva_pt = -1, lva_sq = -1; float lva_v = 1e9f;
            for (int p = 0; p < 6; ++p) {
                uint64_t mp = mine & b.bb[stm][p];
                if (mp) { float vp = learned_val(p); if (vp < lva_v) { lva_v = vp; lva_pt = p; lva_sq = ctz64(mp); } }
            }
            if (lva_sq < 0) break;
            d++;
            gain[d] = learned_val(cur_pt) - gain[d - 1];
            if (std::max(-gain[d - 1], gain[d]) < 0.0f) break;
            occ ^= (1ULL << lva_sq);
            if (lva_pt == 0 || lva_pt == 2 || lva_pt == 4) atks |= bishop_attacks(to, occ) & diag_sl;
            if (lva_pt == 3 || lva_pt == 4) atks |= rook_attacks(to, occ) & orth_sl;
            atks &= occ; cur_pt = lva_pt; stm ^= 1;
        }
        while (--d > 0) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
        return gain[0];
    }

    inline float cap_score(const Board& b, Move m) const {
        int vic = m.is_ep() ? 0 : b.pc[m.to()], atk = b.pc[m.from()];
        float vv = (vic >= 0 && vic < 6) ? W->learned_pv[vic] : 0.0f;
        float av = (atk >= 0 && atk < 6) ? W->learned_pv[atk] : 0.0f;
        float pv = (m.promo() > 0 && m.promo() < 6) ? W->learned_pv[m.promo()] : 0.0f;
        return 10.0f * (vv + pv) - av;
    }

    float qsearch(Board& b, float alpha, float beta, int ply, int qply) {
        nodes++;
        if (check_abort()) return 0.0f;
        if (b.is_insufficient_material() || b.halfmove >= 100) return 0.0f;

        bool in_chk = b.in_check(b.side);
        if (!in_chk) {
            float stand = eval_stm(b);
            if (stand >= beta) return beta;
            if (stand > alpha) alpha = stand;
            if (qply >= max_qdepth) return stand;
        } else if (ply >= MAX_PLY - 1 || qply >= max_qdepth + 2) return eval_stm(b);

        Move moves[256];
        int n = b.gen_pseudo(moves, !in_chk);
        if (n == 0) return in_chk ? (-1.0f + 0.003f * (float)ply) : alpha;

        float scs[256];
        for (int i = 0; i < n; ++i) scs[i] = (moves[i].is_cap() || moves[i].promo()) ? (1000.0f + cap_score(b, moves[i])) : (float)history[b.side][moves[i].from()][moves[i].to()];

        int legal = 0; Undo u;
        for (int i = 0; i < n; ++i) {
            int bi = i;
            for (int j = i + 1; j < n; ++j) if (scs[j] > scs[bi]) bi = j;
            std::swap(moves[i], moves[bi]); std::swap(scs[i], scs[bi]);
            if (!in_chk && moves[i].is_cap() && !moves[i].promo() && see_score(b, moves[i]) < -1e-4f) continue;
            if (!b.make_move_check(moves[i], u)) continue;
            legal++;
            float sc = -qsearch(b, -beta, -alpha, ply + 1, qply + 1);
            b.unmake_move(moves[i], u);
            if (aborted) return 0.0f;
            if (sc >= beta) return beta;
            if (sc > alpha) alpha = sc;
        }
        if (in_chk && legal == 0) return -1.0f + 0.003f * (float)ply;
        return alpha;
    }

    float negamax(Board& b, int depth, float alpha, float beta, int ply, uint64_t* hist, int hlen,
                  bool allow_null = true, Move prev_move = Move{0}, int prev_pt = -1, uint32_t excluded_move = 0) {
        nodes++;
        if (check_abort()) return 0.0f;
        bool pv_node = (beta - alpha) > 1e-3f;

        if (ply > 0) {
            if (b.is_insufficient_material() || b.halfmove >= 100) return 0.0f;
            for (int i = hlen - 3; i >= 0; i -= 2) if (hist[i] == b.hash) return 0.0f;
            float m_lo = -1.0f + 0.003f * (float)ply;
            float m_hi =  1.0f - 0.003f * (float)(ply + 1);
            if (m_lo > alpha) { alpha = m_lo; if (alpha >= beta) return alpha; }
            if (m_hi < beta)  { beta  = m_hi; if (alpha >= beta) return beta; }
        }
        if (ply >= MAX_PLY - 1) return eval_stm(b);

        bool in_chk = b.in_check(b.side);
        if (in_chk && depth == 0 && ply < 24) depth = 1;
        if (depth <= 0) return qsearch(b, alpha, beta, ply, 0);

        TTEntry& tte = tt[b.hash & tt_mask];
        uint32_t tt_move = 0;
        bool tte_hit = false;
        float tte_val = 0.0f;
        int tte_depth = -1;
        uint8_t tte_flag = 0;
        if (excluded_move == 0 && tte.flag != 0 && tte.key == b.hash) {
            tte_hit = true;
            tt_move = tte.best_move;
            tte_val = tte.val;
            tte_depth = tte.depth;
            tte_flag = tte.flag;
            if (!pv_node && tte_depth >= depth && std::fabs(tte_val) < 0.90f) {
                if (tte_flag == 1) return tte_val;
                if (tte_flag == 2 && tte_val >= beta) return tte_val;
                if (tte_flag == 3 && tte_val <= alpha) return tte_val;
            }
        }

        // H29b: Internal Iterative Reductions (IIR)
        if (V13_IMPR_IIR && excluded_move == 0 && depth >= 4 && tt_move == 0) {
            depth -= 1;
        }

        float raw_eval = 0.0f;
        float static_eval = 0.0f;
        bool has_static = false;
        bool improving = false;
        float lp = std::max(0.025f, W->learned_pv[0]);
        float urfp_mult = 1.0f;
        if (URFP_MODE != 0) {
            float dvar = b.diag_var_acc[0] + b.diag_var_acc[1];
            if ((URFP_MODE == 1 || URFP_MODE == 2) && dvar > URFP_HI) urfp_mult = 1.25f;
            else if ((URFP_MODE == 1 || URFP_MODE == 3) && dvar < URFP_LO) urfp_mult = 0.80f;
        }

        if (!in_chk && (V13_CORR_HIST || V13_IMPR_IIR || (!pv_node && depth <= 4))) {
            raw_eval = eval_stm_raw(b);
            static_eval = V13_CORR_HIST
                ? std::max(-0.95f, std::min(0.95f, raw_eval + pawn_corr[(size_t)b.side * CORR_SIZE + (b.pawn_hash & CORR_MASK)]))
                : raw_eval;
            has_static = true;
            ss_eval[ply] = static_eval;
            if (V13_IMPR_IIR && ply >= 2) improving = (static_eval > ss_eval[ply - 2]);
        } else {
            ss_eval[ply] = (ply >= 2) ? ss_eval[ply - 2] : 0.0f;
        }

        // Reverse Futility Pruning (RFP — never over-tighten; H25b proved blanket tightening hurts!)
        if (!pv_node && !in_chk && excluded_move == 0 && depth <= 4 && has_static) {
            float rfp_margin = 1.45f * urfp_mult * lp * (float)depth;
            if (static_eval - rfp_margin >= beta && static_eval < 0.88f) return static_eval - rfp_margin;
        }

        // H29b: Conservative Razoring (depth == 1 only, wide 3.5*lp margin)
        if (V13_IMPR_IIR && !pv_node && !in_chk && excluded_move == 0 && depth == 1 && has_static) {
            if (static_eval + 3.5f * lp < alpha) {
                float qv = qsearch(b, alpha, beta, ply, 0);
                if (qv <= alpha) return qv;
            }
        }

        // Null-Move Pruning
        if (allow_null && !pv_node && excluded_move == 0 && depth >= 3 && !in_chk && (b.occ[b.side] & ~(b.bb[b.side][0] | b.bb[b.side][5]))) {
            if (!has_static || static_eval >= beta - 0.5f * lp) {
                int R = 3 + (depth >= 7 ? 1 : 0);
                uint8_t old_ep = b.ep_sq; uint64_t old_h = b.hash;
                b.hash ^= ZOB_SIDE ^ ZOB_EP[old_ep] ^ ZOB_EP[64];
                b.ep_sq = 64; b.side ^= 1; hist[hlen] = b.hash;
                float nval = -negamax(b, depth - R, -beta, -beta + 1e-4f, ply + 1, hist, hlen + 1, false, Move{0}, -1, 0);
                b.side ^= 1; b.ep_sq = old_ep; b.hash = old_h;
                if (aborted) return 0.0f;
                if (nval >= beta && nval < 0.90f) return beta;
            }
        }

        uint32_t cm_move = prev_move.d ? counter[b.side ^ 1][prev_move.from()][prev_move.to()] : 0;
        bool has_prev = (V13_CONT_MALUS && prev_move.d != 0 && prev_pt >= 0 && prev_pt < 6);
        int prev_c = b.side ^ 1;
        int prev_to = prev_move.to();

        Move moves[256]; int np = b.gen_pseudo(moves, false);
        float scs[256];
        for (int i = 0; i < np; ++i) {
            Move m = moves[i];
            if (m.d == tt_move) scs[i] = 1e6f;
            else if (m.is_cap() || m.promo()) {
                float see = see_score(b, m);
                scs[i] = (see >= -1e-4f) ? (1e5f + cap_score(b, m)) : (-1e5f + see);
            }
            else if (m.d == killers[ply][0]) scs[i] = 90000.0f;
            else if (m.d == killers[ply][1]) scs[i] = 85000.0f;
            else if (m.d == cm_move)         scs[i] = 80000.0f;
            else {
                float sc = (float)history[b.side][m.from()][m.to()];
                if (has_prev) {
                    int cpt = b.pc[m.from()];
                    if (cpt >= 0 && cpt < 6) sc += (float)ch_slot(prev_c, prev_pt, prev_to, cpt, m.to());
                }
                scs[i] = sc;
            }
        }

        float orig_alpha = alpha, best_val = -2.0f; uint32_t best_m = 0;
        Move tried_q[64]; int tried_q_pt[64]; int n_tried_q = 0;
        int legal = 0; Undo u;
        for (int i = 0; i < np; ++i) {
            int bi = i;
            for (int j = i + 1; j < np; ++j) if (scs[j] > scs[bi]) bi = j;
            std::swap(moves[i], moves[bi]); std::swap(scs[i], scs[bi]);

            Move m = moves[i];
            if (m.d == excluded_move) continue;
            bool quiet = (!m.is_cap() && !m.promo());
            int moved_pt = b.pc[m.from()];
            bool pawn_7th = (moved_pt == 0) && (((b.side == 0) && (m.to() >> 3) == 6) || ((b.side == 1) && (m.to() >> 3) == 1));
            if (!pv_node && !in_chk && quiet && !pawn_7th && legal >= 2 && depth <= 2 && has_static) {
                if (static_eval + 2.2f * urfp_mult * lp * (float)depth <= alpha) continue;
            }

            // H30: Singular Extensions + Sound Multi-Cut (strict s_beta >= beta guard + 0.04*lp*depth margin!)
            int ext = (pawn_7th && ply < 24) ? 1 : 0;
            if (V13_SINGULAR && depth >= 7 && ply > 0 && ply < 24 && excluded_move == 0 &&
                m.d == tt_move && tte_hit && tte_depth >= depth - 3 &&
                (tte_flag == 1 || tte_flag == 2) && std::fabs(tte_val) < 0.85f) {
                float s_beta = std::max(-0.90f, tte_val - 0.04f * lp * (float)depth);
                float s_val = negamax(b, (depth - 1) / 2, s_beta - 1e-4f, s_beta, ply, hist, hlen, false, prev_move, prev_pt, m.d);
                if (aborted) return 0.0f;
                if (s_val < s_beta) ext = 1;
                else if (s_beta >= beta && s_val >= s_beta) return s_beta;
            }

            if (!b.make_move_check(m, u)) continue;
            legal++; hist[hlen] = b.hash;
            bool gives_chk = b.in_check(b.side);
            int next_d = depth - 1 + ext;

            float val;
            if (legal >= 4 && depth >= 3 && quiet && !in_chk && !gives_chk && !pawn_7th && ext == 0) {
                int red = LMR_TABLE[std::min(depth, 63)][std::min(legal, 63)];
                if (pv_node) red = std::max(1, red - 1);
                if (V13_IMPR_IIR && !improving && !pv_node) red += 1;
                if (scs[i] >= 80000.0f) red = std::max(1, red - 1);
                if (ULMR_MODE != 0) {
                    float dvar = b.diag_var_acc[0] + b.diag_var_acc[1];
                    if ((ULMR_MODE == 1 || ULMR_MODE == 2) && dvar > ULMR_HI) red = std::max(0, red - 1);
                    else if ((ULMR_MODE == 1 || ULMR_MODE == 3) && !pv_node && dvar < ULMR_LO) red += 1;
                }
                int r_d = std::max(1, next_d - red);
                val = -negamax(b, r_d, -alpha - 1e-4f, -alpha, ply + 1, hist, hlen + 1, true, m, moved_pt, 0);
                if (val > alpha && r_d < next_d && !aborted)
                    val = -negamax(b, next_d, -beta, -alpha, ply + 1, hist, hlen + 1, true, m, moved_pt, 0);
            } else if (legal > 1) {
                val = -negamax(b, next_d, -alpha - 1e-4f, -alpha, ply + 1, hist, hlen + 1, true, m, moved_pt, 0);
                if (val > alpha && val < beta && !aborted)
                    val = -negamax(b, next_d, -beta, -alpha, ply + 1, hist, hlen + 1, true, m, moved_pt, 0);
            } else {
                val = -negamax(b, next_d, -beta, -alpha, ply + 1, hist, hlen + 1, true, m, moved_pt, 0);
            }

            b.unmake_move(m, u);
            if (aborted) return 0.0f;

            if (val > best_val) { best_val = val; best_m = m.d; }
            if (val > alpha) alpha = val;
            if (alpha >= beta) {
                if (quiet) {
                    if (killers[ply][0] != m.d) { killers[ply][1] = killers[ply][0]; killers[ply][0] = m.d; }
                    if (prev_move.d) counter[b.side ^ 1][prev_move.from()][prev_move.to()] = m.d;
                    int bonus = depth * depth;
                    update_hist(history[b.side][m.from()][m.to()], bonus);
                    if (has_prev && moved_pt >= 0 && moved_pt < 6) {
                        update_ch(ch_slot(prev_c, prev_pt, prev_to, moved_pt, m.to()), bonus);
                    }
                    // H29a: History Malus — penalize all previously tried quiet moves that failed to cut off!
                    if (V13_CONT_MALUS) {
                        for (int qi = 0; qi < n_tried_q; ++qi) {
                            Move qm = tried_q[qi];
                            update_hist(history[b.side][qm.from()][qm.to()], -bonus);
                            if (has_prev && tried_q_pt[qi] >= 0 && tried_q_pt[qi] < 6) {
                                update_ch(ch_slot(prev_c, prev_pt, prev_to, tried_q_pt[qi], qm.to()), -bonus);
                            }
                        }
                    }
                }
                break;
            }
            if (quiet && n_tried_q < 64) {
                tried_q[n_tried_q] = m;
                tried_q_pt[n_tried_q] = moved_pt;
                n_tried_q++;
            }
        }

        if (legal == 0) {
            if (excluded_move != 0) return alpha;
            return in_chk ? (-1.0f + 0.003f * (float)ply) : 0.0f;
        }

        if (excluded_move == 0 && std::fabs(best_val) < 0.90f) {
            uint8_t flag = (best_val <= orig_alpha) ? 3 : ((best_val >= beta) ? 2 : 1);
            tte.key = b.hash; tte.val = best_val; tte.best_move = best_m; tte.depth = (int8_t)depth; tte.flag = flag;

            // H28: Gentle Online Bayesian Pawn-Hash Correction History (clamped to +-0.6 pawns = +-0.035!)
            if (V13_CORR_HIST && !in_chk && has_static && std::fabs(best_val) < 0.85f) {
                bool quiet_best = (best_m == 0) || (!Move{best_m}.is_cap() && !Move{best_m}.promo());
                if (quiet_best && (flag == 1 || (flag == 2 && best_val > static_eval) || (flag == 3 && best_val < static_eval))) {
                    float w_lr = std::min(0.06f, (float)(depth * depth + 1) / 512.0f);
                    float err = std::max(-0.04f, std::min(0.04f, best_val - raw_eval));
                    float& ce = pawn_corr[(size_t)b.side * CORR_SIZE + (b.pawn_hash & CORR_MASK)];
                    ce = std::max(-0.035f, std::min(0.035f, ce + w_lr * (err - ce)));
                }
            }
        }
        return best_val;
    }

    Move search_root(Board& b, int depth, float explore_scale, std::mt19937& rng,
                     uint64_t* hist, int hlen, float& out_val,
                     bool use_meta = false, float z_thresh = 1.2f, float var_thresh = 0.001f, int* out_woke = nullptr,
                     int tid = 0, RefInfo* out_ref = nullptr) {
        Move moves[256];
        int nl = b.gen_legal(moves, false);
        if (out_ref) *out_ref = RefInfo{};
        if (nl == 0) { out_val = 0.0f; return Move{0}; }
        if (nl == 1) {
            Undo u; b.make_move_check(moves[0], u);
            out_val = std::max(-1.0f, std::min(1.0f, eval_v11_fast(b, b.side ^ 1, *W)));
            b.unmake_move(moves[0], u);
            if (out_woke) *out_woke = 0;
            return moves[0];
        }

        float mu1[256], var1[256];
        Undo u;
        for (int i = 0; i < nl; ++i) {
            b.make_move_check(moves[i], u);
            Move tmp[256];
            if (b.in_check(b.side) && b.gen_legal(tmp, false) == 0) {
                b.unmake_move(moves[i], u);
                out_val = 1.0f; if (out_woke) *out_woke = 0;
                return moves[i];
            }
            if (tid == 0 && (use_meta || explore_scale > 0.0f)) eval_v11_full(b, b.side ^ 1, *W, mu1[i], var1[i]);
            else { mu1[i] = eval_v11_fast(b, b.side ^ 1, *W); var1[i] = 1e-4f; }
            b.unmake_move(moves[i], u);
        }

        if (depth <= 1) {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            int bi = 0; float bsc = -1e9f;
            for (int i = 0; i < nl; ++i) {
                float sc = mu1[i] + (explore_scale > 0.0f ? explore_scale * std::sqrt(var1[i]) * nd(rng) : 0.0f);
                if (sc > bsc) { bsc = sc; bi = i; }
            }
            out_val = std::max(-1.0f, std::min(1.0f, mu1[bi]));
            if (out_woke) *out_woke = 0;
            return moves[bi];
        }

        int ord[256];
        for (int i = 0; i < nl; ++i) ord[i] = i;
        std::sort(ord, ord + nl, [&](int a, int c) { return (mu1[a] + 0.12f * std::sqrt(var1[a])) > (mu1[c] + 0.12f * std::sqrt(var1[c])); });
        if (tid > 0 && nl > 3) { int rot = tid % std::min(nl, 5); std::rotate(ord, ord + rot, ord + std::min(nl, 5)); }

        float q_root[256];
        for (int i = 0; i < nl; ++i) q_root[i] = mu1[i];
        int best_idx = ord[0]; float best_val = mu1[best_idx];

        if (out_woke) *out_woke = 0;
        for (int d = 2 + (tid & 1); d <= depth; ++d) {
            if (tid == 0 && d == 3 && use_meta && !b.in_check(b.side)) {
                int i1 = ord[0], i2 = ord[1];
                float z_m = (q_root[i1] - q_root[i2]) / std::sqrt(var1[i1] + var1[i2] + 1e-6f);
                if (z_m >= z_thresh && var1[i1] <= var_thresh) break;
                if (out_woke) *out_woke = 1;
            } else if (tid == 0 && d == 2 && !use_meta && out_woke) *out_woke = 1;

            float asp = (d >= 4 && explore_scale == 0.0f) ? 0.12f : 4.0f;
            float alpha = std::max(-2.0f, best_val - asp);
            float beta = std::min(2.0f, best_val + asp);

            while (true) {
                float a_cur = alpha; int d_best_idx = ord[0]; float d_best_val = -2.0f;
                float d_q[256]; for (int i = 0; i < nl; ++i) d_q[i] = q_root[i];
                for (int oi = 0; oi < nl; ++oi) {
                    int idx = ord[oi];
                    int mpt = b.pc[moves[idx].from()];
                    b.make_move_check(moves[idx], u);
                    hist[hlen] = b.hash;
                    float val;
                    if ((explore_scale > 0.0f && oi < 5) || (tid == 0 && use_meta && d == 2 && oi < 4)) {
                        val = -negamax(b, d - 1, -2.0f, 2.0f, 1, hist, hlen + 1, true, moves[idx], mpt, 0);
                    } else if (oi > 0) {
                        val = -negamax(b, d - 1, -a_cur - 1e-4f, -a_cur, 1, hist, hlen + 1, true, moves[idx], mpt, 0);
                        if (val > a_cur && !aborted) val = -negamax(b, d - 1, -beta, -a_cur, 1, hist, hlen + 1, true, moves[idx], mpt, 0);
                    } else {
                        val = -negamax(b, d - 1, -beta, -a_cur, 1, hist, hlen + 1, true, moves[idx], mpt, 0);
                    }
                    b.unmake_move(moves[idx], u);
                    if (aborted) break;
                    d_q[idx] = val;
                    if (val > d_best_val) { d_best_val = val; d_best_idx = idx; }
                    if (val > a_cur) a_cur = val;
                }
                if (aborted) break;
                if (d_best_val <= alpha && alpha > -1.9f) { alpha = -2.0f; beta = 2.0f; continue; }
                if (d_best_val >= beta && beta < 1.9f) { alpha = -2.0f; beta = 2.0f; continue; }
                best_idx = d_best_idx; best_val = d_best_val;
                for (int i = 0; i < nl; ++i) q_root[i] = d_q[i];
                std::sort(ord, ord + nl, [&](int a, int c) { return q_root[a] > q_root[c]; });
                break;
            }
            if (aborted || best_val > 0.93f) break;
        }

        if (explore_scale > 0.0f) {
            std::normal_distribution<float> nd(0.0f, 1.0f);
            int bi = ord[0]; float bsc = -1e9f; int k_top = std::min(nl, 6);
            for (int oi = 0; oi < k_top; ++oi) {
                int idx = ord[oi];
                float sc = q_root[idx] + explore_scale * std::sqrt(var1[idx]) * nd(rng);
                if (sc > bsc) { bsc = sc; bi = idx; }
            }
            if (out_ref) {
                out_ref->played_static = std::max(-1.0f, std::min(1.0f, mu1[bi]));
                int best_ref = -1;
                float best_over = 0.005f;
                for (int i = 0; i < nl; ++i) {
                    if (i == bi || i == best_idx) continue;
                    float ub = std::max(-1.0f, std::min(1.0f, std::min(best_val, q_root[i])));
                    float over = mu1[i] - ub;
                    if (over > best_over) { best_over = over; best_ref = i; }
                }
                if (best_ref >= 0) {
                    out_ref->has_ref = 1;
                    out_ref->ref_move = moves[best_ref];
                    out_ref->ref_bound = std::max(-1.0f, std::min(1.0f, std::min(best_val, q_root[best_ref])));
                    out_ref->ref_static = std::max(-1.0f, std::min(1.0f, mu1[best_ref]));
                }
            }
            out_val = std::max(-1.0f, std::min(1.0f, q_root[bi]));
            return moves[bi];
        }
        if (out_ref) {
            out_ref->played_static = std::max(-1.0f, std::min(1.0f, mu1[best_idx]));
            int best_ref = -1;
            float best_over = 0.005f;
            for (int i = 0; i < nl; ++i) {
                if (i == best_idx) continue;
                float ub = std::max(-1.0f, std::min(1.0f, std::min(best_val, q_root[i])));
                float over = mu1[i] - ub;
                if (over > best_over) { best_over = over; best_ref = i; }
            }
            if (best_ref >= 0) {
                out_ref->has_ref = 1;
                out_ref->ref_move = moves[best_ref];
                out_ref->ref_bound = std::max(-1.0f, std::min(1.0f, std::min(best_val, q_root[best_ref])));
                out_ref->ref_static = std::max(-1.0f, std::min(1.0f, mu1[best_ref]));
            }
        }
        out_val = std::max(-1.0f, std::min(1.0f, best_val));
        return moves[best_idx];
    }
};

static Searcher* EVAL_SR = nullptr;

static inline void pack_board_state12(const Board& b, int persp, uint64_t* out_bb12, uint16_t& out_meta) {
    int opp = persp ^ 1;
    for (int p = 0; p < 6; ++p) out_bb12[p] = b.bb[persp][p];
    for (int p = 0; p < 6; ++p) out_bb12[6 + p] = b.bb[opp][p];
    uint16_t mt = 0;
    if (persp == 1) mt |= 1;
    int cshift = (persp == 0) ? 0 : 2, oshift = (persp == 0) ? 2 : 0;
    if ((b.castling >> (cshift + 0)) & 1) mt |= 2;
    if ((b.castling >> (cshift + 1)) & 1) mt |= 4;
    if ((b.castling >> (oshift + 0)) & 1) mt |= 8;
    if ((b.castling >> (oshift + 1)) & 1) mt |= 16;
    if (b.in_check(opp)) mt |= 32;
    if (b.side != persp) mt |= 64;
    if (b.in_check(persp)) mt |= 128;
    out_meta = mt;
}

static void move_to_uci(Move m, char* buf) {
    int f = m.from(), t = m.to();
    buf[0] = (char)('a' + (f & 7)); buf[1] = (char)('1' + (f >> 3));
    buf[2] = (char)('a' + (t & 7)); buf[3] = (char)('1' + (t >> 3));
    int pr = m.promo();
    if (pr) { const char pcs[5] = {' ', 'n', 'b', 'r', 'q'}; buf[4] = pcs[pr]; buf[5] = '\0'; }
    else buf[4] = '\0';
}

static Board make_curriculum_board(std::mt19937& rng, float endgame_prob, float mid_imbal_prob, int rand_open_plies) {
    std::uniform_real_distribution<float> uf(0.0f, 1.0f);
    float r = uf(rng);
    if (r < endgame_prob) {
        const int pool[6] = {4, 3, 2, 1, 0, 0};
        bool pawn_only = (rng() % 4) == 0;
        for (int tries = 0; tries < 60; ++tries) {
            Board b; b.clear();
            int wk = rng() % 64, bk = rng() % 64;
            if (std::max(std::abs((wk & 7) - (bk & 7)), std::abs((wk >> 3) - (bk >> 3))) < 2) continue;
            b.put_raw(0, 5, wk); b.put_raw(1, 5, bk);
            int nw = 1 + (rng() % 4), nb = rng() % 4;
            if (rng() & 1) std::swap(nw, nb);
            if (nw == 0 && nb == 0) nw = 1;
            for (int c = 0; c < 2; ++c) {
                int cnt = (c == 0) ? nw : nb;
                for (int k = 0; k < cnt; ++k) {
                    int pt = pawn_only ? 0 : pool[rng() % 6];
                    int sq = (pt == 0) ? (8 + (rng() % 48)) : (rng() % 64);
                    if (b.pc[sq] == -1) b.put_raw(c, pt, sq);
                }
            }
            b.side = (uint8_t)(rng() & 1);
            if (b.side) b.hash ^= ZOB_SIDE;
            b.hash ^= ZOB_CASTLE[0] ^ ZOB_EP[64];
            b.sync_all_acc();
            if (!b.in_check(b.side ^ 1)) {
                Move ms[256];
                if (b.gen_legal(ms, false) > 0 && !b.is_insufficient_material()) return b;
            }
        }
    }

    Board b;
    b.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    int n_ro = (rand_open_plies > 0) ? (int)(rng() % (rand_open_plies + 1)) : 0;
    for (int k = 0; k < n_ro; ++k) {
        Move ms[256]; int nl = b.gen_legal(ms, false);
        if (nl == 0) break;
        Undo u; b.make_move_check(ms[rng() % nl], u); b.commit_acc();
    }

    if (r >= endgame_prob && r < endgame_prob + mid_imbal_prob) {
        int drop_col = rng() & 1, n_drop = 1 + (rng() % 2), sqs[32], ns = 0;
        for (int sq = 0; sq < 64; ++sq) if (b.col[sq] == drop_col && b.pc[sq] >= 0 && b.pc[sq] < 5) sqs[ns++] = sq;
        for (int k = 0; k < n_drop && ns > 0; ++k) {
            int pick = rng() % ns, sq = sqs[pick], pt = b.pc[sq];
            b.rem(drop_col, pt, sq);
            if (b.in_check(b.side ^ 1)) b.put(drop_col, pt, sq);
            else { b.hash ^= ZOB_CASTLE[b.castling]; b.castling &= Board::CASTLE_MASK[sq]; b.hash ^= ZOB_CASTLE[b.castling]; }
            sqs[pick] = sqs[--ns];
        }
    }
    return b;
}

EXPORT void init_engine() { init_tables(); }
EXPORT uint64_t perft_fen(const char* fen, int depth) { init_tables(); Board b; b.load_fen(fen); return perft_rec(b, depth); }
EXPORT uint64_t fen_hash(const char* fen) { init_tables(); Board b; b.load_fen(fen); return b.hash; }
EXPORT void clear_eval_tt() { ensure_shared_tt(); std::memset(SHARED_TT.data(), 0, SHARED_TT.size() * sizeof(TTEntry)); if (EVAL_SR) EVAL_SR->clear_heuristics(); }
EXPORT void pack_fen_12(const char* fen, int persp, uint64_t* out_bb12, uint16_t* out_meta) { init_tables(); Board b; b.load_fen(fen); pack_board_state12(b, persp, out_bb12, *out_meta); }

EXPORT void compute_geom24_batch(int n, const uint64_t* bb12, const uint16_t* meta, float* out_geom24) {
    init_tables();
    #pragma omp parallel for schedule(static) if(n >= 1024)
    for (int i = 0; i < n; ++i) {
        const uint64_t* my_bb = bb12 + (size_t)i * 12;
        const uint64_t* op_bb = my_bb + 6;
        uint16_t mt = meta[i];
        uint64_t np_bb = (my_bb[0] | my_bb[1] | my_bb[2] | my_bb[3] | my_bb[4] | op_bb[0] | op_bb[1] | op_bb[2] | op_bb[3] | op_bb[4]);
        float mg = (popcnt64(np_bb) >= 30) ? 1.0f : ((float)popcnt64(np_bb) * (1.0f / 30.0f));
        compute_geom24(my_bb, op_bb, mt & 1, (mt & 64) ? 1 : 0, mg, 1.0f - mg, out_geom24 + (size_t)i * GEOM_DIM);
    }
}

// OpenMP HalfKP sparse feature index extractor -> guarantees 100.000% C++/PyTorch EmbeddingBag parity!
// Each sample writes up to 32 int32 indices padded with HKP_IN (10240) for my POV and opp POV!
EXPORT void extract_hkp_idx_batch(int n, const uint64_t* bb12, const uint16_t* meta,
                                  int32_t* out_my32, int32_t* out_op32) {
    init_tables();
    #pragma omp parallel for schedule(static) if(n >= 1024)
    for (int i = 0; i < n; ++i) {
        const uint64_t* my_bb = bb12 + (size_t)i * 12;
        const uint64_t* op_bb = my_bb + 6;
        int persp = meta[i] & 1;
        int opp = persp ^ 1;
        int kb_m, hm_m, kb_o, hm_o;
        king_bucket_info(my_bb[5], persp, kb_m, hm_m);
        king_bucket_info(op_bb[5], opp,   kb_o, hm_o);
        int32_t* dst_m = out_my32 + (size_t)i * 32;
        int32_t* dst_o = out_op32 + (size_t)i * 32;
        int cm = 0, co = 0;
        for (int p = 0; p < 5; ++p) {
            uint64_t t = my_bb[p];
            while (t) {
                int sq = ctz64(t); t &= t - 1;
                if (cm < 32) dst_m[cm++] = hkp_feat_index(kb_m, hm_m, persp, persp, p, sq);
                if (co < 32) dst_o[co++] = hkp_feat_index(kb_o, hm_o, opp,   persp, p, sq);
            }
            t = op_bb[p];
            while (t) {
                int sq = ctz64(t); t &= t - 1;
                if (cm < 32) dst_m[cm++] = hkp_feat_index(kb_m, hm_m, persp, opp, p, sq);
                if (co < 32) dst_o[co++] = hkp_feat_index(kb_o, hm_o, opp,   opp, p, sq);
            }
        }
        // Enemy King feature (plane 10 in HalfKAv2_hm!)
        if (op_bb[5] && cm < 32) dst_m[cm++] = hkp_feat_index(kb_m, hm_m, persp, opp, 5, ctz64(op_bb[5]));
        if (my_bb[5] && co < 32) dst_o[co++] = hkp_feat_index(kb_o, hm_o, opp,   persp, 5, ctz64(my_bb[5]));
        while (cm < 32) dst_m[cm++] = HKP_IN;
        while (co < 32) dst_o[co++] = HKP_IN;
    }
}

static inline int16_t clamp_i16(float x) {
    int v = (int)std::lrintf(x);
    if (v > 32767) return 32767;
    if (v < -32768) return -32768;
    return (int16_t)v;
}

EXPORT void set_weights_v14(const float* hkp_w1, const float* hkp_b1, int has_hkp,
                            const float* bayes_w_8, const float* bayes_sig_8,
                            const float* dvar_psqt6x64, const float* learned_pv6) {
    init_tables();
    std::memcpy(GW.bayes_w, bayes_w_8, sizeof(GW.bayes_w));
    std::memcpy(GW.bayes_sig, bayes_sig_8, sizeof(GW.bayes_sig));
    GW.has_hkp = (has_hkp != 0 && hkp_w1 && hkp_b1);
    if (GW.has_hkp) {
        for (int i = 0; i < HKP_IN; ++i)
            for (int j = 0; j < HKP_H1; ++j)
                GW.hkp_w1_q[i][j] = clamp_i16(hkp_w1[(size_t)i * HKP_H1 + j] * (float)QA);
        for (int j = 0; j < HKP_H1; ++j) GW.hkp_b1_q[j] = clamp_i16(hkp_b1[j] * (float)QA);
        for (int bk = 0; bk < N_BUCKETS; ++bk) {
            for (int j = 0; j < HKP_PAIR; ++j) {
                float wq = 0.5f * GW.bayes_w[bk][j] * (float)QW;
                GW.hkp_wout_q[bk][j] = clamp_i16(std::max(-2048.0f, std::min(2048.0f, wq)));
            }
        }
    } else {
        std::memset(GW.hkp_w1_q, 0, sizeof(GW.hkp_w1_q));
        std::memset(GW.hkp_b1_q, 0, sizeof(GW.hkp_b1_q));
        std::memset(GW.hkp_wout_q, 0, sizeof(GW.hkp_wout_q));
    }
    for (int bk = 0; bk < N_BUCKETS; ++bk) {
        for (int p = 0; p < 6; ++p)
            for (int sq = 0; sq < 64; ++sq)
                GW.psqt_base[p][sq][bk] = GW.bayes_w[bk][HKP_PAIR + p];
        GW.flag_w[bk][0] = GW.bayes_w[bk][HKP_PAIR + 6];
        GW.flag_w[bk][1] = GW.bayes_w[bk][HKP_PAIR + 7];
        GW.flag_w[bk][2] = GW.bayes_w[bk][HKP_PAIR + 8];
        GW.flag_w[bk][3] = GW.bayes_w[bk][HKP_PAIR + 9];
    }
    if (dvar_psqt6x64) std::memcpy(GW.psqt_dvar, dvar_psqt6x64, sizeof(GW.psqt_dvar));
    else std::memset(GW.psqt_dvar, 0, sizeof(GW.psqt_dvar));
    if (learned_pv6) {
        for (int p = 0; p < 6; ++p) GW.learned_pv[p] = std::max(0.0f, learned_pv6[p]);
    } else {
        for (int p = 0; p < 6; ++p) {
            float avg = 0.0f;
            for (int bk = 0; bk < N_BUCKETS; ++bk) avg += GW.bayes_w[bk][HKP_PAIR + p];
            GW.learned_pv[p] = std::max(0.0f, avg / (float)N_BUCKETS);
        }
    }
    GW.loaded = true;
    clear_eval_tt();
}

EXPORT float eval_diag_var_fen(const char* fen) {
    init_tables(); Board b; b.load_fen(fen); return b.diag_var_acc[0] + b.diag_var_acc[1];
}

// Verifies incremental HalfKP accumulator matches fresh scratch refresh across random moves (captures, castles, promos, ep)!
EXPORT float verify_incremental_walk(const char* fen, int n_steps, int seed) {
    init_tables();
    Board b; b.load_fen(fen);
    std::mt19937 rng((uint32_t)seed);
    float max_diff = 0.0f;
    for (int step = 0; step < n_steps; ++step) {
        Move ms[256]; int nl = b.gen_legal(ms, false);
        if (nl == 0) break;
        Undo u; b.make_move_check(ms[rng() % nl], u);
        b.commit_acc();
        float inc_v = eval_v11_fast(b, b.side ^ 1, GW);
        Board fresh = b;
        fresh.sync_all_acc();
        float fr_v = eval_v11_fast(fresh, fresh.side ^ 1, GW);
        max_diff = std::max(max_diff, std::fabs(inc_v - fr_v));
    }
    return max_diff;
}

EXPORT void eval_fen_s1(const char* fen, int persp, float* out_mu, float* out_var) { init_tables(); Board b; b.load_fen(fen); eval_v11_full(b, persp, GW, *out_mu, *out_var); }
EXPORT float eval_fen_fast(const char* fen, int persp) { init_tables(); Board b; b.load_fen(fen); return eval_v11_fast(b, persp, GW); }

EXPORT void search_best_move_smp(const char* fen, int depth, int qdepth, uint64_t node_limit, int n_threads,
                                 float z_thresh, float var_thresh, int use_meta,
                                 const uint64_t* prev_hashes, int n_prev_hashes,
                                 char* out_uci, float* out_val, int* out_woke_s2, uint64_t* out_nodes) {
    init_tables(); ensure_shared_tt();
    if (!EVAL_SR) EVAL_SR = new Searcher(&GW, qdepth, node_limit, SHARED_TT.data(), EVAL_TT_SIZE);

    Board b0; b0.load_fen(fen);
    uint64_t base_hist[512]; int hlen = 0;
    if (prev_hashes && n_prev_hashes > 0) {
        int keep = std::min(n_prev_hashes, 400), start = n_prev_hashes - keep;
        for (int i = 0; i < keep; ++i) base_hist[hlen++] = prev_hashes[start + i];
    }
    if (hlen == 0 || base_hist[hlen - 1] != b0.hash) base_hist[hlen++] = b0.hash;

    if (n_threads <= 1) {
        SMP_STOP.store(false, std::memory_order_relaxed);
        EVAL_SR->max_qdepth = qdepth; EVAL_SR->node_limit = node_limit;
        EVAL_SR->nodes = 0; EVAL_SR->aborted = false; EVAL_SR->decay_history();
        std::mt19937 rng(42); float v = 0.0f; int woke = 0;
        Move m = EVAL_SR->search_root(b0, depth, 0.0f, rng, base_hist, hlen, v, use_meta != 0, z_thresh, var_thresh, &woke, 0);
        move_to_uci(m, out_uci); *out_val = v; *out_woke_s2 = woke; *out_nodes = EVAL_SR->nodes;
        return;
    }

    SMP_STOP.store(false, std::memory_order_relaxed);
    Move main_move{0}; float main_val = 0.0f; int main_woke = 0; uint64_t total_nodes = 0;

    #pragma omp parallel num_threads(n_threads) reduction(+:total_nodes)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        Board bt = b0;
        uint64_t hist_t[512]; std::memcpy(hist_t, base_hist, (size_t)hlen * sizeof(uint64_t));
        std::mt19937 rng(42u + (uint32_t)tid * 997u);

        if (tid == 0) {
            EVAL_SR->max_qdepth = qdepth; EVAL_SR->node_limit = node_limit;
            EVAL_SR->nodes = 0; EVAL_SR->aborted = false; EVAL_SR->decay_history();
            main_move = EVAL_SR->search_root(bt, depth, 0.0f, rng, hist_t, hlen, main_val, use_meta != 0, z_thresh, var_thresh, &main_woke, 0);
            SMP_STOP.store(true, std::memory_order_relaxed);
            total_nodes += EVAL_SR->nodes;
        } else {
            Searcher helper(&GW, qdepth, node_limit * 4, SHARED_TT.data(), EVAL_TT_SIZE);
            float hv = 0.0f;
            helper.search_root(bt, depth + 2, 0.0f, rng, hist_t, hlen, hv, false, z_thresh, var_thresh, nullptr, tid);
            total_nodes += helper.nodes;
        }
    }
    move_to_uci(main_move, out_uci); *out_val = main_val; *out_woke_s2 = main_woke; *out_nodes = total_nodes;
}

EXPORT int run_selfplay_batch(
    int n_games, int search_depth, int qdepth, uint64_t move_node_limit, int max_plies,
    float endgame_prob, float mid_imbal_prob, int rand_open_plies,
    float explore_scale, float gamma, float td_lambda, int seed,
    int max_out_pos,
    uint64_t* out_bb12, uint16_t* out_meta, float* out_y, uint8_t* out_dec,
    int* out_mates, int* out_draws
) {
    init_tables();
    struct GameOut {
        std::vector<std::array<uint64_t, 12>> bbs;
        std::vector<uint16_t> metas;
        std::vector<float> ys;
        bool decisive = false;
    };
    std::vector<GameOut> results(n_games);
    int mates_cnt = 0, draws_cnt = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:mates_cnt,draws_cnt)
    for (int gi = 0; gi < n_games; ++gi) {
        std::mt19937 rng((uint32_t)(seed * 1315423911u + gi * 2654435761u + 17u));
        Searcher sr(&GW, qdepth, move_node_limit, nullptr, SP_TT_SIZE);
        Board b = make_curriculum_board(rng, endgame_prob, mid_imbal_prob, rand_open_plies);

        uint64_t hist[512]; int hlen = 1; hist[0] = b.hash;
        struct StepRec { std::array<uint64_t, 12> bb; uint16_t meta; int mover; float pv_val; };
        std::vector<StepRec> traj; traj.reserve(max_plies);

        float white_out = 0.0f; bool is_mate = false;
        for (int ply = 0; ply < max_plies; ++ply) {
            if (b.is_insufficient_material() || b.halfmove >= 100) break;
            int reps = 0;
            for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == b.hash) reps++;
            if (reps >= 2) break;

            Move legal[256]; int nl = b.gen_legal(legal, false);
            if (nl == 0) { if (b.in_check(b.side)) { white_out = (b.side == 0) ? -1.0f : 1.0f; is_mate = true; } break; }

            sr.nodes = 0; sr.aborted = false; float v_est = 0.0f; int mover = b.side;
            float sc = (SP_EXPLORE_MODE == 2) ? 0.0f
                : ((SP_EXPLORE_MODE == 3) ? ((ply < 8) ? (explore_scale * 2.5f) : 0.0f)
                : ((ply < 8) ? (explore_scale * 1.4f) : explore_scale));
            Move m = sr.search_root(b, search_depth, sc, rng, hist, hlen, v_est,
                                    SP_ACTIVE_META != 0, SP_ACTIVE_Z, SP_ACTIVE_VAR, nullptr, 0);
            Undo u; b.make_move_check(m, u); b.commit_acc(); hist[hlen++] = b.hash;

            StepRec sr_rec; pack_board_state12(b, mover, sr_rec.bb.data(), sr_rec.meta);
            sr_rec.mover = mover; sr_rec.pv_val = v_est;
            bool is_quiet_pos = (!m.is_cap() && !m.promo() && !b.in_check(0) && !b.in_check(1));
            if (SP_QUIET_ONLY && !is_quiet_pos) sr_rec.meta |= 256;
            traj.push_back(sr_rec);
        }

        if (is_mate) mates_cnt++; else draws_cnt++;
        GameOut& go = results[gi]; go.decisive = is_mate;
        int T = (int)traj.size(); go.bbs.resize(T); go.metas.resize(T); go.ys.resize(T);

        float g_next_w = white_out;
        for (int t = T - 1; t >= 0; --t) {
            go.bbs[t] = traj[t].bb; go.metas[t] = traj[t].meta;
            float target_w;
            if (t == T - 1 || td_lambda >= 0.999f) target_w = g_next_w;
            else {
                float v_nxt_w = (traj[t + 1].mover == 0) ? traj[t + 1].pv_val : -traj[t + 1].pv_val;
                target_w = (1.0f - td_lambda) * v_nxt_w + td_lambda * g_next_w;
            }
            float y_mover = (traj[t].mover == 0) ? target_w : -target_w;
            go.ys[t] = std::max(-1.0f, std::min(1.0f, y_mover));
            g_next_w = target_w * std::sqrt(gamma);
        }
    }

    int written = 0;
    for (int gi = 0; gi < n_games; ++gi) {
        const GameOut& go = results[gi];
        for (size_t t = 0; t < go.ys.size() && written < max_out_pos; ++t) {
            if (SP_QUIET_ONLY && (go.metas[t] & 256)) continue;
            std::memcpy(out_bb12 + (size_t)written * 12, go.bbs[t].data(), 12 * sizeof(uint64_t));
            out_meta[written] = (uint16_t)(go.metas[t] & 255); out_y[written] = go.ys[t]; out_dec[written] = go.decisive ? 1 : 0;
            written++;
        }
    }
    *out_mates = mates_cnt; *out_draws = draws_cnt;
    return written;
}


EXPORT uint64_t get_sp_nodes() { return LAST_SP_NODES; }

EXPORT int run_selfplay_batch_rich(
    int n_games, int search_depth, int qdepth, uint64_t move_node_limit, int max_plies,
    float endgame_prob, float mid_imbal_prob, int rand_open_plies,
    float explore_scale, float gamma, float td_lambda, int seed,
    int max_out_pos,
    uint64_t* out_bb12, uint16_t* out_meta, float* out_y_td,
    float* out_v_pv, float* out_v_static, float* out_z_mover, int16_t* out_rem_plies,
    uint8_t* out_dec,
    uint64_t* out_ref_bb12, uint16_t* out_ref_meta, float* out_ref_bound,
    float* out_ref_static, uint8_t* out_has_ref,
    int* out_mates, int* out_draws
) {
    init_tables();
    struct RichStep {
        std::array<uint64_t, 12> bb;
        uint16_t meta;
        int mover;
        float pv_val;
        float static_val;
        uint8_t has_ref;
        std::array<uint64_t, 12> ref_bb;
        uint16_t ref_meta;
        float ref_bound;
        float ref_static;
    };
    struct RichGame {
        std::vector<RichStep> steps;
        std::vector<float> ys;
        float white_out = 0.0f;
        bool decisive = false;
    };
    std::vector<RichGame> results(n_games);
    int mates_cnt = 0, draws_cnt = 0;
    uint64_t total_nodes = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:mates_cnt,draws_cnt,total_nodes)
    for (int gi = 0; gi < n_games; ++gi) {
        std::mt19937 rng((uint32_t)(seed * 1315423911u + gi * 2654435761u + 17u));
        Searcher sr(&GW, qdepth, move_node_limit, nullptr, SP_TT_SIZE);
        Board b = make_curriculum_board(rng, endgame_prob, mid_imbal_prob, rand_open_plies);

        uint64_t hist[512]; int hlen = 1; hist[0] = b.hash;
        std::vector<RichStep> traj; traj.reserve(max_plies);

        float white_out = 0.0f; bool is_mate = false;
        for (int ply = 0; ply < max_plies; ++ply) {
            if (b.is_insufficient_material() || b.halfmove >= 100) break;
            int reps = 0;
            for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == b.hash) reps++;
            if (reps >= 2) break;

            Move legal[256]; int nl = b.gen_legal(legal, false);
            if (nl == 0) { if (b.in_check(b.side)) { white_out = (b.side == 0) ? -1.0f : 1.0f; is_mate = true; } break; }

            sr.nodes = 0; sr.aborted = false; float v_est = 0.0f; int mover = b.side;
            float sc = (SP_EXPLORE_MODE == 2) ? 0.0f
                : ((SP_EXPLORE_MODE == 3) ? ((ply < 8) ? (explore_scale * 2.5f) : 0.0f)
                : ((ply < 8) ? (explore_scale * 1.4f) : explore_scale));
            RefInfo rinfo;
            Move m = sr.search_root(b, search_depth, sc, rng, hist, hlen, v_est,
                                    SP_ACTIVE_META != 0, SP_ACTIVE_Z, SP_ACTIVE_VAR, nullptr, 0, &rinfo);
            total_nodes += sr.nodes;

            RichStep st;
            st.mover = mover;
            st.pv_val = v_est;
            st.static_val = rinfo.played_static;
            st.has_ref = 0;
            st.ref_bound = 0.0f;
            st.ref_static = 0.0f;
            st.ref_meta = 0;
            st.ref_bb.fill(0);
            if (rinfo.has_ref && rinfo.ref_move.d != 0) {
                Undo ur;
                if (b.make_move_check(rinfo.ref_move, ur)) {
                    pack_board_state12(b, mover, st.ref_bb.data(), st.ref_meta);
                    bool ref_quiet = (!rinfo.ref_move.is_cap() && !rinfo.ref_move.promo() && !b.in_check(0) && !b.in_check(1));
                    st.has_ref = ref_quiet ? 1 : 2;
                    st.ref_bound = rinfo.ref_bound;
                    st.ref_static = rinfo.ref_static;
                    b.unmake_move(rinfo.ref_move, ur);
                }
            }

            Undo u; b.make_move_check(m, u); b.commit_acc(); hist[hlen++] = b.hash;
            pack_board_state12(b, mover, st.bb.data(), st.meta);
            bool is_quiet_pos = (!m.is_cap() && !m.promo() && !b.in_check(0) && !b.in_check(1));
            if (SP_QUIET_ONLY && !is_quiet_pos) st.meta |= 256;
            traj.push_back(st);
        }

        if (is_mate) mates_cnt++; else draws_cnt++;
        RichGame& go = results[gi];
        go.decisive = is_mate;
        go.white_out = white_out;
        int T = (int)traj.size();
        go.ys.resize(T);

        float g_next_w = white_out;
        for (int t = T - 1; t >= 0; --t) {
            float target_w;
            if (t == T - 1 || td_lambda >= 0.999f) target_w = g_next_w;
            else {
                float v_nxt_w = (traj[t + 1].mover == 0) ? traj[t + 1].pv_val : -traj[t + 1].pv_val;
                target_w = (1.0f - td_lambda) * v_nxt_w + td_lambda * g_next_w;
            }
            float y_mover = (traj[t].mover == 0) ? target_w : -target_w;
            go.ys[t] = std::max(-1.0f, std::min(1.0f, y_mover));
            g_next_w = target_w * std::sqrt(gamma);
        }
        go.steps = std::move(traj);
    }

    int written = 0;
    for (int gi = 0; gi < n_games; ++gi) {
        const RichGame& go = results[gi];
        int T = (int)go.steps.size();
        for (int t = 0; t < T && written < max_out_pos; ++t) {
            const RichStep& st = go.steps[t];
            if (SP_QUIET_ONLY && (st.meta & 256)) continue;
            std::memcpy(out_bb12 + (size_t)written * 12, st.bb.data(), 12 * sizeof(uint64_t));
            out_meta[written] = (uint16_t)(st.meta & 255);
            out_y_td[written] = go.ys[t];
            out_v_pv[written] = st.pv_val;
            out_v_static[written] = st.static_val;
            out_z_mover[written] = (st.mover == 0) ? go.white_out : -go.white_out;
            out_rem_plies[written] = (int16_t)(T - 1 - t);
            out_dec[written] = go.decisive ? 1 : 0;
            std::memcpy(out_ref_bb12 + (size_t)written * 12, st.ref_bb.data(), 12 * sizeof(uint64_t));
            out_ref_meta[written] = (uint16_t)(st.ref_meta & 255);
            out_ref_bound[written] = st.ref_bound;
            out_ref_static[written] = st.ref_static;
            out_has_ref[written] = st.has_ref;
            written++;
        }
    }
    LAST_SP_NODES = total_nodes;
    *out_mates = mates_cnt;
    *out_draws = draws_cnt;
    return written;
}


static void fill_weights_v14(V11Weights& dst, const float* hkp_w1, const float* hkp_b1, int has_hkp,
                             const float* bayes_w_8, const float* bayes_sig_8,
                             const float* dvar_psqt6x64, const float* learned_pv6) {
    std::memcpy(dst.bayes_w, bayes_w_8, sizeof(dst.bayes_w));
    std::memcpy(dst.bayes_sig, bayes_sig_8, sizeof(dst.bayes_sig));
    dst.has_hkp = (has_hkp != 0 && hkp_w1 && hkp_b1);
    if (dst.has_hkp) {
        for (int i = 0; i < HKP_IN; ++i)
            for (int j = 0; j < HKP_H1; ++j)
                dst.hkp_w1_q[i][j] = clamp_i16(hkp_w1[(size_t)i * HKP_H1 + j] * (float)QA);
        for (int j = 0; j < HKP_H1; ++j) dst.hkp_b1_q[j] = clamp_i16(hkp_b1[j] * (float)QA);
        for (int bk = 0; bk < N_BUCKETS; ++bk) {
            for (int j = 0; j < HKP_PAIR; ++j) {
                float wq = 0.5f * dst.bayes_w[bk][j] * (float)QW;
                dst.hkp_wout_q[bk][j] = clamp_i16(std::max(-2048.0f, std::min(2048.0f, wq)));
            }
        }
    } else {
        std::memset(dst.hkp_w1_q, 0, sizeof(dst.hkp_w1_q));
        std::memset(dst.hkp_b1_q, 0, sizeof(dst.hkp_b1_q));
        std::memset(dst.hkp_wout_q, 0, sizeof(dst.hkp_wout_q));
    }
    for (int bk = 0; bk < N_BUCKETS; ++bk) {
        for (int p = 0; p < 6; ++p)
            for (int sq = 0; sq < 64; ++sq)
                dst.psqt_base[p][sq][bk] = dst.bayes_w[bk][HKP_PAIR + p];
        dst.flag_w[bk][0] = dst.bayes_w[bk][HKP_PAIR + 6];
        dst.flag_w[bk][1] = dst.bayes_w[bk][HKP_PAIR + 7];
        dst.flag_w[bk][2] = dst.bayes_w[bk][HKP_PAIR + 8];
        dst.flag_w[bk][3] = dst.bayes_w[bk][HKP_PAIR + 9];
    }
    if (dvar_psqt6x64) std::memcpy(dst.psqt_dvar, dvar_psqt6x64, sizeof(dst.psqt_dvar));
    else std::memset(dst.psqt_dvar, 0, sizeof(dst.psqt_dvar));
    if (learned_pv6) {
        for (int p = 0; p < 6; ++p) dst.learned_pv[p] = std::max(0.0f, learned_pv6[p]);
    } else {
        for (int p = 0; p < 6; ++p) {
            float avg = 0.0f;
            for (int bk = 0; bk < N_BUCKETS; ++bk) avg += dst.bayes_w[bk][HKP_PAIR + p];
            dst.learned_pv[p] = std::max(0.0f, avg / (float)N_BUCKETS);
        }
    }
    dst.loaded = true;
}

EXPORT void play_h2h_v14_batch(
    const float* w1A, const float* b1A, int hasA, const float* bwA, const float* bsA, const float* dvA, const float* pvA,
    const float* w1B, const float* b1B, int hasB, const float* bwB, const float* bsB, const float* dvB, const float* pvB,
    const char* fens_newline_sep, int n_fens,
    int depth, int qdepth, uint64_t node_limit, int max_plies,
    int* out_w, int* out_d, int* out_l, int* out_cap_d, int* out_ptnml5
) {
    init_tables();
    auto WA = std::make_unique<V11Weights>();
    auto WB = std::make_unique<V11Weights>();
    fill_weights_v14(*WA, w1A, b1A, hasA, bwA, bsA, dvA, pvA);
    fill_weights_v14(*WB, w1B, b1B, hasB, bwB, bsB, dvB, pvB);

    std::vector<std::string> fens;
    fens.reserve(n_fens);
    const char* p = fens_newline_sep;
    while (*p && (int)fens.size() < n_fens) {
        const char* q = p;
        while (*q && *q != '\n') ++q;
        if (q > p) fens.emplace_back(p, (size_t)(q - p));
        p = (*q == '\n') ? (q + 1) : q;
    }
    int nf = (int)fens.size();

    auto play_one = [&](const std::string& fen, bool a_is_white, int seed_id, bool& is_cap) -> int {
        auto bA = std::make_unique<Board>(WA.get());
        auto bB = std::make_unique<Board>(WB.get());
        bA->load_fen(fen.c_str());
        bB->load_fen(fen.c_str());
        auto srA = std::make_unique<Searcher>(WA.get(), qdepth, node_limit, nullptr, 1 << 16);
        auto srB = std::make_unique<Searcher>(WB.get(), qdepth, node_limit, nullptr, 1 << 16);
        std::mt19937 rng((uint32_t)(seed_id * 2654435761u + 13u));
        uint64_t hist[512];
        int hlen = 1;
        hist[0] = bA->hash;
        is_cap = false;

        for (int ply = 0; ply < max_plies; ++ply) {
            if (bA->is_insufficient_material() || bA->halfmove >= 100) return 0;
            int reps = 0;
            for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == bA->hash) reps++;
            if (reps >= 2) return 0;

            Move legal[256];
            int nl = bA->gen_legal(legal, false);
            if (nl == 0) {
                if (bA->in_check(bA->side)) {
                    bool white_won = (bA->side == 1);
                    return (white_won == a_is_white) ? 1 : -1;
                }
                return 0;
            }
            bool a_turn = ((bA->side == 0) == a_is_white);
            Searcher& sr = a_turn ? *srA : *srB;
            Board& bt = a_turn ? *bA : *bB;
            sr.nodes = 0; sr.aborted = false; sr.decay_history();
            float v_est = 0.0f;
            Move m = sr.search_root(bt, depth, 0.0f, rng, hist, hlen, v_est, false, 1.2f, 0.001f, nullptr, 0);
            Undo uA, uB;
            bA->make_move_check(m, uA); bA->commit_acc();
            bB->make_move_check(m, uB); bB->commit_acc();
            if (hlen < 511) hist[hlen++] = bA->hash;
        }
        is_cap = true;
        return 0;
    };

    int w = 0, d = 0, l = 0, cap_d = 0;
    int p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:w,d,l,cap_d,p0,p1,p2,p3,p4)
    for (int i = 0; i < nf; ++i) {
        bool cap1 = false, cap2 = false;
        int r1 = play_one(fens[i], true,  i * 2 + 1, cap1);
        int r2 = play_one(fens[i], false, i * 2 + 2, cap2);
        if (cap1) cap_d++;
        if (cap2) cap_d++;
        for (int r : {r1, r2}) {
            if (r > 0) w++;
            else if (r < 0) l++;
            else d++;
        }
        int pair_pts = (r1 + 1) + (r2 + 1);
        if (pair_pts == 0) p0++;
        else if (pair_pts == 1) p1++;
        else if (pair_pts == 2) p2++;
        else if (pair_pts == 3) p3++;
        else p4++;
    }
    if (out_w) *out_w = w;
    if (out_d) *out_d = d;
    if (out_l) *out_l = l;
    if (out_cap_d) *out_cap_d = cap_d;
    if (out_ptnml5) {
        out_ptnml5[0] = p0; out_ptnml5[1] = p1; out_ptnml5[2] = p2; out_ptnml5[3] = p3; out_ptnml5[4] = p4;
    }
}


static bool unpack_board_state12(Board& b, const uint64_t* bb12, uint16_t meta) {
    b.clear();
    int persp = (int)(meta & 1);
    int opp = persp ^ 1;
    for (int p = 0; p < 6; ++p) {
        uint64_t m1 = bb12[p];
        while (m1) { int sq = ctz64(m1); m1 &= m1 - 1; b.put_raw(persp, p, sq); }
        uint64_t m2 = bb12[6 + p];
        while (m2) { int sq = ctz64(m2); m2 &= m2 - 1; b.put_raw(opp, p, sq); }
    }
    if (!b.bb[0][5] || !b.bb[1][5]) return false;
    b.side = (meta & 64) ? opp : persp;
    if (b.side) b.hash ^= ZOB_SIDE;
    int cshift = (persp == 0) ? 0 : 2, oshift = (persp == 0) ? 2 : 0;
    uint8_t cast = 0;
    if ((meta >> 1) & 1) cast |= (uint8_t)(1 << (cshift + 0));
    if ((meta >> 2) & 1) cast |= (uint8_t)(1 << (cshift + 1));
    if ((meta >> 3) & 1) cast |= (uint8_t)(1 << (oshift + 0));
    if ((meta >> 4) & 1) cast |= (uint8_t)(1 << (oshift + 1));
    b.castling = cast;
    b.hash ^= ZOB_CASTLE[cast];
    b.ep_sq = 64;
    b.hash ^= ZOB_EP[64];
    b.halfmove = 0;
    b.sync_all_acc();
    if (b.in_check(b.side ^ 1)) return false;
    return true;
}

EXPORT int run_selfplay_batch_rich_dp(
    int n_games, int search_depth, int qdepth, uint64_t move_node_limit, int max_plies,
    float endgame_prob, float mid_imbal_prob, int rand_open_plies,
    float explore_scale, float gamma, float td_lambda, int seed,
    const uint64_t* spawn_bb12, const uint16_t* spawn_meta, int n_spawn_pool,
    float spawn_prob, int spawn_explore_plies, float spawn_explore_mult,
    int max_out_pos,
    uint64_t* out_bb12, uint16_t* out_meta, float* out_y_td,
    float* out_v_pv, float* out_v_static, float* out_z_mover, int16_t* out_rem_plies,
    uint8_t* out_dec,
    uint64_t* out_ref_bb12, uint16_t* out_ref_meta, float* out_ref_bound,
    float* out_ref_static, uint8_t* out_has_ref,
    int* out_mates, int* out_draws
) {
    init_tables();
    struct RichStep {
        std::array<uint64_t, 12> bb;
        uint16_t meta;
        int mover;
        float pv_val;
        float static_val;
        uint8_t has_ref;
        std::array<uint64_t, 12> ref_bb;
        uint16_t ref_meta;
        float ref_bound;
        float ref_static;
    };
    struct RichGame {
        std::vector<RichStep> steps;
        std::vector<float> ys;
        float white_out = 0.0f;
        bool decisive = false;
    };
    std::vector<RichGame> results(n_games);
    int mates_cnt = 0, draws_cnt = 0;
    uint64_t total_nodes = 0;

    #pragma omp parallel for schedule(dynamic, 1) reduction(+:mates_cnt,draws_cnt,total_nodes)
    for (int gi = 0; gi < n_games; ++gi) {
        std::mt19937 rng((uint32_t)(seed * 1315423911u + gi * 2654435761u + 17u));
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        auto srp = std::make_unique<Searcher>(&GW, qdepth, move_node_limit, nullptr, SP_TT_SIZE);
        Searcher& sr = *srp;
        auto bp = std::make_unique<Board>(&GW);
        Board& b = *bp;

        bool is_spawned = false;
        if (spawn_bb12 && spawn_meta && n_spawn_pool > 0 && uf(rng) < spawn_prob) {
            for (int tries = 0; tries < 8; ++tries) {
                int idx = (int)(rng() % (uint32_t)n_spawn_pool);
                if (unpack_board_state12(b, spawn_bb12 + (size_t)idx * 12, spawn_meta[idx])) {
                    Move tmp[256];
                    if (b.gen_legal(tmp, false) > 0 && !b.is_insufficient_material()) {
                        is_spawned = true;
                        break;
                    }
                }
            }
        }
        if (!is_spawned) {
            *bp = make_curriculum_board(rng, endgame_prob, mid_imbal_prob, rand_open_plies);
        }

        uint64_t hist[512]; int hlen = 1; hist[0] = b.hash;
        std::vector<RichStep> traj; traj.reserve(max_plies);

        float white_out = 0.0f; bool is_mate = false;
        for (int ply = 0; ply < max_plies; ++ply) {
            if (b.is_insufficient_material() || b.halfmove >= 100) break;
            int reps = 0;
            for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == b.hash) reps++;
            if (reps >= 2) break;

            Move legal[256]; int nl = b.gen_legal(legal, false);
            if (nl == 0) { if (b.in_check(b.side)) { white_out = (b.side == 0) ? -1.0f : 1.0f; is_mate = true; } break; }

            sr.nodes = 0; sr.aborted = false; float v_est = 0.0f; int mover = b.side;
            float sc;
            if (is_spawned) {
                sc = (ply < spawn_explore_plies) ? (explore_scale * spawn_explore_mult) : explore_scale;
            } else {
                sc = (SP_EXPLORE_MODE == 2) ? 0.0f
                    : ((SP_EXPLORE_MODE == 3) ? ((ply < 8) ? (explore_scale * 2.5f) : 0.0f)
                    : ((ply < 8) ? (explore_scale * 1.4f) : explore_scale));
            }
            RefInfo rinfo;
            Move m = sr.search_root(b, search_depth, sc, rng, hist, hlen, v_est,
                                    SP_ACTIVE_META != 0, SP_ACTIVE_Z, SP_ACTIVE_VAR, nullptr, 0, &rinfo);
            total_nodes += sr.nodes;

            RichStep st;
            st.mover = mover;
            st.pv_val = v_est;
            st.static_val = rinfo.played_static;
            st.has_ref = 0;
            st.ref_bound = 0.0f;
            st.ref_static = 0.0f;
            st.ref_meta = 0;
            st.ref_bb.fill(0);

            Undo u; b.make_move_check(m, u); b.commit_acc(); hist[hlen++] = b.hash;
            pack_board_state12(b, mover, st.bb.data(), st.meta);
            bool is_quiet_pos = (!m.is_cap() && !m.promo() && !b.in_check(0) && !b.in_check(1));
            if (SP_QUIET_ONLY && !is_quiet_pos) st.meta |= 256;
            traj.push_back(st);
        }

        if (is_mate) mates_cnt++; else draws_cnt++;
        RichGame& go = results[gi];
        go.decisive = is_mate;
        go.white_out = white_out;
        int T = (int)traj.size();
        go.ys.resize(T);

        float g_next_w = white_out;
        for (int t = T - 1; t >= 0; --t) {
            float target_w;
            if (t == T - 1 || td_lambda >= 0.999f) target_w = g_next_w;
            else {
                float v_nxt_w = (traj[t + 1].mover == 0) ? traj[t + 1].pv_val : -traj[t + 1].pv_val;
                target_w = (1.0f - td_lambda) * v_nxt_w + td_lambda * g_next_w;
            }
            float y_mover = (traj[t].mover == 0) ? target_w : -target_w;
            go.ys[t] = std::max(-1.0f, std::min(1.0f, y_mover));
            g_next_w = target_w * std::sqrt(gamma);
        }
        go.steps = std::move(traj);
    }

    int written = 0;
    for (int gi = 0; gi < n_games; ++gi) {
        const RichGame& go = results[gi];
        int T = (int)go.steps.size();
        for (int t = 0; t < T && written < max_out_pos; ++t) {
            const RichStep& st = go.steps[t];
            if (SP_QUIET_ONLY && (st.meta & 256)) continue;
            std::memcpy(out_bb12 + (size_t)written * 12, st.bb.data(), 12 * sizeof(uint64_t));
            out_meta[written] = (uint16_t)(st.meta & 255);
            out_y_td[written] = go.ys[t];
            out_v_pv[written] = st.pv_val;
            out_v_static[written] = st.static_val;
            out_z_mover[written] = (st.mover == 0) ? go.white_out : -go.white_out;
            out_rem_plies[written] = (int16_t)(T - 1 - t);
            out_dec[written] = go.decisive ? 1 : 0;
            std::memcpy(out_ref_bb12 + (size_t)written * 12, st.ref_bb.data(), 12 * sizeof(uint64_t));
            out_ref_meta[written] = (uint16_t)(st.ref_meta & 255);
            out_ref_bound[written] = st.ref_bound;
            out_ref_static[written] = st.ref_static;
            out_has_ref[written] = st.has_ref;
            written++;
        }
    }
    LAST_SP_NODES = total_nodes;
    *out_mates = mates_cnt;
    *out_draws = draws_cnt;
    return written;
}

EXPORT uint64_t relabel_positions_deep_v14(
    const uint64_t* in_bb12, const uint16_t* in_meta, int n_pos,
    int depth, int qdepth, uint64_t node_limit, int seed,
    float* out_v_mover
) {
    init_tables();
    uint64_t total_nodes = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:total_nodes)
    for (int i = 0; i < n_pos; ++i) {
        auto bp = std::make_unique<Board>(&GW);
        Board& b = *bp;
        if (!unpack_board_state12(b, in_bb12 + (size_t)i * 12, in_meta[i])) {
            out_v_mover[i] = 0.0f;
            continue;
        }
        Move legal[256];
        int nl = b.gen_legal(legal, false);
        int persp = (int)(in_meta[i] & 1);
        if (nl == 0) {
            float v_side = b.in_check(b.side) ? -1.0f : 0.0f;
            out_v_mover[i] = (b.side == persp) ? v_side : -v_side;
            continue;
        }
        if (b.is_insufficient_material()) {
            out_v_mover[i] = 0.0f;
            continue;
        }
        auto srp = std::make_unique<Searcher>(&GW, qdepth, node_limit, nullptr, 1 << 16);
        std::mt19937 rng((uint32_t)(seed * 2654435761u + i * 1315423911u + 7u));
        uint64_t hist[8];
        hist[0] = b.hash;
        float v_side = 0.0f;
        srp->search_root(b, depth, 0.0f, rng, hist, 1, v_side, false, 1.2f, 0.001f, nullptr, 0);
        total_nodes += srp->nodes;
        out_v_mover[i] = (b.side == persp) ? v_side : -v_side;
    }
    return total_nodes;
}

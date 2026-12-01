#pragma once
#include <string>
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
static constexpr int ACC_STACK_SZ = 144;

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


static constexpr int QA = 255;
static constexpr int QW = 4096;
static constexpr float Q_INV_SCALE = 4.0f / ((float)QA * (float)QA * (float)QW);

struct V14Weights {
    alignas(32) int16_t hkp_w1_q[HKP_IN][HKP_H1];
    alignas(32) int16_t hkp_b1_q[HKP_H1];
    alignas(32) int16_t hkp_wout_q[N_BUCKETS][HKP_PAIR];
    alignas(32) float   psqt_base[6][64][N_BUCKETS];
    alignas(32) float   flag_w[N_BUCKETS][4];
    alignas(32) float   psqt_dvar[6][64];
    float learned_pv[6];
    int   see_val[6];
    float cp_scale = 2000.0f;
    float h12_p25 = 0.000017f;
    float h12_p75 = 0.000018f;
    bool  loaded = false;
    bool  has_hkp = false;

    bool load_bv14(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        char magic[8];
        if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "BV14NNUE", 8) != 0) { std::fclose(f); return false; }
        uint32_t hdr[4];
        if (std::fread(hdr, sizeof(uint32_t), 4, f) != 4) { std::fclose(f); return false; }
        if (hdr[0] != (uint32_t)HKP_IN || hdr[1] != (uint32_t)HKP_H1 || hdr[2] != (uint32_t)N_BUCKETS) { std::fclose(f); return false; }
        bool ok = true;
        ok = ok && (std::fread(hkp_w1_q, sizeof(int16_t), (size_t)HKP_IN * HKP_H1, f) == (size_t)HKP_IN * HKP_H1);
        ok = ok && (std::fread(hkp_b1_q, sizeof(int16_t), HKP_H1, f) == (size_t)HKP_H1);
        ok = ok && (std::fread(hkp_wout_q, sizeof(int16_t), (size_t)N_BUCKETS * HKP_PAIR, f) == (size_t)N_BUCKETS * HKP_PAIR);
        ok = ok && (std::fread(psqt_base, sizeof(float), (size_t)6 * 64 * N_BUCKETS, f) == (size_t)6 * 64 * N_BUCKETS);
        ok = ok && (std::fread(flag_w, sizeof(float), (size_t)N_BUCKETS * 4, f) == (size_t)N_BUCKETS * 4);
        ok = ok && (std::fread(psqt_dvar, sizeof(float), (size_t)6 * 64, f) == (size_t)6 * 64);
        ok = ok && (std::fread(learned_pv, sizeof(float), 6, f) == 6);
        float p2575[2];
        ok = ok && (std::fread(p2575, sizeof(float), 2, f) == 2);
        std::fclose(f);
        if (!ok) return false;
        h12_p25 = p2575[0]; h12_p75 = p2575[1];
        float lp = std::max(0.02f, learned_pv[0]);
        cp_scale = 100.0f / lp;
        for (int p = 0; p < 5; ++p) see_val[p] = std::max(20, (int)std::lrintf(learned_pv[p] * cp_scale));
        see_val[5] = 20000;
        loaded = true;
        has_hkp = true;
        return true;
    }
};
static V14Weights GW;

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
    uint64_t nonpawn_hash[2];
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
    uint64_t bb[2][6];
    uint64_t occ[2];
    uint64_t all_occ;
    int8_t pc[64];
    int8_t col[64];
    uint8_t side, castling, ep_sq, halfmove;
    uint64_t hash;
    uint64_t pawn_hash;
    uint64_t nonpawn_hash[2];
    alignas(32) float psqt_acc[2][N_BUCKETS];
    float diag_var_acc[2];
    int acc_ply;
    AccEntry acc_stack[ACC_STACK_SZ];

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = all_occ = 0;
        std::memset(pc, -1, sizeof(pc));
        std::memset(col, -1, sizeof(col));
        side = 0; castling = 0; ep_sq = 64; halfmove = 0; hash = 0; pawn_hash = 0; nonpawn_hash[0] = nonpawn_hash[1] = 0;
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
        if (!GW.has_hkp) return;
        int16_t* dst = ae.acc[pov_c];
        std::memcpy(dst, GW.hkp_b1_q, HKP_H1 * sizeof(int16_t));
        for (int pc_c = 0; pc_c < 2; ++pc_c) {
            int p_max = (pc_c == pov_c) ? 5 : 6; // include enemy King (p=5 -> rel_p=10)!
            for (int p = 0; p < p_max; ++p) {
                uint64_t t = bb[pc_c][p];
                while (t) {
                    int sq = ctz64(t); t &= t - 1;
                    const int16_t* row = GW.hkp_w1_q[hkp_feat_index(nkb, nhm, pov_c, pc_c, p, sq)];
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
        if (!GW.has_hkp) return;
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
                const int16_t* r0 = GW.hkp_w1_q[r_idx[0]];
                const int16_t* a0 = GW.hkp_w1_q[a_idx[0]];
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
                const int16_t* r0 = GW.hkp_w1_q[r_idx[0]];
                const int16_t* r1 = GW.hkp_w1_q[r_idx[1]];
                const int16_t* a0 = GW.hkp_w1_q[a_idx[0]];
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
                    const int16_t* rr = GW.hkp_w1_q[r_idx[r]];
                    #ifdef __AVX2__
                    for (int j = 0; j < HKP_H1; j += 16)
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + j)), _mm256_load_si256((const __m256i*)(rr + j))));
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] -= rr[j];
                    #endif
                }
                for (int a = 0; a < na; ++a) {
                    const int16_t* aa = GW.hkp_w1_q[a_idx[a]];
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
        if (!GW.has_hkp) return;
        ensure_acc_side(0);
        ensure_acc_side(1);
    }

    inline void sync_all_acc() {
        std::memset(psqt_acc, 0, sizeof(psqt_acc));
        diag_var_acc[0] = diag_var_acc[1] = 0.0f;
        if (GW.loaded) {
            for (int c = 0; c < 2; ++c) {
                int fl = c ? 56 : 0;
                for (int p = 0; p < 6; ++p) {
                    uint64_t t = bb[c][p];
                    while (t) {
                        int sq_c = ctz64(t) ^ fl; t &= t - 1;
                        for (int bk = 0; bk < N_BUCKETS; ++bk) psqt_acc[c][bk] += GW.psqt_base[p][sq_c][bk];
                        diag_var_acc[c] += GW.psqt_dvar[p][sq_c];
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
        else if (p < 5) nonpawn_hash[c] ^= ZOB_PC[c][p][sq];
    }

    inline void put(int c, int p, int sq) {
        put_raw(c, p, sq);
        if (GW.loaded) {
            int sq_c = sq ^ (c ? 56 : 0);
            const float* pb = GW.psqt_base[p][sq_c];
            float* ac = psqt_acc[c];
            for (int bk = 0; bk < N_BUCKETS; ++bk) ac[bk] += pb[bk];
            diag_var_acc[c] += GW.psqt_dvar[p][sq_c];
        }
    }

    inline void rem(int c, int p, int sq) {
        uint64_t m = ~(1ULL << sq);
        bb[c][p] &= m; occ[c] &= m; all_occ &= m;
        pc[sq] = -1; col[sq] = -1;
        hash ^= ZOB_PC[c][p][sq];
        if (p == 0) pawn_hash ^= ZOB_PC[c][0][sq];
        else if (p < 5) nonpawn_hash[c] ^= ZOB_PC[c][p][sq];
        if (GW.loaded) {
            int sq_c = sq ^ (c ? 56 : 0);
            const float* pb = GW.psqt_base[p][sq_c];
            float* ac = psqt_acc[c];
            for (int bk = 0; bk < N_BUCKETS; ++bk) ac[bk] -= pb[bk];
            diag_var_acc[c] -= GW.psqt_dvar[p][sq_c];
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
        u.castling = castling; u.ep_sq = ep_sq; u.halfmove = halfmove; u.hash = hash; u.pawn_hash = pawn_hash; u.nonpawn_hash[0] = nonpawn_hash[0]; u.nonpawn_hash[1] = nonpawn_hash[1]; u.captured = -1;
        std::memcpy(u.psqt_acc, psqt_acc, sizeof(psqt_acc));
        u.diag_var_acc[0]  = diag_var_acc[0];  u.diag_var_acc[1]  = diag_var_acc[1];

        int f = m.from(), t = m.to(), c = side, opp = c ^ 1, pt = pc[f];
        int placed_pt = m.promo() ? m.promo() : pt;
        DirtyDelta* dptr = nullptr;
        if (GW.has_hkp) {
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
        castling = u.castling; ep_sq = u.ep_sq; halfmove = u.halfmove; hash = u.hash; pawn_hash = u.pawn_hash; nonpawn_hash[0] = u.nonpawn_hash[0]; nonpawn_hash[1] = u.nonpawn_hash[1];
        std::memcpy(psqt_acc, u.psqt_acc, sizeof(psqt_acc));
        diag_var_acc[0]  = u.diag_var_acc[0];  diag_var_acc[1]  = u.diag_var_acc[1];
        if (GW.has_hkp) acc_ply--;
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


static inline float eval_v14_raw_persp(const Board& b, int persp, const V14Weights& W) {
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
            __m256i pm = _mm256_mulhi_epi16(_mm256_slli_epi16(ml, 7), _mm256_slli_epi16(mh, 7));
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

static inline int eval_stm_cp(const Board& b, const V14Weights& W) {
    float mu_prev = eval_v14_raw_persp(b, b.side ^ 1, W);
    int cp = (int)std::lrintf(-mu_prev * W.cp_scale);
    return std::max(-25000, std::min(25000, cp));
}

static inline std::string move_to_uci_str(Move m) {
    if (m.d == 0) return "0000";
    char buf[6];
    buf[0] = (char)('a' + (m.from() & 7));
    buf[1] = (char)('1' + (m.from() >> 3));
    buf[2] = (char)('a' + (m.to() & 7));
    buf[3] = (char)('1' + (m.to() >> 3));
    int pr = m.promo();
    if (pr) {
        static const char pc[6] = {0, 'n', 'b', 'r', 'q', 0};
        buf[4] = pc[pr]; buf[5] = 0;
    } else {
        buf[4] = 0;
    }
    return std::string(buf);
}

static inline Move parse_uci_move(Board& b, const std::string& s) {
    Move ms[256];
    int nl = b.gen_legal(ms, false);
    for (int i = 0; i < nl; ++i) {
        if (move_to_uci_str(ms[i]) == s) return ms[i];
    }
    return Move{0};
}


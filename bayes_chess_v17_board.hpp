#pragma once
/*
 * Zero-Softmax Bayesian Chess V15.2 Board & Dual-Format AVX2 NNUE Core (.bv14 + .bv15 Deep L1->L2->L3)
 * ======================================================================================================
 * 100% Pure Self-Play RL:
 *   - ZERO softmax anywhere (Pairwise Mul + Dual CReLU/SCReLU + Exact Closed-Form Bayesian Cholesky)
 *   - ZERO Stockfish / human PGN imitation
 *   - ZERO hardcoded piece values (SEE, MVV-LVA, centipawn scale strictly from emergent learned_pv[])
 *
 * Supports BOTH:
 *   - BV14NNUE: HalfKAv2_hm (22,528 -> 1,024 -> 512 Pairwise Antisymmetric -> 8 Cholesky Heads)
 *   - BV15NNUE: HalfKAv2_hm (22,528 -> 1,024 STM+NSTM Pairwise uint8 + King-Rel PSQT Skip
 *               -> L2 1024->16 AVX2 int8 _mm256_maddubs_epi16
 *               -> L3 30->32 SCReLU -> 8x58 Exact Bayesian Cholesky Posterior!)
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <string>
#include <vector>

static inline int ctz64(uint64_t x) { return __builtin_ctzll(x); }
static inline int popcnt64(uint64_t x) { return __builtin_popcountll(x); }

// ---------------------------------------------------------------------------
// Precomputed Bitboard & Magic Bitboard Tables
// ---------------------------------------------------------------------------
static uint64_t KNIGHT_ATK[64];
static uint64_t KING_ATK[64];
static uint64_t PAWN_ATK[2][64];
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

static constexpr int HKP_BUCKETS  = 32;
static constexpr int HKP_IN       = HKP_BUCKETS * 11 * 64; // 22,528
#ifndef HKP_H1_VAL
#define HKP_H1_VAL 1024
#endif
static constexpr int HKP_H1       = HKP_H1_VAL;
static constexpr int HKP_PAIR     = HKP_H1 / 2;
static constexpr int N_BUCKETS    = 8;
#ifndef V15_L2_OUT_VAL
#define V15_L2_OUT_VAL 16
#endif
static constexpr int V15_L2_OUT   = V15_L2_OUT_VAL;
static constexpr int V15_L2_NL    = V15_L2_OUT - 1;
static constexpr int V15_L3_IN    = 2 * V15_L2_NL;
static constexpr int V15_L3_PAD   = ((V15_L3_IN + 7) / 8) * 8;
static constexpr int V15_L3_OUT   = 32;
static constexpr int V15_PHI_P1   = V15_L3_OUT + V15_L2_NL + 1 + 1 + 6 + 2 + 1; // 58 (L2=16) or 74 (L2=32)
static constexpr int ACC_STACK_SZ = 144;

static constexpr int QA           = 255;
static constexpr int QW_V14       = 4096;
static constexpr int QW2_V15      = 128;
static constexpr float Q_INV_V14  = 4.0f / ((float)QA * (float)QA * (float)QW_V14);
static constexpr float Q_INV_L2   = 512.0f / ((float)QA * (float)QA * (float)QW2_V15);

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
    uint64_t atk = 0; int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1, nf = f + 1; nr < 8 && nf < 8; ++nr, ++nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nr = r + 1, nf = f - 1; nr < 8 && nf >= 0; ++nr, --nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nr = r - 1, nf = f + 1; nr >= 0 && nf < 8; --nr, ++nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nr = r - 1, nf = f - 1; nr >= 0 && nf >= 0; --nr, --nf) { uint64_t b = 1ULL << (nr * 8 + nf); atk |= b; if (occ & b) break; }
    return atk;
}

static uint64_t rook_attacks_slow(int sq, uint64_t occ) {
    uint64_t atk = 0; int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1; nr < 8; ++nr) { uint64_t b = 1ULL << (nr * 8 + f); atk |= b; if (occ & b) break; }
    for (int nr = r - 1; nr >= 0; --nr) { uint64_t b = 1ULL << (nr * 8 + f); atk |= b; if (occ & b) break; }
    for (int nf = f + 1; nf < 8; ++nf) { uint64_t b = 1ULL << (r * 8 + nf); atk |= b; if (occ & b) break; }
    for (int nf = f - 1; nf >= 0; --nf) { uint64_t b = 1ULL << (r * 8 + nf); atk |= b; if (occ & b) break; }
    return atk;
}

static uint64_t bishop_mask(int sq) {
    uint64_t m = 0; int r = sq >> 3, f = sq & 7;
    for (int nr = r + 1, nf = f + 1; nr < 7 && nf < 7; ++nr, ++nf) m |= (1ULL << (nr * 8 + nf));
    for (int nr = r + 1, nf = f - 1; nr < 7 && nf > 0; ++nr, --nf) m |= (1ULL << (nr * 8 + nf));
    for (int nr = r - 1, nf = f + 1; nr > 0 && nf < 7; --nr, ++nf) m |= (1ULL << (nr * 8 + nf));
    for (int nr = r - 1, nf = f - 1; nr > 0 && nf > 0; --nr, --nf) m |= (1ULL << (nr * 8 + nf));
    return m;
}

static uint64_t rook_mask(int sq) {
    uint64_t m = 0; int r = sq >> 3, f = sq & 7;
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
// Dual-Format NNUE Weights (BV14NNUE & BV15NNUE Deep L1->L2->L3->Cholesky!)
// ---------------------------------------------------------------------------
struct NNUEWeights {
    int format = 0; // 14 = BV14NNUE, 15 = BV15NNUE
    alignas(32) int16_t hkp_w1_q[HKP_IN][HKP_H1];
    alignas(32) int16_t hkp_b1_q[HKP_H1];

    // BV14 fields
    alignas(32) int16_t hkp_wout_q[N_BUCKETS][HKP_PAIR];
    alignas(32) float   psqt_base[6][64][N_BUCKETS];
    alignas(32) float   flag_w[N_BUCKETS][4];
    alignas(32) float   psqt_dvar[6][64];

    // BV15 Deep fields
    alignas(32) float   v15_psqt[HKP_IN][N_BUCKETS];
    alignas(32) int8_t  v15_w2_q[N_BUCKETS][V15_L2_OUT][2 * HKP_PAIR];
    alignas(32) int8_t  v15_w2_sparse[N_BUCKETS][(2 * HKP_PAIR) / 4][V15_L2_OUT * 4];
    alignas(32) float   v15_b2[N_BUCKETS][V15_L2_OUT];
    alignas(32) float   v15_w3[N_BUCKETS][V15_L3_OUT][V15_L3_IN];
    alignas(32) float   v15_w3_pad[N_BUCKETS][V15_L3_OUT][V15_L3_PAD];
    alignas(32) float   v15_b3[N_BUCKETS][V15_L3_OUT];
    alignas(32) float   v15_wout[N_BUCKETS][V15_PHI_P1];
    alignas(32) float   v15_s8_diag[N_BUCKETS][V15_PHI_P1];
    float s8_p25 = 0.0f, s8_p75 = 1e9f, s8_p88 = 1e9f;
    bool  has_s8 = false;

    float learned_pv[6];
    int   see_val[6];
    float cp_scale = 2000.0f;
    float h12_p25 = 0.000017f;
    float h12_p75 = 0.000018f;
    uint32_t net_gen = 0;
    bool  loaded = false;
    bool  has_hkp = false;

    void finalize_pv(float pawn_unit = 100.0f) {
        float lp = std::max(0.02f, learned_pv[0]);
        cp_scale = pawn_unit / lp;
        for (int p = 0; p < 5; ++p) see_val[p] = std::max(20, (int)std::lrintf(learned_pv[p] * cp_scale));
        see_val[5] = 20000;
        net_gen++;
        loaded = true;
        has_hkp = true;
    }

    bool load_auto(const char* path) {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        char magic[8];
        if (std::fread(magic, 1, 8, f) != 8) { std::fclose(f); return false; }

        if (std::memcmp(magic, "BV14NNUE", 8) == 0) {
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
            format = 14;
            finalize_pv();
            return true;
        } else if (std::memcmp(magic, "BV15NNUE", 8) == 0) {
            uint32_t hdr[6];
            if (std::fread(hdr, sizeof(uint32_t), 6, f) != 6) { std::fclose(f); return false; }
            if (hdr[0] != (uint32_t)HKP_IN || hdr[1] != (uint32_t)HKP_H1 || hdr[2] != (uint32_t)N_BUCKETS ||
                hdr[3] != (uint32_t)V15_L2_OUT || hdr[4] != (uint32_t)V15_L3_OUT || hdr[5] != (uint32_t)V15_PHI_P1) {
                std::fclose(f); return false;
            }
            bool ok = true;
            ok = ok && (std::fread(hkp_w1_q, sizeof(int16_t), (size_t)HKP_IN * HKP_H1, f) == (size_t)HKP_IN * HKP_H1);
            ok = ok && (std::fread(hkp_b1_q, sizeof(int16_t), HKP_H1, f) == (size_t)HKP_H1);
            ok = ok && (std::fread(v15_psqt, sizeof(float), (size_t)HKP_IN * N_BUCKETS, f) == (size_t)HKP_IN * N_BUCKETS);
            ok = ok && (std::fread(v15_w2_q, sizeof(int8_t), (size_t)N_BUCKETS * V15_L2_OUT * 2 * HKP_PAIR, f) == (size_t)N_BUCKETS * V15_L2_OUT * 2 * HKP_PAIR);
            ok = ok && (std::fread(v15_b2, sizeof(float), (size_t)N_BUCKETS * V15_L2_OUT, f) == (size_t)N_BUCKETS * V15_L2_OUT);
            ok = ok && (std::fread(v15_w3, sizeof(float), (size_t)N_BUCKETS * V15_L3_OUT * V15_L3_IN, f) == (size_t)N_BUCKETS * V15_L3_OUT * V15_L3_IN);
            ok = ok && (std::fread(v15_b3, sizeof(float), (size_t)N_BUCKETS * V15_L3_OUT, f) == (size_t)N_BUCKETS * V15_L3_OUT);
            ok = ok && (std::fread(v15_wout, sizeof(float), (size_t)N_BUCKETS * V15_PHI_P1, f) == (size_t)N_BUCKETS * V15_PHI_P1);
            ok = ok && (std::fread(learned_pv, sizeof(float), 6, f) == 6);
            std::fclose(f);
            if (!ok) return false;
            std::memset(psqt_base, 0, sizeof(psqt_base));
            std::memset(psqt_dvar, 0, sizeof(psqt_dvar));
            std::memset(v15_w3_pad, 0, sizeof(v15_w3_pad));
            for (int b = 0; b < N_BUCKETS; ++b) {
                for (int k = 0; k < V15_L3_OUT; ++k)
                    std::memcpy(v15_w3_pad[b][k], v15_w3[b][k], V15_L3_IN * sizeof(float));
                for (int c = 0; c < (2 * HKP_PAIR) / 4; ++c) {
                    for (int k = 0; k < V15_L2_OUT; ++k) {
                        for (int r = 0; r < 4; ++r)
                            v15_w2_sparse[b][c][k * 4 + r] = v15_w2_q[b][k][c * 4 + r];
                    }
                }
            }
            format = 15;
            has_s8 = false;
            std::memset(v15_s8_diag, 0, sizeof(v15_s8_diag));
            {
                std::string s8p = std::string(path) + ".s8";
                FILE* fs = std::fopen(s8p.c_str(), "rb");
                if (fs) {
                    char sm[8]; int32_t nb = 0, pd = 0; float p25 = 0, p75 = 0, p88 = 0;
                    bool sok = (std::fread(sm, 1, 8, fs) == 8 && std::memcmp(sm, "BV15S8V1", 8) == 0);
                    sok = sok && (std::fread(&nb, 4, 1, fs) == 1 && std::fread(&pd, 4, 1, fs) == 1);
                    sok = sok && (nb == N_BUCKETS && pd == V15_PHI_P1);
                    sok = sok && (std::fread(&p25, 4, 1, fs) == 1 && std::fread(&p75, 4, 1, fs) == 1 && std::fread(&p88, 4, 1, fs) == 1);
                    sok = sok && (std::fread(v15_s8_diag, sizeof(float), (size_t)N_BUCKETS * V15_PHI_P1, fs) == (size_t)N_BUCKETS * V15_PHI_P1);
                    std::fclose(fs);
                    if (sok) { s8_p25 = p25; s8_p75 = p75; s8_p88 = p88; has_s8 = true; }
                }
            }
            finalize_pv();
            return true;
        }
        std::fclose(f);
        return false;
    }
};
static NNUEWeights GW;

static inline void king_bucket_info(uint64_t kbb, int persp, int& out_kb, int& out_hm) {
    int ksq = kbb ? ctz64(kbb) : (persp == 0 ? 4 : 60);
    int kpov = ksq ^ (persp ? 56 : 0);
    int hm = ((kpov & 7) >= 4) ? 7 : 0;
    int kb = (kpov >> 3) * 4 + ((kpov ^ hm) & 7);
    out_kb = kb; out_hm = hm;
}

static inline int hkp_feat_index(int kb, int hm, int pov_c, int pc_c, int p, int sq) {
    int rel_p = (pc_c == pov_c) ? p : (5 + p);
    int rel_sq = (sq ^ (pov_c ? 56 : 0)) ^ hm;
    return (kb * 11 + rel_p) * 64 + rel_sq;
}

static inline int material_bucket(int tot_np) {
    int b = (tot_np - 1) >> 2;
    return (b < 0) ? 0 : ((b >= N_BUCKETS) ? (N_BUCKETS - 1) : b);
}

// ---------------------------------------------------------------------------
// Move, Undo & Board with Lazy Fused-AVX2 Accumulator + King-Rel PSQT!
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
    uint64_t minor_hash;
    alignas(32) float psqt_acc[2][N_BUCKETS];
    float diag_var_acc[2];
};

struct FinnyEntry {
    alignas(32) int16_t acc[HKP_H1];
    alignas(32) float   psqt_k[N_BUCKETS];
    uint64_t bb[2][6];
    uint32_t net_gen = 0;
};

struct FinnyTable {
    FinnyEntry e[2][64];
    void clear() {
        for (int c = 0; c < 2; ++c)
            for (int s = 0; s < 64; ++s) e[c][s].net_gen = 0;
    }
};

struct DirtyDelta {
    uint8_t n_rem, n_add;
    int8_t rem_c[2], rem_p[2], rem_sq[2];
    int8_t add_c[2], add_p[2], add_sq[2];
    uint8_t king_moved;
};

struct AccEntry {
    alignas(32) int16_t acc[2][HKP_H1];
    alignas(32) float   psqt_k[2][N_BUCKETS]; // King-relative PSQT accumulator (BV15)!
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
    uint64_t minor_hash;
    alignas(32) float psqt_acc[2][N_BUCKETS];
    float diag_var_acc[2];
    int acc_ply;
    AccEntry acc_stack[ACC_STACK_SZ];
    FinnyTable* finny_tbl = nullptr;

    void clear() {
        std::memset(bb, 0, sizeof(bb));
        occ[0] = occ[1] = all_occ = 0;
        std::memset(pc, -1, sizeof(pc));
        std::memset(col, -1, sizeof(col));
        side = 0; castling = 0; ep_sq = 64; halfmove = 0; hash = 0; pawn_hash = 0; nonpawn_hash[0] = nonpawn_hash[1] = 0; minor_hash = 0;
        std::memset(psqt_acc, 0, sizeof(psqt_acc));
        diag_var_acc[0] = diag_var_acc[1] = 0.0f;
        acc_ply = 0;
        acc_stack[0].kb[0] = acc_stack[0].kb[1] = 0;
        acc_stack[0].khm[0] = acc_stack[0].khm[1] = 0;
        acc_stack[0].computed[0] = acc_stack[0].computed[1] = 1;
        std::memset(acc_stack[0].acc, 0, sizeof(acc_stack[0].acc));
        std::memset(acc_stack[0].psqt_k, 0, sizeof(acc_stack[0].psqt_k));
    }

    inline void refresh_hkp_side(int pov_c) const {
        AccEntry& ae = const_cast<AccEntry&>(acc_stack[acc_ply]);
        int nkb, nhm;
        king_bucket_info(bb[pov_c][5], pov_c, nkb, nhm);
        ae.kb[pov_c] = (int8_t)nkb; ae.khm[pov_c] = (uint8_t)nhm;
        ae.computed[pov_c] = 1;
        if (!GW.has_hkp) return;
        bool is_v15 = (GW.format == 15);

        // Finny King-Bucket Accumulator Cache: diff only changed pieces instead of all ~28!
        if (finny_tbl != nullptr) {
            int slot = (nkb << 1) | (nhm ? 1 : 0);
            FinnyEntry& fe = finny_tbl->e[pov_c][slot];
            if (fe.net_gen != GW.net_gen) {
                std::memcpy(fe.acc, GW.hkp_b1_q, HKP_H1 * sizeof(int16_t));
                std::memset(fe.psqt_k, 0, N_BUCKETS * sizeof(float));
                std::memset(fe.bb, 0, sizeof(fe.bb));
                fe.net_gen = GW.net_gen;
            }
            int r_idx[32], a_idx[32], nr = 0, na = 0;
            for (int pc_c = 0; pc_c < 2; ++pc_c) {
                int p_max = (pc_c == pov_c) ? 5 : 6;
                for (int p = 0; p < p_max; ++p) {
                    uint64_t cur = bb[pc_c][p];
                    uint64_t old = fe.bb[pc_c][p];
                    if (cur == old) continue;
                    uint64_t rem_bb = old & ~cur;
                    uint64_t add_bb = cur & ~old;
                    while (rem_bb) {
                        int sq = ctz64(rem_bb); rem_bb &= rem_bb - 1;
                        r_idx[nr++] = hkp_feat_index(nkb, nhm, pov_c, pc_c, p, sq);
                    }
                    while (add_bb) {
                        int sq = ctz64(add_bb); add_bb &= add_bb - 1;
                        a_idx[na++] = hkp_feat_index(nkb, nhm, pov_c, pc_c, p, sq);
                    }
                    fe.bb[pc_c][p] = cur;
                }
            }
            int16_t* fdst = fe.acc;
            float* fpdst = fe.psqt_k;
            #if defined(__AVX512F__) && defined(__AVX512BW__)
            for (int r = 0; r < nr; ++r) {
                const int16_t* row = GW.hkp_w1_q[r_idx[r]];
                for (int j = 0; j < HKP_H1; j += 64) {
                    __m512i v0 = _mm512_sub_epi16(_mm512_loadu_si512(fdst + j),      _mm512_loadu_si512(row + j));
                    __m512i v1 = _mm512_sub_epi16(_mm512_loadu_si512(fdst + j + 32), _mm512_loadu_si512(row + j + 32));
                    _mm512_storeu_si512(fdst + j,      v0);
                    _mm512_storeu_si512(fdst + j + 32, v1);
                }
                if (is_v15) _mm256_store_ps(fpdst, _mm256_sub_ps(_mm256_load_ps(fpdst), _mm256_load_ps(GW.v15_psqt[r_idx[r]])));
            }
            for (int a = 0; a < na; ++a) {
                const int16_t* row = GW.hkp_w1_q[a_idx[a]];
                for (int j = 0; j < HKP_H1; j += 64) {
                    __m512i v0 = _mm512_add_epi16(_mm512_loadu_si512(fdst + j),      _mm512_loadu_si512(row + j));
                    __m512i v1 = _mm512_add_epi16(_mm512_loadu_si512(fdst + j + 32), _mm512_loadu_si512(row + j + 32));
                    _mm512_storeu_si512(fdst + j,      v0);
                    _mm512_storeu_si512(fdst + j + 32, v1);
                }
                if (is_v15) _mm256_store_ps(fpdst, _mm256_add_ps(_mm256_load_ps(fpdst), _mm256_load_ps(GW.v15_psqt[a_idx[a]])));
            }
            #elif defined(__AVX2__)
            for (int r = 0; r < nr; ++r) {
                const int16_t* row = GW.hkp_w1_q[r_idx[r]];
                for (int j = 0; j < HKP_H1; j += 32) {
                    __m256i v0 = _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(fdst + j)), _mm256_load_si256((const __m256i*)(row + j)));
                    __m256i v1 = _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(fdst + j + 16)), _mm256_load_si256((const __m256i*)(row + j + 16)));
                    _mm256_store_si256((__m256i*)(fdst + j), v0);
                    _mm256_store_si256((__m256i*)(fdst + j + 16), v1);
                }
                if (is_v15) _mm256_store_ps(fpdst, _mm256_sub_ps(_mm256_load_ps(fpdst), _mm256_load_ps(GW.v15_psqt[r_idx[r]])));
            }
            for (int a = 0; a < na; ++a) {
                const int16_t* row = GW.hkp_w1_q[a_idx[a]];
                for (int j = 0; j < HKP_H1; j += 32) {
                    __m256i v0 = _mm256_add_epi16(_mm256_load_si256((const __m256i*)(fdst + j)), _mm256_load_si256((const __m256i*)(row + j)));
                    __m256i v1 = _mm256_add_epi16(_mm256_load_si256((const __m256i*)(fdst + j + 16)), _mm256_load_si256((const __m256i*)(row + j + 16)));
                    _mm256_store_si256((__m256i*)(fdst + j), v0);
                    _mm256_store_si256((__m256i*)(fdst + j + 16), v1);
                }
                if (is_v15) _mm256_store_ps(fpdst, _mm256_add_ps(_mm256_load_ps(fpdst), _mm256_load_ps(GW.v15_psqt[a_idx[a]])));
            }
            #else
            for (int r = 0; r < nr; ++r) {
                const int16_t* row = GW.hkp_w1_q[r_idx[r]];
                for (int j = 0; j < HKP_H1; ++j) fdst[j] -= row[j];
                if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) fpdst[bk] -= GW.v15_psqt[r_idx[r]][bk];
            }
            for (int a = 0; a < na; ++a) {
                const int16_t* row = GW.hkp_w1_q[a_idx[a]];
                for (int j = 0; j < HKP_H1; ++j) fdst[j] += row[j];
                if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) fpdst[bk] += GW.v15_psqt[a_idx[a]][bk];
            }
            #endif
            std::memcpy(ae.acc[pov_c], fdst, HKP_H1 * sizeof(int16_t));
            if (is_v15) std::memcpy(ae.psqt_k[pov_c], fpdst, N_BUCKETS * sizeof(float));
            return;
        }

        int16_t* dst = ae.acc[pov_c];
        std::memcpy(dst, GW.hkp_b1_q, HKP_H1 * sizeof(int16_t));
        float* pdst = ae.psqt_k[pov_c];
        std::memset(pdst, 0, N_BUCKETS * sizeof(float));
        for (int pc_c = 0; pc_c < 2; ++pc_c) {
            int p_max = (pc_c == pov_c) ? 5 : 6;
            for (int p = 0; p < p_max; ++p) {
                uint64_t t = bb[pc_c][p];
                while (t) {
                    int sq = ctz64(t); t &= t - 1;
                    int fidx = hkp_feat_index(nkb, nhm, pov_c, pc_c, p, sq);
                    const int16_t* row = GW.hkp_w1_q[fidx];
                    #if defined(__AVX512F__) && defined(__AVX512BW__)
                    for (int j = 0; j < HKP_H1; j += 64) {
                        _mm512_storeu_si512(dst + j,      _mm512_add_epi16(_mm512_loadu_si512(dst + j),      _mm512_loadu_si512(row + j)));
                        _mm512_storeu_si512(dst + j + 32, _mm512_add_epi16(_mm512_loadu_si512(dst + j + 32), _mm512_loadu_si512(row + j + 32)));
                    }
                    if (is_v15) {
                        __m256 vp = _mm256_load_ps(pdst);
                        __m256 vr = _mm256_load_ps(GW.v15_psqt[fidx]);
                        _mm256_store_ps(pdst, _mm256_add_ps(vp, vr));
                    }
                    #elif defined(__AVX2__)
                    for (int j = 0; j < HKP_H1; j += 16) {
                        __m256i va = _mm256_load_si256((const __m256i*)(dst + j));
                        __m256i vr = _mm256_load_si256((const __m256i*)(row + j));
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_add_epi16(va, vr));
                    }
                    if (is_v15) {
                        __m256 vp = _mm256_load_ps(pdst);
                        __m256 vr = _mm256_load_ps(GW.v15_psqt[fidx]);
                        _mm256_store_ps(pdst, _mm256_add_ps(vp, vr));
                    }
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] += row[j];
                    if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) pdst[bk] += GW.v15_psqt[fidx][bk];
                    #endif
                }
            }
        }
    }

    inline void ensure_acc_side(int pov_c) const {
        if (!GW.has_hkp) return;
        if (acc_stack[acc_ply].computed[pov_c]) return;
        int k0 = acc_ply;
        bool need_full = false;
        while (k0 > 0 && !acc_stack[k0].computed[pov_c]) {
            if (acc_stack[k0].dp.king_moved == (uint8_t)(pov_c + 1)) need_full = true;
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
        bool is_v15 = (GW.format == 15);
        for (int p = k0 + 1; p <= acc_ply; ++p) {
            const AccEntry& prev = acc_stack[p - 1];
            AccEntry& cur = const_cast<AccEntry&>(acc_stack[p]);
            int kb = prev.kb[pov_c], hm = prev.khm[pov_c];
            cur.kb[pov_c] = (int8_t)kb; cur.khm[pov_c] = (uint8_t)hm;
            const int16_t* src = prev.acc[pov_c];
            int16_t* dst = cur.acc[pov_c];
            const float* psrc = prev.psqt_k[pov_c];
            float* pdst = cur.psqt_k[pov_c];
            const DirtyDelta& d = cur.dp;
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
                #if defined(__AVX512F__) && defined(__AVX512BW__)
                for (int j = 0; j < HKP_H1; j += 128) {
                    __m512i v0 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j),      _mm512_loadu_si512(r0 + j)),      _mm512_loadu_si512(a0 + j));
                    __m512i v1 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j + 32), _mm512_loadu_si512(r0 + j + 32)), _mm512_loadu_si512(a0 + j + 32));
                    __m512i v2 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j + 64), _mm512_loadu_si512(r0 + j + 64)), _mm512_loadu_si512(a0 + j + 64));
                    __m512i v3 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j + 96), _mm512_loadu_si512(r0 + j + 96)), _mm512_loadu_si512(a0 + j + 96));
                    _mm512_storeu_si512(dst + j,      v0);
                    _mm512_storeu_si512(dst + j + 32, v1);
                    _mm512_storeu_si512(dst + j + 64, v2);
                    _mm512_storeu_si512(dst + j + 96, v3);
                }
                if (is_v15) {
                    __m256 vp = _mm256_sub_ps(_mm256_load_ps(psrc), _mm256_load_ps(GW.v15_psqt[r_idx[0]]));
                    vp = _mm256_add_ps(vp, _mm256_load_ps(GW.v15_psqt[a_idx[0]]));
                    _mm256_store_ps(pdst, vp);
                }
                #elif defined(__AVX2__)
                for (int j = 0; j < HKP_H1; j += 16) {
                    __m256i v = _mm256_load_si256((const __m256i*)(src + j));
                    v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(r0 + j)));
                    v = _mm256_add_epi16(v, _mm256_load_si256((const __m256i*)(a0 + j)));
                    _mm256_store_si256((__m256i*)(dst + j), v);
                }
                if (is_v15) {
                    __m256 vp = _mm256_sub_ps(_mm256_load_ps(psrc), _mm256_load_ps(GW.v15_psqt[r_idx[0]]));
                    vp = _mm256_add_ps(vp, _mm256_load_ps(GW.v15_psqt[a_idx[0]]));
                    _mm256_store_ps(pdst, vp);
                }
                #else
                for (int j = 0; j < HKP_H1; ++j) dst[j] = src[j] - r0[j] + a0[j];
                if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) pdst[bk] = psrc[bk] - GW.v15_psqt[r_idx[0]][bk] + GW.v15_psqt[a_idx[0]][bk];
                #endif
            } else if (nr == 2 && na == 1) {
                const int16_t* r0 = GW.hkp_w1_q[r_idx[0]];
                const int16_t* r1 = GW.hkp_w1_q[r_idx[1]];
                const int16_t* a0 = GW.hkp_w1_q[a_idx[0]];
                #if defined(__AVX512F__) && defined(__AVX512BW__)
                for (int j = 0; j < HKP_H1; j += 128) {
                    __m512i v0 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j),      _mm512_loadu_si512(r0 + j)),      _mm512_loadu_si512(r1 + j)),      _mm512_loadu_si512(a0 + j));
                    __m512i v1 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j + 32), _mm512_loadu_si512(r0 + j + 32)), _mm512_loadu_si512(r1 + j + 32)), _mm512_loadu_si512(a0 + j + 32));
                    __m512i v2 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j + 64), _mm512_loadu_si512(r0 + j + 64)), _mm512_loadu_si512(r1 + j + 64)), _mm512_loadu_si512(a0 + j + 64));
                    __m512i v3 = _mm512_add_epi16(_mm512_sub_epi16(_mm512_sub_epi16(_mm512_loadu_si512(src + j + 96), _mm512_loadu_si512(r0 + j + 96)), _mm512_loadu_si512(r1 + j + 96)), _mm512_loadu_si512(a0 + j + 96));
                    _mm512_storeu_si512(dst + j,      v0);
                    _mm512_storeu_si512(dst + j + 32, v1);
                    _mm512_storeu_si512(dst + j + 64, v2);
                    _mm512_storeu_si512(dst + j + 96, v3);
                }
                if (is_v15) {
                    __m256 vp = _mm256_sub_ps(_mm256_load_ps(psrc), _mm256_load_ps(GW.v15_psqt[r_idx[0]]));
                    vp = _mm256_sub_ps(vp, _mm256_load_ps(GW.v15_psqt[r_idx[1]]));
                    vp = _mm256_add_ps(vp, _mm256_load_ps(GW.v15_psqt[a_idx[0]]));
                    _mm256_store_ps(pdst, vp);
                }
                #elif defined(__AVX2__)
                for (int j = 0; j < HKP_H1; j += 16) {
                    __m256i v = _mm256_load_si256((const __m256i*)(src + j));
                    v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(r0 + j)));
                    v = _mm256_sub_epi16(v, _mm256_load_si256((const __m256i*)(r1 + j)));
                    v = _mm256_add_epi16(v, _mm256_load_si256((const __m256i*)(a0 + j)));
                    _mm256_store_si256((__m256i*)(dst + j), v);
                }
                if (is_v15) {
                    __m256 vp = _mm256_sub_ps(_mm256_load_ps(psrc), _mm256_load_ps(GW.v15_psqt[r_idx[0]]));
                    vp = _mm256_sub_ps(vp, _mm256_load_ps(GW.v15_psqt[r_idx[1]]));
                    vp = _mm256_add_ps(vp, _mm256_load_ps(GW.v15_psqt[a_idx[0]]));
                    _mm256_store_ps(pdst, vp);
                }
                #else
                for (int j = 0; j < HKP_H1; ++j) dst[j] = src[j] - r0[j] - r1[j] + a0[j];
                if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) pdst[bk] = psrc[bk] - GW.v15_psqt[r_idx[0]][bk] - GW.v15_psqt[r_idx[1]][bk] + GW.v15_psqt[a_idx[0]][bk];
                #endif
            } else {
                std::memcpy(dst, src, HKP_H1 * sizeof(int16_t));
                if (is_v15) std::memcpy(pdst, psrc, N_BUCKETS * sizeof(float));
                for (int r = 0; r < nr; ++r) {
                    const int16_t* rr = GW.hkp_w1_q[r_idx[r]];
                    #ifdef __AVX2__
                    for (int j = 0; j < HKP_H1; j += 16)
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(dst + j)), _mm256_load_si256((const __m256i*)(rr + j))));
                    if (is_v15) _mm256_store_ps(pdst, _mm256_sub_ps(_mm256_load_ps(pdst), _mm256_load_ps(GW.v15_psqt[r_idx[r]])));
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] -= rr[j];
                    if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) pdst[bk] -= GW.v15_psqt[r_idx[r]][bk];
                    #endif
                }
                for (int a = 0; a < na; ++a) {
                    const int16_t* aa = GW.hkp_w1_q[a_idx[a]];
                    #ifdef __AVX2__
                    for (int j = 0; j < HKP_H1; j += 16)
                        _mm256_store_si256((__m256i*)(dst + j), _mm256_add_epi16(_mm256_load_si256((const __m256i*)(dst + j)), _mm256_load_si256((const __m256i*)(aa + j))));
                    if (is_v15) _mm256_store_ps(pdst, _mm256_add_ps(_mm256_load_ps(pdst), _mm256_load_ps(GW.v15_psqt[a_idx[a]])));
                    #else
                    for (int j = 0; j < HKP_H1; ++j) dst[j] += aa[j];
                    if (is_v15) for (int bk = 0; bk < N_BUCKETS; ++bk) pdst[bk] += GW.v15_psqt[a_idx[a]][bk];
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
        if (GW.loaded && GW.format == 14) {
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
        if (p == 1 || p == 2 || p == 5) minor_hash ^= ZOB_PC[c][p][sq];
    }

    inline void put(int c, int p, int sq) {
        put_raw(c, p, sq);
        if (GW.format == 14) {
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
        if (p == 1 || p == 2 || p == 5) minor_hash ^= ZOB_PC[c][p][sq];
        if (GW.format == 14) {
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
        return (wn + wb <= 1 && bn + bb_ <= 1 && (wn + wb + bn + bb_ <= 1));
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
        u.castling = castling; u.ep_sq = ep_sq; u.halfmove = halfmove; u.hash = hash; u.pawn_hash = pawn_hash;
        u.nonpawn_hash[0] = nonpawn_hash[0]; u.nonpawn_hash[1] = nonpawn_hash[1]; u.minor_hash = minor_hash; u.captured = -1;
        if (GW.format == 14) {
            std::memcpy(u.psqt_acc, psqt_acc, sizeof(psqt_acc));
            u.diag_var_acc[0] = diag_var_acc[0]; u.diag_var_acc[1] = diag_var_acc[1];
        }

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
        castling = u.castling; ep_sq = u.ep_sq; halfmove = u.halfmove; hash = u.hash; pawn_hash = u.pawn_hash;
        nonpawn_hash[0] = u.nonpawn_hash[0]; nonpawn_hash[1] = u.nonpawn_hash[1]; minor_hash = u.minor_hash;
        if (GW.format == 14) {
            std::memcpy(psqt_acc, u.psqt_acc, sizeof(psqt_acc));
            diag_var_acc[0] = u.diag_var_acc[0]; diag_var_acc[1] = u.diag_var_acc[1];
        }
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

// ---------------------------------------------------------------------------
// Blazing Dual-Format AVX2 Evaluation (BV14 & BV15 Deep L1->L2->L3->Cholesky)
// ---------------------------------------------------------------------------
static inline float eval_v14_raw(const Board& b, const NNUEWeights& W, bool stm_in_chk) {
    int persp = b.side ^ 1; // mover who just played
    int opp = b.side;
    int tot_np = popcnt64(b.all_occ & ~(b.bb[0][5] | b.bb[1][5]));
    int bk = material_bucket(tot_np);

    float mu = b.psqt_acc[persp][bk] - b.psqt_acc[opp][bk];
    int cshift = (persp == 0) ? 0 : 2, oshift = (persp == 0) ? 2 : 0;
    float ck_diff = (float)(((b.castling >> (cshift + 0)) & 1) - ((b.castling >> (oshift + 0)) & 1));
    float cq_diff = (float)(((b.castling >> (cshift + 1)) & 1) - ((b.castling >> (oshift + 1)) & 1));
    float chk_diff = stm_in_chk ? 1.0f : 0.0f; // opponent (persp) can NEVER be in check on legal board!
    mu += ck_diff * W.flag_w[bk][0] + cq_diff * W.flag_w[bk][1] + chk_diff * W.flag_w[bk][2] + W.flag_w[bk][3];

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
    mu += (float)_mm_cvtsi128_si32(s128) * Q_INV_V14;
    #else
    int32_t total_q = 0;
    for (int j = 0; j < HKP_PAIR; ++j) {
        int32_t ml = std::max(0, std::min(QA, (int)am[j]));
        int32_t mh = std::max(0, std::min(QA, (int)am[HKP_PAIR + j]));
        int32_t ol = std::max(0, std::min(QA, (int)ao[j]));
        int32_t oh = std::max(0, std::min(QA, (int)ao[HKP_PAIR + j]));
        total_q += (((ml * mh) >> 2) - ((ol * oh) >> 2)) * (int32_t)wq[j];
    }
    mu += (float)total_q * Q_INV_V14;
    #endif
    return -mu; // Return directly from STM perspective!
}

static inline float eval_v15_deep_raw(const Board& b, const NNUEWeights& W, float* out_dvar = nullptr) {
    int stm = b.side, nstm = stm ^ 1;
    int tot_np = popcnt64(b.all_occ & ~(b.bb[0][5] | b.bb[1][5]));
    int bk = material_bucket(tot_np);

    b.ensure_acc();
    const AccEntry& ae = b.acc_stack[b.acc_ply];
    const int16_t* as_ = ae.acc[stm];
    const int16_t* an_ = ae.acc[nstm];

    // 1. Pairwise Mul -> 2*HKP_PAIR uint8 [0..127] + Bit-Exact AVX-512 VNNI 16-Row L2!
    alignas(64) uint8_t x2[2 * HKP_PAIR];
    alignas(32) float u2[V15_L2_OUT];
    #if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
    {
        __m512i v_zero = _mm512_setzero_si512();
        __m512i v_qa   = _mm512_set1_epi16((int16_t)QA);
        __m512i v_perm = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
        for (int p = 0; p < 2; ++p) {
            const int16_t* src = (p == 0) ? as_ : an_;
            uint8_t* dst = x2 + p * HKP_PAIR;
            for (int j = 0; j < HKP_PAIR; j += 64) {
                __m512i lo0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(src + j),                 v_zero), v_qa);
                __m512i hi0 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(src + HKP_PAIR + j),      v_zero), v_qa);
                __m512i lo1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(src + j + 32),            v_zero), v_qa);
                __m512i hi1 = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(src + HKP_PAIR + j + 32), v_zero), v_qa);
                __m512i p0 = _mm512_srli_epi16(_mm512_mullo_epi16(lo0, hi0), 9);
                __m512i p1 = _mm512_srli_epi16(_mm512_mullo_epi16(lo1, hi1), 9);
                __m512i pk = _mm512_permutexvar_epi64(v_perm, _mm512_packus_epi16(p0, p1));
                _mm512_store_si512(dst + j, pk);
            }
        }
        auto hsum512 = [](const __m512i& a0, const __m512i& a1, const __m512i& a2, const __m512i& a3) -> __m128i {
            __m256i b0 = _mm256_add_epi32(_mm512_castsi512_si256(a0), _mm512_extracti64x4_epi64(a0, 1));
            __m256i b1 = _mm256_add_epi32(_mm512_castsi512_si256(a1), _mm512_extracti64x4_epi64(a1, 1));
            __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(a2), _mm512_extracti64x4_epi64(a2, 1));
            __m256i b3 = _mm256_add_epi32(_mm512_castsi512_si256(a3), _mm512_extracti64x4_epi64(a3, 1));
            __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(b0, b1), _mm256_hadd_epi32(b2, b3));
            return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
        };
        const __m256 v_qinv = _mm256_set1_ps(Q_INV_L2);
        for (int k = 0; k < V15_L2_OUT; k += 16) {
            const int8_t* w0  = W.v15_w2_q[bk][k +  0]; const int8_t* w1  = W.v15_w2_q[bk][k +  1];
            const int8_t* w2  = W.v15_w2_q[bk][k +  2]; const int8_t* w3  = W.v15_w2_q[bk][k +  3];
            const int8_t* w4  = W.v15_w2_q[bk][k +  4]; const int8_t* w5  = W.v15_w2_q[bk][k +  5];
            const int8_t* w6  = W.v15_w2_q[bk][k +  6]; const int8_t* w7  = W.v15_w2_q[bk][k +  7];
            const int8_t* w8  = W.v15_w2_q[bk][k +  8]; const int8_t* w9  = W.v15_w2_q[bk][k +  9];
            const int8_t* w10 = W.v15_w2_q[bk][k + 10]; const int8_t* w11 = W.v15_w2_q[bk][k + 11];
            const int8_t* w12 = W.v15_w2_q[bk][k + 12]; const int8_t* w13 = W.v15_w2_q[bk][k + 13];
            const int8_t* w14 = W.v15_w2_q[bk][k + 14]; const int8_t* w15 = W.v15_w2_q[bk][k + 15];
            __m512i a0  = v_zero, a1  = v_zero, a2  = v_zero, a3  = v_zero;
            __m512i a4  = v_zero, a5  = v_zero, a6  = v_zero, a7  = v_zero;
            __m512i a8  = v_zero, a9  = v_zero, a10 = v_zero, a11 = v_zero;
            __m512i a12 = v_zero, a13 = v_zero, a14 = v_zero, a15 = v_zero;
            for (int j = 0; j < 2 * HKP_PAIR; j += 64) {
                __m512i vx = _mm512_load_si512(x2 + j);
                a0  = _mm512_dpbusd_epi32(a0,  vx, _mm512_loadu_si512(w0  + j));
                a1  = _mm512_dpbusd_epi32(a1,  vx, _mm512_loadu_si512(w1  + j));
                a2  = _mm512_dpbusd_epi32(a2,  vx, _mm512_loadu_si512(w2  + j));
                a3  = _mm512_dpbusd_epi32(a3,  vx, _mm512_loadu_si512(w3  + j));
                a4  = _mm512_dpbusd_epi32(a4,  vx, _mm512_loadu_si512(w4  + j));
                a5  = _mm512_dpbusd_epi32(a5,  vx, _mm512_loadu_si512(w5  + j));
                a6  = _mm512_dpbusd_epi32(a6,  vx, _mm512_loadu_si512(w6  + j));
                a7  = _mm512_dpbusd_epi32(a7,  vx, _mm512_loadu_si512(w7  + j));
                a8  = _mm512_dpbusd_epi32(a8,  vx, _mm512_loadu_si512(w8  + j));
                a9  = _mm512_dpbusd_epi32(a9,  vx, _mm512_loadu_si512(w9  + j));
                a10 = _mm512_dpbusd_epi32(a10, vx, _mm512_loadu_si512(w10 + j));
                a11 = _mm512_dpbusd_epi32(a11, vx, _mm512_loadu_si512(w11 + j));
                a12 = _mm512_dpbusd_epi32(a12, vx, _mm512_loadu_si512(w12 + j));
                a13 = _mm512_dpbusd_epi32(a13, vx, _mm512_loadu_si512(w13 + j));
                a14 = _mm512_dpbusd_epi32(a14, vx, _mm512_loadu_si512(w14 + j));
                a15 = _mm512_dpbusd_epi32(a15, vx, _mm512_loadu_si512(w15 + j));
            }
            __m128i s03   = hsum512(a0,  a1,  a2,  a3);
            __m128i s47   = hsum512(a4,  a5,  a6,  a7);
            __m128i s811  = hsum512(a8,  a9,  a10, a11);
            __m128i s1215 = hsum512(a12, a13, a14, a15);
            _mm256_storeu_ps(&u2[k + 0], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(s47, s03)),     v_qinv, _mm256_loadu_ps(&W.v15_b2[bk][k + 0])));
            _mm256_storeu_ps(&u2[k + 8], _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_set_m128i(s1215, s811)), v_qinv, _mm256_loadu_ps(&W.v15_b2[bk][k + 8])));
        }
    }
    #elif defined(__AVX2__)
    __m256i v_zero = _mm256_setzero_si256();
    __m256i v_qa   = _mm256_set1_epi16((int16_t)QA);
    for (int p = 0; p < 2; ++p) {
        const int16_t* src = (p == 0) ? as_ : an_;
        uint8_t* dst = x2 + p * HKP_PAIR;
        for (int j = 0; j < HKP_PAIR; j += 32) {
            __m256i lo0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(src + j)), v_zero), v_qa);
            __m256i hi0 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(src + HKP_PAIR + j)), v_zero), v_qa);
            __m256i lo1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(src + j + 16)), v_zero), v_qa);
            __m256i hi1 = _mm256_min_epi16(_mm256_max_epi16(_mm256_load_si256((const __m256i*)(src + HKP_PAIR + j + 16)), v_zero), v_qa);
            __m256i p0 = _mm256_srli_epi16(_mm256_mullo_epi16(lo0, hi0), 9);
            __m256i p1 = _mm256_srli_epi16(_mm256_mullo_epi16(lo1, hi1), 9);
            __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
            _mm256_store_si256((__m256i*)(dst + j), pk);
        }
    }

    // 2. Bucketed L2 (2*HKP_PAIR uint8 -> V15_L2_OUT float via 8-row-unrolled 32-byte AVX-VNNI / AVX2!)
    #if !defined(__AVXVNNI__)
    __m256i v_ones = _mm256_set1_epi16(1);
    #endif
    for (int k = 0; k < V15_L2_OUT; k += 8) {
        const int8_t* w0 = W.v15_w2_q[bk][k + 0];
        const int8_t* w1 = W.v15_w2_q[bk][k + 1];
        const int8_t* w2 = W.v15_w2_q[bk][k + 2];
        const int8_t* w3 = W.v15_w2_q[bk][k + 3];
        const int8_t* w4 = W.v15_w2_q[bk][k + 4];
        const int8_t* w5 = W.v15_w2_q[bk][k + 5];
        const int8_t* w6 = W.v15_w2_q[bk][k + 6];
        const int8_t* w7 = W.v15_w2_q[bk][k + 7];
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), a3 = _mm256_setzero_si256();
        __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256();
        __m256i a6 = _mm256_setzero_si256(), a7 = _mm256_setzero_si256();
        for (int j = 0; j < 2 * HKP_PAIR; j += 32) {
            __m256i vx = _mm256_load_si256((const __m256i*)(x2 + j));
            #if defined(__AVXVNNI__)
            a0 = _mm256_dpbusd_epi32(a0, vx, _mm256_load_si256((const __m256i*)(w0 + j)));
            a1 = _mm256_dpbusd_epi32(a1, vx, _mm256_load_si256((const __m256i*)(w1 + j)));
            a2 = _mm256_dpbusd_epi32(a2, vx, _mm256_load_si256((const __m256i*)(w2 + j)));
            a3 = _mm256_dpbusd_epi32(a3, vx, _mm256_load_si256((const __m256i*)(w3 + j)));
            a4 = _mm256_dpbusd_epi32(a4, vx, _mm256_load_si256((const __m256i*)(w4 + j)));
            a5 = _mm256_dpbusd_epi32(a5, vx, _mm256_load_si256((const __m256i*)(w5 + j)));
            a6 = _mm256_dpbusd_epi32(a6, vx, _mm256_load_si256((const __m256i*)(w6 + j)));
            a7 = _mm256_dpbusd_epi32(a7, vx, _mm256_load_si256((const __m256i*)(w7 + j)));
            #else
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w0 + j))), v_ones));
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w1 + j))), v_ones));
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w2 + j))), v_ones));
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w3 + j))), v_ones));
            a4 = _mm256_add_epi32(a4, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w4 + j))), v_ones));
            a5 = _mm256_add_epi32(a5, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w5 + j))), v_ones));
            a6 = _mm256_add_epi32(a6, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w6 + j))), v_ones));
            a7 = _mm256_add_epi32(a7, _mm256_madd_epi16(_mm256_maddubs_epi16(vx, _mm256_load_si256((const __m256i*)(w7 + j))), v_ones));
            #endif
        }
        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
        __m256i h4567 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
        __m128i s03 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        __m128i s47 = _mm_add_epi32(_mm256_castsi256_si128(h4567), _mm256_extracti128_si256(h4567, 1));
        __m256  s8f = _mm256_cvtepi32_ps(_mm256_set_m128i(s47, s03));
        __m256  res = _mm256_fmadd_ps(s8f, _mm256_set1_ps(Q_INV_L2), _mm256_loadu_ps(&W.v15_b2[bk][k]));
        _mm256_storeu_ps(&u2[k], res);
    }
    #else
    for (int j = 0; j < HKP_PAIR; ++j) {
        int al = std::max(0, std::min(QA, (int)as_[j]));
        int ah = std::max(0, std::min(QA, (int)as_[HKP_PAIR + j]));
        x2[j] = (uint8_t)((al * ah) >> 9);
        int bl = std::max(0, std::min(QA, (int)an_[j]));
        int bh = std::max(0, std::min(QA, (int)an_[HKP_PAIR + j]));
        x2[HKP_PAIR + j] = (uint8_t)((bl * bh) >> 9);
    }
    float u2[V15_L2_OUT];
    for (int k = 0; k < V15_L2_OUT; ++k) {
        const int8_t* wk = W.v15_w2_q[bk][k];
        int32_t s = 0;
        for (int j = 0; j < 2 * HKP_PAIR; ++j) s += (int32_t)x2[j] * (int32_t)wk[j];
        u2[k] = (float)s * Q_INV_L2 + W.v15_b2[bk][k];
    }
    #endif

    // 3. Dual Activation (CReLU + SCReLU -> V15_L3_PAD) + AVX2 L3 (V15_L3_PAD -> 32 SCReLU) + Exact Cholesky Head!
    alignas(32) float x3[V15_L3_PAD];
    for (int k = 0; k < V15_L2_NL; ++k) {
        float c = (u2[k] < 0.0f) ? 0.0f : ((u2[k] > 1.0f) ? 1.0f : u2[k]);
        x3[k] = c;
        x3[V15_L2_NL + k] = c * c;
    }
    for (int k = V15_L3_IN; k < V15_L3_PAD; ++k) x3[k] = 0.0f;

    const float* wo = W.v15_wout[bk];
    const float* sd = (out_dvar && W.has_s8) ? W.v15_s8_diag[bk] : nullptr;
    float out = wo[V15_PHI_P1 - 1]; // Learned STM bias/tempo
    float dvar = sd ? sd[V15_PHI_P1 - 1] : 0.0f;
    #ifdef __AVX2__
    __m128 v_out4 = _mm_setzero_ps();
    __m128 v_dv4  = _mm_setzero_ps();
    __m128 v_z4 = _mm_setzero_ps();
    __m128 v_14 = _mm_set1_ps(1.0f);
    for (int k = 0; k < V15_L3_OUT; k += 4) {
        const float* w0 = W.v15_w3_pad[bk][k + 0];
        const float* w1 = W.v15_w3_pad[bk][k + 1];
        const float* w2 = W.v15_w3_pad[bk][k + 2];
        const float* w3 = W.v15_w3_pad[bk][k + 3];
        __m256 vx0 = _mm256_load_ps(x3);
        __m256 r0 = _mm256_mul_ps(vx0, _mm256_load_ps(w0));
        __m256 r1 = _mm256_mul_ps(vx0, _mm256_load_ps(w1));
        __m256 r2 = _mm256_mul_ps(vx0, _mm256_load_ps(w2));
        __m256 r3 = _mm256_mul_ps(vx0, _mm256_load_ps(w3));
        for (int j = 8; j < V15_L3_PAD; j += 8) {
            __m256 vx = _mm256_load_ps(x3 + j);
            r0 = _mm256_fmadd_ps(vx, _mm256_load_ps(w0 + j), r0);
            r1 = _mm256_fmadd_ps(vx, _mm256_load_ps(w1 + j), r1);
            r2 = _mm256_fmadd_ps(vx, _mm256_load_ps(w2 + j), r2);
            r3 = _mm256_fmadd_ps(vx, _mm256_load_ps(w3 + j), r3);
        }
        __m256 h0123 = _mm256_hadd_ps(_mm256_hadd_ps(r0, r1), _mm256_hadd_ps(r2, r3));
        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(h0123), _mm256_extractf128_ps(h0123, 1));
        s4 = _mm_add_ps(s4, _mm_loadu_ps(&W.v15_b3[bk][k]));
        __m128 c4 = _mm_min_ps(_mm_max_ps(s4, v_z4), v_14);
        __m128 sq4 = _mm_mul_ps(c4, c4);
        v_out4 = _mm_fmadd_ps(sq4, _mm_loadu_ps(&wo[k]), v_out4);
        if (sd) v_dv4 = _mm_fmadd_ps(_mm_mul_ps(sq4, sq4), _mm_loadu_ps(&sd[k]), v_dv4);
    }
    v_out4 = _mm_add_ps(v_out4, _mm_movehl_ps(v_out4, v_out4));
    v_out4 = _mm_add_ss(v_out4, _mm_shuffle_ps(v_out4, v_out4, 1));
    out += _mm_cvtss_f32(v_out4);
    if (sd) {
        v_dv4 = _mm_add_ps(v_dv4, _mm_movehl_ps(v_dv4, v_dv4));
        v_dv4 = _mm_add_ss(v_dv4, _mm_shuffle_ps(v_dv4, v_dv4, 1));
        dvar += _mm_cvtss_f32(v_dv4);
    }
    #else
    for (int k = 0; k < V15_L3_OUT; ++k) {
        const float* w3k = W.v15_w3[bk][k];
        float s = W.v15_b3[bk][k];
        for (int j = 0; j < V15_L3_IN; ++j) s += w3k[j] * x3[j];
        float c = (s < 0.0f) ? 0.0f : ((s > 1.0f) ? 1.0f : s);
        float h = c * c;
        out += h * wo[k];
        if (sd) dvar += (h * h) * sd[k];
    }
    #endif
    int off = V15_L3_OUT;
    for (int k = 0; k < V15_L2_NL; ++k) {
        out += x3[k] * wo[off + k];
        if (sd) dvar += (x3[k] * x3[k]) * sd[off + k];
    }
    off += V15_L2_NL;
    float h2s = u2[V15_L2_NL];
    out += h2s * wo[off]; if (sd) dvar += (h2s * h2s) * sd[off];
    off++;
    float psqt_diff = 0.5f * (ae.psqt_k[stm][bk] - ae.psqt_k[nstm][bk]);
    out += psqt_diff * wo[off]; if (sd) dvar += (psqt_diff * psqt_diff) * sd[off];
    off++;
    for (int p = 0; p < 6; ++p) {
        float df = (float)(popcnt64(b.bb[stm][p]) - popcnt64(b.bb[nstm][p]));
        out += df * wo[off + p];
        if (sd) dvar += (df * df) * sd[off + p];
    }
    off += 6;
    int cshift = (stm == 0) ? 0 : 2, oshift = (stm == 0) ? 2 : 0;
    float ck_d = (float)(((b.castling >> (cshift + 0)) & 1) - ((b.castling >> (oshift + 0)) & 1));
    float cq_d = (float)(((b.castling >> (cshift + 1)) & 1) - ((b.castling >> (oshift + 1)) & 1));
    out += ck_d * wo[off] + cq_d * wo[off + 1];
    if (sd) dvar += (ck_d * ck_d) * sd[off] + (cq_d * cq_d) * sd[off + 1];
    if (out_dvar) *out_dvar = dvar;
    return out;
}

static inline int eval_stm_cp(const Board& b, const NNUEWeights& W, bool stm_in_chk = false, float* out_dvar = nullptr) {
    if (!W.loaded) { if (out_dvar) *out_dvar = 0.0f; return 0; }
    float raw = (W.format == 15) ? eval_v15_deep_raw(b, W, out_dvar) : eval_v14_raw(b, W, stm_in_chk);
    int cp = (int)std::lrintf(raw * W.cp_scale);
    // Pure FIDE 50-move draw dampening!
    if (b.halfmove > 12) cp = (cp * (200 - (int)b.halfmove)) / 200;
    return std::max(-25000, std::min(25000, cp));
}

// 40-Byte Ultra-Compact Bitpacked Training Sample for Gen-3 / Gen-4 Native C++ Datagen!
#pragma pack(push, 1)
struct V15TrainSample {
    uint8_t  pcs[32];    // 2 nibbles/byte = 64 squares (0=empty, 1..6=W P..K, 9..14=B P..K)
    uint8_t  stm;        // 0=W, 1=B
    uint8_t  castling;   // KQkq 4-bit mask
    int16_t  score_cp;   // V15 search score from STM perspective
    int8_t   wdl;        // +1 STM win, 0 draw, -1 STM loss
    uint8_t  ply;        // ply in game
    uint16_t flags;      // reserved / quiet flag
};
#pragma pack(pop)
static_assert(sizeof(V15TrainSample) == 40, "V15TrainSample must be exactly 40 bytes");

static inline void pack_v15_sample(const Board& b, int score_cp, int8_t wdl, uint8_t ply, V15TrainSample& out) {
    std::memset(&out, 0, sizeof(out));
    for (int sq = 0; sq < 64; sq += 2) {
        uint8_t lo = (b.pc[sq] >= 0) ? (uint8_t)((b.col[sq] ? 8 : 0) + (b.pc[sq] + 1)) : 0;
        uint8_t hi = (b.pc[sq + 1] >= 0) ? (uint8_t)((b.col[sq + 1] ? 8 : 0) + (b.pc[sq + 1] + 1)) : 0;
        out.pcs[sq >> 1] = (uint8_t)(lo | (hi << 4));
    }
    out.stm = b.side;
    out.castling = b.castling;
    out.score_cp = (int16_t)std::max(-3000, std::min(3000, score_cp));
    out.wdl = wdl;
    out.ply = ply;
    out.flags = 1;
}

static inline bool unpack_v15_sample(const V15TrainSample& in, Board& b) {
    b.clear();
    for (int sq = 0; sq < 64; ++sq) {
        uint8_t byte = in.pcs[sq >> 1];
        uint8_t nib = (sq & 1) ? (byte >> 4) : (byte & 0x0F);
        if (nib != 0) {
            int c = (nib >= 9) ? 1 : 0;
            int p = (c ? (nib - 9) : (nib - 1));
            if (p >= 0 && p < 6) b.put(c, p, sq);
        }
    }
    if (!b.bb[0][5] || !b.bb[1][5]) return false;
    b.side = in.stm ? 1 : 0;
    b.castling = in.castling & 15;
    b.ep_sq = 64;
    b.halfmove = 0;
    b.hash ^= ZOB_CASTLE[b.castling] ^ ZOB_EP[64];
    if (b.side) b.hash ^= ZOB_SIDE;
    b.sync_all_acc();
    return true;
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
    } else buf[4] = 0;
    return std::string(buf);
}

static inline Move parse_uci_move(Board& b, const std::string& s) {
    Move ms[256];
    int nl = b.gen_legal(ms, false);
    for (int i = 0; i < nl; ++i) if (move_to_uci_str(ms[i]) == s) return ms[i];
    return Move{0};
}

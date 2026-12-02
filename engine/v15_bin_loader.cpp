/*
 * Ultra-Fast OpenMP C++ Extractor for V15TrainSample (40-byte bitpacked forward-quiet .bin shards)
 * Compiles to v15_bin_loader.dll / .so for instant 50M-150M position PyTorch streaming!
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

static constexpr int HKP_IN = 32 * 11 * 64; // 22,528

#pragma pack(push, 1)
struct V15TrainSample {
    uint8_t  pcs[32];
    uint8_t  stm;
    uint8_t  castling;
    int16_t  score_cp;
    int8_t   wdl;
    uint8_t  ply;
    uint16_t flags;
};
#pragma pack(pop)

static inline void king_bucket_sq(int ksq, int persp, int& out_kb, int& out_hm) {
    int kpov = ksq ^ (persp ? 56 : 0);
    int hm = ((kpov & 7) >= 4) ? 7 : 0;
    out_kb = (kpov >> 3) * 4 + ((kpov ^ hm) & 7);
    out_hm = hm;
}

static inline int feat_idx(int kb, int hm, int pov_c, int pc_c, int p, int sq) {
    int rel_p = (pc_c == pov_c) ? p : (5 + p);
    int rel_sq = (sq ^ (pov_c ? 56 : 0)) ^ hm;
    return (kb * 11 + rel_p) * 64 + rel_sq;
}

/*
 * Extracts a batch of N V15TrainSample records into:
 *   idx_stm  : int32 [N, 32] (padded with HKP_IN)
 *   idx_nstm : int32 [N, 32] (padded with HKP_IN)
 *   bk_out   : int64 [N]     (0..7 material bucket)
 *   ex8_out  : float [N, 8]  ([diff6_stm, ck_diff_stm, cq_diff_stm])
 *   y_out    : float [N]     (ZERO-SOFTMAX smooth blend: w_sc * (cp / (cp_k + |cp|)) + (1 - w_sc) * wdl!)
 */
EXPORT void extract_v15_samples(
    int n,
    const V15TrainSample* samples,
    float w_score,
    float cp_k,
    int16_t* idx_stm,
    int16_t* idx_nstm,
    int64_t* bk_out,
    float* ex8_out,
    float* y_out
) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        const V15TrainSample& s = samples[i];
        int stm = (s.stm & 1);
        int nstm = stm ^ 1;

        int ksq[2] = {4, 60};
        int cnt[2][6] = {{0}};
        int p_col[32], p_pt[32], p_sq[32], np = 0;

        for (int b = 0; b < 32; ++b) {
            uint8_t byte = s.pcs[b];
            uint8_t lo = byte & 0x0F;
            uint8_t hi = (byte >> 4) & 0x0F;
            if (lo) {
                int c = (lo >= 8) ? 1 : 0;
                int pt = (lo & 7) - 1;
                int sq = (b << 1);
                if (pt >= 0 && pt < 6) {
                    if (pt == 5) ksq[c] = sq;
                    cnt[c][pt]++;
                    if (np < 32) { p_col[np] = c; p_pt[np] = pt; p_sq[np] = sq; np++; }
                }
            }
            if (hi) {
                int c = (hi >= 8) ? 1 : 0;
                int pt = (hi & 7) - 1;
                int sq = (b << 1) + 1;
                if (pt >= 0 && pt < 6) {
                    if (pt == 5) ksq[c] = sq;
                    cnt[c][pt]++;
                    if (np < 32) { p_col[np] = c; p_pt[np] = pt; p_sq[np] = sq; np++; }
                }
            }
        }

        int kb_s, hm_s, kb_n, hm_n;
        king_bucket_sq(ksq[stm], stm, kb_s, hm_s);
        king_bucket_sq(ksq[nstm], nstm, kb_n, hm_n);

        int16_t* ds = idx_stm + (size_t)i * 32;
        int16_t* dn = idx_nstm + (size_t)i * 32;
        int ns = 0, nn = 0;
        for (int k = 0; k < np; ++k) {
            int c = p_col[k], pt = p_pt[k], sq = p_sq[k];
            if (!(pt == 5 && c == stm) && ns < 32) ds[ns++] = (int16_t)feat_idx(kb_s, hm_s, stm, c, pt, sq);
            if (!(pt == 5 && c == nstm) && nn < 32) dn[nn++] = (int16_t)feat_idx(kb_n, hm_n, nstm, c, pt, sq);
        }
        while (ns < 32) ds[ns++] = (int16_t)HKP_IN;
        while (nn < 32) dn[nn++] = (int16_t)HKP_IN;

        int tot_np = 0;
        for (int p = 0; p < 5; ++p) tot_np += cnt[0][p] + cnt[1][p];
        int bk = (tot_np - 1) >> 2;
        bk_out[i] = (bk < 0) ? 0 : ((bk >= 8) ? 7 : bk);

        float* ex = ex8_out + (size_t)i * 8;
        for (int p = 0; p < 6; ++p) ex[p] = (float)(cnt[stm][p] - cnt[nstm][p]);
        int cshift = (stm == 0) ? 0 : 2, oshift = (stm == 0) ? 2 : 0;
        ex[6] = (float)(((s.castling >> (cshift + 0)) & 1) - ((s.castling >> (oshift + 0)) & 1));
        ex[7] = (float)(((s.castling >> (cshift + 1)) & 1) - ((s.castling >> (oshift + 1)) & 1));

        // 100% Zero-Softmax smooth bounded target: rational squash cp / (cp_k + |cp|) blended with pure FIDE wdl!
        float cp = (float)s.score_cp;
        float sc_norm = cp / (cp_k + std::fabs(cp));
        float wdl_f = (float)s.wdl;
        y_out[i] = w_score * sc_norm + (1.0f - w_score) * wdl_f;
    }
}

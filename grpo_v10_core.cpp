/*
 * GRPO vs. Zero-Softmax Bayesian Chess — Native C++17 OpenMP Group Rollout & 1-Ply Evaluator
 * ===========================================================================================
 * Shares 100% identical Magic-Bitboard physics, curriculum generator, and 814-dim feature map
 * with bayes_chess_v10.cpp (by direct #include) so GRPO and Zero-Softmax Bayesian RL compete
 * on an 100% apples-to-apples native C++ + RTX 5080 playing field (zero Python slowdown!).
 */

#include "bayes_chess_v10.cpp"

#include <cmath>
#include <memory>

// Fast 1-ply greedy move selector (ZERO alpha-beta, ZERO QSearch — pure 1-ply afterstate argmax!)
static Move pick_1ply_greedy(Board& b, const V10Weights& W) {
    Move legal[256];
    int nl = b.gen_legal(legal, false);
    if (nl == 0) return Move{0};
    int mover = b.side;
    Move best_m = legal[0];
    float best_v = -1e9f;
    Undo u;
    for (int i = 0; i < nl; ++i) {
        b.make_move_check(legal[i], u);
        float v = eval_v10_fast(b, mover, W);
        // Immediate checkmate detection (pure FIDE terminal rule, zero search)
        Move opp_m[256];
        if (b.in_check(b.side) && b.gen_legal(opp_m, false) == 0) v = 100.0f;
        b.unmake_move(legal[i], u);
        if (v > best_v) { best_v = v; best_m = legal[i]; }
    }
    return best_m;
}

EXPORT void pick_1ply_best_move(const char* fen, char* out_uci) {
    init_tables();
    Board b; b.load_fen(fen);
    Move m = pick_1ply_greedy(b, GW);
    move_to_uci(m, out_uci);
}

// Fast 1-ply Opening-Only Epistemic Thompson self-play (ZERO alpha-beta search during training!)
EXPORT int run_bayes_1ply_batch(
    int n_games, int max_plies,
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
        std::mt19937 rng((uint32_t)(seed * 1315423911u + gi * 2654435761u + 31u));
        std::normal_distribution<float> norm(0.0f, 1.0f);
        Board b = make_curriculum_board(rng, endgame_prob, mid_imbal_prob, rand_open_plies);

        uint64_t hist[512]; int hlen = 1; hist[0] = b.hash;
        struct StepRec { std::array<uint64_t, 12> bb; uint16_t meta; int mover; float val; };
        std::vector<StepRec> traj; traj.reserve(max_plies);

        float white_out = 0.0f; bool is_mate = false;
        for (int ply = 0; ply < max_plies; ++ply) {
            if (b.is_insufficient_material() || b.halfmove >= 100) break;
            int reps = 0;
            for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == b.hash) reps++;
            if (reps >= 2) break;

            Move legal[256];
            int nl = b.gen_legal(legal, false);
            if (nl == 0) {
                if (b.in_check(b.side)) { white_out = (b.side == 0) ? -1.0f : 1.0f; is_mate = true; }
                break;
            }

            int mover = b.side;
            bool do_thomp = (ply < 8 && explore_scale > 0.0f);
            Move best_m = legal[0];
            float best_score = -1e9f;
            float best_raw = 0.0f;
            Undo u;
            for (int i = 0; i < nl; ++i) {
                b.make_move_check(legal[i], u);
                float mu = 0.0f, var = 1e-4f;
                if (do_thomp) {
                    eval_v10_full(b, mover, GW, mu, var);
                } else {
                    mu = eval_v10_fast(b, mover, GW);
                }
                Move opp_m[256];
                if (b.in_check(b.side) && b.gen_legal(opp_m, false) == 0) mu = 1.0f;
                b.unmake_move(legal[i], u);
                float sc = do_thomp ? (mu + explore_scale * std::sqrt(var) * norm(rng)) : mu;
                if (sc > best_score) { best_score = sc; best_m = legal[i]; best_raw = std::max(-1.0f, std::min(1.0f, mu)); }
            }

            b.make_move_check(best_m, u);
            hist[hlen++] = b.hash;

            StepRec sr;
            pack_board_state12(b, mover, sr.bb.data(), sr.meta);
            sr.mover = mover; sr.val = best_raw;
            traj.push_back(sr);
        }

        if (is_mate) mates_cnt++; else draws_cnt++;
        GameOut& go = results[gi];
        go.decisive = is_mate;
        int T = (int)traj.size();
        go.bbs.resize(T); go.metas.resize(T); go.ys.resize(T);

        float g_next_w = white_out;
        for (int t = T - 1; t >= 0; --t) {
            go.bbs[t] = traj[t].bb;
            go.metas[t] = traj[t].meta;
            float target_w;
            if (t == T - 1 || td_lambda >= 0.999f) {
                target_w = g_next_w;
            } else {
                float v_nxt_w = (traj[t + 1].mover == 0) ? traj[t + 1].val : -traj[t + 1].val;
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
            std::memcpy(out_bb12 + (size_t)written * 12, go.bbs[t].data(), 12 * sizeof(uint64_t));
            out_meta[written] = go.metas[t];
            out_y[written] = go.ys[t];
            out_dec[written] = go.decisive ? 1 : 0;
            written++;
        }
    }
    *out_mates = mates_cnt; *out_draws = draws_cnt;
    return written;
}

/*
 * Canonical GRPO Group Rollout Engine (Shao et al. 2024 / DeepSeek-R1):
 *   - Samples `n_prompts` curriculum root boards (100% identical to Bayesian curriculum!).
 *   - From each root board, rolls out `group_size` (G=8) full FIDE games via exact Softmax Policy
 *     pi(a|s) = softmax(eval_v10_fast(s'_a) / tau).
 *   - Computes exact group-relative outcome advantage A_g = (r_g - mean(r)) / std(r) (0 if std==0!).
 *   - Records ALL legal sibling afterstates for every step in non-zero-variance groups so PyTorch
 *     computes EXACT clipped GRPO surrogate + exact KL(pi || pi_ref) on GPU!
 */
EXPORT void run_grpo_group_batch(
    int n_prompts, int group_size, int max_plies,
    float endgame_prob, float mid_imbal_prob, int rand_open_plies,
    float tau, int seed,
    int max_steps, int max_cands,
    uint64_t* out_cand_bb12, uint16_t* out_cand_meta,
    int* out_step_start, int* out_step_len, int* out_step_chosen,
    float* out_step_old_logp, float* out_step_adv,
    int* out_stats // [0]=n_steps, [1]=n_cands, [2]=mates, [3]=draws, [4]=zero_var_groups, [5]=raw_total_steps
) {
    init_tables();

    struct StepData {
        std::vector<std::array<uint64_t, 12>> cand_bbs;
        std::vector<uint16_t> cand_metas;
        int chosen_idx;
        float old_logp;
        int mover; // 0=W, 1=B
    };
    struct GroupOut {
        std::vector<StepData> steps;
        std::vector<float> advs;
        int mates = 0, draws = 0, zero_var = 0, raw_steps = 0;
    };

    std::vector<GroupOut> groups(n_prompts);

    #pragma omp parallel for schedule(dynamic, 1)
    for (int pi = 0; pi < n_prompts; ++pi) {
        std::mt19937 rng_p((uint32_t)(seed * 1315423911u + pi * 2654435761u + 97u));
        Board root_b = make_curriculum_board(rng_p, endgame_prob, mid_imbal_prob, rand_open_plies);

        std::vector<std::vector<StepData>> g_trajs(group_size);
        std::vector<float> r_white(group_size, 0.0f);
        GroupOut& gout = groups[pi];

        for (int g = 0; g < group_size; ++g) {
            std::mt19937 rng((uint32_t)(seed * 918273645u + pi * 1000003u + g * 7919u + 13u));
            Board b = root_b;
            uint64_t hist[512]; int hlen = 1; hist[0] = b.hash;
            auto& traj = g_trajs[g];
            traj.reserve(max_plies);

            float white_out = 0.0f; bool is_mate = false;
            for (int ply = 0; ply < max_plies; ++ply) {
                if (b.is_insufficient_material() || b.halfmove >= 100) break;
                int reps = 0;
                for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == b.hash) reps++;
                if (reps >= 2) break;

                Move legal[256];
                int nl = b.gen_legal(legal, false);
                if (nl == 0) {
                    if (b.in_check(b.side)) { white_out = (b.side == 0) ? -1.0f : 1.0f; is_mate = true; }
                    break;
                }

                int mover = b.side;
                float logits[256];
                float max_l = -1e9f;
                StepData sd;
                sd.cand_bbs.resize(nl);
                sd.cand_metas.resize(nl);
                sd.mover = mover;
                Undo u;
                for (int i = 0; i < nl; ++i) {
                    b.make_move_check(legal[i], u);
                    float mu = eval_v10_fast(b, mover, GW);
                    pack_board_state12(b, mover, sd.cand_bbs[i].data(), sd.cand_metas[i]);
                    b.unmake_move(legal[i], u);
                    float l = mu / std::max(0.02f, tau);
                    logits[i] = l;
                    if (l > max_l) max_l = l;
                }

                double sum_e = 0.0;
                double probs[256];
                for (int i = 0; i < nl; ++i) {
                    probs[i] = std::exp((double)(logits[i] - max_l));
                    sum_e += probs[i];
                }
                double u_rand = ((double)rng() / (double)rng.max()) * sum_e;
                int chosen = nl - 1;
                double acc = 0.0;
                for (int i = 0; i < nl; ++i) {
                    acc += probs[i];
                    if (u_rand <= acc) { chosen = i; break; }
                }
                sd.chosen_idx = chosen;
                sd.old_logp = (float)std::log(std::max(1e-12, probs[chosen] / sum_e));

                b.make_move_check(legal[chosen], u);
                hist[hlen++] = b.hash;
                if (nl > 1) traj.push_back(std::move(sd));
            }
            if (is_mate) gout.mates++; else gout.draws++;
            gout.raw_steps += (int)traj.size();
            r_white[g] = white_out;
        }

        // Exact GRPO group-relative outcome normalization!
        double mean_r = 0.0;
        for (int g = 0; g < group_size; ++g) mean_r += r_white[g];
        mean_r /= (double)group_size;
        double var_r = 0.0;
        for (int g = 0; g < group_size; ++g) {
            double d = r_white[g] - mean_r;
            var_r += d * d;
        }
        double std_r = std::sqrt(var_r / (double)group_size);

        if (std_r < 1e-6) {
            // Classic GRPO failure mode: all G rollouts had identical outcome -> ZERO gradient!
            gout.zero_var = 1;
        } else {
            for (int g = 0; g < group_size; ++g) {
                float adv_w = (float)((r_white[g] - mean_r) / (std_r + 1e-8));
                for (auto& sd : g_trajs[g]) {
                    float adv = (sd.mover == 0) ? adv_w : -adv_w;
                    gout.advs.push_back(adv);
                    gout.steps.push_back(std::move(sd));
                }
            }
        }
    }

    int n_steps = 0, n_cands = 0, tot_mates = 0, tot_draws = 0, tot_zv = 0, tot_raw = 0;
    for (int pi = 0; pi < n_prompts; ++pi) {
        const GroupOut& g = groups[pi];
        tot_mates += g.mates;
        tot_draws += g.draws;
        tot_zv += g.zero_var;
        tot_raw += g.raw_steps;
        for (size_t s = 0; s < g.steps.size(); ++s) {
            const StepData& sd = g.steps[s];
            int k = (int)sd.cand_bbs.size();
            if (n_steps >= max_steps || n_cands + k > max_cands) break;
            out_step_start[n_steps] = n_cands;
            out_step_len[n_steps] = k;
            out_step_chosen[n_steps] = sd.chosen_idx;
            out_step_old_logp[n_steps] = sd.old_logp;
            out_step_adv[n_steps] = g.advs[s];
            for (int j = 0; j < k; ++j) {
                std::memcpy(out_cand_bb12 + (size_t)(n_cands + j) * 12, sd.cand_bbs[j].data(), 12 * sizeof(uint64_t));
                out_cand_meta[n_cands + j] = sd.cand_metas[j];
            }
            n_cands += k;
            n_steps++;
        }
    }
    out_stats[0] = n_steps;
    out_stats[1] = n_cands;
    out_stats[2] = tot_mates;
    out_stats[3] = tot_draws;
    out_stats[4] = tot_zv;
    out_stats[5] = tot_raw;
}

// Fast native 1-ply paired H2H match between two V10 weight vectors (ZERO alpha-beta!)
EXPORT void play_1ply_h2h_batch(
    const float* w_a, const float* w_b,
    int n_pairs, int max_plies, int seed,
    int* out_wdl // [0]=wins_a, [1]=draws, [2]=losses_a
) {
    init_tables();
    auto WA_p = std::make_unique<V10Weights>();
    auto WB_p = std::make_unique<V10Weights>();
    V10Weights& WA = *WA_p;
    V10Weights& WB = *WB_p;
    std::memset(&WA, 0, sizeof(V10Weights));
    std::memset(&WB, 0, sizeof(V10Weights));
    std::memcpy(WA.bayes_w, w_a, sizeof(WA.bayes_w));
    std::memcpy(WB.bayes_w, w_b, sizeof(WB.bayes_w));
    for (int p = 0; p < 6; ++p) {
        float sa = 0.0f, sb = 0.0f;
        for (int sq = 0; sq < 64; ++sq) {
            WA.psqt_base[p][sq] = WA.bayes_w[p * 64 + sq] + WA.bayes_w[768 + p];
            WA.psqt_dp[p][sq]   = WA.bayes_w[384 + p * 64 + sq] + WA.bayes_w[774 + p];
            WB.psqt_base[p][sq] = WB.bayes_w[p * 64 + sq] + WB.bayes_w[768 + p];
            WB.psqt_dp[p][sq]   = WB.bayes_w[384 + p * 64 + sq] + WB.bayes_w[774 + p];
            sa += WA.psqt_base[p][sq]; sb += WB.psqt_base[p][sq];
        }
        WA.learned_pv[p] = std::max(0.0f, sa / 64.0f);
        WB.learned_pv[p] = std::max(0.0f, sb / 64.0f);
    }
    WA.loaded = true; WB.loaded = true;

    int wins = 0, draws = 0, losses = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:wins,draws,losses)
    for (int pi = 0; pi < n_pairs; ++pi) {
        std::mt19937 rng((uint32_t)(seed * 73856093u + pi * 19349663u + 5u));
        Board b_start = make_curriculum_board(rng, 0.0f, 0.0f, 4); // balanced 4-ply random opening
        for (int col_a = 0; col_a < 2; ++col_a) {
            Board b = b_start;
            uint64_t hist[512]; int hlen = 1; hist[0] = b.hash;
            int res_a = 0;
            for (int ply = 0; ply < max_plies; ++ply) {
                if (b.is_insufficient_material() || b.halfmove >= 100) break;
                int reps = 0;
                for (int i = hlen - 2; i >= 0; i -= 2) if (hist[i] == b.hash) reps++;
                if (reps >= 2) break;
                Move legal[256];
                int nl = b.gen_legal(legal, false);
                if (nl == 0) {
                    if (b.in_check(b.side)) res_a = (b.side == col_a) ? -1 : 1;
                    break;
                }
                const V10Weights& curW = (b.side == col_a) ? WA : WB;
                Move m = pick_1ply_greedy(b, curW);
                Undo u; b.make_move_check(m, u);
                hist[hlen++] = b.hash;
            }
            if (res_a > 0) wins++;
            else if (res_a < 0) losses++;
            else draws++;
        }
    }
    out_wdl[0] = wins; out_wdl[1] = draws; out_wdl[2] = losses;
}

/*
 * Clean Minimal UCI Wrapper for V13 Lazy AVX2 int16 HalfKP-256 Engine (bayes_chess_v13_lab.cpp)
 * Enables fast, standardized fastchess 1T-vs-1T Stockfish 19 Elo audits of V13 checkpoints (.v13bin).
 *
 * Binary format (.v13bin):
 *   uint32_t magic = 0x33315642 ("BV13")
 *   float hkp_w1[10240 * 256]
 *   float hkp_b1[256]
 *   float bayes_w[1070]
 *   float bayes_sig[1070 * 1070]
 */

#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "../experiments/bayes_chess_v13_lab.cpp"

static bool load_v13bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint32_t magic = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (magic != 0x33315642u) return false;
    std::vector<float> w1((size_t)HKP_IN * HKP_H1);
    std::vector<float> b1(HKP_H1);
    std::vector<float> bw(F_DIM);
    std::vector<float> bs((size_t)F_DIM * F_DIM);
    f.read(reinterpret_cast<char*>(w1.data()), (std::streamsize)(w1.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(b1.data()), (std::streamsize)(b1.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(bw.data()), (std::streamsize)(bw.size() * sizeof(float)));
    f.read(reinterpret_cast<char*>(bs.data()), (std::streamsize)(bs.size() * sizeof(float)));
    if (!f) return false;
    set_weights_v11(w1.data(), b1.data(), 1, bw.data(), bs.data());
    return true;
}

static bool apply_uci_move(Board& b, const std::string& uci) {
    Move ms[256];
    int nl = b.gen_legal(ms, false);
    char buf[8];
    for (int i = 0; i < nl; ++i) {
        move_to_uci(ms[i], buf);
        if (uci == buf) {
            Undo u;
            b.make_move_check(ms[i], u);
            b.commit_acc();
            return true;
        }
    }
    return false;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    init_tables();
    set_v13_flags(0, 0, 1, 0, 0);
    set_ulmr_config(0, 0.0f, 1.0f);
    set_urfp_config(0, 0.0f, 1.0f);
    ensure_shared_tt();

    int n_threads = 1;
    Board pos;
    pos.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    std::vector<uint64_t> hist = {pos.hash};

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string tok;
        iss >> tok;

        if (tok == "uci") {
            std::cout << "id name BayesChess-V13-HalfKP\n"
                      << "id author Zero-Softmax Bayesian Chess\n"
                      << "option name EvalFile type string default \n"
                      << "option name Threads type spin default 1 min 1 max 32\n"
                      << "option name Hash type spin default 64 min 16 max 1024\n"
                      << "uciok\n" << std::flush;
        } else if (tok == "isready") {
            std::cout << "readyok\n" << std::flush;
        } else if (tok == "setoption") {
            std::string sub, name, val;
            iss >> sub; // "name"
            iss >> name;
            while (iss >> sub && sub != "value") name += " " + sub;
            std::getline(iss, val);
            if (!val.empty() && val[0] == ' ') val.erase(0, 1);
            if (name == "EvalFile" && !val.empty()) {
                if (!load_v13bin(val)) {
                    std::cerr << "info string ERROR loading EvalFile: " << val << "\n";
                }
            } else if (name == "Threads" && !val.empty()) {
                n_threads = std::max(1, std::atoi(val.c_str()));
            }
        } else if (tok == "ucinewgame") {
            clear_eval_tt();
        } else if (tok == "position") {
            std::string mode;
            iss >> mode;
            if (mode == "startpos") {
                pos.load_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            } else if (mode == "fen") {
                std::string fen, part;
                for (int k = 0; k < 6 && (iss >> part); ++k) {
                    if (part == "moves") break;
                    if (k > 0) fen += " ";
                    fen += part;
                }
                pos.load_fen(fen.c_str());
            }
            hist.clear();
            hist.push_back(pos.hash);
            std::string mv;
            while (iss >> mv) {
                if (mv == "moves") continue;
                if (apply_uci_move(pos, mv)) hist.push_back(pos.hash);
            }
        } else if (tok == "go") {
            int wtime = 0, btime = 0, winc = 0, binc = 0, movetime = 0, max_depth = 32;
            uint64_t nodes_lim = 0;
            std::string k;
            while (iss >> k) {
                if (k == "wtime") iss >> wtime;
                else if (k == "btime") iss >> btime;
                else if (k == "winc") iss >> winc;
                else if (k == "binc") iss >> binc;
                else if (k == "movetime") iss >> movetime;
                else if (k == "depth") iss >> max_depth;
                else if (k == "nodes") iss >> nodes_lim;
            }
            int my_t = (pos.side == 0) ? wtime : btime;
            int my_inc = (pos.side == 0) ? winc : binc;
            int budget_ms = 0;
            if (movetime > 0) budget_ms = movetime;
            else if (my_t > 0) {
                budget_ms = my_t / 28 + (my_inc * 3) / 4;
                budget_ms = std::max(10, std::min(budget_ms, std::max(10, my_t - 40)));
            } else if (nodes_lim == 0 && max_depth == 32) {
                max_depth = 10;
            }

            if (!EVAL_SR) EVAL_SR = new Searcher(&GW, 6, 100000000ULL, SHARED_TT.data(), EVAL_TT_SIZE);
            EVAL_SR->max_qdepth = 6;
            EVAL_SR->decay_history();

            uint64_t hbuf[512];
            int keep = std::min((int)hist.size(), 400);
            int start = (int)hist.size() - keep;
            for (int i = 0; i < keep; ++i) hbuf[i] = hist[start + i];

            auto t0 = std::chrono::steady_clock::now();
            Move best_m{0};
            float best_v = 0.0f;
            uint64_t cum_nodes = 0;
            std::mt19937 rng(42);

            // Single clean search_root call (search_root already performs iterative deepening internally!)
            // Convert wall-clock budget_ms cleanly to node budget using smoothed live NPS so we never double-search!
            static double smoothed_nps = 5000000.0;
            uint64_t nlim = (nodes_lim > 0) ? nodes_lim : 50000000ULL;
            if (budget_ms > 0) {
                uint64_t est_nodes = (uint64_t)((double)budget_ms * (smoothed_nps / 1000.0) * 0.85);
                est_nodes = std::max<uint64_t>(20000ULL, est_nodes);
                if (est_nodes < nlim) nlim = est_nodes;
            }
            Board bt = pos;
            EVAL_SR->node_limit = nlim;
            EVAL_SR->nodes = 0;
            EVAL_SR->aborted = false;
            SMP_STOP.store(false, std::memory_order_relaxed);
            best_m = EVAL_SR->search_root(bt, max_depth, 0.0f, rng, hbuf, keep, best_v, false, 1.2f, 0.001f, nullptr, 0);
            cum_nodes = EVAL_SR->nodes;
            auto el_ms_chk = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            if (el_ms_chk >= 15 && cum_nodes >= 20000) {
                double inst_nps = (double)cum_nodes * 1000.0 / (double)el_ms_chk;
                smoothed_nps = 0.75 * smoothed_nps + 0.25 * std::max(1000000.0, std::min(15000000.0, inst_nps));
            }

            if (best_m.d == 0) {
                Move ms[256];
                if (pos.gen_legal(ms, false) > 0) best_m = ms[0];
            }
            char uci_m[8] = "0000";
            if (best_m.d != 0) move_to_uci(best_m, uci_m);
            int cp = (int)std::lrintf(best_v * 3000.0f);
            auto el_ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count());
            std::cout << "info score cp " << cp << " nodes " << cum_nodes
                      << " nps " << (cum_nodes * 1000ULL / (uint64_t)el_ms)
                      << " time " << el_ms << "\n"
                      << "bestmove " << uci_m << "\n" << std::flush;
        } else if (tok == "quit") {
            break;
        }
    }
    return 0;
}

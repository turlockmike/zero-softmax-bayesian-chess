# Zero-Softmax Bayesian Chess

**Ultra-Fast Pure Self-Play RL Chess Bootstrapping — `0 → ~2,205` Elo in `95 Seconds` (CPU Only) and `0 → 3,200+` CCRL in `< 1` GPU-Hour (`~5.5–8.9h` Total on One Consumer PC).**

- **100% Pure Self-Play RL:** Zero Stockfish/PGN imitation, zero softmax anywhere, zero hardcoded piece values in evaluation **or** search (`SEE`, `MVV-LVA`, `RFP`, and `Futility` calibrate strictly from emergent learned piece weights).
- **Why It's Fast:** Replacing slow early policy-gradient / MCTS burn-in with **exact one-shot second-order Bayesian Cholesky solves** (`W = (ΦᵀΦ + λI)⁻¹ Φᵀy`) plus **uncertainty-guided active search depth** collapses the initial self-play bootstrap by **1–2 orders of magnitude** in games and **>500×** in GPU compute.

Read the full paper: **[WHITEPAPER.md](WHITEPAPER.md)** | Full 37-experiment log (wins & failures): **[EXPERIMENTS.md](EXPERIMENTS.md)** | Pre-trained Flagship Weights: **[`v16.3-gen5-linwdl`](https://github.com/turlockmike/zero-softmax-bayesian-chess/releases/tag/v16.3-gen5-linwdl)**

---

## Pure Self-Play Bootstrap Speed vs. Literature

*All rows learn strictly from chess rules and self-play outcomes (zero human PGNs, zero Stockfish labels):*

| System | Hardware | Games to Milestone | Machine Run Time | Verified Strength |
| :--- | :--- | :---: | :---: | :---: |
| **Ours — `H17` Linear (`0` Neural Nets)** | 16-core CPU (`0` GPUs) | **`10.6k` games** | **`95 sec`** | **`~2,205`** (1T SF19) |
| **Ours — `V15.4` (First to Cross `3,200`)** | 16-core CPU + `1× RTX 5080` | **`~560k` games** | **`~5.5h` wall** (`~8.9h` 1 PC; **`0.8` GPU-h**) | **`~3,207` CCRL** |
| **Ours — `V16.3` / `V17` Flagship** | 16-core CPU + `1× RTX 5080` | **`~750k–976k` games** | **`~8.0h` wall** (`~13h` 1 PC; **`1.0` GPU-h**) | **`~3,243` CCRL** (`57.5%` vs SF19 `3190`, `7.5%` vs Berserk 14 `3,628`) |
| **Braun (2026)** *(MCTS pure self-play)* | `8× RTX 4070 SUPER` | `3.25M` games | `60h` (**`480` GPU-h**) | `3,251` (SF13) |
| **AlphaZero (2018)** *(MCTS pure self-play)* | `5,000` TPU v1 + `64` TPU v2 | `19.5M–44M` games | `4–9h` (**`20k–45k` TPU-h**) | `~3,350` |

> **Takeaway:** Reaching `3,200+` CCRL from zero knowledge takes **`~6×` fewer games / `~600×` fewer GPU-hours** than modern MCTS pure self-play (Braun 2026) and **`~35×–78×` fewer games** than AlphaZero — reproducible on a single consumer desktop.

---

## Quick Start (Cross-Platform: Windows / Linux / macOS)

Requires **Python 3.10+**, **GCC (`g++` with C++17 & OpenMP)**, and PyTorch (CPU-only works for Steps 1–2; CUDA GPU recommended for Step 4).

```bash
git clone https://github.com/turlockmike/zero-softmax-bayesian-chess.git
cd zero-softmax-bayesian-chess
pip install -r requirements.txt
```

### 1. Build & Verify the Flagship UCI Engine (`~5 seconds`, CPU only)
Compiles `bayes_chess_v17_uci.cpp` with native SIMD (`AVX-512 VNNI` / `AVX2`), verifies `Perft d5 = 4,865,609`, and runs `bench d14`:
```bash
python reproduce.py --stage engine
```

### 2. Reproduce `0 → ~2,205` Elo in `95 Seconds` From Scratch (CPU only, zero neural nets!)
Starts from all-zero weights (`0` piece values, `0` chess knowledge), runs opening-only epistemic Thompson exploration + active `d=2→6` self-play with exact `814×814` Bayesian Cholesky solves, and autonomously discovers `P < N < B < R < Q`:
```bash
python reproduce.py --stage fast
```
*(Optional: set `STOCKFISH_PATH=/path/to/stockfish` or have `stockfish` on `PATH` to automatically run the full-FIDE Stockfish 2000–2200 Elo audit at the end.)*

### 3. Play Against Our Pre-Trained `~3,243` CCRL Pure-RL Engine
1. Download `v16_3_lin_wdl_w1536_39m.bv15` (`66.9 MB`) from GitHub Releases: **[`v16.3-gen5-linwdl`](https://github.com/turlockmike/zero-softmax-bayesian-chess/releases/tag/v16.3-gen5-linwdl)**.
2. Load `bayes_chess_v17_w1536` in any UCI GUI (CuteChess, Arena, En Croissant, Nibbler) and set UCI option `EvalFile` to `v16_3_lin_wdl_w1536_39m.bv15` (`1.68M` 1T / `12.25M` 8T AVX-512 VNNI NPS).
3. Or play directly in your browser:
```bash
python play_chess_server.py --port 8765
```

### 4. Run Your Own Self-Play NNUE Bootstrap (`--stage bootstrap`)
Generate forward-quiet (or live Bayesian active-depth `5k→36k`) self-play shards in C++ and train a Deep Zero-Softmax Bayesian NNUE (`HalfKAv2_hm 22,528 → 1,536 → 16 → 32 → 8×58` Exact Laplace Cholesky):
```bash
# Standard self-play bootstrap (2 shards x 250k positions)
python reproduce.py --stage bootstrap --shards 2 --positions 250000 --nodes 5000

# Live Bayesian Active-Depth self-play (5k fast guard -> 36k deep wake on high-surprise / S8 turning points)
python reproduce.py --stage bootstrap --net v16_3_lin_wdl_w1536_39m.bv15 --shards 4 --positions 500000 --nodes 5000 --active-nodes 36000
```

---

## How the Fast Bootstrap Works

1. **Exact Second-Order Bayesian Last-Layer RL (Zero Softmax):** Solving `W = (ΦᵀΦ + λI)⁻¹ Φᵀy` in closed form untangles correlated chess features (material, king safety, mobility) in one shot — reaching `~2,205` 1T Elo in `95s` (`10.6k` games) on strictly linear features before any neural network is even trained.
2. **Active Uncertainty Self-Play Depth (`H17 + H10` & `H37`):** Routine positions run at a fast guard search (`d=2` early; `5k` nodes late), while high-surprise / high-epistemic-uncertainty turning points wake up a deep search (`d=6` early; `36k` nodes late) — yielding **`WDL corr = 0.8403`** and our lowest unseen Val MSE (**`0.022482`**) from only `~70k` Gen-7 games.
3. **Quantile Scale-Matching (`--quantile-k`) + Exact Laplace Cholesky:** Setting rational squash scale `k = max(240, p99(|sc|)/2.68)` cures both multi-generation squash collapse and vanishing gradients (`+162` Elo recovery on Gen-6), allowing Exact `8×58` Laplace Gauss-Newton Cholesky to beat AdamW on Linear-CP with `0.000000` color symmetry and textbook emergent piece ratios (`[1.00, 3.14, 3.70, 4.24, 7.06]`).
4. **Bit-Exact AVX-512 VNNI (`H34b`) + Check-Guarded `lmr_d` (`H36b`):** `16`-row simultaneous `_mm512_dpbusd_epi32` (`12.25M` 8T NPS, exact node parity) + check-guarded `lmr_d` pruning (`1.58×` smaller d18 tree, `53.3%` in 60g H2H) closes median search depth to within `2` plies of Berserk 14 (`3,628` CCRL) and out-searches `SF19 3190` by `+2.65` plies.

---

## Pure Self-Play Progression Ladder (`0 → 3,243` CCRL)

| Milestone | Architecture | Cum. Self-Play Games | Speed (1T / 8T) | Verified Full-FIDE Strength |
| :--- | :--- | :---: | :---: | :--- |
| **`H17` Linear** | `814×814` Exact Cholesky + Opening Thompson + Active `d=2→6` (`0` NNs) | `10.6k` (`95s`) | `~9M` (1T) | **`~2,205`** (1T SF19) |
| **`V13` (`v13.0`)** | Lazy AVX2 `int16` `HalfKP-256` + Exact `1,070×1,070` Cholesky + Epistemic LMR | `~24k` (`25m`) | `5.5M` / `34M` | **`~2,540`** (1T) / **`~2,680`** (8T) |
| **`V14.1` (`v14.1`)** | Zero-Handcrafted-Features `HalfKAv2_hm 22,528 → 1,024 → 512` + `8×` Cholesky | `~42k` (`43m`) | `4.6M` / `27M` | **`~2,580`** (1T) / **`~2,720`** (8T) |
| **`V15.4` (Crosses `3,200`)** | Deep `HalfKAv2_hm 1,536 → 16 → 32 → 8×58` Cholesky (`Gen-4`) | `~560k` (`5.5h`) | `1.5M` / `10.9M` | **`~3,207` CCRL** |
| **`V16.3` (`v16.3` Release)** | Linear-CP Rational Loss + `8×58` Laplace Cholesky (`39M` Gen-4+5) | `~750k` (`8.0h`) | `1.66M` / `11.4M` | **`~3,243` CCRL** (`57.5%` vs SF19 `3190`) |
| **`V17` (`H34b + H36b + H37`)** | Bit-Exact **AVX-512 VNNI** + `SafeLmrPrune` + `6M` Active `5k→36k` Gen-7 | `~976k` (`<1M`) | **`1.68M` / `12.25M`** | **`~3,237–3,243` CCRL** (`56.7%` / `60g` vs SF19 `3190`; **`7.5%` vs Berserk 14 `3,628`**) |

---

## Repository Map

- **[`reproduce.py`](reproduce.py)** — One-command cross-platform entrypoint (`--stage engine | fast | bootstrap`).
- **Flagship C++17 UCI Engine:** [`bayes_chess_v17_board.hpp`](bayes_chess_v17_board.hpp) + [`bayes_chess_v17_uci.cpp`](bayes_chess_v17_uci.cpp) (AVX-512 VNNI / AVX2, `H36b SafeLmrPrune`, native `--datagen` with `--active-nodes` live Bayesian depth wake, and `--relabel`).
- **NNUE Trainer & Active Learning:** [`train_v15_deep_nnue.py`](train_v15_deep_nnue.py) (`--quantile-k`, `--linear-cp`, Exact `8×58` / `8×74` Laplace Cholesky), [`export_s8_sidecar.py`](export_s8_sidecar.py), [`exp_h33_d_optimal_sherman.py`](exp_h33_d_optimal_sherman.py) (D-Optimal + Woodbury active selection: `1.74×` Shannon info vs random).
- **Early Bootstrap & Research Suites:** [`exp_h17_opening_thompson_active.py`](exp_h17_opening_thompson_active.py) (`95s` `0 → 2,205` demo), [`exp_h22_koth_anchored.py`](exp_h22_koth_anchored.py) (zero-task-ID continual rule-shift habits), [`play_chess_server.py`](play_chess_server.py) (local browser play UI), plus all controlled ablations (`exp_h*.py`) and verified JSON audit logs in [`results/`](results/).
- **Full Documentation:** **[WHITEPAPER.md](WHITEPAPER.md)** and **[EXPERIMENTS.md](EXPERIMENTS.md)**.

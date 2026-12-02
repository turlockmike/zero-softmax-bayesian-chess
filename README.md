# Zero-Softmax Bayesian Chess

**100% Pure Self-Play RL Chess Engine — Zero Softmax, Zero Stockfish/PGN Imitation, Zero Hardcoded Piece Values, Reaching `~3,243` Equal-Clock CCRL Elo in `<1M` Self-Play Games (`~20×–50×` Fewer Games Than AlphaZero).**

Read the full research paper: **[WHITEPAPER.md](WHITEPAPER.md)**  
Browse all controlled experiments (wins, failures & root-cause diagnoses): **[EXPERIMENTS.md](EXPERIMENTS.md)**  
Latest Verified Release: **[`v16.3-gen5-linwdl`](https://github.com/turlockmike/zero-softmax-bayesian-chess/releases/tag/v16.3-gen5-linwdl)**

---

## Headline Results (Consumer Desktop 16-Core CPU + 1× RTX 5080, Full-FIDE Stockfish 19 Referee)

| Engine | Architecture | Total Self-Play Games | Search Speed | Verified Full-FIDE SF19 Elo |
| :--- | :--- | :---: | :---: | :---: |
| **GRPO-Canonical (H31 Control)** | Softmax policy (`G=8`, PPO clip + DeepSeek-R1 KL, identical 814-dim features) | `8,192` games (`42.6s`) | — | **`~1,185` (1T)** (`54.9%` wasted zero-variance groups!) |
| **Bayes-1Ply-ZeroSearch (H31)** | Exact `814×814` Cholesky (**ZERO alpha-beta search during training!**) | `8,192` games (`19.9s`, `2.1×` faster) | — | **`~1,655` (1T)** (**`+470` Elo above GRPO!** `40–0` at `d=6`) |
| **H17 Linear (`Bayes-H17-Active`)** | Strictly Linear `814×814` Exact Cholesky + Opening Thompson + Active `d=2→6` (`0` Neural Nets!) | `8k–10.6k` games (`95s`) | `~9M nps` (1T) | **`~2,170–2,205` (1T)** (**`+985` Elo above GRPO on identical `8,192` games!**) |
| **V13 (`v13.0` Bookmark)** | Lazy AVX2 `int16` `HalfKP-256` + Exact `1,070×1,070` Cholesky + Epistemic LMR + `H29b` Search | `~24k` games (`~25m`) | `5.5M` (1T) / `34M` (8T) | **`~2,540` (1T) / `~2,680` (8T)** |
| **V14.1 (`v14.1`)** | Zero-Handcrafted-Features `HalfKAv2_hm 22,528 → 1,024 → 512` + `8×` Exact Cholesky Buckets | `~42k` games (`~43m`) | `4.6M` (1T) / `27M` (8T) | **`~2,580` (1T) / `~2,720` (8T)** (`47.5%` vs `2800`, `35%` vs `2900`) |
| **V16.6-Gen6-QuantileK** | Deep Zero-Softmax `HalfKAv2_hm 22,528 → 1,536 → 16 → 32` + Exact `8×58×58` Laplace Cholesky + **Quantile-K (`cp_k=355/240`)** on `35.45M` High-Diversity Gen-5+6 | `~906k` cum. games | `1.66M` (1T) / `11.4M+` (8T) | **`~3,225` Equal-Clock CCRL** (`55.0%`, `6W–10D–4L`, **`PairsRatio 4.00`** vs `SF19 3190` `5+0.05s`) |
| **V16.3-Gen5-LinWDL (`v16.3` Flagship)** | Deep Zero-Softmax `HalfKAv2_hm 22,528 → 1,536 → 16 → 32` + Linear-CP Rational Loss + Exact `8×58×58` Laplace Cholesky + Bit-Exact AVX2 `L2/L3` & TT Prefetch | `~700k–906k` cum. games (`~20×–50×` fewer than AlphaZero!) | **`1.66M` (1T) / `11.4M+` (8T)** | **`~3,234–3,243` Equal-Clock CCRL** (`57.50%`, `7W–9D–4L`, `+52.5 Elo`, `0` `0–2` losses vs `SF19 3190`; `56.25%` across `40g`) |
| **V17 (`H34b` AVX-512 VNNI + `H36b` + `H37` Gen-7 Active)** | Bit-Exact **AVX-512 VNNI (`12.25M` 8T NPS)** + Check-Guarded `lmr_d` (`H36b`: `53.3%` over `60g` H2H) + `6M` Live Bayesian `5k→36k` Active-Depth Gen-7 (`WDL corr = 0.8403`, record Val MSE `0.022482`) | **`~976k` cum. games (`<1M`, `~45×` fewer than AlphaZero!)** | **`1.68M` (1T) / `12.25M` (8T)** | **`~3,237–3,243` Equal-Clock CCRL** (`56.67%` over `60g` `H36b` & `57.50%` over `40g` `All3` vs `SF19 3190`; **`7.5%` (`3D/20g`) vs Berserk 14 `3,628` CCRL**, median depth within `2` plies!) |

### Key Scientific Breakthroughs
1. **Direct Proof That GRPO Is Structurally Inefficient vs. Zero-Softmax Bayesian RL (`H31`, [`exp_h31_grpo_vs_bayesian.py`](exp_h31_grpo_vs_bayesian.py)):**
   - On identical `8,192` self-play games and identical 814-dim features, canonical **GRPO** ($G=8$, softmax policy, PPO clip + DeepSeek-R1 KL) wasted **`54.9%`** of all rollout groups to zero variance ($\sigma_r = 0 \implies 0$ gradient), stalling at **`~1,185` SF19 Elo** with broken piece values `[1.0, 1.11, 1.31, 1.10, 1.87]`.
   - **Zero-Softmax Exact Bayesian** crushed GRPO by **`+470` Elo with ZERO search (`1-ply`, `2.1×` faster)** and **`+985` Elo (`~2,170`) with `H17` Active search** (`40W–0D–0L` shutout, textbook PV `[1.00, 2.75, 3.17, 4.31, 8.81]`).
   - Switching from Bayesian to GRPO polish (`Hybrid-Bayes25-GRPO75`) wasted **`59.9%`** of groups and **actively destroyed `-240.8` Elo** (`6W–4D–30L` at `d=6`) against its own `2,048`-game Bayesian warm-start checkpoint!
2. **Exact Information-Theoretic D-Optimal + Woodbury Active Learning (`H33`, [`exp_h33_d_optimal_sherman.py`](exp_h33_d_optimal_sherman.py)):**
   - Using our exact `8 × 58 × 58` Bayesian Laplace covariance `S8` across `15.45M` Gen-6 positions, **H33 D-Optimal + Woodbury covariance downdating** delivered **`76.945 nats` (`111.01 bits`)** of telescoping log-determinant volume compression ($\frac{1}{2}\log\frac{\det\Sigma_0}{\det\Sigma_T}$) — **`1.74×` more Shannon information than uniform random (`44.290 nats`)** and **`2.04×` more than naive pure surprise (`37.661 nats`, which scores `0.85×` *worse* than random!)**, cutting noisy-WDL contamination `5.0×` (`40.7% → 8.1%`) and uncovering `31,860` (`15.93%`) major `>150 cp` tactical corrections at `32k` nodes (`WDL MSE 0.2334 → 0.2204`).
3. **Quantile Scale-Matching (`--quantile-k`) Cures Multi-Gen Rational-Squash Collapse (`V16.6`):**
   - Setting $k = \max(240, p_{99}(|sc|)/2.68)$ simultaneously prevents recursive squash contraction (`k=600` Rook/Queen collapse) and `120×` rational vanishing gradients (`k=120` in `V16.5`), recovering **`+162` Elo** (`32.5% → 55.0%`, `PairsRatio 4.00`) and allowing Exact Bayesian Laplace Cholesky to beat AdamW (`0.024184 → 0.023963`) on Linear-CP with emergent PV `[1.00, 3.16, 3.72, 4.11, 7.03]`.
4. **Strict Purity & Continual Rule-Shift Habits (`H16`, `H22`):**
   - Zero softmax anywhere, zero Stockfish/PGN labels, zero hardcoded piece values anywhere in eval **or** search (`SEE`, `MVV-LVA`, `RFP`, and `Futility` calibrate purely from emergent `learned_pv[]`; exact `0.000000` zero-sum symmetry + `14.7×–109×` OOD epistemic $\sigma^2$).
   - Detects silent `Standard FIDE ↔ King-of-the-Hill` rule shift on Round 1 (`3.80×` Bayesian shock), spawns a prior-anchored KOTH habit (`65×` King-hill surge, `+147.2` Elo on KOTH), and recalls Standard Chess on Round 1 with `100%` Elo retention.

---

## Quick Start

```bash
# Requires Python 3.10+, PyTorch, g++ with OpenMP & AVX2
pip install -r requirements.txt

# 1. Direct GRPO vs Zero-Softmax Bayesian RL proof (H31, 8,192 games/arm, +470 to +985 Elo)
python exp_h31_grpo_vs_bayesian.py

# 2. Zero-to-Master (~2,205 1T Elo) in 95 seconds (strictly linear, zero neural nets)
python exp_h17_opening_thompson_active.py

# 3. Exact D-Optimal + Woodbury Active Information Gain benchmark (H33)
python exp_h33_d_optimal_sherman.py --pt v16_6_gen6_qk_w1536_35m.pt --bin-dir v15_gen6_shards

# 4. Continual Rule-Shift Habits demo (Standard FIDE <-> King-of-the-Hill, zero task IDs)
python exp_h22_koth_anchored.py

# 5. Play live against the engine in your browser
python play_chess_server.py --port 8765
```

---

## Repository Map

- **[WHITEPAPER.md](WHITEPAPER.md)** — Full research whitepaper with mathematical derivations, architecture diagrams, H1–H33 & V15–V16 ablation ladder, GRPO vs. Bayesian proof, and literature comparison.
- **[EXPERIMENTS.md](EXPERIMENTS.md)** — Complete keep/discard/diagnostic log for all controlled experiments (H1–H33 + V15–V16 Super-GM scaling).
- **Flagship C++17 / AVX2 UCI Engine:** `bayes_chess_v15_10_board.hpp` + `bayes_chess_v15_10_uci.cpp` (`HalfKAv2_hm 22,528 → 1,536 → 16 → 32` + `8×58` Exact Laplace Cholesky + Bit-Exact AVX2 `L2/L3` & TT Prefetch, `1.66M` 1T / `11.4M+` 8T NPS, native `--datagen` & `--relabel` modes).
- **GRPO vs. Bayesian Benchmark Core:** `grpo_v10_core.cpp` + `exp_h31_grpo_vs_bayesian.py`.
- **Trainers & Active Learning:** `train_v15_deep_nnue.py`, `exp_h32_extract_blindspots.py`, `exp_h33_d_optimal_sherman.py`, `train_v14_halfkav2.py`, `play_chess_server.py`.
- **Reproducible Experiment Suite (`exp_h*.py`) & Raw Verified Audit Logs ([`results/`](results/))**.

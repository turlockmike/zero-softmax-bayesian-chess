# Zero-Softmax Bayesian Chess

**100% Pure Self-Play RL Chess Engine — Zero Softmax, Zero Stockfish/PGN Imitation, Zero Hardcoded Piece Values, Single Consumer Desktop (`0.00` Cloud Compute Hours).**

Read the full research paper: **[WHITEPAPER.md](WHITEPAPER.md)**  
Browse all 30 controlled experiments (wins, failures & root-cause diagnoses): **[EXPERIMENTS.md](EXPERIMENTS.md)**

---

## Headline Results (Local 16-Core CPU + 1× RTX 5080, Full-FIDE Stockfish 19 Referee)

| Engine | Architecture | Training Time (From Scratch) | Search Speed | Verified Full-FIDE SF19 Elo (`max_plies=350`) |
| :--- | :--- | :---: | :---: | :---: |
| **H17 Linear** | Strictly Linear `814×814` Exact Cholesky + Opening-Only Thompson + Active `d=2→6` (`0` Neural Nets!) | **`95 sec`** (`10.6k` games) | `~9M nps` (1T) | **`~2,205` (1T)** (`72.5%` vs `2000`, `70%` vs `2100`, `50%` vs `2200`) |
| **V12** | `int16` AVX2 `HalfKP-256` SCReLU + Exact `1,070×1,070` Cholesky + O(1) Epistemic LMR | `~22 min` (`36k` games) | `5.36M` (1T) / `33.8–40.5M` (8T) | **`~2,340` (1T) / `~2,550` (8T)** |
| **V12.2 (H27)** | Clean `H17+H10` `HalfKP-256` + Lazy Fused-AVX2 `int16` (`H21`) + Epistemic LMR (`H12`) + True Constant Bayesian Prior (`H27`, **`+16.49%`** Val MSE!) | `~25 min` (`~24k` clean games) | `5.0–5.6M` (1T) / `31.4–36.1M` (8T) | **`~2,455` (1T) / `~2,670` (8T)** (`60%` vs `2400` 1T; `55%` vs `2700` 8T) |
| **V13 (`v13.0` Bookmark)** | V12.2 + **H29b Frontier Search** (Improving LMR + IIR + Depth-1 Razoring: **`+117.2` Elo H2H** over V12.2!) | Same (`~25 min`) | `5.2–5.5M` (1T) / `32.8–34.2M` (8T) | **`~2,540` (1T) / `~2,680` (8T)** (`30%` vs `2800`, `25%` vs `2900` 8T) |
| **V14.1 (`v14.1` Flagship)** | **ZERO Handcrafted Features** (`ZERO geom24`, `ZERO PSQT`!): `HalfKAv2_hm 22,528 → 1,024 → 512 Pairwise Mul` + 3-Level Factorizer + `8` Exact `522×522` Antisymmetric Cholesky Buckets (`+137.0` Elo H2H over `v13.0`!) | `+18 min` from `v13.0` (`1.61M` pos) | `4.1–4.6M` (1T) / `26.0–27.1M` (8T) | **`~2,580` (1T)** (`62.5%` vs `2500`, `45%` vs `2600`, **`37.5%` vs `2700`**, `8D` vs `2800`!) / **`~2,720` (8T)** (`55%` vs `2600`, `47.5%` vs `2700`, **`47.5%` (`3W–13D–4L`) vs `2800`**, **`35%` (`14D–6L`) vs `2900`**!) |

### Key Scientific Breakthroughs
1. **Strict Purity:** Zero softmax anywhere, zero Stockfish/PGN labels, zero hardcoded piece values anywhere in eval **or** search (`SEE`, `MVV-LVA`, `RFP`, and `Futility` calibrate purely from emergent learned weights; exact `0.000000` zero-sum antisymmetry + `14.7×–109×` OOD epistemic $\sigma^2$).
2. **Bayesian Confidence Pays Off Across Training & Search:**
   - **H17 (Opening-Only Epistemic Thompson + Clean Greedy Playouts):** `+52.5` Elo over greedy, **`~2,205` 1T Elo in 95s from scratch**.
   - **H10 (Active Uncertainty Self-Play Depth `d=2→6`):** `+82.6` Elo over `d=4` and `+58.5` Elo over `d=5` at equal wall time.
   - **H20 (Robust Bayesian Student-$t$ Precision Weighting):** `34×` better unseen Val MSE drop than uniform on noisy self-play (`+2.70%` vs `+0.08%`).
   - **H12 (O(1) Diagonal Epistemic Variance LMR):** **`+61.4` Elo** at fixed nodes and `~0.3 ns/move` cost.
   - **H27 (True Constant Bayesian Prior on `HalfKP` Cholesky):** Fixing $N$-scaled ridge over-shrinkage unlocked **`+16.49%` unseen Val MSE reduction** and jumped 1-thread SF19 Elo **`+115` Elo (`~2,340 → ~2,455`)**!
3. **Zero-Task-ID Continual Rule-Shift Habits (`Standard FIDE ↔ Silent King-of-the-Hill`, H16 & H22):**
   - Detects silent rule shift on **Round 1 (`3.80×` Bayesian value shock)**, freezes Standard Habit 0 untouched, and spawns a hierarchically prior-anchored KOTH habit that surges King-hill PSQT **`65×`**, crushes Standard Habit 0 **`28W–0D–12L (+147.2 Elo)`** on KOTH, and recalls Standard Chess on **Round 1** of return with **`100%` Standard Elo retention** (`45%` vs Single-Habit's collapse to `5%` against SF `2000`).

---

## Quick Start

```bash
# Requires Python 3.10+, PyTorch, g++ with OpenMP & AVX2
pip install -r requirements.txt

# 1. Zero-to-Master (~2,205 1T Elo) in 95 seconds (strictly linear, zero neural nets)
python exp_h17_opening_thompson_active.py

# 2. Continual Rule-Shift Habits demo (Standard FIDE <-> King-of-the-Hill, zero task IDs)
python exp_h22_koth_anchored.py

# 3. Lazy Fused-AVX2 int16 HalfKP benchmark & exact parity verification
python exp_h21_h25_lazy_urfp.py

# 4. Play live against V12.2 in your browser (live Bayesian mu, exact sigma^2, System-2 wake badge!)
python play_chess_server.py --port 8765
```

---

## Repository Map

- **[WHITEPAPER.md](WHITEPAPER.md)** — Full research whitepaper with mathematical derivations, architecture diagrams, H1–H30 ablation ladder, and literature comparison (AlphaZero, Braun 2026, Lc0, Stormphrax, Giraffe, TreeStrap).
- **[EXPERIMENTS.md](EXPERIMENTS.md)** — Complete keep/discard/spawned log for all 30 controlled experiments.
- **C++17 / OpenMP / AVX2 Cores:** `bayes_chess_v13.cpp` (flagship `v13.0` bookmark: Lazy `int16` `HalfKP` + O(1) Epistemic LMR + `H29b` Improving/IIR/Razoring), `bayes_chess_v14_halfkav2.cpp` (next-gen `HalfKAv2_hm 22,528 → 1,024 → 512 Pairwise Mul` + `8` Exact Cholesky Buckets), `bayes_chess_v12_lazy.cpp`, `bayes_chess_v12_crp.cpp` (Multi-Habit CRP + King-of-the-Hill), `bayes_chess_v10.cpp`, `bayes_chess_v11.cpp`.
- **Trainers & UI:** `chess_v10_train.py`, `chess_v11_nnue.py`, `train_v12_1_synthesis.py`, `train_v14_halfkav2.py`, `play_chess_server.py`.
- **Reproducible Experiment Suite (`exp_h*.py`) & Raw Verified Audit Logs ([`results/`](results/))**.

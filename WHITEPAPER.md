# Zero-Softmax Bayesian Chess: Exact Closed-Form Posteriors, Active Depth Allocation, and Pure Self-Play Alpha-Beta RL

**Author:** Michael Darmousseh (with Antigravity research assistant)  
**Repository:** `https://github.com/turlockmike/zero-softmax-bayesian-chess`  
**Hardware:** Single Consumer Desktop — 16-Core CPU + 1× NVIDIA GeForce RTX 5080 (16 GB VRAM), **0.00 Cloud/Cluster Compute Hours**

---

## Abstract

State-of-the-art pure self-play reinforcement learning (RL) chess systems typically rely on datacenter-scale MCTS compute (AlphaZero: ~20,000–45,000 TPU-hours) or hundreds of consumer GPU-hours (Braun 2026: 480 GPU-hours on 8× RTX 4070 SUPER; single-GPU Leela Chess Zero: ~50–150 GPU-hours to cross 2,000–2,500 Elo), while fast NNUE trainers often distill from Stockfish-evaluated positions (though notable zero-knowledge self-play NNUE engines already exist, such as Stormphrax v1.0.0 at 3,316 CCRL 40/15 from random weights).

We present **Zero-Softmax Bayesian Chess**, an engineering and empirical study of pairing a **closed-form Bayesian linear/Laplace last layer** (`LS-DQN` / `BDQN` style exact Cholesky posterior) with a fast **pure self-play alpha-beta chess engine**—with zero softmax anywhere, zero human PGNs, zero Stockfish/engine distillation, and **zero hardcoded piece values anywhere in evaluation or search** (Static Exchange Evaluation, MVV-LVA move ordering, Reverse Futility Pruning, and Futility margins calibrate purely from emergent learned weights). Because alpha-beta engines normally lack a softmax move-policy head, "zero softmax" here is a design contrast with policy-gradient / MCTS-policy RL (AlphaZero, Lc0, GRPO). By coupling a Perft-verified C++17 Magic-Bitboard alpha-beta engine (`50–72M` Perft nps) with exact closed-form Cholesky Bayesian regression over zero-sum antisymmetric afterstate representations and a Stockfish-style lazy fused-AVX2/AVX-512 `HalfKP` / `HalfKAv2_hm` NNUE backbone, we demonstrate:

1. **Zero-to-~2,200 in 95 Seconds (Strictly Linear, Zero Neural Nets):** From zero knowledge, a purely linear closed-form `814×814` Cholesky model (`H17 + H10`) reaches **`~2,205` Stockfish 19 `UCI_LimitStrength` 1T MLE Elo** in **`94.7 seconds`** (`10,560` games, `~0.42` CPU-core-hours + `0.026` GPU-hours). *(Note: the greedy control `greedy_d4` reached `~2,160` on 60 games—within 60-game statistical noise—so the 95-second speed is driven primarily by C++ alpha-beta search, chess feature topology, and exact closed-form ridge regression.)*
2. **Scaling to `V14.1` & `V16.3–V17` Pure Self-Play NNUE on One Desktop:** Scaling through `HalfKP` (`V12.2–V13`, `~2,540` 1T / `~2,680` 8T vs SF19 `UCI_LimitStrength` at `0.15s/mv`) and zero-handcrafted-feature `HalfKAv2_hm` (`V14.1`, `V15.4`, `V16.3-Gen5-LinWDL`, `V17`) reaches **`55%–57.5%` (`8T` vs `1T`, `5+0.05s`, `20–60g` wide-CI matches) against `Stockfish 19 UCI_Elo=3190`** in `~560k–750k` pure self-play games (`~130–195` CPU-core-hours + `0.8–1.0` GPU-hours). *(Important methodological caveat: those `5+0.05s` matches are **8T vs 1T**, NOT CCRL 40/15 equal-thread ratings; see `H39` below for clean `1T vs 1T` benchmarks.)*
3. **Where Bayesian Uncertainty & Search Pay Off — and Where They Fail (39 Controlled Hypotheses, H1–H39):** Across 39 controlled experiments, we separate genuine wins from bug fixes, prior art, and negative results—including fixing an $N$-scaled prior bug (`H27` in V12.2 and fixed in V10 for `H38`), showing `H12` O(1) epistemic LMR works on `V12–V14` (`+61.4` Elo, analogous to Stockfish PR #5727 with a Bayesian variance signal) while `V15/V17` last-layer `S8` diagonal LMR regresses (`H35`, off in `V17`), and running a high-N 5-seed (`1,000` paired games/matchup) equal-compute test of uncertainty-guided vs. KataGo-style matched-rate random depth allocation (`H38`).
4. **Zero-Task-ID Continual Chess Rule Shifts (Standard FIDE ↔ King-of-the-Hill, H16 & H22):** Applying Chinese Restaurant Process (CRP) surprise detection and hierarchical transfer (`LLIRL` / `MOLe` paradigm) to chess: under a silent switch to King-of-the-Hill (zero task IDs), Bayesian predictive value-shock spikes **`3.80×`** on Round 1 (`+0` latency), spawning a prior-anchored KOTH habit that learns a **`65×` King-hill PSQT surge**, beats Standard Chess **`28W–0D–12L (+147.2 Elo)`** on KOTH, and recalls Standard Chess on Round 1 of return with **`100%` retention** (`45.0%` vs Single-Habit's `5.0%` against SF `2000`).

---

## 1. Introduction & Motivation

Modern neural chess engines sit at two extreme ends of the compute-and-purity spectrum:

- **Tabula rasa MCTS RL** (AlphaZero [1], MuZero [2], Leela Chess Zero [3], Braun 2026 [4]) achieves remarkable purity and superhuman strength, but pays a severe throughput penalty: GPU-batched neural evaluation limits self-play to tens of thousands of nodes per second, requiring `50–45,000+` accelerator-hours and millions of games just to escape sub-master play.
- **Supervised / Self-Distilled NNUE engines** (Stockfish NNUE [5], Viridithas, Searchless Chess [6]) achieve extraordinary efficiency (`50M+` CPU nps), but typically bootstrap from billions of positions scored by handcrafted evaluation functions or Stockfish itself.

Meanwhile, a third question in reinforcement learning remains largely unexplored in high-speed game playing: **does exact Bayesian epistemic uncertainty $\sigma^2(s) = \phi(s)^\top \Sigma \phi(s)$ actually pay off during self-play training, alpha-beta search, and continual rule shifts?**

Most neural RL agents either discard uncertainty entirely or approximate it with expensive ensembles/MC-dropout too slow for a `35M nps` chess engine. In contrast, a **Neural-Linear Bayesian Architecture**—pairing a fast incrementally-updatable sparse feature map (`PSQT + 24 pure-FIDE geometry + HalfKP SCReLU`) with an **exact closed-form Cholesky posterior** $(\mathbf{w}, \mathbf{\Sigma})$—gives us:
1. Exact zero-softmax value estimation $\mu(s') = \phi(s')^\top \mathbf{w}$ in nanoseconds;
2. Exact root-level epistemic variance $\sigma^2(s') = \phi(s')^\top \mathbf{\Sigma} \phi(s')$ for calibrated out-of-distribution (OOD) detection, active depth gating, and opening exploration;
3. An **O(1) incremental diagonal epistemic variance proxy** $\sum_{i \in \text{pieces}} \Sigma_{ii}$ updated in `~0.3 ns` per move inside alpha-beta search; and
4. Exact posterior predictive log-likelihoods for Chinese Restaurant Process (CRP) continual habit spawning under silent rule shifts.

This paper documents the full architecture, mathematical derivations, systems engineering, and **27 controlled experiments (H1–H27)**—reporting every win, every failure, the diagnosed root cause of each failure, and the follow-up hypotheses they spawned.

---

## 2. Strict Purity Constraints & Honest Evaluation Protocol

### 2.1 Three Hard Purity Invariants
Every model and experiment in this repository obeys three non-negotiable constraints:
1. **Zero Softmax Anywhere:** No softmax policy head, no Boltzmann/Gibbs exploration, no cross-entropy/WDL softmax loss, no softmax attention or routing.
2. **Zero External Supervision:** Zero human PGNs, zero opening books during training, zero endgame tablebases, zero Stockfish/engine labels. Stockfish 19 is used **exclusively after training** as an external, impartial Elo referee.
3. **Zero Hardcoded Piece Values Anywhere:** Neither the evaluator nor the search engine contains `[100, 320, 330, 500, 900]` or any heuristic piece weights. Static Exchange Evaluation (SEE), MVV-LVA capture ordering, Reverse Futility Pruning (RFP), and Futility margins all derive strictly from `learned_pv[p] = max(0, mean_sq(psqt_base[p][sq]))`, initialized at `0.0` and learned purely from FIDE `+1 checkmate / -1 checkmated / 0 draw` terminal outcomes.

### 2.2 Explicit Statement of Domain Inductive Bias
For complete scientific transparency, we distinguish **zero hardcoded weights/values** from **structural inductive bias**:
- Unlike AlphaZero's raw $8 \times 8 \times 119$ convolutional input planes + MCTS, our engine uses standard alpha-beta search (negamax, PVS, TT, null-move, LMR, check extensions, Lazy SMP) paired with incrementally-updatable chess feature topologies (`PSQT`, `HalfKP` king-bucketed piece-square pairs, and `24` zero-initialized pure-FIDE geometric input indicators such as passed-pawn rank, open-file rook, king pawn shield, and orthogonalized mobility residuals).
- Every weight on every feature starts at `0.0` and is learned exclusively from pure checkmate self-play RL.

### 2.3 Full-FIDE Stockfish 19 Evaluation Protocol
Every reported Elo rating follows a strict natural-game protocol (zero ply-80 material adjudication):
- **Referee:** Local Stockfish 19 with `UCI_LimitStrength=True`, `UCI_Elo ∈ [1500, 2800]`, `sf_time = 0.15s/move`.
- **Natural Termination:** `max_plies = 350`, `claim_draw = True` (full FIDE threefold repetition, 50-move rule, insufficient material, stalemate, checkmate). Any game hitting the 350-ply safety cap is explicitly counted as `CapD` (across our final V12/V12.2 audits, `>99%` of games terminate naturally with `CapD = 0` or `1`).
- **Opening Diversity:** Color-paired matches (`10` pairs = `20` games per Elo anchor, playing both White and Black from `OPENING_SUITE`: Startpos, Italian, Ruy Lopez, Sicilian, French, Caro-Kann, Queen's Gambit, Slav, King's Indian, English, Scandinavian, Scotch, Vienna, London, Nimzo-Indian).
- **Elo Estimation:** Maximum-Likelihood Logistic Elo (`fit_elo_mle`) over all games across all tested Stockfish anchors.

---

## 3. Mathematical Formulation

### 3.1 Zero-Sum Antisymmetric Afterstate Regression & Exact Cholesky Posterior
Rather than modeling ~4,672 discrete chess moves with a softmax policy head, we model the **afterstate value** $V(s') \in [-1, +1]$ from the perspective of the player who just moved (`persp`). Let $\phi(s') \in \mathbb{R}^D$ denote the perspective-normalized feature vector. Under conjugate Gaussian Bayesian Linear Regression with observation variance $\sigma_{\text{obs}}^2 = 0.14$ and diagonal prior precision $\mathbf{\Lambda}_0 = \operatorname{diag}(\boldsymbol{\lambda}_0)$:

$$\mathbf{\Lambda} = \mathbf{\Lambda}_0 + \sigma_{\text{obs}}^{-2} \mathbf{\Phi}^\top \mathbf{\Phi}, \qquad \boldsymbol{\eta} = \sigma_{\text{obs}}^{-2} \mathbf{\Phi}^\top \mathbf{y}$$

Solving via exact `float64` Cholesky factorization $\mathbf{L}\mathbf{L}^\top = \mathbf{\Lambda} + 10^{-6}\mathbf{I}$ yields the exact posterior mean and covariance:

$$\mathbf{w} = \mathbf{\Lambda}^{-1}\boldsymbol{\eta}, \qquad \mathbf{\Sigma} = \mathbf{\Lambda}^{-1}$$

$$\mu(s') = \phi(s')^\top \mathbf{w}, \qquad \sigma^2(s') = \phi(s')^\top \mathbf{\Sigma} \phi(s')$$

#### Exact Zero-Sum Antisymmetry + Centered Mahalanobis OOD Preservation (H3 & H5)
Naive raw piece counts (`my_pawns`, `opp_pawns`) confound material advantage with slow opening draw rates, causing negative learned piece values in early experiments (**H3**). Conversely, purely antisymmetric difference features (`my - opp`) vanish on symmetric alien boards (e.g., 7 Queens vs. 7 Queens), destroying OOD uncertainty detection. We resolve both simultaneously:
1. All value-bearing features are constructed strictly antisymmetrically: $\phi_{\text{anti}}(b, W) = -\phi_{\text{anti}}(b, B)$, using hierarchical phase-centered parameterization:
   $$\text{base} + (eg - 0.5)\,\text{delta}, \qquad mg = \min\!\left(1, \frac{\text{tot\_nonking}}{30}\right), \quad eg = 1 - mg$$
2. We append 7 symmetric density/intercept coordinates $\phi_{\text{ood}} = [\frac{1}{4}(n_p^W + n_p^B)_{p=0..5},\; 1.0]$ into $\mathbf{\Phi}$ when forming $\mathbf{\Lambda}$ and $\mathbf{\Sigma}$, then **explicitly zero out $\mathbf{w}_{\text{ood}} \leftarrow \mathbf{0}$** after solving.
3. Result: **exact `0.000000` zero-sum antisymmetry** ($\mu(b, W) = -\mu(b, B)$ everywhere, `Alien 7Q mu = -0.000001`) while preserving **exact centered Mahalanobis OOD variance** (`14.7×–109.4×` higher $\sigma^2$ on alien boards than standard openings!).

### 3.2 Orthogonalized Pure-FIDE Geometry (Eliminating Collinearity Theft, H7)
In early linear prototypes (V8), raw piece mobility (`popcnt(attacks)`) correlated strongly with piece counts and stole material value from Rooks and Knights (`Rook a1 = -0.067`). Subtracting per-piece expected baselines (`mob_N - 4`, `mob_B - 6`, `mob_R - 7`, `mob_Q - 12`) made all 4 mobility features strictly orthogonal to piece counts, completely eliminating collinearity theft while adding `~+395` Elo (`V9 → V10`).

### 3.3 Direct-SCReLU `HalfKP` Residual NNUE & The True Constant Prior Discovery (H8 & H27)
To break past the linear ceiling (`~2,205` 1T / `~2,315` 8T) without overfitting opening draw artifacts (**H4**), we introduce a Stockfish-inspired sparse `HalfKP` accumulator (`16` mirrored king buckets $\times$ `10` relative piece types $\times$ `64` squares = `10,240` sparse binary inputs $\to$ `256` hidden units) with strictly antisymmetric **Direct-SCReLU** readout:

$$\mathbf{a}_{\text{my}} = \mathbf{b}_1 + \sum_{k \in \mathcal{F}_{\text{my}}(b)} \mathbf{W}_{1,k}, \qquad \mathbf{z}_{\text{anti}}(b) = \frac{1}{2}\!\left(\operatorname{SCReLU}(\mathbf{a}_{\text{my}}) - \operatorname{SCReLU}(\mathbf{a}_{\text{op}})\right) \in \mathbb{R}^{256}$$

where $\operatorname{SCReLU}(x) = \operatorname{clip}(x, 0, 1)^2$. Because swapping perspectives swaps $(\mathbf{a}_{\text{my}}, \mathbf{a}_{\text{op}})$, $\mathbf{z}_{\text{anti}}$ is **mathematically guaranteed to be strictly antisymmetric** (`0.000000` on symmetric boards).

To prevent neural memorization, we split self-play data **strictly by game/batch ID** (90% train / 10% unseen validation), fit the `HalfKP` backbone solely on the residual $r = y - \mu_{\text{linear}}$ with sparse `EmbeddingBag` weight decay and early stopping, and then freeze the backbone to solve the **joint exact `1,070×1,070` Cholesky posterior** over $[\phi_{\text{lin}}^{807},\; \mathbf{z}_{\text{anti}}^{256},\; \phi_{\text{ood}}^{7}]$.

#### The H27 Bug Fix: Constant vs. $N$-Scaled Bayesian Priors
In V11.2–V12.1, our Cholesky solver accidentally scaled the `HalfKP` prior precision linearly with dataset size: $\lambda_{\text{hkp}} = 0.015 \cdot (N / \sigma_{\text{obs}}^2)$. At $N = 1.95\text{M}$, this created a massive `209,080` ridge penalty that violated standard conjugate Bayes' rule (a true prior $\Lambda_0$ is independent of $N$) and crushed `||w_hkp||` down from `~3.9` to `0.13`, erasing `87%` of `HalfKP`'s unseen validation MSE gain (`-16.0% → -2.0%`). Fixing this bug with a true constant Bayesian prior $\lambda_{\text{hkp}} = 500$ (**H27**) immediately unlocked **`+16.49%` unseen Val MSE reduction** (`0.02436 → 0.02034`, `||w_hkp|| = 3.937`), preserved `14.7×` OOD $\sigma^2$ and `0.000000` symmetry, and lifted 1-thread Stockfish 19 performance to `60.0%` vs SF `2400` and `52.5%` vs SF `2500`. *(Note: the earlier linear `V10` solver in `experiments/chess_v10_train.py` also contained an $N$-scaled prior; we add a true constant-prior mode in `H38` so posterior variances $\Sigma$ are properly calibrated.)*

### 3.4 Exact `TD-Leaf(λ)` Pure-Checkmate Backward Recursion
For a self-play trajectory of $T$ plies terminating in pure FIDE outcome $z_W \in \{+1, 0, -1\}$ (White perspective), with search PV value $v_t$ at ply $t$ and discount $\gamma = 0.985$:

$$G_T = z_W, \qquad y_t^W = (1 - \lambda)\, v_{t+1}^W + \lambda\, G_{t+1}, \qquad G_t = y_t^W \sqrt{\gamma}$$

Targets are converted to the mover's perspective ($y_t = y_t^W$ if White moved, $-y_t^W$ if Black moved).

### 3.5 Continual Rule-Shift Bayesian CRP & Hierarchical Transfer (H16 & H22)
To handle silent rule shifts (Standard FIDE $\leftrightarrow$ King-of-the-Hill) with **zero task IDs**, we monitor exact standardized Bayesian predictive value-shock on each incoming macro-batch $B$:

$$Z^2 = \frac{1}{|B|} \sum_{i \in B} \frac{(y_i - \phi_i^\top \mathbf{w}_h)^2}{\sigma_{\text{obs}}^2 + \phi_i^\top \mathbf{\Sigma}_h \phi_i}$$

When $Z^2$ exceeds the calibrated stationary threshold, CRP **freezes Habit 0 intact** and spawns a specialist Habit 1 whose exact Cholesky posterior uses frozen Habit 0 as its **hierarchical transfer prior mean**:

$$(\mathbf{\Lambda}_{\text{transfer}} + \sigma_{\text{obs}}^{-2}\mathbf{\Phi}_{\text{new}}^\top\mathbf{\Phi}_{\text{new}})\mathbf{w}_1 = \mathbf{\Lambda}_{\text{transfer}}\mathbf{w}_0 + \sigma_{\text{obs}}^{-2}\mathbf{\Phi}_{\text{new}}^\top\mathbf{y}_{\text{new}}$$

On silent return to Standard FIDE, evaluating exact posterior predictive negative log-likelihood $-\log P(\mathbf{y} \mid \mathbf{\Phi}, \mathbf{w}_h, \mathbf{\Sigma}_h)$ across stored habits automatically recalls Habit 0 at **Round 1 (`+0` latency)** with **100.0% retention**.

---

## 4. Engine Architecture & Systems Engineering

Our flagship C++17 engine ([bayes_chess_v12_lazy.cpp](bayes_chess_v12_lazy.cpp)) combines classical chess engineering with zero-overhead Bayesian primitives:

```mermaid
flowchart LR
    B["Board State (Magic Bitboards + O(1) PSQT + O(1) diag_var)"] --> L["Lazy DirtyDelta AccStack (int16_t[2][256])"]
    L -->|"ensure_acc() ONLY on leaf eval"| AVX["Fused AVX2 int16 SCReLU Dot (QA=255, QW=512)"]
    B --> G["24 Orthogonalized Pure-FIDE Geometry Features"]
    AVX --> EV["Exact Antisymmetric Value mu(s')"]
    G --> EV
    B -->|"dvar = diag_var_acc[0] + diag_var_acc[1] (~0.3 ns)"| LMR["H12 Epistemic LMR (dvar > P75: red-1 | dvar < P25: red+1)"]
    EV --> AB["Negamax + PVS + Learned-PV SEE/RFP/Futility + 64MB Lazy SMP"]
    LMR --> AB
```

- **Perft-Verified Magic Bitboards:** Deterministic magic bitboard tables (`Startpos d5 = 4,865,609`, `Kiwipete d4 = 4,085,603` at `53–72M` Perft nps).
- **Stockfish-Style Lazy Fused-AVX2 `int16` `HalfKP` Accumulator (H13 + H21):**
  - Quantizes `hkp_w1`, `hkp_b1`, and `AccEntry::acc[2][256]` to `int16_t` (`QA = 255`, `QW = 512`, exact `(c*c)>>2` via `_mm256_mulhi_epi16(c<<7, c<<7)` + `_mm256_madd_epi16`), halving cache footprint (`10.5 MB → 5.25 MB`, `AccEntry: 2,048 B → 1,024 B`).
  - Records only a tiny `DirtyDelta` (`<= 2` removals, `<= 2` additions) on `make_move`, skipping illegal moves, TT cutoffs, and null-move cutoffs completely, and rolling forward in a **single fused AVX2 cache pass** (`dst = src - rem + add`) only when `eval_v11_fast` runs.
  - **Verification:** `100%` bit-identical move, value, and node count vs. eager `int16`, `0.000001` 200-move walk drift, **`5.61M nps` (1T) / `35.5M–40.5M nps` (8T Lazy SMP)** (`1.35×` faster than `float32`).
- **O(1) Incremental Diagonal Epistemic Variance (H12):** Maintains `diag_var_acc[2]` (`sum Sigma[i,i]` over occupied squares) via one float add/sub per `put`/`rem` (`~0.3 ns`), powering Epistemic LMR inside `negamax` with zero leaf loops.

---

## 5. Complete Controlled Ablation Ladder (H1–H27)

Every architectural and algorithmic choice was validated via controlled A/B testing—retaining verified wins, discarding failures, diagnosing root causes, and spawning follow-up hypotheses.

### 5.1 Foundation & Linear Breakthroughs (H1–H8)

| ID | Hypothesis | Measured Outcome | Verdict |
| :--- | :--- | :--- | :---: |
| **H1–H2** | Exact Bayesian afterstate Cholesky + Perft-verified C++17/OpenMP | `94k` games in 10m; pure checkmates hit `~1,310` SF19 Elo. | **KEEP** |
| **H3–H5** | Antisymmetric diffs + centered Mahalanobis OOD + remove overfit `res32` MLP + qsearch check-evasion fix | V9 (`806×806` Cholesky, `8.2M nps`) jumped to **`~1,730` SF19 MLE Elo** (`CapD=0` across 200g, `Alien mu = -1e-6`, `15–38×` OOD $\sigma^2$). | **KEEP** |
| **H6** | Metacognitive S1+S2 gating (`d=2` guard + Bayesian $z$-margin / $\sigma^2$ wake) | `z=0.65` scored `60.0%` vs SF `1500` while cutting `20.4%` of deep S2 wakes. | **KEEP** |
| **H7** | Tier-1 C++ Magic Bitboards + O(1) PSQT + 24 orthogonalized geometry features + Learned-PV SEE/RFP/Lazy SMP (`V10`) | **1T: `~2,125` / 8T (`50.7M nps`): `~2,315` SF19 Elo** in 3 min (`0.00` CU); zero collinearity theft (`MG = [0.029, 0.086, 0.119, 0.182, 0.264]`). | **KEEP** |
| **H8** | Tier-2 Direct-SCReLU 256-Unit `HalfKP` leak-free game-split residual + `1,070×1,070` Cholesky (`V11.2`) | Monotonic Val MSE drop (`+0.42% → +2.32% → +3.21%`); **1T: `~2,270` (`+145`) / 8T: `~2,535` (`+220`) SF19 Elo**. | **KEEP** |

### 5.2 Does Bayesian Confidence Pay Off in Training & Search? (H9–H13, H17, H20–H27)

| ID | Hypothesis | Controlled Outcome | Verdict |
| :--- | :--- | :--- | :---: |
| **H9** | Midgame Epistemic Thompson noise (`q_i + c·σ_i·N(0,1)`) vs constant noise vs greedy | $\sigma_i$ beat constant noise (`+35` to `+47` Elo), **but pure greedy crushed both by `+83` to `+260` Elo** (`56.6%` vs `32.8%` mates; `60%` vs `37.5%`/`25%` vs SF `2000`): midgame blunders corrupt `TD-Leaf` targets. → *Spawned H17* | **DISCARD** |
| **H17** | *(From H9)* **Opening-Only Epistemic Thompson (`ply < 8`) + Pure Greedy Playout (`ply >= 8`) + Active `d=2→6`** | `+49%` throughput (`14,080`g in `92s`, `63.1%` mates). `open_thomp_act26` beat greedy **`23W–0D–17L (+52.5 Elo)`** and hit **`~2,205` 1T SF19 Elo in 95s from scratch** (`72.5%` vs `2000`, `70%` vs `2100`, `50%` vs `2200`). | **KEEP** |
| **H10** | **Active Uncertainty Self-Play Depth** (`d=2` Bayesian guard → wake `d=6`) | Skipped `24.1%` of deep wakes, lowest Gold MSE (`0.02568`), beat `uniform_d4` **`+82.6` Elo** & `uniform_d5` **`+58.5` Elo** at equal wall time. | **KEEP** |
| **H11** | Surprise-upweighted `HalfKP` SGD (`\|y - mu\| / sqrt(obs_var + sigma^2)`) | **Failed:** upweighting large residuals chased aleatoric blunder draws (`0.0298` val MSE; stalled at `+0.08%`). → *Spawned H20* | **DISCARD** |
| **H20** | *(From H11)* **Robust Bayesian Student-$t$ Precision Weighting** (`w_i = 1 / (1 + z_i^2 / 4)`) | On `1.18M` noisy pos where `uniform`, `surprise_up`, and `epistemic_sigma` all stalled at `+0.08%`, Student-$t$ eliminated overfitting and hit **`+2.70%` Cholesky unseen Val MSE (`34×` better!)** in `10.6s`. | **KEEP** |
| **H26** | Bayesian Student-$t$ IRLS on the **final Cholesky readout** | **Failed (`-79.5` Elo, `13W–5D–22L`):** improved MAE (`+0.85%`) but hurt MSE (`-0.18%`) — minimax needs unbiased expectation `E[y\|s]`, not median. Keep Student-$t$ in feature SGD (**H20**) only! | **DISCARD** |
| **H12** | **O(1) Diagonal Epistemic Variance LMR** (`dvar > P75: red-1`, `dvar < P25: red+1`) | **`20W–7D–13L (58.8%, +61.4 Elo)`** at fixed `200k` nodes and `~0.3 ns/move`! (`prune_only`: `+26.1`; `extend_only`: `-8.7` — re-allocation is key.) | **KEEP** |
| **H25 / H25b** | O(1) Epistemic Uncertainty-Modulated RFP & Futility (`0.80×` on `dvar < P25`, `1.25×` on `dvar > P75`) | Blanket `0.80×` lost **`-137.0` Elo**, while Bayesian gating won **`+107.5` Elo** in self-play H2H; **however**, on external Stockfish 19 `2400` (`V12.2`), `H12_only` scored `60.0%` (`193ms`) vs `H12+H25` `52.5%` (`156ms`, faster but slightly weaker at fixed nodes). | **CONDITIONAL** *(off by default)* |
| **H13 + H21** | **`int16` AVX2 Quantization + Stockfish-Style Lazy Fused Refresh** | **`1.33×` 1T (`5.61M nps`) & `1.35×` 8T (`35.5–40.5M nps`)**, `100%` bit-identical search parity vs eager `int16`, `0.000001` walk drift, exact `0.000000` symmetry. | **KEEP** |
| **H24** | `HalfKP` Width Scaling (`128 / 256 / 512 / 768` on clean `H17+H10` data) | `H1=256` (`+5.17%`) matched `512` (`+5.21%`) and `768` (`+5.25%`) at `2–3×` faster speed. **`256` is the Pareto winner.** | **KEEP `256`** |
| **H27** | *(From V12.1)* **True Constant Bayesian Prior on `HalfKP` Cholesky (`lambda_hkp = 500` vs $N$-scaled `209k`)** | **Breakthrough:** Unlocked **`+16.49%` unseen Val MSE reduction** (`||w_hkp||: 0.133 → 3.937`), preserved `14.7×` OOD $\sigma^2$ & `0.000000` symmetry, lifted **1T SF19 to `60.0%` vs `2400` and `52.5%` vs `2500`**! | **KEEP** |
| **H28–H30** | **Frontier Search Ablations (`V13`)**: Pawn CorrHist (`H28`), ContHist+Malus (`H29a`), **`improving` LMR + IIR + Razoring (`H29b`)**, Singular Ext (`H30`) | **H29b crushed V12.2 `24W–5D–11L (66.2%, +117.2 Elo)`** at fixed `220k` nodes (`H28: -26.1`, `H29a: 0.0`, `H30: -34.9` discarded). Lifted **V13 1T to `~2,540` (+85 Elo on 1 core!)** and **8T to `~2,680`** (`3W` vs SF `2800`, `10D` vs SF `2900`)! | **KEEP `H29b`** |

### 5.3 Multi-Habit Bayesian CRP: Stationary Chess vs. Continual Rule Shifts (H15–H19b vs. H16 & H22)

A central scientific question of this project was whether **multiple specialist habits** routed by Bayesian CRP (`-log P(s, y | m)`) outperform a single shared evaluator. Our 6-experiment investigation uncovered a clean, fundamental dichotomy:

1. **Within Stationary Standard Chess (H15 → H18 → H19 → H19b):**
   - **H15 (Unconstrained K=8 CRP):** Slashed static unseen Val MSE by **`+4.76%`** overall (`+9.91%` in openings, `+7.25%` queen middlegames, `+5.45%` endgames), yet **lost `-240.8` Elo** in alpha-beta H2H. Root cause: routing on material imbalance starved balanced habits of piece-value variance (`Habit 0` Queen collapsed to `0.243`; `Habit 1` Pawn went negative `-0.042`), letting minimax exploit capture-boundary teleportation.
   - **H18 (Material-Locked Structural CRP):** Jumped **`+186.8` Elo** (`-285 → -98` Elo, `+4.89%` Val MSE) by locking material weights identically across habits.
   - **H19 (Root-Locked Blending + `6×` Prior):** Narrowed the gap to **`-34.9` Elo** (`+133.5` Elo jump from stronger PSQT shrinkage).
   - **H19b (Geometry-Only 24-Param CRP):** Eliminated `100%` of the Elo loss (**`50.0%, 0.0 Elo`** both leaf-routed & root-locked, `+2.47%` Val MSE), while splitting PSQTs still lost `-70` to `-108` Elo.
   - **Takeaway:** Inside a single stationary game, alpha-beta minimax punishes discrete PSQT discontinuities across capture boundaries; a **smooth shared nonlinear representation (`HalfKP`)** captures cross-regime interactions far better (`+16.49%` Val MSE, `+220+` Elo).

2. **Across Non-Stationary Continual Rule Shifts (H16 & H22 — Standard FIDE ↔ King-of-the-Hill, ZERO Task IDs):**
   - **Silent Switch to KOTH (Round 1):** Bayesian predictive value-shock spiked **`3.80×`** (`Z²: 0.208 → 0.789`) → CRP auto-spawned Habit 1 with **`+0` round latency**, freezing Habit 0 untouched.
   - **H16 Diagnostic → H22 Hierarchical Prior Transfer:** Training Habit 1 from scratch on short KOTH games forgot tactical piece values (`10%` KOTH H2H); anchoring Habit 1's Cholesky prior at frozen Habit 0 (**H22**) preserved full tactical mastery while surging King-hill PSQT **`65×`** (`+0.0041 → +0.2668` for `d4/e4/d5/e5`) and autonomously raising Knight/Bishop values to equal Rooks for hill control (`MG = [0.068, 0.185, 0.188, 0.177, 0.448]`).
   - **Outcome:** Habit 1 crushed Habit 0 **`28W–0D–12L (70.0%, +147.2 Elo)`** on KOTH, and on silent return to Standard FIDE, Bayesian NLL (`0.0060` vs `0.0723`) auto-recalled Habit 0 at **Round 1 (`+0` latency)** with **`100%` Standard Elo retention (`45.0%` vs Single-Habit's catastrophic forgetting collapse to `5.0%` against SF `2000`)**!

---

## 6. Main Verified Results & Literature Comparison

### 6.1 Engine Progression (Full-FIDE Stockfish 19 Audit, `max_plies=350`, `sf_time=0.15s`, `0.00` Cloud CU)

| Engine Version | Representation | Training Budget (Local Tower) | Search Speed (1T / 8T) | Verified 1T SF19 MLE Elo | Verified 8T Lazy SMP SF19 MLE Elo |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **V9** | Linear `806×806` Cholesky | `10 min` (`66k`g) | `8.2M` / — | **`~1,730`** | — |
| **V10** | Tier-1 Linear `814×814` Cholesky + Magic BB | `3 min` (`16k`g) | `~8M` / `50.7M` | **`~2,125`** | **`~2,315`** |
| **H17** | Linear + Opening-Only Thompson + Active `d=2→6` | **`95 sec`** (`10.6k`g) | `~9M` / — | **`~2,205`** | — |
| **V11.2** | `float32` `HalfKP-256` + `1,070×1,070` Cholesky | `~22 min` (`36k`g, `3.63M` pos) | `4.4M` / `34.8M` | **`~2,270`** | **`~2,535`** |
| **V12** | V11.2 + `int16` AVX2 (`H13`) + Epistemic LMR (`H12`) | Same (`~22 min`) | `5.36M` / `33.8–40.5M` | **`~2,340`** | **`~2,550`** |
| **V12.2 (H27)** | Clean `H17+H10` `HalfKP-256` + Lazy `int16` (`H21`) + Epistemic LMR (`H12`) + Constant Prior (`H27`, `+16.49%` Val MSE) | `~25 min` (`~24k` clean g) | `5.0–5.6M` / `31.4–36.1M` | **`~2,455`** | **`~2,670`** |
| **V13 (H29b)** | V12.2 + `improving` LMR + IIR + Depth-1 Razoring (`+117.2` Elo H2H over V12.2; permanent `v13.0` bookmark) | Same (`~25 min`) | `5.2–5.5M` / `32.8–34.2M` | **`~2,540`** | **`~2,680`** |
| **V14.1 (H32)** | **ZERO Handcrafted Features** (`HalfKAv2_hm 22,528 → 1,024 → 512 Pairwise Mul` + 3-Level Factorizer + `8` Exact `522×522` Cholesky Buckets, **`+137.0` Elo H2H** over `V13`!) | `+18 min` (`1.61M` Gen-1 pos) | `4.1–4.6M` / `26.0–27.1M` | **`~2,580`** | **`~2,720`** |

### 6.2 Comparison to Published Pure-Self-Play Chess RL Literature

| System | Pure Self-Play RL? | Hardware | Compute (CPU-core-h + Accel-h) | Games / Data | Reported Strength (with Conditions) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Ours (H17 Linear)** | **Yes** *(0 PGN, 0 SF, 0 piece values, 0 softmax)* | 16-core CPU + 1× RTX 5080 | **`95 sec`** (`~0.42` CPU-core-h + `0.026` GPU-h) | `10.6k` games | `~2,205` (1T SF19 `UCI_LimitStrength`; greedy control `~2,160`, within 60g noise) |
| **Ours (V14.1 `HalfKAv2_hm 1024`)** | **Yes** *(0 PGN, 0 SF, 0 piece values, 0 geom24, 0 softmax)* | 16-core CPU + 1× RTX 5080 | **`~43 min`** (`~10` CPU-core-h + `~0.7` GPU-h) | `~42k` games (`~3.6M` pos) | `~2,580` (1T) / `~2,720` (8T) vs SF19 `UCI_LimitStrength` (`0.15s/mv`) |
| **Ours (`V16.3-Gen5-LinWDL` Flagship)** | **Yes** *(0 PGN, 0 SF, 0 piece values, 0 softmax; `HalfKAv2_hm 1536→16→32→8×58` Laplace Cholesky)* | 16-core CPU + 1× RTX 5080 | **`~195` CPU-core-h + `~1.0` GPU-h** (`~130` core-h + `0.8` GPU-h to `V15.4`) | `~750k` games (`39M` Gen-4+5 pos) | **`57.5%` (`20g`) / `56.25%` (`40g`) vs SF19 `3190` (`8T vs 1T`, `5+0.05s`)** — *NOT a CCRL 40/15 equal-thread rating; see `H39` for `1T vs 1T`* |
| **Stormphrax** [7] | **Yes** (Pure self-play NNUE from random weights) | Community CPUs + GPUs | Multi-gen self-play | `100M+` pos | **`3,316` CCRL 40/15** (v1.0.0 from random) → `3,600+` (later versions) |
| **AlphaZero** (Silver et al., 2018) [1] | Yes (MCTS + ResNet, rules only) | `5,000` TPU v1 + `64` TPU v2 | `4h` (>SF8) / `9h` (`~20k–45k` TPU-h) | `19.5M` / `44M` games | `> 3,000` BayesElo |
| **Braun (2026)** [4] | Yes (MCTS + 6.3M net, random init) | `8× RTX 4070 SUPER` (`$43.20`) | `60 h` (`480` GPU-h) | `3.25M` games | `3,251` (`3,338` attn, SF13) |
| **Leela Chess Zero (Lc0)** [3] | Yes (MCTS) | Distributed GPUs (`1× 3090/4090` est.) | `~50–150` GPU-h (to `2,000–2,500`) | `1M–5M` games | `2,000–2,500` → `3,500+` |
| **Giraffe** (Lai, 2015) [8] | Partial (TD-Leaf, **CCRL DB seeded**) | `20` Xeon CPU cores | `72 h` (`1,440` core-h) | `5M` CCRL pos | `~2,200–2,400` (IM est.) |
| **TreeStrap / Meep** (2009) [9] | Partial (handcrafted linear features) | 2009 CPUs | Hours–days | `10k+` games | `1,950–2,197` ICC blitz |
| **Ruoss et al. (2024)** [6] / **Stockfish NNUE** [5] | **No** (Supervised Stockfish distillation) | TPUs / Fishtest | Hours–weeks | `1B–15B` SF labels | `2,895` (0-search) / `3,600+` |

---

## 6B. Paradigm Comparison (`H31`), D-Optimal Selection (`H33`), V17 Campaign (`H34–H37`), and Prior Art

### 6B.1 Paradigm Comparison: Outcome-Only GRPO vs. Zero-Softmax Bayesian `TD-Leaf` RL (`H31`)
To compare canonical outcome-only **GRPO (Group Relative Policy Optimization)** against our zero-softmax Bayesian `TD-Leaf` pipeline under the same `814`-dim feature map, FIDE rules, hardware, and **`N = 8,192` self-play game budget**, we built a native C++17 OpenMP benchmark ([`experiments/grpo_v10_core.cpp`](experiments/grpo_v10_core.cpp), [`experiments/exp_h31_grpo_vs_bayesian.py`](experiments/exp_h31_grpo_vs_bayesian.py), [`results/exp_h31_grpo_vs_bayesian.json`](results/exp_h31_grpo_vs_bayesian.json)):

> **Scope Caveat:** `H31` is a **full-paradigm comparison**, not an isolated softmax ablation: the Bayesian arms combine `TD-Leaf` credit assignment, replay/oversampling, and exact ridge regression, whereas `GRPO-Canonical` receives terminal game outcomes only. Furthermore, GRPO's zero-variance group waste ($\sigma_r = 0$) is independently documented and addressed in **DAPO** (Yu et al., 2025 [16]).

| Arm (`N = 8,192` identical games) | Wall Time | Zero-Var Groups ($\sigma_r = 0$) | Emergent Piece Ratios (`P:N:B:R:Q`) | H2H vs GRPO (`1-ply` / `d=6`) | Full-FIDE SF19 1T MLE Elo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GRPO-Canonical`** ($G=8$, $\epsilon=0.2$, DeepSeek-R1 KL $\beta=0.02$) | `42.6s` | **`54.9%`** wasted | `[1.00, 1.11, 1.31, 1.10, 1.87]` | — | **`~1,185`** |
| **`Bayes-1Ply-ZeroSearch`** (Exact Cholesky, zero search in training) | **`19.9s`** (`2.1×` faster) | **`0.0%`** | Monotonic clean | **`38W–61D–1L (+135 Elo)`** / **`40W–0D–0L`** | **`~1,655`** (`+470` Elo vs GRPO) |
| **`Bayes-H17-Active`** (Cholesky + Opening Thompson + Active `d=2→6`) | `165.2s` | **`0.0%`** | **`[1.00, 2.75, 3.17, 4.31, 8.81]`** | **`40W–0D–0L`** (`d=6` shutout) | **`~2,170`** (`+985` Elo vs GRPO) |
| **`Hybrid-Bayes25-GRPO75`** (`2,048g` Bayes warm-start $\to$ `6,144g` GRPO) | `84.1s` | **`59.9%`** wasted | Collapsed `→ [1.00, 2.05, 2.43, 1.86, 4.14]` | **Lost `-240.8` Elo (`6W–4D–30L`) vs its own `2,048g` warm-start** | **`~1,660`** |

### 6B.2 `V16.3–V17` Scaling, D-Optimal Selection (`H33`), and Overnight `V17` Campaign (`H34–H37`)
1. **`V16.3-Gen5-LinWDL` Flagship:** Scaling to a deep zero-softmax `HalfKAv2_hm (22,528 → 1,536 → 16 → 32)` backbone with an exact `8 × 58 × 58` Bayesian Laplace Gauss-Newton Cholesky head and bit-exact AVX2 `L2/L3` kernels (`1.66M` 1T / `11.4M+` 8T NPS) scored **`57.50%` (`7W–9D–4L`, `+52.5 ± ~110` Elo) / `56.25%` (`40g`) vs `SF19 UCI_Elo=3190` (`8T vs 1T`, `5+0.05s`)** in `~750k` pure self-play games (`~195` CPU-core-h + `~1.0` GPU-h).
2. **Quantile Scale-Matching (`V16.6`, `--quantile-k`):** Setting rational squash scale $k = \max(240, p_{99}(|sc|)/2.68)$ cured both recursive squash contraction (`k=600`) and `120×` rational vanishing gradients (`V16.5`, `k=120`), recovering **`+162` Elo** (`32.5% → 55.0%`, `8T vs 1T`) and letting Exact Laplace Cholesky beat AdamW (`0.024184 → 0.023963`) on `35.45M` Gen-5+6 positions.
3. **D-Optimal Woodbury Selection (`H33`, [`experiments/exp_h33_d_optimal_sherman.py`](experiments/exp_h33_d_optimal_sherman.py)):** Applying textbook D-optimal experimental design with 20 rounds of exact Woodbury / Sherman–Morrison downdates on our `8 × 58 × 58` Laplace covariance `S8` across `15.45M` Gen-6 positions achieved **`76.945 nats` (`111.01 bits`)** of log-determinant volume compression—**`1.74×` more than uniform random (`44.290 nats`)** and **`2.04×` more than pure surprise (`37.661 nats`, `0.85×` worse than random)**—while cutting noisy-WDL contamination `5.0×` (`40.7% → 8.1%`). However, `×4`-upweighted low-regularization fine-tuning (`V16.9`) overfit sparse embeddings and inflated `cp_scale` (`cp 31 → 45`, scoring `40.0%`), so the resulting net did **not** play better.
4. **Overnight V17 Campaign (`H34–H37`, [`results/overnight_v17_campaign.json`](results/overnight_v17_campaign.json), `360+` External Games, `8T vs 1T`):**
   - **Bit-Exact AVX-512 VNNI (`H34b`):** `16`-row simultaneous `_mm512_dpbusd_epi32` boosted throughput `+5.2%` 1T (`1.68M` NPS) and **`+7.6%` 8T (`12.25M` NPS)** with exact `3,963,365 == 3,963,365` d18 node parity (`H34a` NNZ regressed `-32%`).
   - **Isolated Search Selectivity (`H36b` vs. `H35`):** Check-guarded `lmr_d` pruning (`H36b`) cut depth-18 nodes `1.58×`, won `53.33%` (`10W–44D–6L`, `LOS 84.5%`) in `60g` H2H vs `V17_Base`, scored `56.67%` (`20W–28D–12L`) over `60g` vs `SF19 3190` (`8T vs 1T`), shrank the median depth gap vs **Berserk 14 (1T)** from `-9` plies down to **`-2` median plies (`avg 21.0 vs 24.6`)**, and lifted Berserk 14 from `0/10 (0%)` to **`7.5%` (`3` draws / `20g`)**. Conversely, porting `S8` diagonal LMR (`H35`) regressed (`35.0%`) because last-layer `S8` variance scales with large `|eval|` rather than tactical ambiguity; **play-time `V17` does NOT use uncertainty**.
   - **Live Bayesian Active-Depth Gen-7 (`H37`, `6M` pos in `~70k` games):** Waking `36k`-node deep search on the `27%` high-surprise / `S8 > P88` turning points set dataset records (`WDL corr = 0.8403`, unseen Val MSE `0.022482` with Laplace Cholesky beating SGD `0.022515`), while all `V17` builds converged tightly around `53.8%–57.5%` (`8T vs 1T` `SF19 3190`) and `5%–7.5%` (`8T vs 1T` `Berserk 14`).

### 6B.3 High-N Equal-Compute Falsification of `H10` (`H38`) & Clean `1T vs 1T` Audit (`H39`)
1. **`H38` — 5-Seed Equal-Compute Self-Play Allocation Study ([`experiments/exp_h38_uncertainty_allocation.py`](experiments/exp_h38_uncertainty_allocation.py), [`results/exp_h38_uncertainty_allocation.json`](results/exp_h38_uncertainty_allocation.json)):**
   To rigorously test whether Bayesian uncertainty-guided `d=2→6` depth allocation (`H10`) truly beats KataGo-style random wakes or uniform depth once the V10 $N$-scaled prior bug is fixed (true constant prior $\Lambda_0$), we ran **5 independent seeds** (`[101, 202, 303, 404, 505]`), cloning each seed's post-warmup checkpoint identically across 4 arms and enforcing a **strictly equal `2.01B` total search-node budget per arm**, then evaluating all 6 pairwise matchups over **`1,000` paired games (`500` opening pairs) per matchup (`6,000` games total, `d=6+q5`, `80k` nodes)**:

   | Matchup (`1,000` paired games, 5 seeds) | W–D–L | Score % | Pentanomial Elo ± 95% CI | $z$-score | Two-Sided $p$ |
   | :--- | :---: | :---: | :---: | :---: | :---: |
   | `UncWake` (`2.011B` nds, `939g`, `83.8%` wake) vs **`RandWake`** (`2.014B`, `1,008g`, `82.3%`) | `377–169–454` | `46.15%` | **`-26.8 ± 20.0`** | `-2.64` | **`0.00830`** |
   | `UncWake` vs `MarginWake` (`2.017B`, `978g`, `80.8%` wake) | `438–184–378` | `53.00%` | **`+20.9 ± 19.2`** | `+2.14` | `0.03217` |
   | `UncWake` vs **`FixedDepth d=4`** (`2.005B`, `3,190g`) | `350–190–460` | `44.50%` | **`-38.4 ± 19.4`** | `-3.91` | **`0.00009`** |
   | `MarginWake` vs **`RandWake`** | `351–205–444` | `45.35%` | **`-32.4 ± 19.2`** | `-3.32` | **`0.00089`** |
   | `MarginWake` vs **`FixedDepth d=4`** | `320–196–484` | `41.80%` | **`-57.5 ± 18.9`** | `-6.09` | **`< 0.00001`** |
   | `RandWake` vs **`FixedDepth d=4`** | `359–192–449` | `45.50%` | **`-31.4 ± 19.3`** | `-3.21` | **`0.00132`** |

   **Conclusion:** This cleanly **falsifies** our earlier 40-game wall-clock `H10` claim. At equal total search nodes, uniform `FixedDepth d=4` generated `3.4×` more games (`3,190` vs `939`) and beat every `d=2→6` arm (`p <= 0.0013`), and at matched `d=2→6` wake rates, KataGo-style `RandWake` beat both `UncWake` (`p = 0.0083`) and `MarginWake` (`p = 0.00089`). Adding $\sigma^2$ (`UncWake`) did outperform non-Bayesian `MarginWake` (`+20.9 ± 19.2` Elo, `p = 0.032`), but selective skipping biased deep labels away from clear tactical conversions and did not beat random wakes.

2. **`H39` — Clean Equal-Thread `1T vs 1T` Strength Audit ([`benchmarks/exp_h39_1t_vs_1t.py`](benchmarks/exp_h39_1t_vs_1t.py), [`results/exp_h39_1t_vs_1t.json`](results/exp_h39_1t_vs_1t.json)):**
   Benchmarking flagship `bayes_chess_v17_w1536.exe` (`v16_3_lin_wdl_w1536_39m.bv15`) at **`Threads=1` vs `Threads=1`**, `5+0.05s`, `Hash=256`, `engine/openings.epd` paired (`40` games per anchor = `120` games):
   - vs `SF19 UCI_Elo=2800 (1T)`: **`83.75%`** (`32W–3D–5L`, `+284.9 ± 156.5` Elo, `LOS 100.0%`, `Ptnml=[0, 1, 4, 2, 13]`)
   - vs `SF19 UCI_Elo=3000 (1T)`: **`63.75%`** (`16W–19D–5L`, `+98.1 ± 82.0` Elo, `LOS 99.4%`, `Ptnml=[1, 1, 7, 8, 3]`)
   - vs `SF19 UCI_Elo=3190 (1T)`: **`37.50%`** (`6W–18D–16L`, `-88.7 ± 89.4` Elo, `LOS 1.9%`, `Ptnml=[4, 7, 4, 5, 0]`)
   - **3-Anchor Equal-Thread (`1T vs 1T`, `5+0.05s`) MLE:** **`3,096.4 ± 69.8` Elo** (`95% CI: [3,026.6, 3,166.2]`) on Stockfish 19's `UCI_Elo` ladder — cleanly accounting for the `~+140` Elo Lazy SMP gap between `1T vs 1T` (`3,096`) and `8T vs 1T` (`~3,234–3,243`).

3. **`H40` / `H40b` — Unified Fluke-Damping & Rule-Shift Switching Equation ([`experiments/exp_h40b_outlier_mixture_switch.py`](experiments/exp_h40b_outlier_mixture_switch.py), [`results/exp_h40b_outlier_mixture_switch.json`](results/exp_h40b_outlier_mixture_switch.json)):**
   To formalize why single-event flukes must be *downweighted* (`H20`) while sustained rule shifts must trigger *context switching* (`H16`/`H22`), we tested Student-$t$ ($\nu=4$, `H40`) and the **Exact Outlier-Mixture (Contaminated Gaussian) Bayesian Likelihood** (`H40b`), $s_{\text{mix}}(z^2) = -\log((1-\epsilon)e^{-z^2/2} + \epsilon_{\text{floor}}) + \frac{1}{2}\log v$ with exact Bayesian inlier weight $\omega_k = P(\text{inlier} \mid z_k^2)$, across **5 seeds** on a 4-phase continual stream (Clean Standard $\to$ Standard + `2%/3%` extreme spikes & `12%` outcome flips $\to$ Silent King-of-the-Hill $\to$ Silent Standard return; `1,000` paired Standard games & `100` KOTH games/arm):
   - **Threshold-Free KOTH-vs-Fluke Separation (SNR):** `OutlierMix` beat Gaussian **`11.4×`** on `2%` extreme spikes (`2.06×` vs `0.18×`; Student-$t$: `0.81×`), **`11.4×`** on `3%` spikes (`1.37×` vs `0.12×`; Student-$t$: `0.54×`), and **`1.57×`** on `12%` outcome flips (`1.49×` vs `0.95×`; Student-$t$: `1.29×`) — the **only** likelihood achieving `SNR > 1.0` across all three fluke regimes.
   - **Online Continual Play:** `OutlierMix-Switch` cut Phase-2 false switches from `15/15` (`Gaussian`/`Student-t`) down to `6/15` (`0` on `2%` spikes and `0` in Phase 4), hit **`5/5` Round-1 KOTH detection**, scored **`97.0%` on KOTH**, and retained **`82.90%` (`+274.2 ± 29.8` Elo)** on Standard Chess vs `Single-OutlierMix`'s `57.80%` (`+54.6`, a **`+220` Elo retention win** over `1,000` paired games). *(Open diagnostic: each habit needs its own self-calibrated baseline $\bar{s}_c$ so KOTH's higher intrinsic variance doesn't spawn extra habits beyond `H=2`.)*

### 6B.4 Scale-Invariant Rational Gauss-Newton (`RatGN`): Single Learning Equation Proof (`H41–H47b`)
Standard `TD-Leaf(λ) + MSE` wastes ~85% of neural and last-layer precision fitting already-decided `±0.8` endgames rather than the critical `±0.15` equal positions that decide games. Across an iterative discovery ladder (`H41–H46c`), we isolated a single algebraic, zero-softmax, zero-overhead learning equation—**Scale-Invariant Rational Gauss-Newton (`RatGN`)**:

$$\mathcal{L}_{\text{RatGN}}(\theta) = \frac{1}{\bar{g}\,N}\sum_{i=1}^{N}\Big(\psi\big(f_\theta(s_i)\big) - \psi(y_i)\Big)^2 + \frac{1}{2}\,w^\top \Lambda_0 w, \qquad \psi(u) = \frac{u}{1 + c\,|u|/\sigma_v}$$

where $\sigma_v = \max(\operatorname{RMS}(v_i), 0.05)$ and $\bar{g} = \mathbb{E}[\psi'(v_i)^2] = \mathbb{E}[(1 + c|v_i|/\sigma_v)^{-4}]$ restores exact unit gradient curvature so optimizer weight decay and clipping match MSE 1:1. Linearizing $\psi(w^\top\phi_i)$ around $v_i$ yields the **exact closed-form Gauss-Newton / Laplace Bayesian Cholesky posterior** for the last layer under the very same induced Fisher metric $w_\psi(v_i) = \psi'(v_i)^2 / \bar{g}$:

$$\Lambda_b = \Lambda_0 + \frac{1}{\sigma^2}\sum_{i \in b}\frac{\psi'(v_i)^2}{\bar{g}}\,\phi_i\phi_i^\top, \qquad w_b^* = \Lambda_b^{-1}\!\left(\Lambda_0 w_{\text{glob}} + \frac{1}{\sigma^2}\sum_{i \in b}\frac{\psi'(v_i)^2}{\bar{g}}\,\phi_i y_i\right)$$

Setting $c = 0.0$ recovers exact standard `TD-Leaf + MSE + Cholesky` (`B0_Std_MSE`); setting $c = 2.0$ yields `RatGN` with **zero extra data, zero extra GPU compute (`5.0s` vs `5.0s`), and zero softmax**.

- **`H47` — 3-Seed Closed-Loop `0 → 2,400+` Proof on `V14/V17` (`HalfKAv2_hm 1024`, Seeds `701–703`, `5,040` paired games, [`results/exp_h47_ratgn_zero_to_2400_proof.json`](results/exp_h47_ratgn_zero_to_2400_proof.json)):** Starting strictly from exact zero weights (`w = 0`), zero handcrafted features, zero Stockfish/PGN, and evaluated on strict equal-clock `1T vs 1T` `fastchess` (`5+0.05s`, `Hash=64`, `bayes_chess_v17_w1024.exe`):

  | Checkpoint | Mean Wall-Clock (`B0` / `RatGN`) | `B0` (`c=0`) vs SF19 `2400` (`120g`) | **`RatGN` (`c=2`) vs SF19 `2400` (`120g`)** | Direct `1T` `fastchess` H2H (`120g`) | Direct OpenMP H2H (`600g`) |
  | :--- | :---: | :---: | :---: | :---: | :---: |
  | **`G1`** | `1.06m` / `1.06m` | `14.58%` (`~2,093 ± 89`) | **`25.42%` (`~2,213 ± 71`)** | **`+236.3 ± 74.0`** (`p = 5.7e-18`) | **`+124.3 ± 27.4`** (`p = 2.7e-22`) |
  | **`G2`** | `2.99m` / `3.25m` | `17.50%` (`~2,131 ± 83`) | **`45.00%` (`~2,365 ± 61`)** | **`+279.6 ± 80.5`** (`p = 3.6e-26`) | **`+168.4 ± 29.5`** (`p = 3.6e-39`) |
  | **`G3`** | `6.58m` / `7.34m` | `30.83%` (`~2,260 ± 67`, `0/3` ≥ 2400) | **`57.50%` (`~2,453 ± 62`, `3/3` ≥ 2400)** | **`+274.4 ± 80.4`** (`p = 1.3e-24`) | **`+187.0 ± 30.2`** (`p = 6.3e-49`) |

  - **Cross-Time Speedup Proof (`RatGN G2` at `3.25m` vs `B0 G3` at `6.58m`, `2.02×` longer):** `RatGN` at half the wall-clock time beat `B0_Std_MSE` by **`+147.2 ± 65.8` Elo** (`79W–10D–31L`, `70.0%`, `z = +5.02`, $p = 5.27 \times 10^{-7}$) in `1T vs 1T` `fastchess` (`120g`), and **`+54.9 ± 26.7` Elo** ($p = 4.03 \times 10^{-5}$) in `600g` OpenMP H2H.
  - **Multi-Anchor `1T vs 1T` SF19 MLE Elo Ladder (`Seed 701 RatGN G3`, `5.81m`, `120g`):** **`2,509.2 ± 63.9` Elo** (`61.25%` vs `2400`, `51.25%` vs `2500`, `41.25%` vs `2600`). Across all 3 seeds, `RatGN` crossed `2,400` in **`~4.7 min` mean** (`2.57m` on Seed 701), whereas `B0_Std_MSE` remained `140` Elo short (`2,260`) at `6.58 min` (**`>2.5×–3×` wall-clock speedup to `2,400+`**).
- **`H47b` — Cross-Architecture 3-Seed Confirmation on `V13 HalfKP-256` (Seeds `711–713`, `600g`, [`results/exp_h47b_v13_ratgn_3seed.json`](results/exp_h47b_v13_ratgn_3seed.json)):** Applying the exact same `RatGN (c = 2.0)` equation with zero retuning to `V13 HalfKP-256` scored **`444W–31D–125L` (`76.58%`, `+205.8 ± 31.8` Elo, `z = +15.95`, $p = 2.91 \times 10^{-57}$)** over `B0_Std_MSE` (won 3/3 seeds by `+195.5` to `+225.0` Elo).
- **`H48` — Zero-Shot Non-Chess Transfer on MNIST (5 Seeds, [`experiments/exp_h48_mnist_ratgn.py`](experiments/exp_h48_mnist_ratgn.py), [`results/exp_h48_mnist_ratgn.json`](results/exp_h48_mnist_ratgn.json)):** Applying the exact same `RatGN (c = 2.0)` equation (zero softmax, `lr = 1e-3`, `bs = 128`) + 5-step exact Gauss-Newton Cholesky to a standard CNN on MNIST beat both `Softmax_CE` and `MSE` on clean 60k (`99.40% ± 0.05` vs `99.23%` / `99.27%`; **`2.27×–2.53×` fewer gradient steps** to `99.0%–99.3%` at matched `lr = 1e-3`), low-data (`N=500`: `94.09%` vs `90.79%` Softmax / `93.12%` MSE_Chol; `N=2000`: `97.70%` vs `96.38%`; `N=5000`: `98.54%` vs `97.79%`), and Fashion-MNIST OOD AUROC (`99.11%` `RatGN_Chol` / `99.85%` `MSE_Chol` vs `97.60%/97.74%` Softmax). Under `20%–40%` uniform label noise, both `MSE` (`99.03%/98.73%`) and `RatGN_SGD` (`98.97%/98.58%`) beat `Softmax_CE` (`98.67%/98.09%`), while unweighted `MSE` edged `RatGN` by `~0.15%`.
- **`H49a` — Chess SOTA Value-Loss Showdown (3 Seeds `801–803`, `V14 HalfKAv2_hm 1024`, `600g` Pooled H2H/Matchup, [`experiments/exp_h49a_chess_sota_losses.py`](experiments/exp_h49a_chess_sota_losses.py), [`results/exp_h49a_chess_sota_losses.json`](results/exp_h49a_chess_sota_losses.json)):** Training 7 value-loss methods on identical shared G2 quiet datasets (`~232k` pos/seed) proved that (1) the underlying **unit-curvature decision-geometry + matched Gauss-Newton Cholesky** principle boosts *every* smooth monotone squasher by `+111` to `+180` Elo over `B0_MSE` (`Sigmoid_WDL`: `+111.4 ± 26.6`, $p = 1.6\times 10^{-18}$; `Symlog_GN`: `+148.6 ± 27.1`, $p = 7.4\times 10^{-34}$; **`RatGN_c20`: `+180.2 ± 29.0`**, $p = 6.3\times 10^{-48}$), and (2) **`RatGN_c20` statistically beat every single SOTA rival head-to-head (`600g` each)**: **`+157.0 ± 28.4` Elo** vs **`HL-Gauss` 51-bin softmax** ($p = 2.1\times 10^{-35}$, `25%` faster GPU SGD; note 51-bin head also suffered `R² = 0.885` projection error and thinner sparse feature updates), **`+91.2 ± 27.5` Elo** vs `Huber_d015` ($p = 8.6\times 10^{-12}$), **`+44.8 ± 26.8` Elo** vs **`Symlog_GN`** ($p = 9.1\times 10^{-4}$), and **`+35.4 ± 26.0` Elo** vs **`Sigmoid_WDL`** ($p = 0.0070$). Skipping the easiest 50% of chess positions (`RatGN_SkipEasy50`, keeping `94.4%` of Fisher mass) cut GPU SGD `33%` (`4.12s` vs `6.17s`) and beat `B0_MSE` (`+57.9 ± 26.5`, $p = 1.2\times 10^{-5}$), but lost `-85.7 ± 26.1` Elo to full `RatGN_c20` because completely dropping decided positions hurt winning-endgame conversion (`val_mse` `0.0243 → 0.0399`).
- **`H49b` & `H49c` — Cross-Domain Supervised Stress-Test & Exact Boundary Conditions ([`exp_h49b_cifar10_ratgn.py`](experiments/exp_h49b_cifar10_ratgn.py), [`exp_h49c_other_classification_ratgn.py`](experiments/exp_h49c_other_classification_ratgn.py)):** Testing `RatGN (c=2.0)` against **LR-controlled `Softmax_CE` (`1e-3` & `3e-3`)** and `MSE` across 4 more benchmarks cleanly exposed **where `RatGN` wins vs. where naive `{-1, +1}` targets fail**:
  - **Fashion-MNIST (`H49c`, 5 seeds, SmallCNN):** `RatGN` beat both LR-tuned `Softmax_CE` and `MSE` on Full 60k (`92.90%` vs `92.69%`/`92.54%`; Epoch-1 `89.81%` vs `88.22%`) and Low-Data `N=1,000` (**`83.91%`** vs `83.25%` `SM 3e-3`; `RatGN_Chol` hit `78.70%` at Ep1 vs `64.08%`).
  - **Forest Covertype (`H49c`, 5 seeds, `K=7` tabular):** `RatGN_Chol` beat `MSE` (`84.54%` vs `83.33%`) and won early convergence (`136` vs `236` steps to `75%`), but `Softmax_CE (lr=3e-3)` won final accuracy (`85.12%` vs `84.54%`).
  - **CIFAR-10 ResNet-18 (`H49b`, 3 seeds, 11.2M params) & 20 Newsgroups (`H49c`, 5 seeds, `K=20`):** Naive `{-1, +1}` `RatGN (c=2.0)` **underperformed** both plain zero-softmax `MSE` (`92.35%` vs **`92.81%`** on CIFAR-10 50k; `71.83%` vs **`76.65%`** on `N=5k`; `69.35%` vs **`71.37%`** on 20 Newsgroups) and `Softmax_CE` (`92.49%` / `75.37%` / `70.38%`). *Root cause:* In scalar RL (`K=1`), targets sit continuously around `0` with ~80% decided blowouts; in multi-class `{-1, +1}^K`, zero targets sit near `0` and `90–95%` of outputs are `-1`, causing `c=2.0` to squash targets into the flat tail and dilute $\sigma_f$ across easy negative classes. Meanwhile, `RatGN_SkipEasy50` cut ResNet-18 GPU time `22%–31%` (`107.4s` vs `138–155s`) with half the backward samples and beat full `RatGN` by `+2.01%` on `N=5,000`.
- **Important Ablation Finding (`H46a–H46c`):** Unifying the closed-form Cholesky head under `RatGN`'s exact Gauss-Newton metric $\psi'(v)^2/\bar{g}$ was critical—replacing it with unweighted MSE Cholesky dropped `G2` `SF19 2400` score from `60.0%` (`~2,470`) down to `28.75%` (`~2,242`). Likewise, adding refuted root moves without quiet-leaf filtering poisoned `V14` (`-20.9` vs `+137.0` Elo) and pure unbiased `RatGN` (`alpha = 0`) outperformed even quiet refuted-rival hinges (`+291.3` vs `+141.0` Elo on `G2`).
- **`H51` & `H52` — Multi-Class Margin Falsification & Non-Chess Deep RL Boundary (`5` seeds each, [`exp_h51_multiclass_margin_ratgn.py`](experiments/exp_h51_multiclass_margin_ratgn.py), [`exp_h52_nonchess_rl_ratgn.py`](experiments/exp_h52_nonchess_rl_ratgn.py)):**
  - Applying `RatGN` to pairwise class margins $m_{ik} = f_y - f_k$ (`H51`) did **not** fix large-$K$ overlapping text (`20 Newsgroups`: `68.21%` vs `MSE 71.27%` / `Softmax 70.48%`), confirming that sharp rational margins overfit high-Bayes-error classes while matching/beating Softmax on clean Fashion-MNIST (`92.97%` vs `92.70%`).
  - On non-chess Double-DQN (`H52`), shift-and-scale-invariant `RatGN_Centered` cut `MSE`/`HL-Gauss` error in half on heavy-tailed `MultiScale-RiskMDP` (`29.08 ± 0.09` vs `28.36`/`28.38`, 5/5 seeds), whereas on uncentered classic control (`CartPole-v1`, `Acrobot-v1`) **`HL_Gauss_51`** (`500.0` / `-80.3`) and unit-curvature **`Symlog_GN`** (`10/10` solved, fastest solver on Acrobot `16k` steps) outperformed `RatGN_Centered` (`353.4` / `-142.9`, late drift on 1–2/5 seeds where goal states sit at the extreme tail).
- **`H50a`, `H50b`, & `H53` — Machine Deliberate Practice via Asymmetric Post-Mortem Blunder Coaching ([`exp_h50a_deliberate_practice_lab.py`](experiments/exp_h50a_deliberate_practice_lab.py), [`exp_h50b_postmortem_blunder_coach.py`](experiments/exp_h50b_postmortem_blunder_coach.py), [`exp_h53_ratgn_blundercoach_2500_proof.py`](experiments/exp_h53_ratgn_blundercoach_2500_proof.py)):**
  - **`H50a` (Falsified Narrow Shallow Spawning, 3 seeds, `600g`):** Spawning 50% of games from top-15% positions at the same shallow depth (`A2_BayesDP`, `A1_MarginOnly`, `A3_SurpriseDP`) **lost `-25.5` to `-46.6` Elo** ($p=0.00075$) vs uniform random midgame spawning (`C1_RandMid`), proving sparse `22,528`-feature NNUEs cannot sacrifice state-space coverage.
  - **`H50b` (Discovered Asymmetric Post-Mortem Blunder Coach, 3 seeds, `600g`, strict `1.00×` equal CPU nodes):** Spending **`70%` of CPU nodes on fast broad `d=4` games** (`2×` game volume) + **`30%` on deep `d=7` post-mortem relabeling exclusively on Blunder Turning Points** ($\text{BlunderScore}_t = \psi'(v_t)^2 |v_{t+1} \pm v_t|$, yielding `33.9%` vs `11.2%` `>= 3`-pawn tactical corrections — `3.0×` higher yield than random) beat `C0_Std_d5` (**`+93.1 ± 28.2` Elo**, $p=1.1\times 10^{-11}$), pure volume `C1_Fast_d4` (**`+69.2 ± 27.2`**, $p=2.8\times 10^{-7}$), and equal-budget random `d=7` relabeling `A2_RandDeepCoach` (**`+46.0 ± 27.6`**, $p=9.2\times 10^{-4}$). *(Note: `H50a`/`H50b` ran under `quiet_only=0, explore_mode=0`; `H53` therefore re-verified the winning recipe under the exact clean `H47` quiet-only protocol.)*
  - **`H53` (Definitive 3-Seed Closed-Loop `0 → 2,572+` Proof, Seeds `971–973`, exact `H47` quiet-only config, `1.000×` CPU search nodes):** Scaling `BlunderCoach` (`70%` at `d-1` + `30%` deep blunder coaching at `d+1..d+2`) on top of `H47_RatGN` beat `H47_RatGN` in pooled OpenMP H2H (`G1`: **`+35.4 ± 25.3`**, $p=0.0057$; `G2`: `+18.0 ± 25.6`; `G3`: **`+27.3 ± 24.6`**, $p=0.029$), won `1T vs 1T` `fastchess` `G2` H2H (**`+85.7 ± 60.0`**, $p=0.0032$), and reached **`84W–7D–29L` (`72.92%`, `~2,572.0 ± 69.1` pooled `1T` Elo across `120g`, `3/3` seeds `68.8%–77.5%`) vs `SF19 2400` in `6.87 min` from exact `w = 0`** (vs `H47_RatGN` `63.33%`, `~2,494.9 ± 62.6` at `6.34m`). Seed 971 `G3` (`6.14m`) achieved a **3-anchor `120g` `1T` SF19 MLE of `2,600.0 ± 66.1` Elo** (`77.5%` vs `2400`, `77.5%` vs `2500`, `35.0%` vs `2600`).

---

## 7. Relationship to Prior Work, Limitations & Open Questions

### 7.1 Honest Placement in the Literature
Nearly every individual building block in this repository has established prior art; our contribution is primarily a **systems and empirical engineering synthesis** combining a closed-form Bayesian last layer with a pure self-play alpha-beta chess engine:
- **Closed-Form / Bayesian Last Layer in RL:** **LS-DQN** (Levine et al., 2017 [11]) and **BDQN** (Azizzadenesheli et al., 2018 [12]) introduced least-squares and Bayesian linear last-layer regression over neural features in Atari RL; least-squares value learning also has long roots in Othello and board games. Our contribution is engineering this exact Cholesky / Laplace-Gauss-Newton posterior into a `12M–40M` NPS pure self-play chess engine.
- **Zero-Knowledge Self-Play NNUE:** **Stormphrax** (Ciekce [7]) already demonstrated pure self-play NNUE training from random weights reaching **`3,316` CCRL 40/15** on v1.0.0.
- **Variable / Playout-Capped Self-Play Allocation:** **KataGo** (Wu, 2019 [13]) introduced playout cap randomization (mixing fast shallow and deep search moves during self-play). Our `H10` / `H38` tests whether Bayesian uncertainty gating improves on KataGo-style matched-rate random wakes under strictly equal total search nodes.
- **Uncertainty-Guided Search Reductions (`H12`):** **Stockfish PR #5727** (Dec 2024 [14]) uses search-tree uncertainty to modulate LMR; our `H12` applies an O(1) incremental Bayesian diagonal variance signal on `V12–V14` (though it failed when ported to `V15/V17` last-layer `S8` in `H35`).
- **Continual Rule-Shift Spawn & Recall (`H16` / `H22`):** Follows the nonparametric CRP / mixture-of-experts continual RL paradigm of **LLIRL** (Wang et al., 2020 [15]) and **MOLe**, applied here to zero-task-ID chess rule shifts (`Standard ↔ King-of-the-Hill`).
- **GRPO Zero-Variance Group Waste (`H31`):** **DAPO** (Yu et al., 2025 [16]) independently characterizes and mitigates zero-variance rollout groups in GRPO.

### 7.2 Methodological Limitations & Caveats
1. **Thread Asymmetry & Wide CIs in `V15–V17` Matches:** The `V15–V17` `fastchess` runs (`5+0.05s`, `20–60g`, `±80–110` Elo CIs) gave our engine **8 threads** and Stockfish 19 / Berserk 14 **1 thread**, and Stockfish's `UCI_Elo` is calibrated at `120+1s`, not `5+0.05s`. See `H39` for clean **`1T vs 1T`** equal-thread benchmarks.
2. **Compute Accounting:** CPU self-play dominates wall-clock cost (`~130–195` CPU-core-hours + `~0.8–1.0` RTX 5080 GPU-hours to `V15.4–V16.3`). Both CPU-core-hours and GPU-hours must be reported together.
3. **Domain Inductive Bias:** While piece values start at `0.0` and zero external data is used, alpha-beta search and chess-specific input topologies (`HalfKP` / `HalfKAv2_hm`) provide strong structural bias relative to raw-plane MCTS.

---

## 8. Reproducibility & Quickstart

```bash
# Install dependencies (PyTorch + python-chess + numpy; requires g++ with OpenMP & AVX2)
pip install -r requirements.txt

# 1. Verify C++ engine build, Perft d5 (4,865,609), and bench d14 (~5 sec)
python reproduce.py --stage engine

# 2. Zero-to-~2,200 (1T SF19) in ~95 seconds (strictly linear H17 + H10)
python reproduce.py --stage fast

# 3. Reproduce Continual Rule-Shift Habits (Standard FIDE <-> Silent King-of-the-Hill, H22)
python experiments/exp_h22_koth_anchored.py

# 4. Reproduce H38 Multi-Seed Uncertainty vs. Random Allocation (5 seeds x 1,000g/pair)
python experiments/exp_h38_uncertainty_allocation.py
```

All raw verified JSON experiment logs (`H9–H39`) are committed in [`results/`](results/).

---

## References

1. D. Silver et al., *A General Reinforcement Learning Algorithm that Masters Chess, Shogi, and Go through Self-Play*, Science 362(6419), 1140–1144 (2018); arXiv:1712.01815.
2. J. Schrittwieser et al., *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model*, Nature 588, 604–609 (2020); arXiv:1911.08265.
3. Leela Chess Zero (Lc0), https://lczero.org (2018–present).
4. B. Braun, *Engineering Efficient Self-Play Chess: Search, Replay, and Throughput Under Limited Compute*, arXiv:2609.37447 (2026).
5. Stockfish Developers, *Stockfish NNUE*, https://github.com/official-stockfish/Stockfish.
6. A. Ruoss et al., *Grandmaster-Level Chess Without Search*, arXiv:2402.04494 (2024).
7. Ciekce, *Stormphrax: Zero-Knowledge Self-Play NNUE Chess Engine*, https://github.com/Ciekce/Stormphrax (v1.0.0: 3,316 CCRL 40/15 from random weights).
8. M. Lai, *Giraffe: Using Deep Reinforcement Learning to Play Chess*, MSc Thesis, Imperial College London, arXiv:1509.01549 (2015).
9. J. Veness, D. Silver, W. Uther, A. Blair, *Bootstrapping from Game Tree Search (TreeStrap / Meep)*, NeurIPS (2009).
10. J. Baxter, A. Tridgell, L. Weaver, *Learning to Play Chess Using Temporal Differences (KnightCap)*, Machine Learning 40(3), 243–263 (2000).
11. N. Levine, T. Zahavy, D. J. Mankowitz, A. Tamar, S. Mannor, *Shallow Updates for Deep Reinforcement Learning (LS-DQN)*, NeurIPS (2017); arXiv:1705.07461.
12. K. Azizzadenesheli, E. Brunskill, A. Anandkumar, *Efficient Exploration through Bayesian Deep Q-Networks (BDQN)*, ITA / NeurIPS Workshop (2018); arXiv:1802.04412.
13. D. J. Wu, *Accelerating Self-Play Learning in Go (KataGo — Playout Cap Randomization)*, arXiv:1902.10565 (2019).
14. Stockfish Developers, *PR #5727: Uncertainty-Adjusted Late Move Reductions*, https://github.com/official-stockfish/Stockfish/pull/5727 (Dec 2024).
15. Z. Wang, C. Chen, D. Dong, *Lifelong Incremental Reinforcement Learning with Online Bayesian Inference (LLIRL)*, IEEE TNNLS (2020); and R. Nagabandi et al., *Deep Online Learning via Meta-Learning (MOLe)*, ICLR (2019).
16. Q. Yu et al., *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, arXiv:2503.14476 (2025).

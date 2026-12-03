# Zero-Softmax Bayesian Chess

**Fast Pure Self-Play Chess Bootstrapping on Consumer Hardware — `0 → 2,572 ± 69` (`1T vs 1T` SF19 pooled 3 seeds; `2,600 ± 66` 3-anchor MLE on Seed 971) in `~6.1–6.9 Minutes` via `RatGN + Asymmetric Blunder Coach` (`H53`), Scaling to `3,096 ± 70` (`1T vs 1T` SF19 `UCI_Elo`, `120g`) in `~8h` Wall-Clock Time (`~195` CPU-core-h + `1.0` GPU-h).**

- **100% Pure Self-Play RL:** Zero Stockfish/PGN imitation, zero hardcoded piece values in evaluation **or** search (`SEE`, `MVV-LVA`, `RFP`, and `Futility` calibrate strictly from emergent learned piece weights), and no policy softmax network (like standard alpha-beta engines, contrasting with MCTS engines like AlphaZero/Lc0).
- **Single-Equation Breakthrough (`H47` / `H47b` — Scale-Invariant Rational Gauss-Newton, `RatGN`):** One scalar change ($c = 0.0 \to c = 2.0$, zero softmax, zero extra data, zero extra GPU time) delivers **`+236` to `+280` Elo** ($p \le 5.7 \times 10^{-18}$) across 3 seeds on `HalfKAv2_hm 1024`, **`+205.8 ± 31.8` Elo** ($p = 2.9 \times 10^{-57}$) across 3 seeds on `HalfKP-256`, and a **`>2.5×–3×` wall-clock speedup to `2,400+`** from exact zero weights.
- **Rigorous High-N Verification:** Includes **`H38` (6,000 paired games, 5 seeds)** which **falsified** our earlier 40-game `H10` active-depth claim under strictly equal search nodes, and **`H39`** (`1T vs 1T` flagship benchmark).

Read the full paper: **[WHITEPAPER.md](WHITEPAPER.md)** | Full experiment log (wins, failures & caveats): **[EXPERIMENTS.md](EXPERIMENTS.md)** | Pre-trained Weights: **[`v16.3-gen5-linwdl`](https://github.com/turlockmike/zero-softmax-bayesian-chess/releases/tag/v16.3-gen5-linwdl)**

---

## Featured Result: Scale-Invariant Rational Gauss-Newton (`RatGN`, `H47` & `H47b`)

Standard `TD-Leaf + MSE` spends most of its capacity fitting already-decided endgames instead of the balanced positions that decide games. **`RatGN`** unifies neural SGD and the exact closed-form Bayesian Cholesky last layer under **one single algebraic equation**:

$$\mathcal{L}_{\text{RatGN}}(\theta) = \frac{1}{\bar{g}\,N}\sum_{i=1}^{N}\Big(\psi\big(f_\theta(s_i)\big) - \psi(y_i)\Big)^2 + \frac{1}{2}\,w^\top \Lambda_0 w, \qquad \psi(u) = \frac{u}{1 + c\,|u|/\sigma_v}$$

with $\sigma_v = \max(\operatorname{RMS}(v_i), 0.05)$, $\bar{g} = \mathbb{E}[\psi'(v_i)^2] = \mathbb{E}[(1 + c|v_i|/\sigma_v)^{-4}]$, and exact Gauss-Newton Cholesky weights $w_\psi(v_i) = \psi'(v_i)^2 / \bar{g}$ (`c = 0.0` is exact standard MSE + Cholesky; `c = 2.0` is `RatGN`).

**Pooled 3-Seed Closed-Loop Proof From Exact Zero Weights (`w = 0`, `V14/V17 HalfKAv2_hm 1024`, `5,040` paired games, [results/exp_h47_ratgn_zero_to_2400_proof.json](results/exp_h47_ratgn_zero_to_2400_proof.json)):**

| Checkpoint | Mean Wall-Clock (`B0` / `RatGN`) | `B0` (`c=0.0`) vs SF19 `2400` (`1T`, `120g`) | **`RatGN` (`c=2.0`) vs SF19 `2400` (`1T`, `120g`)** | Direct `1T` `fastchess` H2H (`120g`) | Direct OpenMP H2H (`600g`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`G1`** | `1.06m` / `1.06m` | `14.58%` (`~2,093 ± 89`) | **`25.42%` (`~2,213 ± 71`)** | **`+236.3 ± 74.0`** ($p = 5.7\times 10^{-18}$) | **`+124.3 ± 27.4`** ($p = 2.7\times 10^{-22}$) |
| **`G2`** | `2.99m` / `3.25m` | `17.50%` (`~2,131 ± 83`) | **`45.00%` (`~2,365 ± 61`)** | **`+279.6 ± 80.5`** ($p = 3.6\times 10^{-26}$) | **`+168.4 ± 29.5`** ($p = 3.6\times 10^{-39}$) |
| **`G3`** | `6.58m` / `7.34m` | `30.83%` (`~2,260 ± 67`, `0/3` ≥ 2400) | **`57.50%` (`~2,453 ± 62`, `3/3` ≥ 2400)** | **`+274.4 ± 80.4`** ($p = 1.3\times 10^{-24}$) | **`+187.0 ± 30.2`** ($p = 6.3\times 10^{-49}$) |

- **Cross-Time Speedup (`RatGN G2` at `3.25m` vs `B0 G3` at `6.58m`, `2.02×` longer):** `RatGN` at half the wall-clock time beat `B0_Std_MSE` **`79W–10D–31L` (`70.0%`, `+147.2 ± 65.8` Elo, $p = 5.3 \times 10^{-7}$)** in `1T vs 1T` `fastchess` (`120g`).
- **3-Anchor `1T vs 1T` SF19 MLE (`Seed 701 RatGN G3`, `5.81m`, `120g`):** **`2,509.2 ± 63.9` Elo** (`61.25%` vs `2400`, `51.25%` vs `2500`, `41.25%` vs `2600`).
- **Cross-Architecture Replication (`H47b`, `V13 HalfKP-256`, 3 Seeds `711–713`, `600g`, [results/exp_h47b_v13_ratgn_3seed.json](results/exp_h47b_v13_ratgn_3seed.json)):** Exact same `c = 2.0` equation with zero retuning scored **`444W–31D–125L` (`76.58%`, `+205.8 ± 31.8` Elo, `z = +15.95`, $p = 2.91 \times 10^{-57}$)**.
- **Chess SOTA Value-Loss Showdown (`H49a`, `V14 HalfKAv2_hm 1024`, 3 Seeds `801–803`, `600g` pooled H2H/matchup, [results/exp_h49a_chess_sota_losses.json](results/exp_h49a_chess_sota_losses.json)):** On identical G2 quiet datasets, zero-softmax `RatGN_c20` beat **every** SOTA value-loss baseline with statistical significance (`p < 0.008`): **`+180.2 ± 29.0` Elo** vs `B0_MSE` ($p = 6.3\times 10^{-48}$), **`+157.0 ± 28.4` Elo** vs **`HL-Gauss` 51-bin softmax** ($p = 2.1\times 10^{-35}$, `25%` faster GPU time), **`+91.2 ± 27.5` Elo** vs `Huber` ($p = 8.6\times 10^{-12}$), **`+44.8 ± 26.8` Elo** vs **`Symlog_GN`** (DreamerV3 equipped with our own unit-curvature normalization + GN Cholesky, $p = 9.1\times 10^{-4}$), and **`+35.4 ± 26.0` Elo** vs **`Sigmoid_WDL`** (Stockfish-style equipped with the same, $p = 0.0070$). All three unit-curvature GN losses beat `B0_MSE` by `+111` to `+180` Elo, directly validating the general unit-curvature decision-geometry principle, with `RatGN`'s inverse-quartic polynomial tails winning outright with zero `exp()`, `log()`, or softmax.
- **Machine Deliberate Practice — Asymmetric Post-Mortem Blunder Coach (`H50a`, `H50b`, `H53`):**
  - **What failed (`H50a`, 3 seeds, `600g`):** Narrow top-15% shallow midgame spawning (`A2_BayesDP`, `A1_MarginOnly`, `A3_SurpriseDP`) **lost `-25` to `-47` Elo** vs uniform random midgame spawning (`C1_RandMid`) at equal CPU nodes — confirming broad state-space diversity is essential for sparse `22,528`-feature NNUEs.
  - **What succeeded (`H50b` + `H53`, 3 seeds, strict `1.000×` equal CPU search nodes):** Spend **`70%` of CPU nodes playing fast, broad diverse games (`d-1`)** + **`30%` of CPU nodes running a deep post-mortem search (`d+1..d+2`) exclusively on the `~4.5%–10%` Blunder Turning Points** where a balanced position suddenly swung ($\text{BlunderScore}_t = \psi'(v_t)^2 |v_{t+1} \pm v_t|$, finding `3.0×` more `>= 3`-pawn tactical refutations than random).
  - **Clean 3-Seed Closed-Loop Proof (`H53`, exact `H47` quiet-only config, `w=0 → G3`, [results/exp_h53_ratgn_blundercoach_2500_proof.json](results/exp_h53_ratgn_blundercoach_2500_proof.json)):** Stacking `BlunderCoach` on top of our `H47` `RatGN` champion at `1.000×` identical CPU nodes beat `H47_RatGN` in pooled OpenMP H2H (`G1`: **`+35.4 ± 25.3`**, $p=0.0057$; `G3`: **`+27.3 ± 24.6`**, $p=0.029$), beat `H47_RatGN` at `G2` in strict `1T vs 1T` `fastchess` (**`+85.7 ± 60.0` Elo**, $p=0.0032$), and surged to **`84W–7D–29L` (`72.92%`, `~2,572.0 ± 69.1` pooled 3-seed `1T` Elo across `120g`, `3/3` seeds `68.8%–77.5%`) vs `SF19 2400` in `6.87 min`** (vs `H47_RatGN` `63.33%`, `~2,494.9 ± 62.6` at `6.34m`). Seed 971 `G3` (`6.14m`) hit **`2,600.0 ± 66.1` 3-anchor `1T` MLE** (`77.5%` vs `2400`, `77.5%` vs `2500`, `35.0%` vs `2600`).
- **Cross-Domain Supervised & Non-Chess RL Stress-Test (`H48`, `H49b`, `H49c`, `H51`, `H52`):**
  - **Wins:** Beat LR-controlled `Softmax_CE` & `MSE` on **MNIST** (`H48`: `99.40%`), **Fashion-MNIST** (`H49c`/`H51`: `92.95%–92.97%`, `N=1k`: `83.76%–83.91%`), and cut `MSE`/`HL-Gauss` error in half on heavy-tailed **`MultiScale-RiskMDP`** (`H52`, 5 seeds: `29.08 ± 0.09` vs `28.36`/`28.38`).
  - **Honest Failures / Boundary Conditions:** Naive `{-1,+1}` `RatGN` (and pairwise `MarginRatGN` in `H51`) trailed plain zero-softmax `MSE` / `Softmax_CE` on **CIFAR-10 ResNet-18** (`H49b`: `92.35%` vs `MSE 92.81%` / `SM 92.49%`) and **20 Newsgroups `K=20`** (`H49c`/`H51`: `69.52%`/`68.21%` vs `MSE 71.27%`). On uncentered classic-control off-policy DQN (`H52` **CartPole-v1** & **Acrobot-v1**), **`HL_Gauss_51`** (`500.0` / `-80.3`) and unit-curvature **`Symlog_GN`** (`10/10` solved, fastest on Acrobot `16k` steps) were more stable than `RatGN_Centered`'s sharper inverse-quartic tails (`353.4` / `-142.9` due to late drift on 1–2/5 seeds). **Conclusion:** `RatGN` excels specifically on **zero-centered symmetric scalar value learning with heavy-tailed blowouts** (like chess RL), while `Symlog_GN` / `HL-Gauss` / `MSE` / `Softmax` win uncentered TD chains or large-$K$ ambiguous classification.

```bash
# Reproduce the 3-seed 0 -> 2,572+ RatGN + Asymmetric BlunderCoach proof (H53)
python experiments/exp_h53_ratgn_blundercoach_2500_proof.py --seeds 971,972,973

# Reproduce the 3-seed Chess SOTA Value-Loss Showdown vs HL-Gauss / Symlog / Sigmoid-WDL (H49a)
python experiments/exp_h49a_chess_sota_losses.py --seeds 801,802,803

# Reproduce the cross-domain supervised & non-chess RL transfer tests (H48, H49b/c, H51, H52)
python experiments/exp_h49b_cifar10_ratgn.py
python experiments/exp_h49c_other_classification_ratgn.py
python experiments/exp_h52_nonchess_rl_ratgn.py
```

---

## Pure Self-Play Compute & Context vs. Literature

*All rows learn strictly from chess rules and self-play outcomes (zero human PGNs, zero Stockfish labels). Note that rating scales, thread counts, and time controls differ across studies and are NOT directly comparable as official CCRL 40/15 ratings:*

| System | Hardware | Self-Play Games | Machine Run Time (CPU + Accel.) | Measured Strength (Exact Conditions) |
| :--- | :--- | :---: | :---: | :--- |
| **Ours — `H17` Linear (`0` NNs)** | 16-core CPU (`0` GPUs) | `10.6k` games | `95 sec` (`~0.4` CPU-core-h) | `~2,160–2,205` (1T vs SF19 `UCI_LimitStrength`, `0.15s/mv`, 60g; greedy & Thompson tie within CI) |
| **Ours — `H47` `RatGN` (`HalfKAv2_hm 1024`, `w=0`)** | 16-core CPU + `1× RTX 5080` | `~13.8k` games | **`5.8–7.3 min`** (`~1.6` CPU-core-h + `0.02` GPU-h) | **`2,453 ± 62` (3-seed pooled `1T vs 1T` vs SF19 `2400`, `5+0.05s`, `120g`: `57.5%`, `3/3` seeds `>= 50%`); Seed 701 `5.81m` 3-anchor MLE = `2,509 ± 64`** (`B0 MSE`: `2,260` at `6.6m`) |
| **Ours — `H53` `RatGN + BlunderCoach` (`HalfKAv2_hm 1024`, `w=0`)** | 16-core CPU + `1× RTX 5080` | `~16.4k` games (equal CPU nodes!) | **`6.1–6.9 min`** (`~1.6` CPU-core-h + `0.02` GPU-h) | **`2,572 ± 69` (3-seed pooled `1T vs 1T` vs SF19 `2400`, `5+0.05s`, `120g`: `72.9%`, `3/3` seeds `68.8%–77.5%`); Seed 971 `6.14m` 3-anchor MLE = `2,600 ± 66`** |
| **Ours — `V15.4` (Gen-4)** | 16-core CPU + `1× RTX 5080` | `~560k` games | `~5.5h` wall (`~8.9h` 1 PC: `~130` CPU-core-h + `0.8` GPU-h) | `>50%` (`8T` vs `1T` SF19 `UCI_Elo=3190`, `5+0.05s`) |
| **Ours — `V16.3` / `V17` (Equal-Thread `H39`)** | 16-core CPU + `1× RTX 5080` | `~750k` games | `~8.0h` wall (`~13h` 1 PC: `~195` CPU-core-h + `1.0` GPU-h) | **`3,096 ± 70` MLE (`1T vs 1T`, `5+0.05s`, `120g`)**: `83.75%` vs `SF19 2800`, `63.75%` vs `3000`, `37.50%` vs `3190` |
| **Ours — `V16.3` / `V17` (`8T vs 1T`)** | 16-core CPU + `1× RTX 5080` | `~750k–976k` games | Same (`~195` CPU-core-h + `1.0` GPU-h) | `56.7%–57.5%` (`40–60g`, `8T` vs `1T` SF19 `3190`, `5+0.05s`, CI `±80–90`); `7.5%` (`0W–3D–17L`) vs `Berserk 14 (1T)` |
| **Stormphrax v1.0.0** *(Pure self-play NNUE)* | Community CPUs + GPUs | Multi-gen (`100M+` pos) | Days–weeks | **`3,316` official CCRL 40/15** (`3,600+` in later releases) |
| **Braun (2026)** *(MCTS pure self-play)* | `8× RTX 4070 SUPER` | `3.25M` games | `60h` (`480` GPU-h) | `3,251` (SF13 internal scale) |
| **AlphaZero (2018)** *(MCTS pure self-play)* | `5,000` TPU v1 + `64` TPU v2 | `19.5M–44M` games | `4–9h` (`20k–45k` TPU-h) | `>SF8` (`~3,350` est.) |

### Important Methodological Caveats & Key Controlled Results (`H38` & `H39`)
- **Equal-thread `1T vs 1T` strength (`H39`, [results/exp_h39_1t_vs_1t.json](results/exp_h39_1t_vs_1t.json)):** Under strictly equal `1T vs 1T` (`5+0.05s`, `Hash=256`, `120` paired games), `bayes_chess_v17_w1536` (`v16_3_lin_wdl_w1536_39m.bv15`) scored **`83.75%`** (`32W–3D–5L`) vs `SF19 2800`, **`63.75%`** (`16W–19D–5L`) vs `SF19 3000`, and **`37.50%`** (`6W–18D–16L`) vs `SF19 3190` — a 3-anchor MLE of **`3,096.4 ± 69.8` Elo** on Stockfish 19's `UCI_Elo` ladder (`5+0.05s`, note `UCI_Elo` is calibrated at `120+1s`, not CCRL 40/15). The earlier `~3,240` headline came from `8T vs 1T` (`~+140` Elo Lazy SMP advantage).
- **High-N falsification of `H10` uncertainty depth allocation (`H38`, [results/exp_h38_uncertainty_allocation.json](results/exp_h38_uncertainty_allocation.json)):** Fixing V10's $N$-scaled prior bug (true constant prior $\Lambda_0$) and equalizing **exact total search nodes (`2.01B` nodes/arm)** across **5 seeds × `1,000` paired games per matchup (`6,000` games total)**:
  - **`FixedDepth (d=4)` beat every `d=2→6` arm** (`3,190` games vs `939–1,008` games for the same `2.01B` nodes): `UncWake vs FixedDepth = 44.50%` (`-38.4 ± 19.4` Elo, $p = 0.00009$, lost 5/5 seeds); `RandWake vs FixedDepth = 45.50%` (`-31.4 ± 19.3` Elo, $p = 0.0013$); `MarginWake vs FixedDepth = 41.80%` (`-57.5 ± 18.9` Elo, $p < 10^{-5}$).
  - **At matched `d=2→6` wake rate (`~81–84%`), KataGo-style `RandWake` beat both selective policies:** `UncWake vs RandWake = 46.15%` (`-26.8 ± 20.0` Elo, $p = 0.0083$); `MarginWake vs RandWake = 45.35%` (`-32.4 ± 19.2` Elo, $p = 0.00089$). `UncWake` edged `MarginWake` (`53.00%`, `+20.9 ± 19.2` Elo, $p = 0.032$), showing $\sigma^2$ hurt less than pure score-margin gating, but neither outperformed random wakes or uniform `d=4`.
- **CPU vs. GPU compute:** Alpha-beta self-play shifts compute from GPUs to CPUs (`~130–195` CPU-core-hours for datagen + `0.8–1.0` GPU-hours for training).
- **Play-time uncertainty:** `H12` epistemic LMR runs only on the older `V14` format; its `V15/V17` port (`H35`) regressed (`35%`) and is **off by default**. Play-time `V17` does not use uncertainty.
- **Prior art:** Nearly every individual component has published precedent—exact last-layer linear solves ([LS-DQN](https://arxiv.org/abs/1705.05105), [BDQN](https://arxiv.org/abs/1802.04412)), pure zero-knowledge NNUE self-play ([Stormphrax](https://github.com/Ciekce/Stormphrax)), uncertainty-modulated search ([Stockfish PR 5727](https://github.com/official-stockfish/Stockfish/pull/5727)), variable self-play search depth ([KataGo](https://arxiv.org/abs/1902.10565), Braun 2026), zero-variance GRPO group waste ([DAPO](https://arxiv.org/abs/2503.14476)), and continual rule-shift modules (LLIRL/MOLe). Our contribution is the **systems engineering synthesis** in a self-play alpha-beta engine and transparent empirical testing of where Bayesian uncertainty helps vs. fails.

---

## Quick Start (Cross-Platform: Windows / Linux / macOS)

Requires **Python 3.10+**, **GCC (`g++` with C++17 & OpenMP)**, and PyTorch (CPU-only works for Steps 1–2; CUDA GPU recommended for Step 4).

```bash
git clone https://github.com/turlockmike/zero-softmax-bayesian-chess.git
cd zero-softmax-bayesian-chess
pip install -r requirements.txt
```

### 1. Build & Verify the Flagship UCI Engine (`~5 seconds`, CPU only)
Compiles `engine/bayes_chess_v17_uci.cpp` with native SIMD (`AVX-512 VNNI` / `AVX2`), verifies `Perft d5 = 4,865,609`, and runs `bench d14`:
```bash
python reproduce.py --stage engine
```

### 2. Reproduce `0 → ~2,205` Elo in `95 Seconds` From Scratch (CPU only, zero neural nets!)
Starts from all-zero weights (`0` piece values, `0` chess knowledge), runs opening-only epistemic Thompson exploration + active `d=2→6` self-play with exact `814×814` Bayesian Cholesky solves, and autonomously discovers `P < N < B < R < Q`:
```bash
python reproduce.py --stage fast
```
*(Optional: set `STOCKFISH_PATH=/path/to/stockfish` or have `stockfish` on `PATH` to automatically run the full-FIDE Stockfish 2000–2200 Elo audit at the end.)*

### 3. Play Against Our Pre-Trained Pure-RL Engine (`v16.3-gen5-linwdl`)
1. Download `v16_3_lin_wdl_w1536_39m.bv15` (`66.9 MB`) from GitHub Releases: **[`v16.3-gen5-linwdl`](https://github.com/turlockmike/zero-softmax-bayesian-chess/releases/tag/v16.3-gen5-linwdl)**.
2. Load `bayes_chess_v17_w1536` in any UCI GUI (CuteChess, Arena, En Croissant, Nibbler) and set UCI option `EvalFile` to `v16_3_lin_wdl_w1536_39m.bv15` (`1.68M` 1T / `12.25M` 8T AVX-512 VNNI NPS).
3. Or play directly in your browser:
```bash
python training/play_chess_server.py --port 8765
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

1. **Exact Second-Order Last-Layer Solves (LS-DQN / BDQN style in Alpha-Beta Chess):** Solving `W = (ΦᵀΦ + λI)⁻¹ Φᵀy` in closed form untangles correlated chess features (material, king safety, mobility) in one shot — reaching `~2,160–2,205` (1T SF19) in `95s` (`10.6k` games) on strictly linear features before any neural network is even trained. *(Note: both greedy and Thompson exploration reach this range in 95s; the speed comes primarily from fast C++ alpha-beta + features + the exact linear solve.)*
2. **Active Depth vs. Fixed Depth (`H10`, `H37`, `H38`):** While `H37` live `5k→36k` active depth produced high dataset WDL correlation (`0.8403`), our rigorous 5-seed equal-node study (**`H38`**, `6,000` paired games, true constant prior $\Lambda_0$) **falsified** the earlier 40-game `H10` claim: uniform `FixedDepth d=4` beat all `d=2→6` arms (`p <= 0.0013`) and matched-rate `RandWake` beat `UncWake` (`p = 0.0083`).
3. **Quantile Scale-Matching (`--quantile-k`) + Exact Laplace Cholesky:** Setting rational squash scale `k = max(240, p99(|sc|)/2.68)` cures both multi-generation squash collapse and vanishing gradients (`+162` Elo recovery on Gen-6 in 20g), allowing Exact `8×58` Laplace Gauss-Newton Cholesky to match/beat AdamW on Linear-CP with `0.000000` color symmetry and textbook emergent piece ratios (`[1.00, 3.14, 3.70, 4.24, 7.06]`).
4. **Bit-Exact AVX-512 VNNI (`H34b`) + Check-Guarded `lmr_d` (`H36b`):** `16`-row simultaneous `_mm512_dpbusd_epi32` (`12.25M` 8T NPS, exact node parity) + check-guarded `lmr_d` pruning (`1.58×` smaller d18 tree) closes median search depth to within `2` plies of Berserk 14 (`1T`) and out-searches `SF19 3190 (1T)` by `+2.65` plies.

---

## Pure Self-Play Progression Ladder

| Milestone | Architecture | Cum. Self-Play Games | Speed (1T / 8T) | Measured Strength (Exact Match Conditions) |
| :--- | :--- | :---: | :---: | :--- |
| **`H17` Linear** | `814×814` Ridge/Cholesky + Active `d=2→6` (`0` NNs) | `10.6k` (`95s`) | `~9M` (1T) | `~2,160–2,205` (1T vs SF19 `0.15s/mv`, 60g) |
| **`V13` (`v13.0`)** | Lazy AVX2 `int16` `HalfKP-256` + Cholesky + `H12` LMR | `~24k` (`25m`) | `5.5M` / `34M` | `~2,540` (1T) / `~2,680` (8T vs SF19 `0.15s/mv`) |
| **`V14.1` (`v14.1`)** | Zero-Handcrafted-Features `HalfKAv2_hm 22,528 → 1,024 → 512` + `8×` Cholesky | `~42k` (`43m`) | `4.6M` / `27M` | `~2,580` (1T) / `~2,720` (8T vs SF19 `0.15s/mv`) |
| **`V15.4` (Gen-4)** | Deep `HalfKAv2_hm 1,536 → 16 → 32 → 8×58` Cholesky | `~560k` (`5.5h`) | `1.5M` / `10.9M` | `>50%` (`8T` vs `1T` SF19 `3190`, `5+0.05s`) |
| **`V16.3` (`v16.3` Release)** | Linear-CP Rational Loss + `8×58` Laplace Cholesky (`39M` Gen-4+5) | `~750k` (`8.0h`) | `1.66M` / `11.4M` | `57.5%` (`20g`) / `56.25%` (`40g`) (`8T` vs `1T` SF19 `3190`, `5+0.05s`) |
| **`V17` (`H34b + H36b + H39`)** | Bit-Exact **AVX-512 VNNI** + `SafeLmrPrune` (`v16.3` weights) | `~750k` | **`1.68M` / `12.25M`** | **`3,096 ± 70` MLE (`1T vs 1T`, `120g`, `5+0.05s`)**; `56.7%` (`60g`, `8T vs 1T` `SF19 3190`); `7.5%` (`3D/20g`, `8T vs 1T` `Berserk 14`) |

---

## Repository Layout

```text
zero-softmax-bayesian-chess/
├── reproduce.py         # One-command cross-platform runner (--stage engine | fast | bootstrap)
├── engine/              # Flagship V17 C++17 UCI engine (AVX-512 VNNI / AVX2), binary loader & openings.epd
├── training/            # Deep Zero-Softmax Bayesian NNUE trainer (--quantile-k, Laplace Cholesky), S8 exporter & browser UI
├── experiments/         # Reproducible H9–H47b experiments (incl. 95s H17, H22 continual habits, H38 5-seed allocation, H47 RatGN 0->2400+ proof) & V10–V14 cores
├── benchmarks/          # Clean-CPU fastchess match harnesses (incl. H39 1T-vs-1T audit & H45 SF19 curve) & campaign scripts
├── results/             # Verified raw JSON audit logs for all H9–H47b & V9–V17 runs
├── archive/             # Historical V15 snapshots, Colab datagen helpers & verified proof PGNs
├── WHITEPAPER.md        # Full research paper, prior-art citations & limitations
└── EXPERIMENTS.md       # Complete keep/discard/falsified log across all 47 controlled experiments
```

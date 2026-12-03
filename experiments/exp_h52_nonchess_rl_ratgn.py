"""
H52: Non-Chess Deep RL Transfer — Shift-and-Scale-Invariant RatGN vs SOTA RL Value Losses
=========================================================================================
Tests whether our simplified 1-fraction zero-softmax RatGN equation transfers to standard
NON-CHESS Deep RL (Double-DQN) against every real SOTA RL value loss:
  1. MSE            : Standard Bellman squared error (Q - y)^2
  2. Huber          : Standard DQN SmoothL1 / Huber loss (delta=1.0)
  3. Symlog_GN      : DreamerV3 symlog(u - mu) with unit-curvature normalization
  4. HL_Gauss_51    : Farebrother et al. (ICML 2024) 51-bin categorical softmax CE
  5. RatGN_Centered : Zero-softmax shift-and-scale-invariant RatGN:
                        psi(u) = (u - mu) / (1 + c * |u - mu| / sigma),  c = 2.0
                        L = E[(psi(Q) - psi(y))^2] / E[psi'(y)^2]
                      (Reduces identically to Chess RatGN when mu = 0!)

3 Distinct Non-Chess RL Environments (exact zero-dependency NumPy physics, 5 seeds each):
  1. CartPole-v1 (exact Barto-Sutton-Anderson physics, max 500 steps, return [0, 500])
  2. Acrobot-v1  (exact Sutton 1996 2-link pendulum RK4 physics, sparse goal, return [-500, 0])
  3. MultiScale-RiskMDP (continuous 8-D stochastic control MDP with knife-edge +-1 optimal
     action choices mixed with heavy-tailed +-40 bonus/trap states — directly tests
     heavy-tailed value compression like Atari/chess without domain bias)

Metrics (5 seeds [501..505] per env):
  - Sample efficiency: exact episodes & env steps to solve threshold
  - Final evaluation return (50 greedy test episodes)
  - Training wall-clock time
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "results" / "exp_h52_nonchess_rl_ratgn.json"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================================
# 1. Exact Standard Classic-Control & Multi-Scale RL Environments (Zero Deps)
# ===========================================================================

class CartPoleEnv:
    """Exact Gymnasium CartPole-v1 physics (Barto, Sutton & Anderson 1983)."""
    obs_dim = 4
    n_actions = 2
    max_steps = 500
    v_min, v_max = 0.0, 120.0
    solve_thresh = 450.0

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masspole + self.masscart
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
        self.tau = 0.02
        self.theta_threshold_radians = 12 * 2 * math.pi / 360
        self.x_threshold = 2.4
        self.state = None
        self.steps = 0

    def reset(self):
        self.state = self.rng.uniform(-0.05, 0.05, size=(4,)).astype(np.float32)
        self.steps = 0
        return self.state.copy()

    def step(self, action: int):
        x, x_dot, theta, theta_dot = [float(v) for v in self.state]
        force = self.force_mag if action == 1 else -self.force_mag
        costheta = math.cos(theta)
        sintheta = math.sin(theta)
        temp = (force + self.polemass_length * theta_dot * theta_dot * sintheta) / self.total_mass
        thetaacc = (self.gravity * sintheta - costheta * temp) / (
            self.length * (4.0 / 3.0 - self.masspole * costheta * costheta / self.total_mass)
        )
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        x = x + self.tau * x_dot
        x_dot = x_dot + self.tau * xacc
        theta = theta + self.tau * theta_dot
        theta_dot = theta_dot + self.tau * thetaacc
        self.state = np.array([x, x_dot, theta, theta_dot], dtype=np.float32)
        self.steps += 1
        terminated = bool(
            x < -self.x_threshold or x > self.x_threshold
            or theta < -self.theta_threshold_radians or theta > self.theta_threshold_radians
        )
        truncated = (self.steps >= self.max_steps)
        return self.state.copy(), 1.0, terminated, truncated


class AcrobotEnv:
    """Exact Gymnasium Acrobot-v1 physics (Sutton 1996, RK4 integration)."""
    obs_dim = 6
    n_actions = 3
    max_steps = 500
    v_min, v_max = -105.0, 5.0
    solve_thresh = -110.0

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.dt = 0.2
        self.LINK_LENGTH_1 = 1.0
        self.LINK_LENGTH_2 = 1.0
        self.LINK_MASS_1 = 1.0
        self.LINK_MASS_2 = 1.0
        self.LINK_COM_POS_1 = 0.5
        self.LINK_COM_POS_2 = 0.5
        self.LINK_MOI = 1.0
        self.MAX_VEL_1 = 4 * math.pi
        self.MAX_VEL_2 = 9 * math.pi
        self.AVAIL_TORQUE = (-1.0, 0.0, 1.0)
        self.state = None
        self.steps = 0

    def _obs(self):
        t1, t2, d1, d2 = self.state
        return np.array([math.cos(t1), math.sin(t1), math.cos(t2), math.sin(t2), d1, d2], dtype=np.float32)

    def reset(self):
        self.state = self.rng.uniform(-0.1, 0.1, size=(4,)).astype(np.float64)
        self.steps = 0
        return self._obs()

    def _dsdt(self, s, torque):
        theta1, theta2, dtheta1, dtheta2 = s
        m1, m2, l1, lc1, lc2, I1, I2, g = (
            self.LINK_MASS_1, self.LINK_MASS_2, self.LINK_LENGTH_1,
            self.LINK_COM_POS_1, self.LINK_COM_POS_2, self.LINK_MOI, self.LINK_MOI, 9.8,
        )
        d1 = m1 * lc1 ** 2 + m2 * (l1 ** 2 + lc2 ** 2 + 2 * l1 * lc2 * math.cos(theta2)) + I1 + I2
        d2 = m2 * (lc2 ** 2 + l1 * lc2 * math.cos(theta2)) + I2
        phi2 = m2 * lc2 * g * math.cos(theta1 + theta2 - math.pi / 2.0)
        phi1 = (
            -m2 * l1 * lc2 * dtheta2 ** 2 * math.sin(theta2)
            - 2 * m2 * l1 * lc2 * dtheta2 * dtheta1 * math.sin(theta2)
            + (m1 * lc1 + m2 * l1) * g * math.cos(theta1 - math.pi / 2.0)
            + phi2
        )
        ddtheta2 = (
            torque + d2 / d1 * phi1 - m2 * l1 * lc2 * dtheta1 ** 2 * math.sin(theta2) - phi2
        ) / (m2 * lc2 ** 2 + I2 - d2 ** 2 / d1)
        ddtheta1 = -(d2 * ddtheta2 + phi1) / d1
        return np.array([dtheta1, dtheta2, ddtheta1, ddtheta2], dtype=np.float64)

    @staticmethod
    def _wrap(x, lo, hi):
        diff = hi - lo
        while x > hi:
            x -= diff
        while x < lo:
            x += diff
        return x

    def step(self, action: int):
        torque = self.AVAIL_TORQUE[action]
        s = self.state
        dt = self.dt
        k1 = self._dsdt(s, torque)
        k2 = self._dsdt(s + 0.5 * dt * k1, torque)
        k3 = self._dsdt(s + 0.5 * dt * k2, torque)
        k4 = self._dsdt(s + dt * k3, torque)
        ns = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        ns[0] = self._wrap(ns[0], -math.pi, math.pi)
        ns[1] = self._wrap(ns[1], -math.pi, math.pi)
        ns[2] = float(np.clip(ns[2], -self.MAX_VEL_1, self.MAX_VEL_1))
        ns[3] = float(np.clip(ns[3], -self.MAX_VEL_2, self.MAX_VEL_2))
        self.state = ns
        self.steps += 1
        terminated = bool(-math.cos(ns[0]) - math.cos(ns[1] + ns[0]) > 1.0)
        truncated = (self.steps >= self.max_steps)
        reward = 0.0 if terminated else -1.0
        return self._obs(), reward, terminated, truncated


class MultiScaleMDP:
    """
    Heavy-tailed multi-scale continuous-state MDP (horizon=30, 4 actions):
    - 80% of episodes start in high-magnitude "decided" regimes (baseline state value +-25 to +-50,
      like being up/down a queen in chess or Atari jackpot/penalty states) where action differences
      are small (+-0.5),
    - 20% of episodes start in knife-edge regimes (baseline ~0.0) where choosing the right nonlinear
      action (a* = argmax of a smooth quadratic/sinusoidal landscape over the 8-D state) yields
      +1.5/step vs -1.5/step!
    Directly tests whether value losses preserve decision precision in critical near-0 states
    despite heavy-tailed magnitude distractors.
    """
    obs_dim = 8
    n_actions = 4
    max_steps = 30
    v_min, v_max = -60.0, 60.0
    solve_thresh = 16.0  # measured on critical (knife-edge) test episodes!

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        # Fixed environment dynamics matrix (identical across all methods & seeds!)
        env_rng = np.random.default_rng(20261203)
        self.W_act = env_rng.normal(0.0, 1.0, size=(4, 8)).astype(np.float32)
        self.W_act /= np.linalg.norm(self.W_act, axis=1, keepdims=True)
        self.A_dyn = (0.75 * np.eye(8) + env_rng.normal(0.0, 0.12, size=(8, 8))).astype(np.float32)
        self.B_act = env_rng.normal(0.0, 0.35, size=(4, 8)).astype(np.float32)
        self.state = None
        self.regime = 0.0
        self.steps = 0

    def reset(self, force_critical: bool = False):
        self.steps = 0
        s = self.rng.normal(0.0, 1.0, size=(8,)).astype(np.float32)
        if force_critical or self.rng.random() < 0.25:
            self.regime = 0.0
        else:
            # Heavy-tailed decided regime (+-15 to +-45) encoded in s[0]
            sign = 1.0 if self.rng.random() < 0.5 else -1.0
            self.regime = sign * float(self.rng.uniform(15.0, 45.0))
        s[0] = self.regime / 20.0
        self.state = s
        return self.state.copy()

    def _action_scores(self, s: np.ndarray) -> np.ndarray:
        # Nonlinear decision boundary depending on s[1..7]
        lin = self.W_act @ s
        quad = 0.4 * np.array([
            s[1] * s[2] - s[3] * s[4],
            s[2] * s[5] - s[6] * s[7],
            s[3] * s[6] + s[1] * s[7],
            -s[1] * s[5] - s[2] * s[4],
        ], dtype=np.float32)
        return lin + quad

    def step(self, action: int):
        scores = self._action_scores(self.state)
        best = int(np.argmax(scores))
        # Decision reward: +1.0 for optimal action, -1.0 for suboptimal
        r_dec = 1.0 if action == best else -1.0
        # On terminal step, deliver the heavy-tailed regime payout (decided blowout)
        self.steps += 1
        terminated = (self.steps >= self.max_steps)
        r_reg = self.regime if terminated else 0.0
        reward = r_dec + r_reg
        # Evolve state
        ns = np.tanh(self.A_dyn @ self.state + self.B_act[action] + self.rng.normal(0.0, 0.15, size=(8,)).astype(np.float32))
        ns[0] = self.regime / 20.0
        self.state = ns.astype(np.float32)
        return self.state.copy(), float(reward), terminated, False


# ===========================================================================
# 2. Q-Networks (Scalar + 51-Bin HL-Gauss Categorical) & Replay Buffer
# ===========================================================================

class ScalarQNet(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class HLGaussQNet(nn.Module):
    """Farebrother et al. (ICML 2024) 51-bin HL-Gauss categorical Q-network."""
    def __init__(self, obs_dim: int, n_actions: int, v_min: float, v_max: float, n_bins: int = 51, hidden: int = 128):
        super().__init__()
        self.n_actions = n_actions
        self.n_bins = n_bins
        self.v_min = v_min
        self.v_max = v_max
        self.bin_w = (v_max - v_min) / n_bins
        self.sigma_bin = 0.75 * self.bin_w
        edges = torch.linspace(v_min, v_max, n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("edges", edges)
        self.register_buffer("centers", centers)
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.head = nn.Linear(hidden, n_actions * n_bins)

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x)).view(-1, self.n_actions, self.n_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.logits(x), dim=-1)
        return (probs * self.centers).sum(dim=-1)

    def target_probs(self, y: torch.Tensor) -> torch.Tensor:
        yc = y.clamp(self.v_min + 1e-4, self.v_max - 1e-4).unsqueeze(-1)
        inv_s = 1.0 / (math.sqrt(2.0) * self.sigma_bin)
        cdf = 0.5 * (1.0 + torch.erf((self.edges.unsqueeze(0) - yc) * inv_s))
        p = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
        return p / p.sum(dim=-1, keepdim=True)


class ReplayBuffer:
    def __init__(self, cap: int, obs_dim: int):
        self.cap = cap
        self.s = np.zeros((cap, obs_dim), dtype=np.float32)
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.ns = np.zeros((cap, obs_dim), dtype=np.float32)
        self.d = np.zeros(cap, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, s, a, r, ns, done):
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.ns[self.ptr] = ns
        self.d[self.ptr] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, bs: int, rng: np.random.Generator):
        idx = rng.integers(0, self.size, size=bs)
        return (
            torch.from_numpy(self.s[idx]).to(DEVICE),
            torch.from_numpy(self.a[idx]).to(DEVICE),
            torch.from_numpy(self.r[idx]).to(DEVICE),
            torch.from_numpy(self.ns[idx]).to(DEVICE),
            torch.from_numpy(self.d[idx]).to(DEVICE),
        )


# ===========================================================================
# 3. Exact Autograd Symlog & Unified Loss Dispatch
# ===========================================================================

class _ExactSymlogFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor, scale: torch.Tensor):
        ctx.save_for_backward(u, scale)
        return torch.sign(u) * torch.log1p(scale * u.abs())

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        u, scale = ctx.saved_tensors
        return grad_out * (scale / (1.0 + scale * u.abs())), None


def compute_td_loss(method: str, q_net, tgt_net, sb, ab, rb, nsb, db, gamma: float):
    with torch.no_grad():
        # Double-DQN target
        a_star = q_net(nsb).argmax(dim=1, keepdim=True)
        q_next = tgt_net(nsb).gather(1, a_star).squeeze(1)
        y = rb + gamma * (1.0 - db) * q_next

    if method == "HL_Gauss_51":
        lg = q_net.logits(sb)  # (B, A, 51)
        lg_a = lg.gather(1, ab.view(-1, 1, 1).expand(-1, 1, q_net.n_bins)).squeeze(1)
        log_p = F.log_softmax(lg_a, dim=-1)
        p_t = q_net.target_probs(y)
        return -(p_t * log_p).sum(dim=-1).mean()

    q_a = q_net(sb).gather(1, ab.unsqueeze(1)).squeeze(1)

    if method == "MSE":
        return ((q_a - y) ** 2).mean()
    if method == "Huber":
        return 2.0 * F.huber_loss(q_a, y, delta=1.0)
    if method == "Symlog_GN":
        with torch.no_grad():
            mu = y.mean()
            yc = y - mu
            sig = torch.sqrt((yc ** 2).mean()).clamp_min(1.0)
            sc = 2.0 / sig
            # Unit-curvature denominator E[(sc / (1 + sc*|yc|))^2]
            g_bar = ((sc / (1.0 + sc * yc.abs())) ** 2).mean().clamp_min(1e-6)
        pq = _ExactSymlogFn.apply(q_a - mu, sc)
        py = _ExactSymlogFn.apply(y - mu, sc)
        return ((pq - py) ** 2).mean() / g_bar
    if method == "RatGN_Centered":
        with torch.no_grad():
            mu = y.mean()
            yc = y - mu
            sig = torch.sqrt((yc ** 2).mean()).clamp_min(1.0)
            sc = 2.0 / sig
            g_bar = ((1.0 + sc * yc.abs()) ** (-4.0)).mean().clamp_min(1e-4)
        qc = q_a - mu
        yc = y - mu
        pq = qc / (1.0 + sc * qc.abs())
        py = yc / (1.0 + sc * yc.abs())
        return ((pq - py) ** 2).mean() / g_bar
    raise ValueError(f"Unknown method: {method}")


@torch.no_grad()
def evaluate_policy(env_cls, q_net, n_eval: int = 30, seed: int = 9999, force_critical: bool = False) -> float:
    q_net.eval()
    env = env_cls(seed=seed)
    rets = []
    for _ in range(n_eval):
        s = env.reset(force_critical=force_critical) if force_critical else env.reset()
        ep_r = 0.0
        done = False
        while not done:
            st = torch.from_numpy(s).unsqueeze(0).to(DEVICE)
            a = int(q_net(st).argmax(dim=1).item())
            s, r, term, trunc = env.step(a)
            ep_r += r
            done = term or trunc
        rets.append(ep_r)
    q_net.train()
    return float(np.mean(rets))


def run_env_benchmark(env_name: str, env_cls, total_steps: int, gamma: float, eval_every: int,
                      seeds: list[int], lr: float = 1e-3, force_critical_eval: bool = False):
    print(f"\n{'='*76}\nH52 RL ENV: {env_name} | steps={total_steps:,} | gamma={gamma} | {len(seeds)} seeds\n{'='*76}", flush=True)
    methods = ["MSE", "Huber", "Symlog_GN", "HL_Gauss_51", "RatGN_Centered"]
    results = {m: {"final": [], "auc": [], "steps_to_solve": [], "sec": []} for m in methods}

    for si, sd in enumerate(seeds):
        seed_row = {}
        for m in methods:
            torch.manual_seed(sd)
            np.random.seed(sd)
            rng = np.random.default_rng(sd * 31337 + 7)
            env = env_cls(seed=sd)

            if m == "HL_Gauss_51":
                q_net = HLGaussQNet(env_cls.obs_dim, env_cls.n_actions, env_cls.v_min, env_cls.v_max).to(DEVICE)
                tgt_net = HLGaussQNet(env_cls.obs_dim, env_cls.n_actions, env_cls.v_min, env_cls.v_max).to(DEVICE)
            else:
                q_net = ScalarQNet(env_cls.obs_dim, env_cls.n_actions).to(DEVICE)
                tgt_net = ScalarQNet(env_cls.obs_dim, env_cls.n_actions).to(DEVICE)
            tgt_net.load_state_dict(q_net.state_dict())

            opt = torch.optim.AdamW(q_net.parameters(), lr=lr, weight_decay=1e-4)
            buf = ReplayBuffer(cap=50000, obs_dim=env_cls.obs_dim)

            s = env.reset()
            eval_hist = []
            solve_step = None
            warmup = 1000
            eps_decay = max(1, int(total_steps * 0.45))

            t0 = time.perf_counter()
            for step in range(1, total_steps + 1):
                eps = max(0.05, 1.0 - 0.95 * (step / eps_decay))
                if rng.random() < eps:
                    a = int(rng.integers(0, env_cls.n_actions))
                else:
                    with torch.no_grad():
                        st = torch.from_numpy(s).unsqueeze(0).to(DEVICE)
                        a = int(q_net(st).argmax(dim=1).item())
                ns, r, term, trunc = env.step(a)
                buf.push(s, a, r, ns, term)
                s = env.reset() if (term or trunc) else ns

                if step >= warmup and (step % 2 == 0):
                    sb, ab, rb, nsb, db = buf.sample(128, rng)
                    opt.zero_grad(set_to_none=True)
                    loss = compute_td_loss(m, q_net, tgt_net, sb, ab, rb, nsb, db, gamma)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(q_net.parameters(), 10.0)
                    opt.step()
                    # Soft target update (tau = 0.01)
                    with torch.no_grad():
                        for p, tp in zip(q_net.parameters(), tgt_net.parameters()):
                            tp.data.mul_(0.99).add_(p.data, alpha=0.01)

                if step % eval_every == 0:
                    ev = evaluate_policy(env_cls, q_net, n_eval=25, seed=9000 + step, force_critical=force_critical_eval)
                    eval_hist.append(ev)
                    if solve_step is None and ev >= env_cls.solve_thresh:
                        solve_step = step

            el = time.perf_counter() - t0
            final_ev = evaluate_policy(env_cls, q_net, n_eval=50, seed=77777 + sd, force_critical=force_critical_eval)
            auc_ev = float(np.mean(eval_hist)) if eval_hist else final_ev
            results[m]["final"].append(final_ev)
            results[m]["auc"].append(auc_ev)
            if solve_step is not None:
                results[m]["steps_to_solve"].append(solve_step)
            results[m]["sec"].append(el)
            seed_row[m] = (final_ev, auc_ev, solve_step)

        print(
            f"  [Seed {si+1}/{len(seeds)} sd={sd}] "
            + " | ".join(f"{m[:6]}={seed_row[m][0]:6.1f}(auc={seed_row[m][1]:5.1f})" for m in methods),
            flush=True,
        )

    summary = {}
    print(f"  --- Summary: {env_name} (solve >= {env_cls.solve_thresh}) ---", flush=True)
    for m in methods:
        r = results[m]
        fm, fs = float(np.mean(r["final"])), float(np.std(r["final"]))
        am, a_s = float(np.mean(r["auc"])), float(np.std(r["auc"]))
        solved = r["steps_to_solve"]
        st_m = round(float(np.mean(solved)), 0) if solved else None
        tm = float(np.mean(r["sec"]))
        summary[m] = {
            "final_mean": round(fm, 2), "final_std": round(fs, 2),
            "auc_mean": round(am, 2), "auc_std": round(a_s, 2),
            "steps_to_solve_mean": st_m, "solved_count": f"{len(solved)}/{len(seeds)}",
            "sec_mean": round(tm, 2),
            "per_seed_final": [round(x, 2) for x in r["final"]],
            "per_seed_auc": [round(x, 2) for x in r["auc"]],
        }
        st_str = f"{st_m:7.0f}st ({len(solved)}/{len(seeds)})" if st_m is not None else f"    --- (0/{len(seeds)})"
        print(
            f"  {m:15s} | Final={fm:7.2f}+/-{fs:5.2f} | AUC={am:7.2f}+/-{a_s:5.2f} | "
            f"Solve={st_str} | Time={tm:5.1f}s",
            flush=True,
        )
    return summary


def main():
    t0 = time.perf_counter()
    seeds = [501, 502, 503, 504, 505]
    print(f"H52 Non-Chess Deep RL Transfer | device={DEVICE} | seeds={seeds}", flush=True)

    out = {"experiment": "H52_nonchess_rl_ratgn", "seeds": seeds, "envs": {}}
    out["envs"]["MultiScaleMDP"] = run_env_benchmark(
        "MultiScale-RiskMDP (Heavy-Tailed +-45 Blowouts + Knife-Edge +-1 Decisions)",
        MultiScaleMDP, total_steps=30000, gamma=0.95, eval_every=2000, seeds=seeds, lr=1e-3,
        force_critical_eval=True,
    )
    out["envs"]["CartPole_v1"] = run_env_benchmark(
        "CartPole-v1 (Classic Control, Return [0, 500])",
        CartPoleEnv, total_steps=40000, gamma=0.99, eval_every=2500, seeds=seeds, lr=1e-3,
    )
    out["envs"]["Acrobot_v1"] = run_env_benchmark(
        "Acrobot-v1 (Sparse-Goal Swing-Up, Return [-500, 0])",
        AcrobotEnv, total_steps=50000, gamma=0.99, eval_every=5000, seeds=seeds, lr=1e-3,
    )

    out["total_sec"] = round(time.perf_counter() - t0, 1)
    RES_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nAll H52 RL benchmarks complete in {out['total_sec']}s -> {RES_PATH}", flush=True)


if __name__ == "__main__":
    main()

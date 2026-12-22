"""
Proximal Policy Optimization from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""Proximal Policy Optimization from Scratch in PyTorch (Schulman et al., 2017).

Story: the paper compares surrogate objectives on seven MuJoCo tasks for one million timesteps each and scores every
setting by a normalized score (random policy 0, best run 1). MuJoCo is not available here, so two small continuous
tasks written in code stand in for it, a point reacher and a cart-pole with a continuous push, and every run is
20,480 timesteps. The script trains each of six surrogate settings with three seeds on both tasks, prints the
normalized scores next to the paper's, the KL divergence and the clip fraction of each policy update, the objectives
along one policy update, and finally trains the shared policy-and-value network on the discrete cart-pole with the
paper's Atari settings and two value coefficients. Our runs are tiny, so the paper's numbers are a reference for
direction, not for size. Takes about two to four minutes on one CPU core.
"""
import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PointReacher:
    """N copies of a point in the plane that must move to a target (a small stand-in for the paper's Reacher task).

    Observation (4 numbers): position, then target minus position. Action: a 2-D velocity command, clipped to
    [-1, 1]; the point moves by 0.1 times it. Reward per step: minus the distance to the target, minus 0.05 times the
    squared command. Start and target are uniform in [-1, 1]^2. Episodes last 30 steps. Finished episodes reset on
    their own, and the total reward of every finished episode is appended to self.episode_returns.
    """
    obs_dim, act_dim, discrete, max_steps = 4, 2, False, 30

    def __init__(self, n_envs=1, seed=0):
        self.n = n_envs
        self.rng = np.random.default_rng(seed)
        self.episode_returns = []

    def _new(self, idx):
        self.pos[idx] = self.rng.uniform(-1.0, 1.0, (len(idx), 2))
        self.target[idx] = self.rng.uniform(-1.0, 1.0, (len(idx), 2))
        self.t[idx] = 0
        self.ret[idx] = 0.0

    def _obs(self):
        return np.concatenate([self.pos, self.target - self.pos], axis=1).astype(np.float32)

    def reset(self):
        self.pos, self.target = np.zeros((self.n, 2)), np.zeros((self.n, 2))
        self.t, self.ret = np.zeros(self.n, dtype=np.int64), np.zeros(self.n)
        self._new(np.arange(self.n))
        return self._obs()

    def step(self, actions):
        a = np.clip(np.asarray(actions, dtype=np.float64).reshape(self.n, 2), -1.0, 1.0)
        self.pos = self.pos + 0.1 * a
        reward = -np.linalg.norm(self.target - self.pos, axis=1) - 0.05 * (a ** 2).sum(axis=1)
        self.t += 1
        self.ret += reward
        done = self.t >= self.max_steps
        idx = np.nonzero(done)[0]
        self.episode_returns.extend(self.ret[idx].tolist())
        if len(idx):
            self._new(idx)
        return self._obs(), reward.astype(np.float32), done


class CartPole:
    """N copies of the classic cart-pole: push a cart so that the pole hinged on it stays upright.

    Observation (4 numbers): cart position, cart velocity, pole angle, pole angular velocity. With continuous=True
    (a small stand-in for the paper's InvertedPendulum task) the action is one number, clipped to [-1, 1], and the
    push is 10 times it; with continuous=False there are two actions, push left (0) or right (1) with force 10.
    Reward: +1 for every step the pole is still up. An episode ends when the pole leans more than 12 degrees, the
    cart leaves [-2.4, 2.4], or after 200 steps. Finished episodes reset on their own; their total rewards are
    appended to self.episode_returns.
    """
    obs_dim, max_steps = 4, 200

    def __init__(self, n_envs=1, seed=0, continuous=True):
        self.n = n_envs
        self.rng = np.random.default_rng(seed)
        self.discrete = not continuous
        self.act_dim = 1 if continuous else 2
        self.episode_returns = []

    def _new(self, idx):
        self.s[idx] = self.rng.uniform(-0.05, 0.05, (len(idx), 4))
        self.t[idx] = 0
        self.ret[idx] = 0.0

    def reset(self):
        self.s = np.zeros((self.n, 4))
        self.t, self.ret = np.zeros(self.n, dtype=np.int64), np.zeros(self.n)
        self._new(np.arange(self.n))
        return self.s.astype(np.float32)

    def step(self, actions):
        a = np.asarray(actions)
        if self.discrete:
            force = np.where(a.reshape(self.n) == 1, 10.0, -10.0)
        else:
            force = 10.0 * np.clip(a.astype(np.float64).reshape(self.n), -1.0, 1.0)
        x, x_dot, th, th_dot = self.s.T
        cos, sin = np.cos(th), np.sin(th)
        temp = (force + 0.05 * th_dot ** 2 * sin) / 1.1
        th_acc = (9.8 * sin - cos * temp) / (0.5 * (4.0 / 3.0 - 0.1 * cos ** 2 / 1.1))
        x_acc = temp - 0.05 * th_acc * cos / 1.1
        self.s = np.stack([x + 0.02 * x_dot, x_dot + 0.02 * x_acc, th + 0.02 * th_dot, th_dot + 0.02 * th_acc], axis=1)
        reward = np.ones(self.n)
        self.t += 1
        self.ret += reward
        fell = (np.abs(self.s[:, 0]) > 2.4) | (np.abs(self.s[:, 2]) > 12 * 2 * math.pi / 360)
        done = fell | (self.t >= self.max_steps)
        idx = np.nonzero(done)[0]
        self.episode_returns.extend(self.ret[idx].tolist())
        if len(idx):
            self._new(idx)
        return self.s.astype(np.float32), reward.astype(np.float32), done


def make_env(name, n_envs=1, seed=0):
    """The project's three tasks by name: "reacher", "balance" (continuous cart-pole) and "cartpole" (discrete)."""
    if name == "reacher":
        return PointReacher(n_envs, seed)
    if name == "balance":
        return CartPole(n_envs, seed, continuous=True)
    if name == "cartpole":
        return CartPole(n_envs, seed, continuous=False)
    raise ValueError(name)


PAPER_TABLE = {
    "No clipping or penalty": -0.39,
    "Clipping, eps = 0.1": 0.76, "Clipping, eps = 0.2": 0.82, "Clipping, eps = 0.3": 0.70,
    "Adaptive KL, d_targ = 0.01": 0.74,
    "Fixed KL, beta = 1": 0.71,
}
SETTINGS = [
    ("No clipping or penalty", "none", {}),
    ("Clipping, eps = 0.1", "clip", {"eps": 0.1}),
    ("Clipping, eps = 0.2", "clip", {"eps": 0.2}),
    ("Clipping, eps = 0.3", "clip", {"eps": 0.3}),
    ("Adaptive KL, d_targ = 0.01", "kl", {"beta": 1.0, "d_targ": 0.01}),
    ("Fixed KL, beta = 1", "kl", {"beta": 1.0}),
]
TASKS = ["reacher", "balance"]
SEEDS = [0, 1, 2]


def figure_two():
    """One clipped update on the continuous cart-pole from a fresh policy, then the objectives along the update."""
    torch.manual_seed(0)
    env = make_env("balance", 4, 0)
    policy, value_net = GaussianPolicy(4, 1), mlp(4, 1)
    batch, _ = collect_segments(env, env.reset(), policy, lambda o: value_net(o).squeeze(-1), 512, torch.Generator().manual_seed(0))
    old = copy.deepcopy(policy)
    optimizer = torch.optim.Adam(list(policy.parameters()) + list(value_net.parameters()), lr=3e-4, foreach=True)
    stats = ppo_update(policy, value_net, optimizer, batch, "clip", eps=0.2, generator=torch.Generator().manual_seed(0))
    adv = truncated_gae(batch["rewards"], batch["values"], batch["dones"]).reshape(-1)
    factors = [i / 4 for i in range(-2, 13)]
    c = surrogate_along_update(old, policy, batch["obs"].reshape(-1, 4), batch["actions"].reshape(-1, 1), adv, factors)
    print("[3] The objectives along one clipped update: the first update on the continuous cart-pole with the paper's")
    print("    batch size, 4 actors x T = 512 = 2,048 samples, eps = 0.2, 10 epochs of minibatch 64, Adam 3e-4.")
    print("    The factor runs from theta_old (0) to the updated parameters (1) and beyond.")
    print("    factor     E[KL]     L^CPI   E[clip(r) A]   L^CLIP")
    for i, f in enumerate(factors):
        print(f"    {f:6.2f}  {c['kl'][i]:8.4f}  {c['cpi'][i]:8.4f}  {c['clip_term'][i]:12.4f}  {c['clip'][i]:8.4f}")
    k = max(range(len(factors)), key=lambda i: c["clip"][i])
    below = all(a <= b + 1e-6 for a, b in zip(c["clip"], c["cpi"]))
    print(f"    L^CLIP is largest at factor {factors[k]:.2f}, where E[KL] = {c['kl'][k]:.4f}; the update itself reached KL {stats['kl']:.4f}.")
    print(f"    L^CLIP <= L^CPI at every factor: {below}.")
    print("    paper (first update on Hopper, 2,048 samples): the update ends at KL about 0.02, where L^CLIP is maximal,")
    print("    and L^CLIP is a lower bound on L^CPI with a penalty for too large an update.")
    print("    Our advantages are not centred, so the curves do not pass through 0 at factor 0 (the paper's do).")


def shared_network():
    print("[4] Shared policy-and-value network on the discrete cart-pole, the paper's Atari settings: 8 actors x T = 128,")
    print("    3 epochs, minibatch 256, Adam 2.5e-4 x alpha, eps = 0.1 x alpha, c2 = 0.01, alpha annealed from 1 to 0;")
    print("    40,960 timesteps (40 updates) per run instead of 10 million. Mean episode length (200 is the maximum):")
    rand = random_score("cartpole", 100, seed=0)
    print(f"    random policy {rand:6.1f}")
    for c1 in (1.0, 0.01):
        first, last, vf = [], [], []
        for seed in (0, 1):
            res = train_shared(c1=c1, seed=seed)
            first.append(np.mean(res["returns"][:20]))
            last.append(run_score(res["returns"], 20))
            vf.append(res["log"][-1]["vf"])
        tag = "  (the paper's value)" if c1 == 1.0 else ""
        print(f"    c1 = {c1:<5}  first 20 episodes {np.mean(first):6.1f}   last 20 episodes {np.mean(last):6.1f}"
              f"   (seeds {last[0]:.1f}, {last[1]:.1f}; final value error {np.mean(vf):.1f}){tag}")
    print("    The cart-pole pays +1 per step, so its values reach the tens and the squared value error is large: with")
    print("    c1 = 1 that term dominates the shared trunk's gradient. The paper used c1 = 1 for Atari, a different reward")
    print("    scale; it gives no value for a task like this one.")


def main():
    torch.set_num_threads(1)      # tiny networks: one thread is fastest and keeps the timing steady
    t0 = time.time()
    print("Settings (paper -> this script):")
    print("  7 MuJoCo tasks, 1 million timesteps each -> 2 tasks written in code (point reacher, cart-pole with a")
    print("    continuous push), 20,480 timesteps each")
    print("  T = 2,048, number of actors not given -> N = 4 actors x T = 128 (512 samples, 40 updates per run)")
    print("  Adam 3e-4, 10 epochs, minibatch 64, gamma 0.99, lambda 0.95, separate 64-64 tanh policy and value")
    print("    networks, Gaussian policy with a learned state-independent log std, no entropy bonus: same")
    print("  11 objective settings -> 6; 3 seeds: same; score = mean of the last 100 episodes -> last 20 episodes")
    print("  episodes that end inside a segment stop the advantage estimate (not described in the paper)")
    print()

    # ---------------- the comparison of surrogate objectives
    rand = {e: random_score(e, 100, seed=0) for e in TASKS}
    runs, stats, raw = {}, {}, {}
    for name, kind, kw in SETTINGS:
        runs[name] = {}
        for e in TASKS:
            runs[name][e] = []
            for seed in SEEDS:
                res = train_ppo(e, kind, seed=seed, total_steps=20480, **kw)
                runs[name][e].append(run_score(res["returns"], 20))
                stats[(name, e, seed)] = res["stats"]
    norm = normalized_scores(runs, rand)
    print(f"[1] Comparison of surrogate objectives: normalized score (random policy 0, best run 1), mean of 2 tasks x 3 seeds.")
    print(f"    random policy: reacher {rand['reacher']:.1f}, balance {rand['balance']:.1f}; best run: reacher "
          f"{max(s for r in runs.values() for s in r['reacher']):.1f}, balance {max(s for r in runs.values() for s in r['balance']):.1f}")
    print("    setting                        ours   paper   reacher (3 seeds)       balance (3 seeds)")
    for name, _, _ in SETTINGS:
        rr = ", ".join(f"{s:.1f}" for s in runs[name]["reacher"])
        bb = ", ".join(f"{s:.0f}" for s in runs[name]["balance"])
        print(f"    {name:28s} {norm[name]:6.2f}  {PAPER_TABLE[name]:6.2f}   {rr:22s}  {bb}")
    order = sorted(norm, key=lambda k: -norm[k])
    print(f"    ranking here: {' > '.join(order)}")
    print("    paper ranking: clipping eps = 0.2 best (0.82), no clipping or penalty last (-0.39, driven by one task")
    print("    where it ended far below the random policy).")
    below = {name: sum(s < rand[e] for e in TASKS for s in runs[name][e]) for name, _, _ in SETTINGS}
    print("    runs that ended below the random policy (of 6): " + ", ".join(f"{k} {v}" for k, v in below.items()))
    print("    Our runs have 40 updates each, the paper's about 490 (one million timesteps in segments of 2,048).")
    print()

    print("[2] How far each update moved the policy: mean KL from the old to the new policy per update, and the clip")
    print("    fraction (share of samples with |r - 1| > 0.2, or > eps for the clipped settings), over all 6 runs.")
    print("    setting                       mean KL   largest KL   mean clip fraction   final beta (seed 0)")
    for name, kind, kw in SETTINGS:
        all_s = [s for e in TASKS for seed in SEEDS for s in stats[(name, e, seed)]]
        kl = [s["kl"] for s in all_s]
        cf = [s["clip_frac"] for s in all_s]
        beta = stats[(name, "balance", 0)][-1]["beta"] if kind == "kl" else float("nan")
        print(f"    {name:28s} {np.mean(kl):8.4f}   {max(kl):10.4f}   {np.mean(cf):18.3f}   {beta:10.3g}")
    s_none, s_clip = stats[("No clipping or penalty", "balance", 0)], stats[("Clipping, eps = 0.2", "balance", 0)]
    print("    KL of every second update on the cart-pole, seed 0:")
    print("      no clipping  " + " ".join(f"{s['kl']:.3f}" for s in s_none[::2]))
    print("      eps = 0.2    " + " ".join(f"{s['kl']:.3f}" for s in s_clip[::2]))
    print("    The paper does not report KL per update for these runs; it reports KL about 0.02 for one clipped update.")
    print()

    figure_two()
    print()
    shared_network()
    print(f"\n[total time {time.time() - t0:.0f}s]")


main()


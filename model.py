"""
Proximal Policy Optimization from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - GaussianPolicy
import math
import torch
import torch.nn as nn


def mlp(in_dim, out_dim, hidden=64):
    """Linear -> Tanh -> Linear -> Tanh -> Linear."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out_dim)
    )


def gaussian_log_prob(mean, log_std, actions):
    """Log-density of actions under independent Gaussians, summed over the last dimension."""
    z = (actions - mean) * torch.exp(-log_std)
    return (-0.5 * z**2 - log_std - 0.5 * math.log(2 * math.pi)).sum(dim=-1) 


class GaussianPolicy(nn.Module):
    """Mean from a 64-64 tanh network, a state-independent learned log standard deviation."""

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.mean_net = mlp(obs_dim, act_dim, hidden)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        mean = self.mean_net(obs)
        log_std = torch.zeros_like(mean) + self.log_std
        return mean, log_std

    def log_prob(self, obs, actions):
        return gaussian_log_prob(*self(obs), actions)

    def sample(self, obs, generator=None):
        mean, log_std = self(obs)
        return mean + torch.exp(log_std) * torch.randn(mean.shape, generator=generator)

# Step 2 - gaussian_kl
import torch


def gaussian_kl(mean_old, log_std_old, mean, log_std):
    """KL[old || new] per row, summed over action dimensions."""
    sigma_old = torch.exp(log_std_old)
    sigma = torch.exp(log_std)
    return torch.sum(
        log_std - log_std_old + (sigma_old**2 + (mean_old - mean) ** 2) / (2 * sigma ** 2) - 1/2,
        dim=-1
    )

# Step 3 - collect_segments
import torch


def collect_segments(env, obs, policy, value_fn, T, generator=None):
    """Run the old policy for T steps in every actor; return (batch dict, last observation)."""
    keys = ("obs", "actions", "log_probs", "rewards", "dones", "values")
    batch = {k: [] for k in keys}

    with torch.no_grad():
        for _ in range(T):
            o = torch.as_tensor(obs, dtype=torch.float32)       # s_t
            a = policy.sample(o, generator)                     # a_t

            batch["obs"].append(o)
            batch["actions"].append(a)
            batch["log_probs"].append(policy.log_prob(o, a))
            batch["values"].append(value_fn(o))                 # V(s_t)

            obs, r, d = env.step(a.numpy())                     # obs is now s_{t+1}
            batch["rewards"].append(torch.as_tensor(r, dtype=torch.float32))
            batch["dones"].append(torch.as_tensor(d, dtype=torch.float32))

        # V(s_T): the (T+1)-th value
        batch["values"].append(value_fn(torch.as_tensor(obs, dtype=torch.float32)))
    return {k: torch.stack(v) for k, v in batch.items()}, obs

# Step 4 - truncated_gae
import torch


def truncated_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """Truncated GAE for a (T, N) segment; values has T + 1 rows."""
    T = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    next_adv = torch.zeros_like(rewards[0]) # A_T = 0
    for t in range(T - 1, -1, -1):
        not_done = 1.0 - dones[t]
        delta= rewards[t] + gamma * not_done * values[t + 1] - values[t]
        next_adv = delta + gamma * lam * not_done * next_adv
        advantages[t] = next_adv
    return advantages

# Step 5 - surrogate_objective
import torch


def surrogate_objective(log_prob, old_log_prob, advantages, eps=None):
    """L^CPI (eps None) or L^CLIP, averaged over the samples."""
    ratio = torch.exp(log_prob - old_log_prob)
    surrogate = ratio * advantages
    if eps is not None: 
        clipped = torch.clamp(ratio, 1 - eps, 1 + eps) * advantages
        surrogate = torch.min(surrogate, clipped)
    return surrogate.mean()

# Step 6 - kl_penalty_objective
import torch


def kl_penalty_objective(log_prob, old_log_prob, advantages, kl, beta):
    """Mean of r_t A_t - beta KL_t."""
    ratios = torch.exp(log_prob - old_log_prob)
    surrogate = ratios * advantages
    return (surrogate - beta * kl).mean()


def update_beta(beta, d, d_targ):
    """Halve beta if d < d_targ / 1.5, double it if d > 1.5 d_targ."""
    if d < d_targ / 1.5:
        return beta / 2
    if d > 1.5 * d_targ:
        return 2 * beta
    return beta

# Step 7 - ppo_update
import torch


def ppo_update(policy, value_net, optimizer, batch, kind, eps=0.2, beta=1.0, d_targ=None, epochs=10,
               minibatch=64, gamma=0.99, lam=0.95, generator=None):
    """K epochs of minibatch steps on (value loss - objective); returns {"kl", "clip_frac", "beta"}."""
    adv = truncated_gae(batch["rewards"], batch["values"], batch["dones"], gamma, lam)
    targets = adv + batch["values"][:-1]

    n = adv.numel()
    obs = batch["obs"].reshape(n, -1)
    actions = batch["actions"].reshape(n, -1)
    old_log_prob = batch["log_probs"].reshape(n)
    adv = adv.reshape(n)
    targets = targets.reshape(n)

    # Freeze the old policy's distribution
    with torch.no_grad(): 
        old_mean, old_log_std = policy(obs)

    # Several epoch of minibatch steps on the same data
    for _ in range(epochs):
        perm = torch.randperm(n, generator=generator)
        for start in range(0, n, minibatch):
            b = perm[start:start + minibatch]
            mean, log_std = policy(obs[b])
            log_prob = gaussian_log_prob(mean, log_std, actions[b])

            if kind == "kl":
                kl = gaussian_kl(old_mean[b], old_log_std[b], mean, log_std)
                objective = kl_penalty_objective(log_prob, old_log_prob[b], adv[b], kl, beta)
            else: 
                clip_eps = eps if kind == "clip" else None
                objective = surrogate_objective(log_prob, old_log_prob[b], adv[b], clip_eps)
            
            value_loss = ((value_net(obs[b]).squeeze(-1) - targets[b]) ** 2).mean()

            optimizer.zero_grad()
            (value_loss - objective).backward()
            optimizer.step()
    
    # How far did the policy move 
    with torch.no_grad(): 
        mean, log_std = policy(obs)
        d = gaussian_kl(old_mean, old_log_std, mean, log_std).mean().item()
        ratio = torch.exp(gaussian_log_prob(mean, log_std, actions) - old_log_prob)
        clip_frac = ((ratio - 1).abs() > eps).float().mean().item()
    
    if kind == "kl" and d_targ is not None:
        beta = update_beta(beta, d, d_targ)
    
    return {"kl": d, "clip_frac": clip_frac, "beta": float(beta)}

# Step 8 - train_ppo
import torch


def train_ppo(env_name, kind, eps=0.2, beta=1.0, d_targ=None, total_steps=20480, n_actors=4, T=128, epochs=10,
              minibatch=64, lr=3e-4, seed=0):
    """PPO, actor-critic style: collect N x T samples, update, repeat. Returns returns, stats and the networks."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    env = make_env(env_name, n_actors, seed)

    policy = GaussianPolicy(env.obs_dim, env.act_dim)
    value_net = mlp(env.obs_dim, 1)
    optimizer = torch.optim.Adam(
        list(policy.parameters()) + list(value_net.parameters()), lr = lr, foreach=True
    )
    def value_fn(o):
        return value_net(o).squeeze(-1)

    
    obs = env.reset()                                
    all_stats = []
    for _ in range(total_steps // (n_actors * T)):
        batch, obs = collect_segments(env, obs, policy, value_fn, T, gen)
        stats = ppo_update(policy, value_net, optimizer, batch, kind, eps, beta,
                           d_targ, epochs, minibatch, generator=gen)
        beta = stats["beta"]                         
        all_stats.append(stats)

    return {
        "returns": env.episode_returns,
        "stats": all_stats,
        "policy": policy,
        "value_net": value_net,
    }

# Step 9 - SharedActorCritic
import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedActorCritic(nn.Module):
    """A shared 64-64 tanh trunk with a softmax policy head and a value head."""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden), 
            nn.Tanh()
        )
        self.pi_head = nn.Linear(hidden, n_actions)
        self.v_head = nn.Linear(hidden, 1)

    def forward(self, obs):
        h = self.trunk(obs)
        return self.pi_head(h), self.v_head(h).squeeze(-1)

    def log_prob(self, obs, actions):
        logits, _ = self(obs)
        log_p = F.log_softmax(logits, dim=-1)
        return log_p.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    def value(self, obs):
        return self(obs)[1]

    def sample(self, obs, generator=None):
        logits, _ = self(obs)
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, 1, generator=generator).squeeze(-1)

# Step 10 - combined_objective
import torch
import torch.nn.functional as F


def combined_objective(net, obs, actions, old_log_prob, advantages, value_targets, eps, c1=1.0, c2=0.01):
    """L^CLIP - c1 L^VF + c2 S for a shared network; returns (objective, parts)."""
    logits, values = net(obs)

    log_pi = F.log_softmax(logits, dim=-1)
    log_probs = log_pi.gather(-1, actions.long().unsqueeze(-1)).squeeze(-1)

    clip = surrogate_objective(log_probs, old_log_prob, advantages, eps)
    vf = ((values - value_targets) ** 2).mean()
    entropy = -(log_pi.exp() * log_pi).sum(dim=-1).mean()

    objective = clip - c1 * vf + c2 * entropy
    parts = {"clip": clip.item(), "vf": vf.item(), "entropy": entropy.item()}
    return objective, parts

# Step 11 - train_shared
import torch


def train_shared(env_name="cartpole", total_steps=40960, n_actors=8, T=128, epochs=3, minibatch=256, lr=2.5e-4,
                 eps=0.1, c1=1.0, c2=0.01, gamma=0.99, lam=0.95, seed=0):
    """PPO with a shared policy-and-value network; step size and clip range annealed by alpha = 1 - u / U."""
    # Seed, env, net
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    env = make_env(env_name, n_actors, seed)
    net = SharedActorCritic(env.obs_dim, env.act_dim)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, foreach=True)
    obs = env.reset()

    U = total_steps // (n_actors * T)
    log = []
    for u in range(U):
        # Linear annealing of step size and clipping range
        alpha = 1 - u / U
        for group in optimizer.param_groups:
            group["lr"] = lr * alpha
        eps_u = eps * alpha

        # Rollout with the current (soon to be "old") policy
        batch, obs = collect_segments(env, obs, net, net.value, T, gen)
        advantages = truncated_gae(batch["rewards"], batch["values"], batch["dones"], gamma, lam)
        targets = advantages + batch["values"][:-1]

        # Flatten (T, N, ...) -> (n, ...)
        n = advantages.numel()
        b_obs = batch["obs"].reshape(n, -1)
        b_actions = batch["actions"].reshape(n)
        b_old_log_prob = batch["log_probs"].reshape(n)
        b_advantages = advantages.reshape(n)
        b_targets = targets.reshape(n)

        # Several epochs of minibatch ascent on the combined objective
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, minibatch):
                idx = perm[start: start+minibatch]
                objective, parts = combined_objective(
                    net, b_obs[idx], b_actions[idx], b_old_log_prob[idx],
                    b_advantages[idx], b_targets[idx], eps_u, c1, c2,
                )
                optimizer.zero_grad()
                (-objective).backward()
                optimizer.step()
        
        # Diagnostics from the last minibatch
        log.append({"alpha": alpha, "lr": lr * alpha, "eps": eps_u, **parts})
    
    return {"returns": env.episode_returns, "log": log, "net": net}


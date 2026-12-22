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


"""Causal temporal convolutional network (TCN): window of proprioceptive signals -> external torque + contact."""
from __future__ import annotations

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, ch: int, k: int, dilation: int):
        super().__init__()
        self.pad = (k - 1) * dilation                      # left padding only: causal
        self.conv = nn.Conv1d(ch, ch, k, dilation=dilation)
        self.norm = nn.GroupNorm(8, ch)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.norm(self.conv(nn.functional.pad(x, (self.pad, 0)))))


class TCN(nn.Module):
    """Receptive field 1 + (k-1) * sum(dilations) = 127 samples (0.25 s at 500 Hz) with the defaults."""

    def __init__(self, n_in=28, ch=128, k=3, dilations=(1, 2, 4, 8, 16, 32), n_joints=7):
        super().__init__()
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.Sequential(*[Block(ch, k, d) for d in dilations])
        self.head = nn.Sequential(nn.Linear(ch, ch), nn.GELU(), nn.Linear(ch, n_joints + 1))
        self.register_buffer("x_mean", torch.zeros(n_in, 1))
        self.register_buffer("x_std", torch.ones(n_in, 1))
        self.register_buffer("y_std", torch.ones(n_joints))

    def forward(self, x):
        """x: (B, 28, W) raw features. Returns tau_ext in N m (B, 7) and the contact logit (B,)."""
        h = self.blocks(self.inp((x - self.x_mean) / self.x_std))
        out = self.head(h[:, :, -1])
        return out[:, :-1] * self.y_std, out[:, -1]

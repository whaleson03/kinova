"""Causal temporal convolutional network (TCN): window of proprioceptive signals -> external torque, contact
and (optionally) the payload mass on the flange."""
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

    def __init__(self, n_in=28, ch=128, k=3, dilations=(1, 2, 4, 8, 16, 32), n_joints=7, mass_head=False):
        super().__init__()
        self.nj, self.mass_head = n_joints, mass_head
        self.inp = nn.Conv1d(n_in, ch, 1)
        self.blocks = nn.Sequential(*[Block(ch, k, d) for d in dilations])
        self.head = nn.Sequential(nn.Linear(ch, ch), nn.GELU(), nn.Linear(ch, n_joints + 1 + int(mass_head)))
        self.register_buffer("x_mean", torch.zeros(n_in, 1))
        self.register_buffer("x_std", torch.ones(n_in, 1))
        self.register_buffer("y_std", torch.ones(n_joints))
        self.register_buffer("m_mean", torch.zeros(()))
        self.register_buffer("m_std", torch.ones(()))

    def forward(self, x):
        """x: (B, 28, W) raw features. Returns tau_ext in N m (B, 7), the contact logit (B,) and the payload
        mass in kg (B,), or None for a model without the mass head."""
        h = self.blocks(self.inp((x - self.x_mean) / self.x_std))
        with torch.autocast(device_type=x.device.type, enabled=False):   # head in float32: gram-level mass
            out = self.head(h[:, :, -1].float())
        tau, logit = out[:, :self.nj] * self.y_std, out[:, self.nj]
        mass = out[:, self.nj + 1] * self.m_std + self.m_mean if self.mass_head else None
        return tau, logit, mass


def load_model(path, device="cpu") -> TCN:
    """Model saved by train.pretrain (weights, normalization, config)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    model = TCN(ch=cfg.get("channels", 128), mass_head=cfg.get("mass_weight", 0.0) > 0)
    model.load_state_dict(ck["model"], strict=False)    # older checkpoints have no m_mean / m_std buffers
    return model.to(device).eval()

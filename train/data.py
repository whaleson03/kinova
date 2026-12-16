"""Load simulated shards and sample training windows on the GPU.

Inputs per time step (28 channels): sin(q), cos(q), qd and one of
  * inputs="raw": tau, the measured joint torque (default);
  * inputs="residual": tau - tau_g, the measured torque minus the gravity torques of the arm's static
    calibration (sim/calib.py; on the real arm, est/calibrate.py). The hand is part of that calibration.
Targets at the last step of each window: tau_ext (7), push_active (contact flag) and the load mass (kg):
what the hand holds (container + contents, changing while pouring) or the payload of other episodes.
The whole dataset is kept on the device and windows are gathered there, so the GPU never waits for a loader.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch

N_IN = 28


INPUTS = ("raw", "residual")


def features(q: np.ndarray, qd: np.ndarray, tau: np.ndarray, tau_g: np.ndarray | None = None) -> np.ndarray:
    """(..., 7) arrays -> (..., 28) network input. Used for simulated and real data alike.
    With tau_g (calibrated gravity torques at q) the torque channels are the residual tau - tau_g."""
    t = tau if tau_g is None else tau - tau_g
    return np.concatenate([np.sin(q), np.cos(q), qd, t], axis=-1).astype(np.float32)


def load(data_dir: str, max_episodes: int | None = None, inputs: str = "raw") -> dict:
    """Read all shards in data_dir (sorted by episode index)."""
    if inputs not in INPUTS:
        raise ValueError(f"inputs must be one of {INPUTS}")
    paths = sorted(glob.glob(os.path.join(data_dir, "shard_*.npz")))
    if not paths:
        raise FileNotFoundError(f"no shard_*.npz in {data_dir}")
    xs, ys, cs, ms, mts, eps = [], [], [], [], [], []
    n = 0
    for p in paths:
        z = np.load(p)
        if inputs == "residual" and "tau_g" not in z:
            raise ValueError(f"{p} has no tau_g (made before the calibration emulation): regenerate the data")
        xs.append(features(z["q"], z["qd"], z["tau"], z["tau_g"] if inputs == "residual" else None))
        ys.append(z["tau_ext"].astype(np.float32))
        cs.append(z["push_active"])
        ms.append(z["payload_mass"].astype(np.float32))
        if "load_mass_t" in z:                          # datasets with pouring (sim/pour.py)
            mts.append(z["load_mass_t"].astype(np.float32))
        else:                                           # older datasets: constant payload
            mts.append(np.repeat(z["payload_mass"].astype(np.float32)[:, None], z["q"].shape[1], 1))
        eps.append(z["episode"])
        n += len(z["episode"])
        if max_episodes and n >= max_episodes:
            break
    out = dict(x=np.concatenate(xs), y=np.concatenate(ys), c=np.concatenate(cs), mass=np.concatenate(ms),
               m=np.concatenate(mts), episode=np.concatenate(eps))
    if max_episodes:
        out = {k: v[:max_episodes] for k, v in out.items()}
    return out


def split(episode: np.ndarray, val_every: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic split by episode index: every val_every-th episode is validation."""
    val = episode % val_every == 0
    return np.flatnonzero(~val), np.flatnonzero(val)


class Windows:
    """Dataset on the device; `sample` returns a random batch of windows."""

    def __init__(self, d: dict, idx: np.ndarray, window: int, device, x_dtype=torch.float16):
        self.x = torch.as_tensor(d["x"][idx], dtype=x_dtype, device=device)       # (E, T, 28)
        self.y = torch.as_tensor(d["y"][idx], device=device)                      # (E, T, 7)
        self.c = torch.as_tensor(d["c"][idx], device=device)                      # (E, T)
        self.m = torch.as_tensor(d["m"][idx], device=device)                      # (E, T) payload mass
        self.E, self.T = self.x.shape[:2]
        self.W = window
        self.offsets = torch.arange(-window + 1, 1, device=device)
        self.device = device

    def gather(self, e: torch.Tensor, t: torch.Tensor):
        """Windows ending at (e, t): inputs (B, 28, W), tau_ext (B, 7), contact (B,), payload mass (B,)."""
        tt = t[:, None] + self.offsets                                            # (B, W)
        xw = self.x[e[:, None], tt].float()                                       # (B, W, 28)
        return xw.transpose(1, 2), self.y[e, t], self.c[e, t].float(), self.m[e, t]

    def sample(self, batch: int, gen: torch.Generator | None = None):
        e = torch.randint(0, self.E, (batch,), device=self.device, generator=gen)
        t = torch.randint(self.W - 1, self.T, (batch,), device=self.device, generator=gen)
        return self.gather(e, t)

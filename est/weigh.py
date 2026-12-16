"""Weighing what the hand holds from the joint torque sensors, and an evaluation on simulated data.

Static methods (no learning). They use the payload part of the measured torques,

    tau_pl = g(q) - tau_meas      (g: gravity torques of the arm, sim/calib.py)

which equals J_c^T m g0 when the arm is at rest (same sign as the label tau_ext in sim/episode.py), and they
assume that the only load is a weight m g0 = (0, 0, -m g) at its centre of mass c. Exact at rest for any c;
wrong while the arm accelerates. g is either the nominal arm model, which knows nothing of the hand and
the torque sensor offsets, or the static calibration (est/calibrate.py), which includes both; the mass is
then that of everything on the flange, or of what the hand holds.

  * "wrench" (the analytical baseline of Piacenza, Lee and Isler, "Pouring by Feel", arXiv 2310.18473):
    least-squares flange wrench from all 7 torques, w = pinv(J^T) tau_pl, and m = -F_z / g.
    Six unknowns.
  * "weight": the same assumption written with three unknowns. With u = m c, the torque of joint j (axis
    a_j through p_j) is linear in (u_x, u_y, m):
        tau_j = a_j . ((c - p_j) x m g0) = g [a_jy u_x - a_jx u_y + m (a_jx p_jy - a_jy p_jx)]
    Least squares over all joints, or over joints 2, 4, 6 only in a planar pose (q3, q5 in {0, pi}: these
    axes are then parallel and horizontal, u's component along them is not observable and is dropped, and
    the mass follows from torque differences, e.g. m = (tau_2 - tau_4) / (g (x_4 - x_2)) with x_j the
    horizontal position of axis j in the arm's plane). The planar variant uses only the large actuators
    2 and 4 and the wrist pitch 6; it returns nan where the pose does not determine the mass.

Evaluation (simulated episodes from sim.generate, measured q and tau with the sensor model; the TCN if
--model is given):

    python -m est.weigh --data data/pour_v1 --episodes 200
    python -m est.weigh --data data/pour_v1 --episodes 200 --model runs/pour/s0/model.pt

The static methods see q and tau averaged over the last --avg samples (default 100 = 0.2 s, the TCN's
window), since a single sample carries up to 0.15 N m of sensor noise (about 30 g).
It reports the absolute mass error and the error of the change in mass since the start of the episode
(what a pour needs: constant offsets cancel), at rest and while moving, for pouring and other episodes.
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
from scipy.ndimage import maximum_filter1d

from sim.calib import Gravity
from sim.model import VISION

G = 9.81


class Weigher:
    """Static weighing for batches of samples q, tau (T, 7)."""

    def __init__(self, vision: bool = VISION):
        self.grav = Gravity(vision=vision)

    def payload_torque(self, q, tau, theta=None, bias=None) -> np.ndarray:
        """tau_pl (T, 7) with the nominal model (theta, bias None) or a calibrated one."""
        return self.grav.torque(q, theta, bias) - tau

    def mass_wrench(self, q, tau_pl) -> np.ndarray:
        a, p = self.grav.axes(q)
        _, pf = self.grav.flange(q)
        Jt = np.concatenate([np.cross(a, pf[:, None] - p), a], axis=2)        # (T, 7, 6): tau = Jt w
        w = np.linalg.pinv(Jt) @ np.atleast_2d(tau_pl)[..., None]
        return -w[:, 2, 0] / G

    def mass_weight(self, q, tau_pl, joints=(1, 2, 3, 4, 5, 6, 7), rtol=0.01) -> np.ndarray:
        a, p = self.grav.axes(q)
        sel = np.asarray(joints) - 1
        a, p = a[:, sel], p[:, sel]
        A = G * np.stack([a[..., 1], -a[..., 0], a[..., 0] * p[..., 1] - a[..., 1] * p[..., 0]], axis=-1)
        U, s, Vt = np.linalg.svd(A, full_matrices=False)                       # (T, k, 3), (T, 3), (T, 3, 3)
        keep = s > rtol * s[:, :1]
        coef = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
        r = np.einsum("tki,tk->ti", U, np.atleast_2d(tau_pl)[:, sel])
        m = np.einsum("ti,ti->t", Vt[:, :, 2], coef * r)
        unobservable = (~keep & (np.abs(Vt[:, :, 2]) > 0.3)).any(axis=1)       # dropped direction moves m
        return np.where(unobservable, np.nan, m)

    def estimates(self, q, tau, theta=None, bias=None, planar=True) -> dict:
        tp = self.payload_torque(q, tau, theta, bias)
        out = {"wrench": self.mass_wrench(q, tp), "weight": self.mass_weight(q, tp)}
        if planar:
            out["weight, planar 2,4,6"] = self.mass_weight(q, tp, joints=(2, 4, 6))
        return out


KEYS = ("q", "qd", "tau", "tau_g", "push_active", "payload_mass_t", "load_mass_t", "kind",
        "calib_theta", "calib_bias")


def _episodes(data_dir, n):
    for path in sorted(glob.glob(os.path.join(data_dir, "shard_*.npz"))):
        z = np.load(path)
        if "calib_theta" not in z:
            raise SystemExit(f"{path} has no calibration (made before sim/calib.py): regenerate the data")
        for e in range(len(z["episode"])):
            yield {k: z[k][e] for k in KEYS}
            n -= 1
            if n <= 0:
                return


def causal_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean over the last n samples (fewer at the start) along axis 0."""
    c = np.cumsum(x, axis=0, dtype=float)
    out = c.copy()
    out[n:] = c[n:] - c[:-n]
    return out / np.minimum(np.arange(1, len(x) + 1), n).reshape((-1,) + (1,) * (x.ndim - 1))


def _rmse(errs, masks) -> float:
    """RMSE in grams over the masked samples of all episodes."""
    v = np.concatenate([e[mk] for e, mk in zip(errs, masks)]) if errs else np.zeros(0)
    v = v[np.isfinite(v)]
    return float(np.sqrt(np.mean(v ** 2)) * 1000) if len(v) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with shard_*.npz from sim.generate")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--stride", type=int, default=25, help="evaluate every stride-th logged sample")
    ap.add_argument("--rest-qd", type=float, default=0.003,
                    help="at rest: |qd| (smoothed over 20 samples) below this (rad/s) over the whole --avg window")
    ap.add_argument("--vision", type=int, default=int(VISION))
    ap.add_argument("--model", default=None, help="model.pt from train.pretrain (with a mass head)")
    ap.add_argument("--avg", type=int, default=100, help="static methods: average q, tau over this many samples")
    args = ap.parse_args()

    w = Weigher(vision=bool(args.vision))
    net, window, inputs = None, 1, "raw"
    if args.model:
        import torch

        from train.data import features
        from train.model import load_model
        net = load_model(args.model)
        if not net.mass_head:
            raise SystemExit(f"{args.model} has no mass head (trained with --mass-weight 0)")
        cfg = torch.load(args.model, map_location="cpu", weights_only=False)["config"]
        window, inputs = cfg["window"], cfg.get("inputs", "raw")

    rows = {"pour": {}, "other": {}}
    for ep in _episodes(args.data, args.episodes):
        t = np.arange(max(window, args.avg) - 1, len(ep["q"]), args.stride)
        t = t[~ep["push_active"][t].astype(bool)]
        if len(t) == 0:
            continue
        q, tau = causal_mean(ep["q"], args.avg)[t], causal_mean(ep["tau"], args.avg)[t]
        est = {}
        planar = str(ep["kind"]) == "pour"              # the planar variant only for the planar pour motion
        for name, m in w.estimates(q, tau, planar=planar).items():
            est[(name, "nominal")] = (m, ep["payload_mass_t"][t])     # the nominal arm has no hand
        for name, m in w.estimates(q, tau, ep["calib_theta"], ep["calib_bias"], planar=planar).items():
            est[(name, "calibrated")] = (m, ep["load_mass_t"][t])
        if net is not None:
            x = features(ep["q"], ep["qd"], ep["tau"], ep["tau_g"] if inputs == "residual" else None)
            xw = np.stack([x[k - window + 1:k + 1].T for k in t])
            with torch.no_grad():
                m = np.concatenate([net(torch.as_tensor(xw[i:i + 4096]))[2].numpy()
                                    for i in range(0, len(xw), 4096)])
            est[("TCN", inputs)] = (m, ep["load_mass_t"][t])
        speed = np.abs(causal_mean(ep["qd"], 20)).max(axis=1)
        rest = maximum_filter1d(speed, args.avg, origin=(args.avg - 1) // 2)[t] < args.rest_qd
        ref = np.flatnonzero(rest)[:1]                  # first sample at rest: the tare for changes in mass
        group = rows["pour" if str(ep["kind"]) == "pour" else "other"]
        for key, (m, true) in est.items():
            true = true.astype(float)
            err = m - true
            if len(ref):
                d_err = (m - m[ref[0]]) - (true - true[ref[0]])
            else:
                d_err = np.full_like(err, np.nan)
            group.setdefault(key, []).append((err, d_err, rest))

    for group, res in rows.items():
        if not res:
            continue
        items = next(iter(res.values()))
        n_rest = sum(int(r.sum()) for _, _, r in items)
        n_all = sum(len(r) for _, _, r in items)
        print(f"\n{group} episodes: {len(items)}   samples: {n_rest} at rest, {n_all - n_rest} moving "
              f"(no push acting)   RMSE in grams")
        print(f"{'method':22s} {'model':11s} {'abs, rest':>10s} {'abs, moving':>12s} {'change, rest':>13s} "
              f"{'change, moving':>15s} {'valid':>6s}")
        for (name, model), lst in res.items():
            errs, d_errs, rests = zip(*lst)
            cols = [_rmse(errs, rests), _rmse(errs, [~r for r in rests]),
                    _rmse(d_errs, rests), _rmse(d_errs, [~r for r in rests])]
            valid = np.mean(np.concatenate([np.isfinite(e) for e in errs]))
            print(f"{name:22s} {model:11s} {cols[0]:10.1f} {cols[1]:12.1f} {cols[2]:13.1f} {cols[3]:15.1f} "
                  f"{valid:6.0%}")


if __name__ == "__main__":
    main()

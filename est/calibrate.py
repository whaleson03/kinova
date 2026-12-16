"""Static gravity calibration of the real arm with the hand on the flange (model in sim/calib.py).

1. Poses to visit, checked against the table and self-collision, in an order with short moves:

       python -m est.calibrate poses --n 40 --out calib_poses.csv

   One pose per line, joint angles in degrees (Kortex convention). The hand is not in the collision model:
   the flange is kept above --min-flange-z, so watch the first run.

2. On the robot (your Kortex script): move to each pose, wait about 1 s for the arm to settle, then average
   the joint positions and torques over about 1 s. Keep the fingers in the posture used for grasping, and
   hold nothing. Save q (N, 7) in radians and tau (N, 7) in N m as an .npz.

3. Fit the gravity parameters and torque sensor offsets:

       python -m est.calibrate fit --samples calib_samples.npz --out calib.npz

   It prints the fit residual and a leave-out check (fit on 3/4 of the poses, error on the rest).
   est.weigh and the residual network inputs use g(q) = Y(q) theta + bias from calib.npz.
"""
from __future__ import annotations

import argparse

import numpy as np

from sim.calib import Gravity, calibration_poses, fit
from sim.model import VISION


def _order(q: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Greedy nearest-neighbour order (largest joint move as the distance)."""
    left, out, cur = list(range(len(q))), [], start
    while left:
        i = min(left, key=lambda k: np.abs(q[k] - cur).max())
        out.append(i)
        left.remove(i)
        cur = q[i]
    return q[out]


def poses(args) -> None:
    from sim.safety import Checker
    from sim.trajectories import HOME

    rng = np.random.default_rng(args.seed)
    grav = Gravity(vision=bool(args.vision))
    check = Checker(vision=bool(args.vision), min_flange_z=args.min_flange_z)
    cand = calibration_poses(rng, 20 * args.n, grav, z_min=args.min_flange_z - 0.1)
    cand = np.array([q for q in cand if check.check(q[None])["ok"]])
    q = _order(cand[:2 * args.n], HOME)
    # keep poses reachable from the previous one by a straight joint-space move that passes the check
    kept, cur = [], HOME
    for p in q:
        path = cur + np.linspace(0, 1, 30)[:, None] * (p - cur)
        if check.check(path)["ok"]:
            kept.append(p)
            cur = p
        if len(kept) == args.n:
            break
    kept = np.array(kept)
    np.savetxt(args.out, np.degrees(kept), fmt="%.3f", delimiter=",",
               header="joint_1,...,joint_7 (deg); start from Home, visit in this order", comments="# ")
    print(f"{len(kept)} poses -> {args.out}")


def fit_cmd(args) -> None:
    z = np.load(args.samples)
    q, tau = np.asarray(z["q"], float), np.asarray(z["tau"], float)
    grav = Gravity(vision=bool(args.vision))
    theta, bias = fit(grav.regressor(q), tau, grav.theta_nom)
    res = tau - grav.torque(q, theta, bias)
    res_nom = tau - grav.torque(q)
    print("RMS residual per joint (N m), calibrated:", np.sqrt((res ** 2).mean(0)).round(3))
    print("                         nominal model:   ", np.sqrt((res_nom ** 2).mean(0)).round(3))
    print("sensor offsets (N m):", bias.round(3))
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(q))
    k = len(q) * 3 // 4
    th2, b2 = fit(grav.regressor(q[idx[:k]]), tau[idx[:k]], grav.theta_nom)
    held = tau[idx[k:]] - grav.torque(q[idx[k:]], th2, b2)
    print(f"held-out poses ({len(q) - k}): RMS error per joint (N m):", np.sqrt((held ** 2).mean(0)).round(3))
    np.savez(args.out, theta=theta, bias=bias, vision=args.vision)
    print("->", args.out)


def load(path: str):
    """theta, bias from a calib.npz written by `fit`."""
    z = np.load(path)
    return z["theta"], z["bias"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("poses", help="write calibration poses")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--min-flange-z", type=float, default=0.30, help="m above the table (room for the hand)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--vision", type=int, default=int(VISION))
    a.add_argument("--out", default="calib_poses.csv")
    b = sub.add_parser("fit", help="fit the gravity model to recorded static samples")
    b.add_argument("--samples", required=True, help=".npz with q (N, 7) rad and tau (N, 7) N m")
    b.add_argument("--vision", type=int, default=int(VISION))
    b.add_argument("--out", default="calib.npz")
    args = ap.parse_args()
    poses(args) if args.cmd == "poses" else fit_cmd(args)


if __name__ == "__main__":
    main()

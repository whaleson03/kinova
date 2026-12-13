"""Joint-space reference trajectories, shared by the simulator and the real arm.

Two kinds, both starting and ending at rest at their centre pose:
  * "fourier": band-limited Fourier-series excitation (the usual choice for dynamic identification),
    faded in and out with a quintic window;
  * "ptp": point-to-point quintic moves between random poses with holds in between (static holds
    are what payload weighing needs).

Every trajectory is scaled joint by joint to stay inside position, velocity and acceleration limits.
`python -m sim.trajectories` makes a set for the real arm and checks it with sim.safety.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from sim.model import VISION, DT, HOME, NJ, POS_LIMIT


def _arr(*v):
    return field(default_factory=lambda: np.array(v, dtype=float))


@dataclass
class Limits:
    """Conservative limits for the real arm (Kortex defaults allow more)."""
    vel: np.ndarray = _arr(0.6, 0.6, 0.6, 0.6, 0.8, 0.8, 0.8)        # rad/s
    acc: np.ndarray = _arr(1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0)        # rad/s^2
    pos_margin: float = 0.15                                          # rad from the position limits
    centre_range: np.ndarray = _arr(0.5, 0.35, 0.5, 0.35, 0.8, 0.5, 1.0)  # centre = HOME +- this
    amp: np.ndarray = _arr(0.6, 0.4, 0.6, 0.4, 1.0, 0.6, 1.2)        # excursion around the centre


def quintic(x):
    """Smoothstep s(x) = 10x^3 - 15x^4 + 6x^5 on [0, 1] and its first two derivatives (in x)."""
    x = np.clip(x, 0.0, 1.0)
    s = x ** 3 * (10 - 15 * x + 6 * x ** 2)
    ds = 30 * x ** 2 * (1 - x) ** 2
    dds = 60 * x * (1 - x) * (1 - 2 * x)
    return s, ds, dds


def window(t, T, ramp):
    """Fade-in / fade-out window w(t) (and derivatives): 0 at both ends with zero slope and curvature."""
    a, da, dda = quintic(t / ramp)
    b, db, ddb = quintic((T - t) / ramp)
    da, dda = da / ramp, dda / ramp ** 2
    db, ddb = -db / ramp, ddb / ramp ** 2
    return a * b, da * b + a * db, dda * b + 2 * da * db + a * ddb


def _bounds(centre, lim: Limits):
    lo = np.where(np.isfinite(POS_LIMIT), -POS_LIMIT + lim.pos_margin, -np.inf)
    hi = np.where(np.isfinite(POS_LIMIT), POS_LIMIT - lim.pos_margin, np.inf)
    up = np.minimum(lim.amp, hi - centre)      # allowed excursion above / below the centre
    down = np.minimum(lim.amp, centre - lo)
    return np.maximum(up, 0.0), np.maximum(down, 0.0)


def sample_centre(rng, lim: Limits):
    c = HOME + rng.uniform(-1, 1, NJ) * lim.centre_range
    lo = np.where(np.isfinite(POS_LIMIT), -POS_LIMIT + lim.pos_margin + 0.1, -np.inf)
    hi = np.where(np.isfinite(POS_LIMIT), POS_LIMIT - lim.pos_margin - 0.1, np.inf)
    return np.clip(c, lo, hi)


def fourier(rng, T, centre, lim: Limits, speed=1.0, f0=None, n_harm=5, ramp=2.0, dt=DT):
    """Fourier excitation q = centre + w(t) * sum_l a_l sin(l w0 t) + b_l cos(l w0 t), scaled into limits."""
    t = np.arange(int(round(T / dt)) + 1) * dt
    f0 = rng.uniform(0.05, 0.15) if f0 is None else f0
    w0 = 2 * np.pi * f0
    l = np.arange(1, n_harm + 1)
    a = rng.normal(size=(NJ, n_harm)) / l
    b = rng.normal(size=(NJ, n_harm)) / l
    ph = np.outer(t, l * w0)                                     # (T, L)
    s, c = np.sin(ph), np.cos(ph)
    d0 = s @ a.T + c @ b.T                                       # (T, NJ)
    d1 = (c * (l * w0)) @ a.T - (s * (l * w0)) @ b.T
    d2 = -(s * (l * w0) ** 2) @ a.T - (c * (l * w0) ** 2) @ b.T
    w, dw, ddw = (x[:, None] for x in window(t, T, ramp))
    p, v, acc = w * d0, dw * d0 + w * d1, ddw * d0 + 2 * dw * d1 + w * d2
    up, down = _bounds(centre, lim)
    activity = rng.uniform(0.3, 1.0, NJ)                          # not every joint at its limit at once
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.nanmin(np.stack([
            up / np.maximum(p.max(0), 1e-9),
            down / np.maximum(-p.min(0), 1e-9),
            speed * lim.vel / np.abs(v).max(0),
            speed * lim.acc / np.abs(acc).max(0),
        ]), axis=0) * activity
    return t, centre + k * p, k * v, k * acc


def ptp(rng, T, centre, lim: Limits, speed=1.0, hold=(1.0, 3.0), dt=DT):
    """Quintic point-to-point moves between random poses (within the excursion bounds) with holds,
    starting with a hold at the centre and ending back at the centre with a hold."""
    up, down = _bounds(centre, lim)
    vmax, amax = speed * lim.vel, speed * lim.acc

    def duration(delta):  # quintic: peak velocity 15/8 d/D, peak acceleration 10/sqrt(3) d/D^2
        return max(np.max(15 / 8 * np.abs(delta) / vmax),
                   np.max(np.sqrt(10 / np.sqrt(3) * np.abs(delta) / amax)), 0.5)

    segs, cur, t0 = [], centre.copy(), rng.uniform(*hold)
    while True:
        target = centre + rng.uniform(-down, up)
        D, h = duration(target - cur), rng.uniform(*hold)
        if t0 + D + h + duration(centre - target) + hold[0] > T:
            break
        segs.append((t0, cur, target, D))
        t0, cur = t0 + D + h, target
    if segs:
        segs.append((t0, cur, centre.copy(), duration(centre - cur)))

    n = int(round(T / dt)) + 1
    t = np.arange(n) * dt
    q, qd, qdd = np.tile(centre, (n, 1)), np.zeros((n, NJ)), np.zeros((n, NJ))
    for ts, a, b, D in segs:
        i0, i1 = int(np.floor(ts / dt)), min(int(np.ceil((ts + D) / dt)), n - 1)
        x = (t[i0:i1 + 1] - ts) / D
        s, ds, dds = quintic(x)
        q[i0:i1 + 1] = a + s[:, None] * (b - a)
        qd[i0:i1 + 1] = ds[:, None] * (b - a) / D
        qdd[i0:i1 + 1] = dds[:, None] * (b - a) / D ** 2
        q[i1 + 1:], qd[i1 + 1:], qdd[i1 + 1:] = b, 0.0, 0.0
    return t, q, qd, qdd


def sample(rng, T, lim: Limits | None = None, kind=None, speed=None, centre=None, dt=DT):
    lim = lim or Limits()
    kind = kind or rng.choice(["fourier", "ptp"], p=[0.6, 0.4])
    speed = rng.uniform(0.3, 1.0) if speed is None else speed
    centre = sample_centre(rng, lim) if centre is None else centre
    fn = fourier if kind == "fourier" else ptp
    t, q, qd, qdd = fn(rng, T, centre, lim, speed=speed, dt=dt)
    return dict(t=t, q=q, qd=qd, qdd=qdd, kind=kind, speed=speed, centre=centre)


def summarize(tr, lim: Limits):
    return dict(
        kind=str(tr["kind"]), duration=float(tr["t"][-1]), speed=float(tr["speed"]),
        max_qd_ratio=float(np.max(np.abs(tr["qd"]).max(0) / lim.vel)),
        max_qdd_ratio=float(np.max(np.abs(tr["qdd"]).max(0) / lim.acc)),
        start_end_rest=bool(np.abs(tr["qd"][[0, -1]]).max() < 1e-9),
    )


def main() -> None:
    from sim import safety

    ap = argparse.ArgumentParser(description="Make a set of reference trajectories for the real arm.")
    ap.add_argument("--n", type=int, default=12, help="number of trajectories")
    ap.add_argument("--T", type=float, default=30.0, help="duration of each trajectory (s)")
    ap.add_argument("--kind", choices=["fourier", "ptp", "mixed"], default="mixed")
    ap.add_argument("--speed", type=float, default=0.6, help="fraction of the velocity/acceleration limits")
    ap.add_argument("--vision", type=int, default=int(VISION), help="1: wrist vision module (default, this arm); 0: none")
    ap.add_argument("--table-z", type=float, default=0.0, help="table height relative to the robot base (m)")
    ap.add_argument("--payload-clearance", type=int, default=1, help="also keep a hanging bag clear of the table")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="trajs/real_set.npz")
    args = ap.parse_args()

    lim = Limits()
    rng = np.random.default_rng(args.seed)
    checker = safety.Checker(vision=bool(args.vision), table_z=args.table_z, bag=bool(args.payload_clearance))
    trajs, info, tries = [], [], 0
    while len(trajs) < args.n:
        tries += 1
        kind = None if args.kind == "mixed" else args.kind
        if args.kind == "mixed":
            kind = "fourier" if len(trajs) % 2 == 0 else "ptp"
        tr = sample(rng, args.T, lim, kind=kind, speed=args.speed)
        rep = checker.check(tr["q"][:: int(0.02 / DT)])
        if not rep["ok"]:
            continue
        s = summarize(tr, lim) | rep
        trajs.append(tr)
        info.append(s)
        print(f"[{len(trajs):2d}] {s['kind']:7s} T={s['duration']:.0f}s  |qd|max={s['max_qd_ratio']:.2f}xlim  "
              f"|qdd|max={s['max_qdd_ratio']:.2f}xlim  table={s['min_table_dist']*100:.1f}cm  "
              f"self={s['min_self_dist']*100:.1f}cm  flange z>={s['min_flange_z']:.2f}m")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, t=trajs[0]["t"], q=np.stack([x["q"] for x in trajs]), qd=np.stack([x["qd"] for x in trajs]),
        qdd=np.stack([x["qdd"] for x in trajs]), centre=np.stack([x["centre"] for x in trajs]),
        kind=np.array([x["kind"] for x in trajs]), dt=DT,
        info=json.dumps(dict(args=vars(args), limits={k: np.asarray(v).tolist() for k, v in asdict(lim).items()},
                             trajectories=info, rejected=tries - len(trajs))))
    print(f"saved {len(trajs)} trajectories ({tries - len(trajs)} rejected by the safety check) -> {out}")


if __name__ == "__main__":
    main()

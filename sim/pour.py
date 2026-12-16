"""Pouring episodes: the hand on the flange holds a container, carries it upright to a pour pose, then
tilts it about its spout while the contents flow out. Used to train the estimator on a payload whose
mass and centre of mass change, and to test the static weighing methods in est/weigh.py.

Geometry, in the flange frame (= frame of the `payload` and `contents` bodies, see sim/model.py):
  container axis a: bottom -> top, close to flange +y. With q7 = HOME[6] the flange y axis is vertical
      when the tool points forward (as at HOME), so the container stands upright.
  bottom centre b, height H, radius R. The pour direction e is flange +z made orthogonal to a (away
      from the palm), and the spout is the rim point s = b + H a + R e.

Motion (all poses are "planar": q3 = pi, q5 = 0, q7 fixed, so the axes of joints 2, 4 and 6 are parallel
and horizontal and the arm moves in a vertical plane):
  * transport: joint-space quintic between two upright planar poses. In a planar pose the container's
    tilt is a fixed linear combination of q2, q4, q6, so the whole move keeps it upright.
  * pour: rotation about the spout, which stays fixed in space, using joints 2, 4 and 6 only (numerical
    IK at every millisecond). The tilt follows a random sequence of quintic segments with holds, like a
    closed-loop pour that keeps adjusting the tilt.

Contents (a heuristic with randomized parameters, not a fluid simulation):
  * flow starts above an onset tilt that falls as the container fills,
        th_on(f) = th_empty - (th_empty - th_full) f        (f: fill fraction of the capacity)
  * flow rate k (th - th_on)^n kg/s, times a non-negative noisy factor (granular media pour in bursts);
  * centre of mass: a cylinder with a level free surface tilted by th has its contents' centre shifted
    towards the low side by R^2 tan(th) / (4 h) and up the axis by R^2 tan^2(th) / (8 h) (h: fill height).
    Both shifts are scaled by kappa (rice has a slope, not a level surface) and clipped to the container.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.interpolate import CubicSpline

from sim import trajectories as tj
from sim.model import DT, HOME, NJ, POS_LIMIT, ids

PLANAR = np.array([1, 3, 5])          # indices of joints 2, 4, 6
G = 9.81

# Parameters that every episode stores (zeros for episodes without pouring), so dataset shards stack.
POUR_KEYS = dict(
    is_pour=0.0, hand_mass=0.0, hand_com=np.zeros(3), cup_mass=0.0, rigid_mass=0.0, contents_mass0=0.0,
    capacity=1.0, radius=0.0, height=0.0, kappa=0.0,
    th_full=0.0, th_empty=0.0, flow_k=0.0, flow_n=1.0, burst=0.0, burst_tau=0.1,
    axis=np.zeros(3), bottom=np.zeros(3), pour_dir=np.zeros(3), spout=np.zeros(3),
    spout_world=np.zeros(3), tilt_max=0.0,
)


def _unit(v):
    return v / np.linalg.norm(v)


def _rot(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    k = _unit(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def sample_container(rng) -> dict:
    """Container, grasp and contents parameters (flange frame, metres, kilograms, radians)."""
    R = rng.uniform(0.025, 0.045)
    H = rng.uniform(0.10, 0.22)
    d_palm = rng.uniform(0.08, 0.12)              # palm surface, distance from the flange along its z axis
    below = rng.uniform(0.02, 0.08)               # length of container below the grasp centre
    beta = rng.uniform(-0.6, 0.6)                 # angle of the container axis from flange +y (grasp)
    a = _unit(np.array([0.0, np.cos(beta), np.sin(beta)]))
    e = _unit(np.array([0.0, 0.0, 1.0]) - a[2] * a)
    b = np.array([0.0, 0.0, d_palm + R]) - below * a
    spout = b + H * a + R * e
    capacity = rng.uniform(0.25, 0.8)              # kg when full
    fill0 = rng.uniform(0.25, 0.95)
    # hand + adapter plate (part of the arm after the calibration in sim/calib.py) and the empty container
    hand_mass = rng.uniform(0.45, 0.65)
    hand_com = np.array([rng.uniform(-0.01, 0.01), rng.uniform(-0.01, 0.01), rng.uniform(0.05, 0.09)])
    cup_mass = rng.uniform(0.03, 0.35)
    cup_com = b + rng.uniform(0.35, 0.5) * H * a
    rigid_mass = hand_mass + cup_mass
    return dict(
        radius=R, height=H, axis=a, pour_dir=e, bottom=b, spout=spout, capacity=capacity,
        contents_mass0=capacity * fill0,
        hand_mass=hand_mass, hand_com=hand_com, cup_mass=cup_mass,
        # hand + adapter + empty container, rigidly attached to the flange (the `payload` body)
        rigid_mass=rigid_mass,
        rigid_com=(hand_mass * hand_com + cup_mass * cup_com) / rigid_mass,
        rigid_gyr=rng.uniform(0.03, 0.06, 3),      # radii of gyration (m)
        kappa=rng.uniform(0.5, 1.2),
        th_full=np.radians(rng.uniform(15, 45)),
        th_empty=np.radians(rng.uniform(95, 130)),
        flow_k=rng.uniform(0.15, 1.2),             # kg/s at 1 rad above onset (n = 1)
        flow_n=rng.uniform(1.0, 1.8),
        burst=rng.uniform(0.0, 0.6),               # 0: water-like steady flow, larger: rice-like bursts
        burst_tau=rng.uniform(0.05, 0.3),
    )


class Contents:
    """Mass and centre of mass of the contents while the container tilts (see the module docstring)."""

    def __init__(self, c: dict, rng, n_steps: int):
        self.c = c
        self.mass = c["contents_mass0"]
        # Ornstein-Uhlenbeck noise for the burst factor, precomputed for reproducibility
        a = np.exp(-DT / c["burst_tau"])
        w = rng.normal(size=n_steps) * np.sqrt(1 - a * a)
        x = np.empty(n_steps)
        acc = rng.normal()
        for i in range(n_steps):
            acc = a * acc + w[i]
            x[i] = acc
        self.factor = np.maximum(0.0, 1.0 + c["burst"] * x)
        self.rate = 0.0

    def tilt(self, R_flange: np.ndarray) -> float:
        """Angle between the container axis and the vertical."""
        return float(np.arccos(np.clip((R_flange @ self.c["axis"])[2], -1.0, 1.0)))

    def step(self, th: float, k: int) -> None:
        c = self.c
        f = self.mass / c["capacity"]
        th_on = c["th_empty"] - (c["th_empty"] - c["th_full"]) * f
        self.rate = c["flow_k"] * max(th - th_on, 0.0) ** c["flow_n"] * self.factor[k] if self.mass > 0 else 0.0
        self.mass = max(self.mass - self.rate * DT, 0.0)

    def com(self, th: float) -> np.ndarray:
        """Centre of mass of the contents in the flange frame."""
        c = self.c
        R, H = c["radius"], c["height"]
        h = max(0.9 * H * self.mass / c["capacity"], 1e-3)        # fill height (capacity fills 90% of H)
        t = np.tan(min(th, np.radians(80)))
        lateral = min(c["kappa"] * R * R * t / (4 * h), 0.9 * R)
        axial = min(h / 2 + c["kappa"] * R * R * t * t / (8 * h), H)
        return c["bottom"] + axial * c["axis"] + lateral * c["pour_dir"]


def set_container_sites(m: mujoco.MjModel, c: dict) -> None:
    """Put the spout and container-axis sites of the model where the container is (for viewing, IK)."""
    i = ids(m)
    m.site_pos[i["spout"]] = c["spout"]
    m.site_pos[i["container_top"]] = c["bottom"] + c["height"] * c["axis"]
    m.site_pos[i["container_bottom"]] = c["bottom"]


class PourPlanner:
    """Inverse kinematics for upright poses and spout-centred tilts (joints 2, 4, 6 only)."""

    def __init__(self, m: mujoco.MjModel):
        self.m = m
        self.d = mujoco.MjData(m)
        self.ids = ids(m)
        self.jacp = np.zeros((3, m.nv))
        self.jacr = np.zeros((3, m.nv))
        self.damp_eye = np.eye(len(PLANAR))
        self.lo = np.where(np.isfinite(POS_LIMIT), -POS_LIMIT + 0.15, -np.inf)
        self.hi = np.where(np.isfinite(POS_LIMIT), POS_LIMIT - 0.15, np.inf)

    def set_container(self, c: dict) -> None:
        set_container_sites(self.m, c)
        self.axis, self.pour_dir = c["axis"], c["pour_dir"]

    def fk(self, q):
        d = self.d
        d.qpos[:] = q
        mujoco.mj_kinematics(self.m, d)
        s = self.ids["spout"]
        return d.site_xpos[s].copy(), d.site_xmat[s].reshape(3, 3).copy()

    def plane_normal(self, q) -> np.ndarray:
        self.fk(q)
        return self.d.xaxis[self.m.joint("joint_2").id].copy()

    def ik(self, q0, p_t, R_t, iters=30, step_tol=1e-9, err_tol=1e-4, damping=1e-10):
        """Move joints 2, 4, 6 so that the spout site reaches position p_t and orientation R_t (least squares;
        Newton steps until they vanish, so that solutions along a path are smooth). ok: error < err_tol."""
        m, d, s = self.m, self.d, self.ids["spout"]
        q = q0.copy()
        dofs = PLANAR
        err = np.full(6, np.inf)
        for _ in range(iters):
            d.qpos[:] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, R = d.site_xpos[s], d.site_xmat[s].reshape(3, 3)
            Re = R_t @ R.T
            err = np.concatenate([p_t - p, 0.5 * np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0],
                                                           Re[1, 0] - Re[0, 1]])])
            mujoco.mj_jacSite(m, d, self.jacp, self.jacr, s)
            J = np.vstack([self.jacp[:, dofs], self.jacr[:, dofs]])
            dq = np.linalg.solve(J.T @ J + self.damp_eye * damping, J.T @ err)
            q[dofs] += dq
            if np.linalg.norm(dq) < step_tol:
                break
        return q, bool(np.linalg.norm(err) < err_tol)

    def within_limits(self, q) -> bool:
        return bool(np.all(q >= self.lo) and np.all(q <= self.hi))

    def upright_pose(self, rng, q1, reach, height, seed=None):
        """Planar pose with the container upright and the spout at (reach, height) in the pour plane."""
        q = HOME.copy() if seed is None else seed.copy()
        q[0], q[2], q[4], q[6] = q1, np.pi, 0.0, HOME[6]
        p, R = self.fk(q)
        n = self.plane_normal(q)
        a_w = R @ self.axis
        ang = np.arctan2(np.dot(np.cross(a_w, [0.0, 0.0, 1.0]), n), a_w[2])    # rotate a_w onto +z about n
        R_t = _rot(n, ang) @ R
        out = _unit(np.cross(n, [0.0, 0.0, 1.0]))                              # outward from the base,
        out = out if np.dot(out, p) > 0 else -out                              # in the pour plane
        r_now = np.dot(p, out)
        p_t = p + (reach - r_now) * out + (height - p[2]) * np.array([0.0, 0.0, 1.0])
        q, ok = self.ik(q, p_t, R_t)
        return q, ok and self.within_limits(q)

    def max_tilt(self, q_up, step=np.radians(5), cap=np.radians(135)) -> float:
        """Largest spout-centred tilt reachable from q_up within the joint limits (multiple of step)."""
        p0, R0 = self.fk(q_up)
        axis = _unit(np.cross(R0 @ self.axis, R0 @ self.pour_dir))
        q, th = q_up.copy(), 0.0
        while th + step <= cap + 1e-9:
            q, ok = self.ik(q, p0, _rot(axis, th + step) @ R0)
            if not ok or not self.within_limits(q):
                break
            th += step
        return th

    def tilt_path(self, q_up, thetas):
        """Joint positions for spout-centred tilts thetas (rad) starting from the upright pose q_up."""
        p0, R0 = self.fk(q_up)
        a_w = R0 @ self.axis
        e_w = R0 @ self.pour_dir
        axis = _unit(np.cross(a_w, e_w))
        qs = np.empty((len(thetas), NJ))
        q = q_up.copy()
        for i, th in enumerate(thetas):
            q, ok = self.ik(q, p0, _rot(axis, th) @ R0)
            if not ok or not self.within_limits(q):
                return None
            qs[i] = q
        return qs


def _segments_profile(segs, dt=DT):
    """Concatenate quintic segments (start, end, duration, hold after) into a sampled profile."""
    out = []
    for a, b, D, hold in segs:
        n = max(int(round(D / dt)), 1)
        s, _, _ = tj.quintic(np.arange(1, n + 1) / n)
        out.append(a + s * (b - a))
        out.append(np.full(int(round(hold / dt)), b))
    return np.concatenate(out) if out else np.zeros(0)


def _quintic_move(qa, qb, D, dt=DT):
    n = max(int(round(D / dt)), 1)
    x = np.arange(1, n + 1) / n
    s, ds, dds = tj.quintic(x)
    return (qa + s[:, None] * (qb - qa), ds[:, None] * (qb - qa) / D, dds[:, None] * (qb - qa) / D ** 2)


def _move_duration(delta, lim, speed):
    vmax, amax = speed * lim.vel, speed * lim.acc
    return max(np.max(15 / 8 * np.abs(delta) / vmax), np.max(np.sqrt(10 / np.sqrt(3) * np.abs(delta) / amax)), 0.5)


SEEDS = [np.array([0.0, q2, np.pi, q4, 0.0, q6, HOME[6]])
         for q2 in (-0.5, 0.0, 0.5, 1.0) for q4 in (-2.2, -1.5, -0.8) for q6 in (-1.5, -0.7, 0.0, 0.7, 1.5)]


def _best_upright(rng, planner, q1, reach, height, min_tilt, n_seeds=12, n_candidates=3):
    """Upright planar pose with the spout at (reach, height): of the first few that IK finds from random
    seeds, the one that allows the largest spout-centred tilt (at least min_tilt)."""
    best, found = None, 0
    for i in rng.permutation(len(SEEDS))[:n_seeds]:
        q, ok = planner.upright_pose(rng, q1, reach, height, seed=SEEDS[i])
        if not ok:
            continue
        if min_tilt <= 0:
            return q, 0.0
        found += 1
        t = planner.max_tilt(q)
        if t >= min_tilt and (best is None or t > best[1]):
            best = (q, t)
        if found >= n_candidates:
            break
    return best


def _tilt_motion(planner, q_pour, thetas, dt_ik, lim):
    """IK along the tilt profile at 1/dt_ik Hz, cubic spline in time, slowed down uniformly if a joint
    would exceed the velocity or acceleration limit. Returns q, qd, qdd sampled at DT, or None."""
    qs = planner.tilt_path(q_pour, thetas)
    if qs is None:
        return None
    t = np.arange(len(qs)) * dt_ik
    for _ in range(2):
        sp = CubicSpline(t, qs, axis=0, bc_type="clamped")
        tf = np.arange(int(round(t[-1] / DT)) + 1) * DT
        qd, qdd = sp(tf, 1), sp(tf, 2)
        k = max(1.0, np.max(np.abs(qd) / lim.vel), np.sqrt(np.max(np.abs(qdd) / lim.acc)))
        if k <= 1.0 + 1e-6:
            return sp(tf), qd, qdd
        t = t * k * 1.02
    return None


def sample_pour(rng, T: float, planner: PourPlanner, lim: tj.Limits | None = None, tries: int = 40):
    """One pouring episode: (trajectory dict like sim.trajectories.sample, container dict) or None."""
    lim = lim or tj.Limits()
    n_total = int(round(T / DT)) + 1
    dt_ik = 0.04                                   # IK at 25 Hz along the tilt, cubic spline in between
    for _ in range(tries):
        c = sample_container(rng)
        planner.set_container(c)
        speed = rng.uniform(0.3, 0.9)
        q1 = rng.uniform(-0.7, 0.7)
        best = _best_upright(rng, planner, q1, rng.uniform(0.6, 0.8), rng.uniform(0.15, 0.6), np.radians(45))
        if best is None:
            continue
        q_pour, th_cap = best
        # tilt profile: approach to just below the flow onset, a few adjustments that mostly tilt further
        # (a closed-loop pour), then back upright; quintic segments with holds
        th_on = c["th_empty"] - (c["th_empty"] - c["th_full"]) * c["contents_mass0"] / c["capacity"]
        if th_on > th_cap - np.radians(5) and rng.random() > 0.1:
            continue                                   # would not pour (keep 10% of such episodes)
        start = _best_upright(rng, planner, q1 + rng.uniform(-0.8, 0.8), rng.uniform(0.5, 0.75),
                              rng.uniform(0.25, 0.6), 0.0)
        if start is None:
            continue
        q_start = start[0]
        segs = []
        th = float(np.clip(th_on - np.radians(rng.uniform(3, 15)), np.radians(5), th_cap))
        segs.append((0.0, th, rng.uniform(0.8, 2.0), rng.uniform(0.0, 0.5)))
        for i in range(rng.integers(1, 4)):
            if i == 0:                                 # first adjustment: past the onset, flow starts
                nxt = th_on + np.radians(rng.uniform(2, 15))
            else:
                nxt = th + np.radians(rng.uniform(-5, 12))
            nxt = float(np.clip(nxt, 0.0, th_cap))
            segs.append((th, nxt, rng.uniform(0.4, 1.5), rng.uniform(0.2, 1.5)))
            th = nxt
        segs.append((th, 0.0, rng.uniform(0.8, 1.5), 0.0))
        tilt = _tilt_motion(planner, q_pour, np.concatenate([[0.0], _segments_profile(segs, dt_ik)]), dt_ik, lim)
        if tilt is None:
            continue
        hold0, hold1, hold2 = rng.uniform(0.2, 0.8), rng.uniform(0.0, 0.6), rng.uniform(0.2, 0.8)
        D1 = _move_duration(q_pour - q_start, lim, speed)
        if rng.random() < 0.3 or hold0 + D1 + hold1 + len(tilt[0]) * DT + hold2 > T - 0.3:
            q_start, D1 = q_pour.copy(), 0.0           # start at the pour pose (no transport)
        if hold0 + D1 + hold1 + len(tilt[0]) * DT + hold2 > T - 0.3:
            continue

        def hold(q, secs):
            n = int(round(secs / DT))
            return np.repeat(q[None], n, 0), np.zeros((n, NJ)), np.zeros((n, NJ))

        parts = [hold(q_start, hold0 + DT)]
        if D1 > 0:
            parts.append(_quintic_move(q_start, q_pour, D1))
        parts += [hold(q_pour, hold1), tilt, hold(q_pour, hold2)]
        n_sofar = sum(len(x[0]) for x in parts)
        D2 = D1                                       # same move back (when there is time)
        if D1 > 0 and n_sofar * DT + D2 + 0.3 < T:
            parts.append(_quintic_move(q_pour, q_start, D2))
        q, qd, qdd = (np.concatenate([x[i] for x in parts]) for i in range(3))
        if len(q) < n_total:
            pad = hold(q[-1], (n_total - len(q)) * DT)
            q, qd, qdd = np.concatenate([q, pad[0]]), np.concatenate([qd, pad[1]]), np.concatenate([qdd, pad[2]])
        q, qd, qdd = q[:n_total], qd[:n_total], qdd[:n_total]
        thetas = _segments_profile(segs, dt_ik)
        p0, _ = planner.fk(q_pour)
        c.update(spout_world=p0, tilt_max=float(np.max(thetas)))
        t = np.arange(n_total) * DT
        return dict(t=t, q=q, qd=qd, qdd=qdd, kind="pour", speed=speed, centre=q_pour), c
    return None


def pour_params(c: dict | None) -> dict:
    """Fixed-size pour parameters for saving (POUR_KEYS; zeros when the episode has no pouring)."""
    out = {}
    for k, default in POUR_KEYS.items():
        if c is None:
            out[k] = np.asarray(default, dtype=np.float32)
        elif k == "is_pour":
            out[k] = np.float32(1.0)
        else:
            out[k] = np.asarray(c.get(k, default), dtype=np.float32)
    return out

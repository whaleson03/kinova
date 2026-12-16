"""Static gravity model of the Gen3, linear in its inertial parameters, and the calibration that fits it to
joint torques measured at rest.

    g(q) = Y(q) theta + b          (joint torques that hold the arm still in pose q, N m)

theta: for each of the 7 moving links its mass m_i and first moment h_i = m_i c_i (c_i: centre of mass in
the link frame): 28 numbers. Anything rigidly attached to the bracelet, such as the hand, adds to the last
link's m and h, so a calibration done with the hand on the flange makes the hand part of the arm.
b: offsets of the 7 torque sensors.

The fitted model gives each joint its own copy of theta (theta has shape (7, 28)): a torque sensor whose
gain is off by a few percent then reads (1 + s_j) Y_j theta, which one shared theta cannot match (about
0.1 N m of error on joints 2 and 4 at +-3 %, i.e. about 30 g of weighing error), but a per-joint copy can.
The load being weighed is still read with that gain; only a known reference mass would calibrate it.

Calibration on the real arm: hold the arm still at about 40 poses with the hand on (fingers in the posture
used later, nothing grasped), average the joint torques over about a second at each pose, and call `fit`.
Gravity torques determine only some combinations of the 28 parameters; `fit` keeps the others at their
nominal values, which does not change g(q) at any pose.

For training data, `emulate` repeats this for every simulated episode with that episode's randomized arm
and torque sensor errors, so the network sees the same calibrated gravity model it will get on the real
arm. Everything here is plain numpy over batches of poses (forward kinematics of the serial chain), so a
whole episode is evaluated at once.
"""
from __future__ import annotations

import numpy as np

from sim.model import FLANGE_POS, FLANGE_QUAT, LINKS, NJ, POS_LIMIT, VISION, build_model

N_THETA = 4 * NJ


def _quat_mat(qw):
    w, x, y, z = qw
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Gravity:
    """Kinematics and the gravity regressor Y(q) of the arm, for batches of poses q (T, 7)."""

    def __init__(self, vision: bool = VISION):
        m = build_model(vision=vision)
        body = [m.body(n).id for n in LINKS]
        for i, b in enumerate(body):
            assert m.body_parentid[b] == (body[i - 1] if i else 1), "LINKS must be a chain on base_link"
            assert m.jnt_bodyid[m.body_jntadr[b]] == b and np.allclose(m.jnt_pos[m.body_jntadr[b]], 0)
            assert np.allclose(m.jnt_axis[m.body_jntadr[b]], [0, 0, 1])
        assert np.allclose(m.body_pos[1], 0) and np.allclose(m.body_quat[1], [1, 0, 0, 0])
        self.pos = m.body_pos[body].copy()                        # link origin in the parent frame
        self.rot = np.stack([_quat_mat(m.body_quat[b]) for b in body])
        self.g0 = m.opt.gravity.copy()
        self.theta_nom = np.concatenate([np.r_[m.body_mass[b], m.body_mass[b] * m.body_ipos[b]] for b in body])
        self.mass_nom = m.body_mass[body].copy()
        self.ipos_nom = m.body_ipos[body].copy()
        self.flange_rot = _quat_mat(FLANGE_QUAT)                  # flange (payload) frame in the bracelet frame

    def fk(self, q):
        """Link frames: rotations (T, 7, 3, 3) and origins (T, 7, 3). Link i's origin is on joint i+1's axis,
        which is the frame's z axis."""
        q = np.atleast_2d(q)
        T = len(q)
        R, p = np.empty((T, NJ, 3, 3)), np.empty((T, NJ, 3))
        Rp, pp = np.broadcast_to(np.eye(3), (T, 3, 3)), np.zeros((T, 3))
        c, s = np.cos(q), np.sin(q)
        Rz = np.zeros((T, 3, 3))
        Rz[:, 2, 2] = 1.0
        for i in range(NJ):
            p[:, i] = pp + Rp @ self.pos[i]
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c[:, i], -s[:, i], s[:, i], c[:, i]
            R[:, i] = Rp @ self.rot[i] @ Rz
            Rp, pp = R[:, i], p[:, i]
        return R, p

    def flange(self, q):
        """Flange frame: rotation (T, 3, 3) and position (T, 3)."""
        R, p = self.fk(q)
        return R[:, -1] @ self.flange_rot, p[:, -1] + R[:, -1] @ FLANGE_POS

    def axes(self, q):
        """Joint axes (T, 7, 3) and points on them (T, 7, 3), world frame."""
        R, p = self.fk(q)
        return R[:, :, :, 2], p

    def regressor(self, q) -> np.ndarray:
        """Y (T, 7, 28) with g(q) = Y theta (no sensor offsets)."""
        R, p = self.fk(q)
        ga = np.cross(self.g0, R[:, :, :, 2])                     # g0 x a_j  (T, 7, 3)
        Y = np.zeros((len(R), NJ, NJ, 4))
        for j in range(NJ):
            for i in range(j, NJ):                                # links moved by joint j
                # holding torque of a weight at c = p_i + R_i c_i about axis j:  -a_j . ((c - p_j) x m g0)
                Y[:, j, i, 0] = -np.einsum("tk,tk->t", p[:, i] - p[:, j], ga[:, j])
                Y[:, j, i, 1:] = -np.einsum("tkl,tk->tl", R[:, i], ga[:, j])
        return Y.reshape(len(R), NJ, N_THETA)

    def torque(self, q, theta=None, bias=None) -> np.ndarray:
        """g(q) (T, 7) for parameters theta (28,) or one copy per joint (7, 28) (default nominal) and sensor
        offsets bias (default 0)."""
        theta = self.theta_nom if theta is None else np.asarray(theta)
        Y = self.regressor(q)
        g = Y @ theta if theta.ndim == 1 else np.einsum("tjk,jk->tj", Y, theta)
        return g if bias is None else g + bias

    def theta_for(self, mass_scale, com_offset, hand_mass=0.0, hand_com=(0.0, 0.0, 0.0)) -> np.ndarray:
        """theta of an arm randomized as in sim/episode.py, with a rigid hand (mass, centre of mass in the
        flange frame) on the flange."""
        mass = self.mass_nom * np.asarray(mass_scale)
        h = mass[:, None] * (self.ipos_nom + np.asarray(com_offset))
        mass[-1] += hand_mass
        h[-1] += hand_mass * (FLANGE_POS + self.flange_rot @ np.asarray(hand_com))
        return np.concatenate([mass[:, None], h], axis=1).reshape(-1)


def calibration_poses(rng, n: int, grav: Gravity, z_min: float = 0.15) -> np.ndarray:
    """n random static poses within the joint limits with the elbow and wrist above the table (z_min) and
    the flange at least 0.1 m higher (room for the hand)."""
    lim = np.where(np.isfinite(POS_LIMIT), POS_LIMIT - 0.2, np.pi)
    out = np.zeros((0, NJ))
    while len(out) < n:
        q = rng.uniform(-lim, lim, (4 * n, NJ))
        R, p = grav.fk(q)
        flange = p[:, -1] + R[:, -1] @ FLANGE_POS
        ok = (p[:, 2:, 2].min(axis=1) > z_min) & (flange[:, 2] > z_min + 0.1)
        out = np.concatenate([out, q[ok]])
    return out[:n]


def fit(Y: np.ndarray, tau: np.ndarray, theta0: np.ndarray, rcond: float = 1e-6):
    """Least-squares parameters theta (7, 28), one copy per joint, and sensor offsets b (7,) from static
    samples (Y (N, 7, 28), tau (N, 7)). Directions of theta that a joint's gravity torque does not determine
    stay at theta0."""
    theta, bias = np.tile(theta0, (NJ, 1)), np.zeros(NJ)
    for j in range(NJ):
        A = np.concatenate([Y[:, j], np.ones((len(Y), 1))], axis=1)
        x = np.linalg.lstsq(A, tau[:, j] - Y[:, j] @ theta0, rcond=rcond)[0]
        theta[j] += x[:N_THETA]
        bias[j] = x[N_THETA]
    return theta, bias


def emulate(rng, p: dict, grav: Gravity, n_poses: int = 40, n_avg: int = 200):
    """The calibration the real arm would get, for the simulated episode with parameters p: static torques
    of the randomized arm (with the hand, for pouring episodes) at random poses, read through the episode's
    torque sensor model (scale, offset, noise averaged over n_avg samples), then `fit`.
    Returns theta (7, 28) and sensor offsets (7,)."""
    pour = p.get("pour")
    hand_m, hand_c = (pour["hand_mass"], pour["hand_com"]) if pour is not None else (0.0, np.zeros(3))
    theta_true = grav.theta_for(p["mass_scale"], p["com_offset"], hand_m, hand_c)
    q = calibration_poses(rng, n_poses, grav)
    tau = ((1 + p["tau_scale"]) * grav.torque(q, theta_true) + p["tau_bias"]
           + rng.normal(size=q.shape) * p["tau_noise"] / np.sqrt(n_avg))
    q_meas = q + rng.normal(0.0, p["q_noise"], q.shape)
    return fit(grav.regressor(q_meas), tau, grav.theta_nom)

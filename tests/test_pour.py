"""Checks of the pouring extension: gravity model and calibration, static weighing, pour episodes.
Run: python -m pytest -q tests   (or python tests/test_pour.py)"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from est.weigh import Weigher  # noqa: E402
from sim import pour  # noqa: E402
from sim.calib import Gravity, calibration_poses, emulate  # noqa: E402
from sim.episode import Simulator, sample_params  # noqa: E402
from sim.model import HOME, LINKS, NJ, build_model, set_payload  # noqa: E402

G = Gravity()
ONES, ZEROS = np.ones(NJ), np.zeros((NJ, 3))


def _point_load(mass, com):
    """theta of a point mass at com (flange frame), as an addition to the last link."""
    return G.theta_for(ONES, ZEROS, mass, com) - G.theta_for(ONES, ZEROS)


def _holding_torques(m, q):
    d = mujoco.MjData(m)
    out = []
    for qk in q:
        d.qpos[:], d.qvel[:], d.qacc[:] = qk, 0.0, 0.0
        mujoco.mj_inverse(m, d)
        out.append(d.qfrc_inverse.copy())
    return np.array(out)


def test_gravity_regressor_matches_mujoco():
    """Y(q) theta equals MuJoCo's holding torques, for the nominal arm and a randomized arm with a hand."""
    rng = np.random.default_rng(0)
    q = calibration_poses(rng, 50, G, z_min=-10.0)            # inside the joint limits (no limit forces)
    m = build_model()
    assert np.abs(G.torque(q) - _holding_torques(m, q)).max() < 1e-4   # payload placeholder mass 1e-6 kg
    p = sample_params(rng, 5.0)
    L = [m.body(n).id for n in LINKS]
    m.body_mass[L] *= p["mass_scale"]
    m.body_ipos[L] += p["com_offset"]
    set_payload(m, 0.55, np.array([0.004, -0.006, 0.07]), np.full(3, 1e-3))
    theta = G.theta_for(p["mass_scale"], p["com_offset"], 0.55, [0.004, -0.006, 0.07])
    assert np.abs(G.torque(q, theta) - _holding_torques(m, q)).max() < 1e-6


def test_calibration_recovers_gravity():
    """The emulated calibration (40 poses, +-3 % sensor gain, offsets, noise) predicts the measured static
    torques at new poses to within a few hundredths of a N m."""
    rng = np.random.default_rng(1)
    for _ in range(5):
        p = sample_params(rng, 5.0)
        p["pour"] = dict(hand_mass=0.55, hand_com=np.array([0.0, 0.0, 0.07]))
        theta, bias = emulate(rng, p, G)
        assert np.abs(bias - p["tau_bias"]).max() < 0.05
        q = calibration_poses(rng, 100, G)
        truth = (1 + p["tau_scale"]) * G.torque(q, G.theta_for(p["mass_scale"], p["com_offset"], 0.55,
                                                                   [0.0, 0.0, 0.07])) + p["tau_bias"]
        assert np.abs(G.torque(q, theta, bias) - truth).max() < 0.05


def test_static_weighing_exact_at_rest():
    """With exact load torques, both static methods return the mass whatever the centre of mass; the planar
    variant does so in planar poses."""
    rng = np.random.default_rng(2)
    w = Weigher()
    q = calibration_poses(rng, 30, G)
    for _ in range(5):
        mass, com = rng.uniform(0.05, 1.0), rng.uniform([-0.05, -0.05, 0.0], [0.05, 0.2, 0.25])
        tau_pl = -G.regressor(q) @ _point_load(mass, com)     # = J_c^T m g0
        assert np.abs(w.mass_wrench(q, tau_pl) - mass).max() < 1e-6
        assert np.abs(w.mass_weight(q, tau_pl) - mass).max() < 1e-6
    qp = np.tile(HOME, (30, 1))
    qp[:, 0] = rng.uniform(-1, 1, 30)
    qp[:, [1, 3, 5]] = HOME[[1, 3, 5]] + rng.uniform(-0.6, 0.6, (30, 3))
    tau_pl = -G.regressor(qp) @ _point_load(0.3, [0.01, 0.12, 0.15])
    assert np.abs(w.mass_weight(qp, tau_pl, joints=(2, 4, 6)) - 0.3).max() < 1e-6


def test_pour_episode():
    """Planar spout-centred pour: q3, q5 fixed, spout still while tilted, contents only flow out, and at rest
    the label is the weight of what the hand holds (container + contents; the hand is part of the robot)."""
    m = build_model()
    planner = pour.PourPlanner(m)
    sim = Simulator()
    rng = np.random.default_rng(5)
    for _ in range(10):
        r = pour.sample_pour(rng, 20.0, planner)
        if r is None:
            continue
        traj, c = r
        assert np.ptp(traj["q"][:, 2]) < 1e-9 and np.ptp(traj["q"][:, 4]) < 1e-9
        planner.set_container(c)
        tilts = np.array([np.arccos(np.clip((_flange_rot(planner, qk) @ c["axis"])[2], -1, 1))
                          for qk in traj["q"][::20]])
        spout = np.array([planner.fk(qk)[0] for qk in traj["q"][::20]])
        tilted = tilts > np.radians(3)
        assert tilted.any()
        assert np.linalg.norm(spout[tilted] - c["spout_world"], axis=1).max() < 2e-3
        p = sample_params(rng, 20.0, payload_prob=1.0, push_rate=(0.0, 0.0))
        p.update(payload_mass=c["rigid_mass"], payload_com=c["rigid_com"],
                 payload_inertia=c["rigid_mass"] * c["rigid_gyr"] ** 2, pour=c)
        out = sim.run(traj, p, log_every=1, rng=rng, debug=True)
        mc = out["contents_mass"]
        assert np.all(np.diff(mc) <= 1e-9)
        assert np.allclose(out["load_mass_t"], out["payload_mass_t"] - c["hand_mass"], atol=1e-6)
        rest = np.where((np.abs(out["qd_true"]).max(1) < 1e-3) & (np.abs(out["qacc"]).max(1) < 0.02))[0]
        assert len(rest) > 100
        cup_com = (c["rigid_mass"] * c["rigid_com"] - c["hand_mass"] * c["hand_com"]) / c["cup_mass"]
        for k in rest[::200]:
            theta = _point_load(c["cup_mass"], cup_com) + _point_load(mc[k], out["contents_com"][k])
            label = -G.regressor(out["q_true"][k][None]) @ theta
            assert np.abs(out["tau_ext"][k] - label[0]).max() < 0.01
        if mc[-1] < mc[0] - 0.005:                     # this episode poured: done
            return
    raise AssertionError("no pouring episode in 10 tries")


def _flange_rot(planner, q):
    planner.fk(q)
    return planner.d.xmat[planner.ids["payload"]].reshape(3, 3)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

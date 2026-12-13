"""Checks of the model and the simulator. Run: python -m pytest -q tests   (or python tests/test_sim.py)"""
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import trajectories as tj  # noqa: E402
from sim.episode import Simulator, sample_params  # noqa: E402
from sim.model import HOME, NJ, POS_LIMIT, URDF, build_model  # noqa: E402
from sim.safety import Checker  # noqa: E402


def test_pinocchio_matches_mujoco():
    """Same URDF, same rigid-body dynamics in Pinocchio and in the MuJoCo training model (no armature)."""
    try:
        import pinocchio as pin
    except ImportError:
        print("pinocchio not installed, skipped")
        return
    for vision in (False, True):
        pm = pin.buildModelFromUrdf(str(URDF[vision]))
        pd = pm.createData()
        m = build_model(vision=vision)
        m.dof_armature[:] = 0.0
        d = mujoco.MjData(m)
        rng = np.random.default_rng(0)
        for _ in range(20):
            q = np.clip(HOME + rng.uniform(-1, 1, NJ), -POS_LIMIT + 0.05, POS_LIMIT - 0.05)  # no limit forces
            qd, qdd = rng.uniform(-1, 1, NJ), rng.uniform(-2, 2, NJ)
            qp = np.concatenate([[np.cos(x), np.sin(x)] if pm.joints[i + 1].nq == 2 else [x] for i, x in enumerate(q)])
            tau_pin = pin.rnea(pm, pd, qp, qd, qdd)
            d.qpos[:], d.qvel[:], d.qacc[:] = q, qd, qdd
            mujoco.mj_inverse(m, d)
            assert np.abs(tau_pin - d.qfrc_inverse).max() < 1e-5, (tau_pin, d.qfrc_inverse)


def test_trajectories_within_limits():
    rng = np.random.default_rng(0)
    lim = tj.Limits()
    for kind in ("fourier", "ptp"):
        for _ in range(5):
            tr = tj.sample(rng, 20.0, lim, kind=kind)
            assert np.all(np.abs(tr["qd"]) <= lim.vel + 1e-9)
            assert np.all(np.abs(tr["qdd"]) <= lim.acc + 1e-6)
            assert np.abs(tr["qd"][[0, -1]]).max() < 1e-9
            assert np.allclose(tr["q"][[0, -1]], tr["centre"])


def test_safety_checker():
    c = Checker()
    assert c.check(HOME[None])["ok"]
    q = HOME.copy()
    q[1], q[3] = 2.0, 0.0  # arm stretched down into the table
    assert not c.check(q[None])["ok"]


def test_episode_labels():
    """tau_true = ID_loaded + tau_fl - tau_push exactly, and at rest tau_ext = J_c^T m g of the payload."""
    sim = Simulator()
    rng = np.random.default_rng(3)
    traj = tj.sample(rng, 8.0, kind="ptp")
    p = sample_params(rng, 8.0, payload_prob=1.0, push_rate=(0.3, 0.3))
    out = sim.run(traj, p, log_every=1, rng=rng, debug=True)
    m, d = sim.m, mujoco.MjData(sim.m)
    for k in range(0, len(out["q"]), 97):
        d.qpos[:], d.qvel[:], d.qacc[:] = out["q_true"][k], out["qd_true"][k], out["qacc"][k]
        mujoco.mj_inverse(m, d)
        id_loaded = d.qfrc_inverse - p["armature"] * out["qacc"][k]
        assert np.abs(id_loaded + out["tau_fl"][k] - out["tau_push"][k] - out["tau_true"][k]).max() < 1e-4
    jacp = np.zeros((3, NJ))
    rest = np.where((np.abs(out["qd_true"]).max(1) < 1e-3) & (np.abs(out["qacc"]).max(1) < 0.02)
                    & (np.abs(out["tau_push"]).max(1) == 0))[0]
    assert len(rest) > 100
    for k in rest[::50]:
        d.qpos[:] = out["q_true"][k]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacBodyCom(m, d, jacp, None, sim.ids["payload"])
        tau_payload = jacp.T @ np.array([0.0, 0.0, -9.81 * p["payload_mass"]])
        assert np.abs(out["tau_ext"][k] - tau_payload).max() < 0.01


def test_no_payload_no_push_zero_label():
    sim = Simulator()
    rng = np.random.default_rng(4)
    traj = tj.sample(rng, 6.0, kind="fourier")
    p = sample_params(rng, 6.0, payload_prob=0.0, push_rate=(0.0, 0.0))
    out = sim.run(traj, p, log_every=2, rng=rng)
    assert np.abs(out["tau_ext"]).max() < 1e-4
    assert np.degrees(np.abs(out["q"] - traj["q"][::2]).max()) < 5.0  # the joint controller tracks


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

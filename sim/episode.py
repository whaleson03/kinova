"""One simulated episode of the Gen3: randomized robot, payload, pushes, sensor model, and labels.

Physics (per joint, link side of the joint torque sensor):

    (M(q) + A) qdd + h(q, qd) = tau_m - tau_fl(qd) + J^T F_push        (MuJoCo, payload included in M, h)
    tau_s = tau_m - A qdd = M qdd + h + tau_fl - J^T F_push              (what the torque sensor reads)

    A: reflected rotor inertia (armature), motor side of the sensor
    tau_m: motor torque after motor-side friction = controller torque - tau_fm(qd)
    tau_fl: friction on the link side of the sensor (seen by the sensor)

Label (what the estimator should output), relative to the same robot without payload:

    tau_ext = M0 qdd + h0 + tau_fl - tau_s = J^T F_push + tau_payload

    M0, h0: this episode's (randomized) robot without payload. tau_payload is the generalized force the
    payload exerts on the arm (gravity and inertia), J^T F_push the pushes / collisions.

Measured inputs: q + noise, low-passed qd + noise, and the torque reading
    tau = (1 + scale) * lowpass(delay(tau_s)) + bias + noise.
"""
from __future__ import annotations

import mujoco
import numpy as np

from sim import trajectories as tj
from sim.model import VISION, DT, EFFORT, LARGE, LINKS, NJ, TAU_CLIP, build_model, ids, set_payload

PUSH_LINKS = [1, 2, 3, 4, 5, 6]          # indices into LINKS that can be pushed (not the shoulder)
PUSH_LINK_P = np.array([0.1, 0.15, 0.25, 0.15, 0.15, 0.2])


def _u(rng, lo, hi, n=None):
    return rng.uniform(lo, hi, n)


def _per_joint(rng, large, small):
    """Uniform samples with separate ranges for the large (1-4) and small (5-7) actuators."""
    return np.where(LARGE, _u(rng, *large, NJ), _u(rng, *small, NJ))


def sample_params(rng, T, payload_prob=0.7, push_rate=(0.0, 0.4)) -> dict:
    p = dict(
        mass_scale=_u(rng, 0.9, 1.1, NJ),
        com_offset=_u(rng, -0.005, 0.005, (NJ, 3)),
        inertia_scale=_u(rng, 0.85, 1.15, (NJ, 3)),
        armature=_per_joint(rng, (0.05, 0.3), (0.05, 0.2)),
        fc_motor=_per_joint(rng, (0.5, 2.5), (0.2, 1.0)),
        fv_motor=_per_joint(rng, (0.5, 3.0), (0.2, 1.0)),
        fc_link=_per_joint(rng, (0.0, 0.6), (0.0, 0.25)),
        fv_link=_per_joint(rng, (0.0, 0.5), (0.0, 0.2)),
        v_eps=_u(rng, 0.005, 0.05),
        ctrl_omega=_u(rng, 15.0, 40.0),
        ctrl_zeta=_u(rng, 0.6, 1.2),
        ff_scale=_u(rng, 0.85, 1.05),
        tau_bias=_per_joint(rng, (-0.5, 0.5), (-0.2, 0.2)),
        tau_scale=_u(rng, -0.03, 0.03, NJ),
        tau_noise=_per_joint(rng, (0.02, 0.15), (0.01, 0.06)),
        tau_lpf_hz=_u(rng, 50.0, 300.0),
        tau_delay=int(rng.integers(0, 4)),       # sim steps (ms)
        q_noise=2e-5,
        qd_noise=_u(rng, 5e-4, 3e-3),
        qd_lpf_hz=_u(rng, 100.0, 500.0),
    )
    has_payload = rng.random() < payload_prob
    mass = _u(rng, 0.05, 1.5) if has_payload else 0.0
    r = _u(rng, 0.03, 0.07)
    p.update(payload_mass=mass,
             payload_com=np.array([_u(rng, -0.02, 0.02), _u(rng, -0.02, 0.02), _u(rng, 0.0, 0.12)]),
             payload_inertia=np.full(3, 0.4 * mass * r ** 2))
    # pushes / collisions: non-overlapping events
    events, t = [], _u(rng, 0.5, 2.0)
    rate = _u(rng, *push_rate)
    while rate > 0:
        t += rng.exponential(1.0 / rate)
        impact = rng.random() < 0.7
        dur = _u(rng, 0.03, 0.25) if impact else _u(rng, 0.3, 1.5)
        if t + dur > T - 0.5:
            break
        direction = rng.normal(size=3)
        events.append(dict(t0=t, dur=dur, impact=impact,
                           force=direction / np.linalg.norm(direction) * _u(rng, 3.0, 40.0),
                           link=int(rng.choice(PUSH_LINKS, p=PUSH_LINK_P)),
                           offset=_u(rng, -0.03, 0.03, 3)))
        t += dur
    p["pushes"] = events
    return p


class Simulator:
    """Holds the models for one worker; `run` simulates one episode."""

    def __init__(self, vision=VISION):
        self.m = build_model(vision=vision)          # true robot with payload
        self.m0 = build_model(vision=vision)         # true robot, no payload (labels)
        self.mn = build_model(vision=vision)         # nominal robot (controller feedforward)
        self.d, self.d0, self.dn = (mujoco.MjData(x) for x in (self.m, self.m0, self.mn))
        self.ids = ids(self.m)
        L = self.ids["links"]
        self.nom = dict(mass=self.m.body_mass[L].copy(), ipos=self.m.body_ipos[L].copy(),
                        inertia=self.m.body_inertia[L].copy())
        # inertia seen by each joint at Home (nominal), for the controller gains
        self.dn.qpos[:] = tj.HOME
        mujoco.mj_forward(self.mn, self.dn)
        M = np.zeros((NJ, NJ))
        mujoco.mj_fullM(self.mn, self.dn, M)
        self.j_home = np.diag(M).copy()              # includes the nominal armature (0.1)

    def _apply_params(self, p):
        L = self.ids["links"]
        for m in (self.m, self.m0):
            m.body_mass[L] = self.nom["mass"] * p["mass_scale"]
            m.body_ipos[L] = self.nom["ipos"] + p["com_offset"]
            m.body_inertia[L] = self.nom["inertia"] * p["inertia_scale"]
            m.dof_armature[:] = p["armature"]
        set_payload(self.m, p["payload_mass"], p["payload_com"], p["payload_inertia"])
        set_payload(self.m0, 0.0, p["payload_com"], np.zeros(3))
        set_payload(self.mn, 0.0, p["payload_com"], np.zeros(3))

    def run(self, traj: dict, p: dict, log_every=2, rng=None, debug=False, settle=0.5) -> dict:
        """Simulate one episode. The arm first holds the start pose for `settle` seconds (not logged), so
        logging starts from a settled state, as on the real arm."""
        rng = rng or np.random.default_rng()
        m, d, m0, d0, mn, dn = self.m, self.d, self.m0, self.d0, self.mn, self.dn
        self._apply_params(p)
        ns = int(round(settle / DT))
        hold = lambda x, v: np.concatenate([np.repeat(v[None], ns, 0), x])
        qr = hold(traj["q"], traj["q"][0])
        qdr = hold(traj["qd"], np.zeros(NJ))
        qddr = hold(traj["qdd"], np.zeros(NJ))
        n = len(qr)

        # feedforward along the reference with the nominal model (rigid body + nominal armature)
        tau_ff = np.empty((n, NJ))
        for k in range(n):
            dn.qpos[:], dn.qvel[:], dn.qacc[:] = qr[k], qdr[k], qddr[k]
            mujoco.mj_inverse(mn, dn)
            tau_ff[k] = dn.qfrc_inverse
        tau_ff *= p["ff_scale"]
        w, z = p["ctrl_omega"], p["ctrl_zeta"]
        kp, kd = self.j_home * w ** 2, self.j_home * 2 * z * w

        # pushes -> per-step schedule (event index or -1, and profile value)
        ev_idx = np.full(n, -1, dtype=np.int32)
        prof = np.zeros(n)
        for i, e in enumerate(p["pushes"]):
            k0, k1 = ns + int(e["t0"] / DT), min(ns + int((e["t0"] + e["dur"]) / DT), n - 1)
            x = (np.arange(k0, k1 + 1) - k0) / max(k1 - k0, 1)
            if e["impact"]:
                v = np.sin(np.pi * x)
            else:
                ramp = min(0.1 / e["dur"], 0.5)
                v = np.clip(np.minimum(x, 1 - x) / ramp, 0, 1)
            ev_idx[k0:k1 + 1], prof[k0:k1 + 1] = i, v
        scale_ev = {}                                   # force scale so |J^T F| <= 0.6 * effort

        A = p["armature"]
        fcm, fvm, fcl, fvl, veps = p["fc_motor"], p["fv_motor"], p["fc_link"], p["fv_link"], p["v_eps"]
        a_tau = DT / (DT + 1 / (2 * np.pi * p["tau_lpf_hz"]))
        a_qd = DT / (DT + 1 / (2 * np.pi * p["qd_lpf_hz"]))
        delay = p["tau_delay"]
        buf = np.zeros((delay + 1, NJ))

        nlog = (n - ns - 1) // log_every + 1
        out = {k: np.empty((nlog, NJ)) for k in ("q", "qd", "tau", "tau_ext", "tau_push")}
        out["push_active"] = np.zeros(nlog, dtype=bool)
        out["push_link"] = np.full(nlog, -1, dtype=np.int8)
        if debug:
            for k in ("q_true", "qd_true", "qacc", "tau_true", "tau_fl", "q_ref", "tau_cmd"):
                out[k] = np.empty((nlog, NJ))

        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:] = qr[0], qdr[0]
        tau_f, qd_f = None, d.qvel.copy()
        tau_push = np.zeros(NJ)
        unit = np.zeros(NJ)
        body_ids = self.ids["links"]
        j = 0
        for k in range(n):
            q, qd = d.qpos.copy(), d.qvel.copy()
            mujoco.mj_step1(m, d)
            tau_cmd = tau_ff[k] + kp * (qr[k] - q) + kd * (qdr[k] - qd)
            d.ctrl[:] = np.clip(tau_cmd - (fcm * np.tanh(qd / veps) + fvm * qd), -TAU_CLIP, TAU_CLIP)
            tau_fl = fcl * np.tanh(qd / veps) + fvl * qd
            tau_push[:] = 0.0
            ei = ev_idx[k]
            if ei >= 0:
                e = p["pushes"][ei]
                b = body_ids[e["link"]]
                point = d.xipos[b] + d.ximat[b].reshape(3, 3) @ e["offset"]
                if ei not in scale_ev:
                    unit[:] = 0.0
                    mujoco.mj_applyFT(m, d, e["force"], np.zeros(3), point, b, unit)
                    scale_ev[ei] = min(1.0, float(np.min(0.6 * EFFORT / np.maximum(np.abs(unit), 1e-9))))
                mujoco.mj_applyFT(m, d, e["force"] * scale_ev[ei] * prof[k], np.zeros(3), point, b, tau_push)
            d.qfrc_applied[:] = tau_push - tau_fl
            mujoco.mj_step2(m, d)
            qacc = d.qacc.copy()
            tau_s = d.qfrc_actuator - A * qacc                 # link-side joint torque at time k

            # sensor dynamics at 1 kHz (delay line, then first-order low-pass)
            if tau_f is None:
                buf[:] = tau_s
                tau_f = tau_s.copy()
            buf = np.roll(buf, 1, axis=0)
            buf[0] = tau_s
            tau_f = tau_f + a_tau * (buf[-1] - tau_f)
            qd_f = qd_f + a_qd * (qd - qd_f)

            if k >= ns and (k - ns) % log_every == 0:
                d0.qpos[:], d0.qvel[:], d0.qacc[:] = q, qd, qacc
                mujoco.mj_inverse(m0, d0)
                id0 = d0.qfrc_inverse - A * qacc               # M0 qdd + h0 (link side, no payload)
                out["q"][j] = q + rng.normal(0, p["q_noise"], NJ)
                out["qd"][j] = qd_f + rng.normal(0, p["qd_noise"], NJ)
                out["tau"][j] = (1 + p["tau_scale"]) * tau_f + p["tau_bias"] + rng.normal(0, 1, NJ) * p["tau_noise"]
                out["tau_ext"][j] = id0 + tau_fl - tau_s
                out["tau_push"][j] = tau_push
                if ei >= 0 and prof[k] > 0.05:
                    out["push_active"][j] = True
                    out["push_link"][j] = p["pushes"][ei]["link"]
                if debug:
                    out["q_true"][j], out["qd_true"][j], out["qacc"][j] = q, qd, qacc
                    out["tau_true"][j], out["tau_fl"][j], out["q_ref"][j] = tau_s, tau_fl, qr[k]
                    out["tau_cmd"][j] = tau_cmd
                j += 1
        return {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in out.items()}


def flat_params(p: dict) -> dict:
    """Episode parameters as fixed-size arrays (pushes summarized), for saving."""
    f = {k: np.asarray(v, dtype=np.float32) for k, v in p.items() if k != "pushes"}
    f["n_pushes"] = np.int32(len(p["pushes"]))
    return f

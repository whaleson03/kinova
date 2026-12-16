"""Generate a simulated dataset on CPU cores: one process per core, shards of episodes as .npz.

    python -m sim.generate --episodes 64 --out data/smoke              # quick local test
    python -m sim.generate --episodes 2000 --start 0 --out data/v1      # one SLURM array task's share
    python -m sim.generate --task mix --pour-frac 0.7 --episodes 64 --out data/pour_smoke   # with pouring

Episode i always uses the random seed (seed, i), so a dataset can be split over array tasks with --start
and stays reproducible. Each shard holds `--shard-size` episodes:

    q, qd, tau        (E, T, 7) float32  measured joint position, velocity, torque (network inputs)
    tau_ext           (E, T, 7) float32  label: external joint torque (pushes + payload)
    tau_push          (E, T, 7) float32  the push / collision part of tau_ext
    push_active       (E, T)    bool     a push is acting
    push_link         (E, T)    int8     pushed link (index into sim.model.LINKS) or -1
    payload_mass      (E,)               kg (0 = none), plus all other episode parameters (see meta.json)
    payload_mass_t    (E, T)   float32  everything on the flange (changes while pouring)
    load_mass_t       (E, T)   float32  the same without the hand: container + contents, or the payload
    contents_mass, tilt, flow (E, T)    contents (kg), container tilt (rad), outflow (kg/s); 0 without pouring
    tau_g             (E, T, 7) float32  gravity torques of the calibrated model at the measured q (sim/calib.py)
    calib_theta, calib_bias (E, 28), (E, 7)  that model's parameters and torque offsets
    kind              (E,)               "fourier", "ptp" or "pour"

--task pour / mix: pouring episodes (sim/pour.py): the hand holds a container that is carried upright and
tilted about its spout while the contents flow out. With mix, a fraction --pour-frac of the episodes pour
and the rest are the usual excitation episodes.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from sim import pour
from sim import trajectories as tj
from sim.episode import Simulator, flat_params, sample_params
from sim.model import VISION, DT, JOINTS, LINKS, build_model

_SIM = None
_CHECK = None
_PLANNER = None


def _init(vision, safety):
    global _SIM, _CHECK, _PLANNER
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _SIM = Simulator(vision=vision)
    _PLANNER = pour.PourPlanner(build_model(vision=vision))
    if safety:
        from sim.safety import Checker
        _CHECK = Checker(vision=vision, bag=False)


def _ok(traj):
    return _CHECK is None or _CHECK.check(traj["q"][:: int(0.1 / DT)])["ok"]


def _pour_episode(rng, a):
    """Pour trajectory and parameters, or None if no valid one was found."""
    for _ in range(5):
        r = pour.sample_pour(rng, a["T"], _PLANNER)
        if r is not None and _ok(r[0]):
            traj, c = r
            p = sample_params(rng, a["T"], payload_prob=1.0, push_rate=(0.0, a["pour_push_rate_max"]))
            p.update(payload_mass=c["rigid_mass"], payload_com=c["rigid_com"],
                     payload_inertia=c["rigid_mass"] * c["rigid_gyr"] ** 2, pour=c)
            return traj, p
    return None


def _episode(i, a):
    rng = np.random.default_rng([a["seed"], i])
    if a["task"] == "pour" or (a["task"] == "mix" and rng.random() < a["pour_frac"]):
        r = _pour_episode(rng, a)
        if r is not None:
            traj, p = r
            out = _SIM.run(traj, p, log_every=a["log_every"], rng=rng, debug=a["debug"])
            out["params"] = flat_params(p)
            out["kind"] = traj["kind"]
            return out
    for _ in range(50):                                  # resample until the trajectory passes the check
        traj = tj.sample(rng, a["T"])
        if _ok(traj):
            break
    p = sample_params(rng, a["T"], payload_prob=a["payload_prob"], push_rate=(0.0, a["push_rate_max"]))
    out = _SIM.run(traj, p, log_every=a["log_every"], rng=rng, debug=a["debug"])
    out["params"] = flat_params(p)
    out["kind"] = traj["kind"]
    return out


def _shard(job):
    idx, a, path = job
    eps = [_episode(i, a) for i in idx]
    data = {k: np.stack([e[k] for e in eps]) for k in eps[0] if k not in ("params", "kind")}
    for k in eps[0]["params"]:
        data["p_" + k] = np.stack([e["params"][k] for e in eps])
    data["payload_mass"] = data["p_payload_mass"]                    # constant part (payload body)
    data["kind"] = np.array([e["kind"] for e in eps])
    data["episode"] = np.asarray(idx)
    np.savez(path, **data)
    return path, len(idx)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--start", type=int, default=0, help="index of the first episode (for array jobs)")
    ap.add_argument("--T", type=float, default=20.0, help="episode length (s)")
    ap.add_argument("--log-hz", type=int, default=500, choices=[1000, 500, 250, 200, 100])
    ap.add_argument("--vision", type=int, default=int(VISION), help="1: wrist vision module (default, this arm); 0: none")
    ap.add_argument("--payload-prob", type=float, default=0.7)
    ap.add_argument("--push-rate-max", type=float, default=0.4, help="max pushes per second (uniform 0..max)")
    ap.add_argument("--task", choices=["excite", "pour", "mix"], default="excite",
                    help="excite: excitation trajectories (default); pour: pouring episodes; mix: both")
    ap.add_argument("--pour-frac", type=float, default=0.7, help="with --task mix: fraction of pouring episodes")
    ap.add_argument("--pour-push-rate-max", type=float, default=0.15, help="max pushes per second while pouring")
    ap.add_argument("--safety", type=int, default=1, help="only use trajectories that pass sim.safety")
    ap.add_argument("--debug", type=int, default=0, help="also save true states, accelerations, torques")
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/smoke")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    a = dict(T=args.T, log_every=1000 // args.log_hz, seed=args.seed, payload_prob=args.payload_prob,
             push_rate_max=args.push_rate_max, debug=bool(args.debug), task=args.task, pour_frac=args.pour_frac,
             pour_push_rate_max=args.pour_push_rate_max)
    idx = np.arange(args.start, args.start + args.episodes)
    jobs = [(idx[s:s + args.shard_size].tolist(), a, out / f"shard_{idx[s]:07d}.npz")
            for s in range(0, len(idx), args.shard_size)]
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        commit = ""
    meta = dict(args=vars(args), dt=DT, joints=JOINTS, links=LINKS, mujoco=mujoco.__version__, commit=commit,
                labels="tau_ext = M0 qdd + h0 + tau_fl - tau_s = J^T F_push + tau_payload (see sim/episode.py)")
    (out / f"meta_{args.start:07d}.json").write_text(json.dumps(meta, indent=1))

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers, initargs=(bool(args.vision), bool(args.safety)),
                             initializer=_init) as ex:
        for path, k in ex.map(_shard, jobs):
            done += k
            el = time.time() - t0
            print(f"{path.name}  {done}/{len(idx)} episodes  {el:.0f}s  "
                  f"({done * args.T / el:.0f} sim-s per wall-s)", flush=True)
    print(f"done: {done} episodes in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()

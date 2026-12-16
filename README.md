# Kinova Gen3 7-DoF: payload and collision estimation from joint torque sensors

ROB-GY 6003 extra-credit project. Goal: estimate external joint torques and payload mass, and detect
collisions, using only the Gen3's built-in joint torque sensors (no extra sensors).

- Baseline: least-squares dynamics identification + generalized-momentum observer.
- Learned estimator: a temporal convolutional network (TCN), pretrained on randomized MuJoCo data, then
  fine-tuned on real-robot data.

What is in the repo now: the URDF, the MuJoCo training scene with labeled data generation, GPU
pretraining, real-robot excitation trajectories, and a collision check for them. Identification, real-data
logging and fine-tuning come next.

Extension, [pouring by feel](#pouring-by-feel-extension): a dexterous hand on the flange holds a container
and pours a target mass of its contents while the arm moves, weighing what is left from the joint torques
alone. Simulation of the pour, a static gravity calibration, static weighing baselines and the TCN with a
mass output.

## CPU or GPU

| Step | Runs on | Why |
|---|---|---|
| Simulated data (`sim/generate.py`) | CPU | MuJoCo is CPU code. About 20 simulated seconds per second per core. |
| Pretraining (`train/pretrain.py`) | GPU | Large dataset, several seeds and ablations. |
| Identification, momentum observer | CPU | Seconds of compute. |
| Real-time inference on the robot | CPU | The network is small (318k parameters). |

## Layout

```
assets/urdf/         Kinova URDFs from ros2_kortex: gen3_7dof.urdf (no camera), gen3_7dof_vision.urdf
                     (wrist vision module), STL meshes. BSD-3-Clause, see assets/urdf/LICENSE
assets/mjcf/         MuJoCo models written by sim/model.py
                     *_train.xml: no contacts, 1 kHz, torque motors, payload body on the flange
                     *_check.xml: collision meshes, table, hanging payload sphere
sim/model.py         Builds the MuJoCo model from the URDF (single source of parameters for MuJoCo and Pinocchio)
sim/trajectories.py  Reference trajectories (Fourier excitation + point-to-point holds); CLI for real-robot sets
sim/safety.py        Trajectory collision check: table, self-collision, flange height, hanging payload
sim/episode.py       One simulated episode: randomize robot, payload, pushes, sensor; compute labels
sim/generate.py      Parallel dataset generation (npz shards)
sim/pour.py          Pouring episodes: container and contents model, spout-centred planar pour trajectories
sim/calib.py         Gravity model linear in the link parameters; static calibration (and its emulation)
train/data.py        Features, train/val split by episode, GPU window sampler
train/model.py       Causal TCN: 7 external torques + 1 contact logit (+ 1 load mass)
train/pretrain.py    Pretraining loop and evaluation
est/weigh.py         Static weighing (flange wrench baseline, 3-unknown weight fit); evaluation vs the TCN
est/calibrate.py     Real-arm calibration: poses to visit, fit of the recorded static torques
hpc/                 Torch cluster: env setup, CPU data job, GPU pretraining job
tests/test_sim.py    Correctness checks
tests/test_pour.py   Checks of the pouring extension
```

## Quick start (local)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt torch
python tests/test_sim.py                                          # 5 checks, about 1 s
python tests/test_pour.py                                         # 4 checks, about 3 s
python -m sim.generate --episodes 16 --out data/smoke             # small dataset
python -m train.pretrain --data data/smoke --out runs/smoke --steps 300 --device cpu   # pipeline test
python -m sim.trajectories --n 12 --T 30 --out trajs/real_set.npz # real-robot set, safety-checked
python -m mujoco.viewer --mjcf assets/mjcf/gen3_vision_train.xml  # view the scene
```

The default model includes the wrist vision module (`VISION = True` in `sim/model.py`). It adds 0.14 kg
at the wrist (0.500 kg vs 0.364 kg), which matters for payload weighing. For an arm without it, set
`VISION = False` or pass `--vision 0`. To confirm the module: the Kortex Web App shows a camera stream, or
`DeviceManagerClient.ReadAllDevices()` lists a `VISION` device.

## On the Torch cluster

```bash
git clone https://github.com/whaleson03/kinova && cd kinova
bash hpc/setup_env.sh                       # once: creates /scratch/$USER/envs/gen3, runs the tests
mkdir -p slurm
sbatch --account=<account> hpc/gen_data_cpu.sbatch          # CPU: 10 tasks x 1000 episodes -> data/v1
sbatch --account=<account> --dependency=afterok:<data_job_id> hpc/pretrain_gpu.sbatch   # GPU: seeds 0-2
```

- Data: 20 s episodes logged at 500 Hz, about 1.4 GB per 1000 episodes. Episode i always uses seed
  `(seed, i)`, so results do not depend on how the work is split. Options:
  `OUT=data/v2 PER_TASK=2000 EXTRA="--log-hz 250" sbatch ...`
- Pretraining: one A100 per seed. Output in `runs/pretrain/s<seed>/` (`model.pt`, `metrics.jsonl`).
  GPU use is logged to `slurm/gpu_<jobid>.csv`.
- Data-size ablation: `DATA=data/v1 EXTRA="--max-episodes 2000" OUT=runs/sim2k sbatch ...`

## Physics and labels

The torque sensor sits on the output side of each actuator:

```
(M(q) + A) q̈ + h(q, q̇) = τ_m − τ_fl(q̇) + Jᵀ F_push      (MuJoCo; payload included in M, h)
τ_s = τ_m − A q̈ = M q̈ + h + τ_fl − Jᵀ F_push              (sensor reading)
```

- A: rotor inertia (motor side, not seen by the sensor). τ_m: motor torque after motor-side friction.
  τ_fl: link-side friction (seen by the sensor).
- Label: `tau_ext = M0 q̈ + h0 + τ_fl − τ_s = Jᵀ F_push + τ_payload`, where M0, h0 are the same randomized
  robot without payload. So the label is the push torque plus the payload's gravity and inertia torque.
- Network input (noisy): `q`, filtered `qd`, and `tau = (1 + scale error) · LPF(delay(τ_s)) + bias + noise`.

Randomized per episode (`sim/episode.py: sample_params`):

| Group | Range |
|---|---|
| Links | mass ±10%, CoM ±5 mm, inertia ±15% |
| Actuators | rotor inertia 0.05–0.3, motor- and link-side Coulomb/viscous friction, controller bandwidth 15–40 rad/s, damping ratio, feedforward scale |
| Payload | in 70% of episodes: 0.05–1.5 kg, CoM 0–12 cm below the flange |
| Pushes | 0–0.4 per second; 70% impacts (30–250 ms half-sine), 30% steady pushes (0.3–1.5 s); 3–40 N on links 2–7; joint torque capped at 60% of rating |
| Sensor | torque bias, ±3% scale, noise, 50–300 Hz low-pass, 0–3 ms delay; encoder and velocity noise |

`tests/test_sim.py` checks that Pinocchio and MuJoCo agree on inverse dynamics (< 1e-5 N·m), that the
sensor model satisfies the equation above, that the static payload label equals J_cᵀ m g (< 0.01 N·m),
that the label is zero with no payload and no pushes, and that trajectories stay inside limits.

## Real-robot trajectories and safety

Each trajectory from `python -m sim.trajectories` starts and ends at rest at the centre pose, and is
checked for:

- joint limits with 0.15 rad margin;
- speed ≤ 0.6 rad/s (joints 1–4) / 0.8 rad/s (joints 5–7) and acceleration ≤ 1 / 2 rad/s², times
  `--speed` (default 0.6);
- links ≥ 5 cm above the table, self-collision clearance ≥ 1 cm, flange ≥ 15 cm above the table, and a
  payload hanging 13 cm below the flange (8 cm radius sphere) ≥ 2 cm above the table.

The table is at the base height by default (`--table-z`). The check only knows the table and the robot:
clear everything else, lower the speed limits on the robot, and keep the e-stop in reach.

## Pouring by feel (extension)

Task on the real robot: the hand (Wuji Hand 2 on an adapter plate) grasps a container of rice or water,
the arm carries it to a target cup and pours until a target mass (50, 100 or 200 g) has left, judging the
poured mass from the joint torques only, also while the arm moves. Prior work: Piacenza, Lee and Isler,
"Pouring by Feel" (arXiv 2310.18473): a Gen3 with a parallel gripper, a static arm (only the wrist turns),
water only; their joint-torque baseline is the flange-wrench method below.

**Simulation** (`sim/pour.py`, `--task pour` or `mix`). The container stands upright in the hand and is
tilted about its spout (which stays still) with joints 2, 4 and 6 only (q3 = π, q5 = 0: the arm moves in a
vertical plane). Feasible tilts are about 45–105° at 0.6–0.8 m reach, so the container has to be filled
well enough to pour below that. The contents follow a randomized heuristic, not a fluid simulation: flow
starts above an onset tilt that falls as the container fills, the flow rate grows with the tilt beyond it,
with bursts for grains, and the contents' centre of mass shifts with the tilt. Hand 0.45–0.65 kg, empty
container 0.03–0.35 kg, contents 0.06–0.76 kg. Episodes keep the arm randomization, the sensor model and
occasional pushes of the excitation episodes.

**Calibration** (`sim/calib.py`, `est/calibrate.py`). Weighing needs the arm's own gravity torques to
within a few hundredths of a N·m, better than the nominal model with ±10 % link masses and sensor offsets
of up to 0.5 N·m. Before experiments, hold the arm still at about 40 poses with the hand on (fingers in the
grasp posture, nothing held) and fit g(q) = Y(q) θ + b: link masses and first moments θ (one copy per
joint, which absorbs per-joint sensor gain errors) and sensor offsets b. The hand then counts as part of
the arm and what is weighed is the container and its contents. Every simulated episode emulates this
calibration with its own randomized arm and sensor, and stores the calibrated gravity torques `tau_g`.

**Estimators** (`est/weigh.py`), compared on held-out simulated episodes:

- `wrench`: least-squares flange wrench from the 7 torques, m = −F_z / g (the paper's baseline).
- `weight`: the same assumption (the load is a weight at an unknown point) with 3 unknowns (m and m·c in
  the horizontal plane) instead of 6; in the planar pour poses joints 2, 4 and 6 alone determine m.
- `TCN`: the network of `train/` with a mass head, input `tau − tau_g` (`--inputs residual`).

Both static methods are exact at rest whatever the centre of mass, and need the calibration. While the
arm moves they also read the inertial and friction torques as weight. Smoke test (48 episodes, 34 pouring;
the TCN trained 400 steps on CPU on the same episodes, so its numbers mean only that the pipeline works),
RMSE in grams on pouring episodes, change = mass change since the start (what pouring needs):

| method | model | at rest | moving | change, at rest | change, moving |
|---|---|---|---|---|---|
| wrench | nominal | 139 | 181 | 64 | 151 |
| weight | nominal | 135 | 167 | 36 | 124 |
| wrench | calibrated | 16 | 135 | 11 | 135 |
| weight | calibrated | 15 | 117 | 7 | 117 |
| TCN (smoke test) | residual | 14 | 22 | 17 | 24 |

**On the cluster**:

```bash
# CPU: 10 tasks x 1000 episodes, 70 % pouring (about 19 GB), and a held-out pouring test set
OUT=data/pour_v1 EXTRA="--task mix --pour-frac 0.7" sbatch --account=<account> hpc/gen_data_cpu.sbatch
OUT=data/pour_test PER_TASK=500 EXTRA="--task pour --seed 1" sbatch --account=<account> --array=0 hpc/gen_data_cpu.sbatch
# GPU: seeds 0-2, residual inputs, keep the best mass checkpoint, then evaluate on the test set
DATA=data/pour_v1 OUT=runs/pour TEST=data/pour_test EXTRA="--inputs residual --select mass" \
  sbatch --account=<account> --dependency=afterok:<data_job_id>:<test_job_id> hpc/pretrain_gpu.sbatch
# Ablation: raw torque inputs (no calibration)
DATA=data/pour_v1 OUT=runs/pour_raw TEST=data/pour_test EXTRA="--inputs raw --select mass" \
  sbatch --account=<account> --dependency=afterok:<data_job_id>:<test_job_id> hpc/pretrain_gpu.sbatch
```

The results table of each seed is in `runs/pour/s<seed>/weigh_test.txt`. Datasets made before this
extension lack `tau_g` and the calibration; regenerate them for `--inputs residual` and `est.weigh`.

**On the robot** (next): calibration poses with `python -m est.calibrate poses`, record and
`python -m est.calibrate fit`; then the pour controller (tilt about the spout with joints 2, 4, 6 and stop
at the target estimated change in mass) and fine-tuning on real pours weighed on a kitchen scale.

## Sources

- URDF and meshes: [Kinovarobotics/ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex),
  `kortex_description/arms/gen3/7dof` (BSD-3-Clause). Generated with xacro (dof=7, no gripper), with the
  ros2_control block removed and relative mesh paths.
- Inertial parameters match [MuJoCo Menagerie kinova_gen3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/kinova_gen3).

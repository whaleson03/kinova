# Kinova Gen3 7-DoF: payload and collision estimation from joint torque sensors

ROB-GY 6003 extra-credit project. Goal: estimate external joint torques and payload mass, and detect
collisions, using only the Gen3's built-in joint torque sensors (no extra sensors).

- Baseline: least-squares dynamics identification + generalized-momentum observer.
- Learned estimator: a temporal convolutional network (TCN), pretrained on randomized MuJoCo data, then
  fine-tuned on real-robot data.

What is in the repo now: the URDF, the MuJoCo training scene with labeled data generation, GPU
pretraining, real-robot excitation trajectories, and a collision check for them. Identification, real-data
logging and fine-tuning come next.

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
train/data.py        Features, train/val split by episode, GPU window sampler
train/model.py       Causal TCN: 7 external torques + 1 contact logit
train/pretrain.py    Pretraining loop and evaluation
hpc/                 Torch cluster: env setup, CPU data job, GPU pretraining job
tests/test_sim.py    Correctness checks
```

## Quick start (local)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt torch
python tests/test_sim.py                                          # 5 checks, about 1 s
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

## Sources

- URDF and meshes: [Kinovarobotics/ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex),
  `kortex_description/arms/gen3/7dof` (BSD-3-Clause). Generated with xacro (dof=7, no gripper), with the
  ros2_control block removed and relative mesh paths.
- Inertial parameters match [MuJoCo Menagerie kinova_gen3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/kinova_gen3).

# Kinova Gen3 7-DoF：只靠关节力矩传感器估计负载和碰撞

ROB-GY 6003 extra credit。目标：不加任何外部传感器，只用 Gen3 自带的关节力矩传感器，估计外力矩、负载质量，并检测碰撞。
做法：最小二乘辨识 + 广义动量观测器作为基线；神经网络先在 MuJoCo 仿真数据上预训练，再用真机数据微调。

这个仓库目前包含：**URDF**、**MuJoCo 训练场景**（随机化动力学、负载、外推力、传感器模型，并带标签批量生成数据）、
**真机激励轨迹生成**和**碰撞安全检查**。辨识、训练和真机采集代码后面再加。

## CPU 还是 GPU

| 步骤 | 跑在哪 | 原因 |
|---|---|---|
| 仿真生成数据（`sim/generate.py`） | **CPU** | MuJoCo 是 CPU 代码。7 个关节、不算碰撞，单核每秒能模拟约 20 秒；一个 48 核节点几分钟就能生成上万条 20 秒的轨迹。放到 GPU 上 GPU 会闲着（Torch 集群上 GPU 利用率太低的作业还会被取消）。 |
| 训练神经网络（之后加） | **GPU** | 数据量大、要扫消融（仿真数据量、真机数据量、随机化范围、多个种子），这一步 A100/H100 最有用。 |
| 最小二乘辨识、动量观测器 | CPU | 计算量很小，几秒钟。 |
| 真机实时运行 | CPU | 网络很小，导出成 numpy/ONNX 在控制电脑上跑。 |

## 目录

```
assets/urdf/   Kinova 官方 URDF（ros2_kortex 的 xacro 生成）：gen3_7dof.urdf（无腕部相机）、gen3_7dof_vision.urdf（有相机模块）
               和 STL 网格。BSD-3-Clause，见 assets/urdf/LICENSE
assets/mjcf/   由 sim/model.py 生成的 MuJoCo 模型，可以直接用 MuJoCo viewer 打开看：
               *_train.xml 训练用（无碰撞、1 kHz、力矩电机、末端带负载 body）
               *_check.xml 安全检查用（碰撞网格 + 桌面 + 挂袋小球）
sim/model.py        从 URDF 搭 MuJoCo 模型（URDF 是唯一的参数来源，Pinocchio 和 MuJoCo 读同一个文件）
sim/trajectories.py 参考轨迹：傅里叶激励 + 点到点停顿，仿真和真机共用；命令行生成真机轨迹集
sim/safety.py       轨迹碰撞检查：桌面、自碰撞、末端高度、挂着的负载
sim/episode.py      一条仿真轨迹：随机化机器人、负载、外推力、传感器，算标签
sim/generate.py     多进程批量生成数据集（npz 分片）
hpc/                Torch 集群：建环境、CPU 数组作业生成数据
tests/test_sim.py   正确性检查
```

## 快速开始（本地）

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python tests/test_sim.py                                  # 5 项检查，约 1 秒
python -m sim.generate --episodes 16 --out data/smoke     # 小数据集
python -m sim.trajectories --n 12 --T 30 --out trajs/real_set.npz   # 给真机的轨迹集，带安全检查
python -m mujoco.viewer --mjcf assets/mjcf/gen3_vision_train.xml  # 看训练场景
```

这台 Gen3 带腕部相机模块（vision module），所以默认用带相机的版本（`sim/model.py` 里 `VISION = True`）：末端质量 0.5 kg，
不带相机是 0.364 kg，差的 0.14 kg 会直接影响称重。换成不带相机的手臂时，把 `VISION` 改成 False，或者命令加 `--vision 0`。

确认方法（任选一个）：Kortex Web App 里能打开相机画面；或者用 Kortex API 的 `DeviceManagerClient.ReadAllDevices()`，
设备列表里有 `VISION` 类型的设备；或者看手腕末端有没有两个镜头（彩色 + 深度）。

## 在 Torch 集群上生成数据（CPU）

```bash
bash hpc/setup_env.sh                                           # 一次，建 /scratch/$USER/envs/gen3
mkdir -p slurm && sbatch --account=<你的账号> hpc/gen_data_cpu.sbatch   # 10 个任务 x 1000 条 = 1 万条
```

默认每条 20 秒、记录频率 500 Hz，每 1000 条约 1.4 GB。改参数：`OUT=data/v2 PER_TASK=2000 EXTRA="--log-hz 250" sbatch ...`。
第 i 条轨迹的随机种子固定为 `(seed, i)`，所以拆成多少个任务都能复现。

## 仿真里的物理和标签

力矩传感器在关节输出端，测的是传到连杆上的力矩：

```
(M(q) + A) q̈ + h(q, q̇) = τ_m − τ_fl(q̇) + Jᵀ F_push          （MuJoCo；负载算在 M、h 里）
τ_s = τ_m − A q̈ = M q̈ + h + τ_fl − Jᵀ F_push                 （传感器读数）
```

- A：电机转子折算惯量（传感器电机侧，看不到）；τ_m：控制器力矩减去电机侧摩擦；τ_fl：传感器连杆侧的摩擦（看得到）。
- **标签** `tau_ext = M0 q̈ + h0 + τ_fl − τ_s = Jᵀ F_push + τ_payload`，M0、h0 是同一台（随机化后的）机器人不带负载的动力学。
  也就是外推力加上负载对手臂的作用力（重力和惯性力）。
- **网络输入**（带噪声）：`q`、低通后的 `qd`、`tau = (1 + 比例误差) · 低通(延迟(τ_s)) + 偏置 + 噪声`。

每条轨迹随机化的东西（`sim/episode.py: sample_params`）：

| 类别 | 内容 |
|---|---|
| 连杆 | 质量 ±10%，质心 ±5 mm，惯量 ±15% |
| 驱动 | 转子惯量 0.05–0.3，电机侧和连杆侧库仑/粘性摩擦，控制器带宽 15–40 rad/s、阻尼比、前馈比例 |
| 负载 | 70% 的轨迹有负载：0.05–1.5 kg，质心离法兰 0–12 cm |
| 外推力 | 0–0.4 次/秒；70% 是 30–250 ms 的撞击（半正弦），30% 是 0.3–1.5 s 的持续推；3–40 N，作用在第 2–7 节连杆上，关节力矩不超过额定值的 60% |
| 传感器 | 力矩偏置、±3% 比例误差、噪声、50–300 Hz 低通、0–3 ms 延迟；编码器和速度噪声 |

`tests/test_sim.py` 检查了：Pinocchio 和 MuJoCo 对同一个 URDF 的逆动力学一致（误差 < 1e-5 N·m）；
传感器读数满足上面的等式；静止时负载标签等于 J_cᵀ m g（误差 < 0.01 N·m）；没有负载和外力时标签为 0；轨迹不超限。

## 真机轨迹和安全

`python -m sim.trajectories` 生成的每条轨迹都从中心姿态静止开始、静止结束，并且检查过：
关节限位留 0.15 rad 余量；速度不超过 0.6 rad/s（1–4 轴）/ 0.8 rad/s（5–7 轴），加速度 1 / 2 rad/s²（再乘 `--speed`，默认 0.6）；
连杆离桌面 ≥ 5 cm、自碰撞间隙 ≥ 1 cm、法兰离桌面 ≥ 15 cm、挂在法兰下 13 cm 的负载（半径 8 cm 的球）离桌面 ≥ 2 cm。
桌面默认和机器人底座同高（`--table-z` 可改）。检查只知道桌子和机器人自己，其他东西要你自己清开；跑真机时速度上限调低、急停放在手边。

## 来源

- URDF 和网格：[Kinovarobotics/ros2_kortex](https://github.com/Kinovarobotics/ros2_kortex) `kortex_description/arms/gen3/7dof`（BSD-3-Clause），
  用 xacro 生成（dof=7，无夹爪），删去 ros2_control 部分，网格路径改成相对路径。
- 惯性参数和 [MuJoCo Menagerie 的 kinova_gen3](https://github.com/google-deepmind/mujoco_menagerie/tree/main/kinova_gen3) 一致（它也是从 Kinova URDF 转来的）。

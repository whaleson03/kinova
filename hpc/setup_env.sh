#!/bin/bash
# One-time conda env for simulation (CPU) and training (GPU). Run from the repo root on a login node:
#   bash hpc/setup_env.sh
set -eo pipefail
cd "$(dirname "$0")/.."
ENV=${ENV:-/scratch/$USER/envs/gen3}
module purge
module load anaconda3/2025.06
[ -x "$ENV/bin/python" ] || conda create -y -p "$ENV" -c conda-forge --override-channels python=3.11
export PYTHONNOUSERSITE=1
"$ENV/bin/python" -m pip install --no-cache-dir --upgrade pip
"$ENV/bin/python" -m pip install --no-cache-dir -r requirements.txt
"$ENV/bin/python" -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
"$ENV/bin/python" tests/test_sim.py
"$ENV/bin/python" -c "import torch, mujoco; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| mujoco', mujoco.__version__)"
echo "ENV READY: $ENV"

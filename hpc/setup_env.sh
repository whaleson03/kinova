#!/bin/bash
# Conda env for data generation (CPU). From the repo root on a login node:  bash hpc/setup_env.sh
set -eo pipefail
cd "$(dirname "$0")/.."
ENV=${ENV:-/scratch/$USER/envs/gen3}
module purge
module load anaconda3/2025.06
[ -x "$ENV/bin/python" ] || conda create -y -p "$ENV" -c conda-forge --override-channels python=3.11
export PYTHONNOUSERSITE=1
"$ENV/bin/python" -m pip install --no-cache-dir --upgrade pip
"$ENV/bin/python" -m pip install --no-cache-dir -r requirements.txt
"$ENV/bin/python" tests/test_sim.py
echo "ENV READY: $ENV"

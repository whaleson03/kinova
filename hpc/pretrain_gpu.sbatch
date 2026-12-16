#!/bin/bash
#SBATCH --job-name=gen3-pretrain
#SBATCH --array=0-2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/%x_%A_%a.out
# Pretrain the estimator on the simulated dataset, one seed per array task (default seeds 0-2).
# The dataset is loaded onto the GPU once and windows are sampled there, so the GPU stays busy.
#   mkdir -p slurm && sbatch --account=<account> hpc/pretrain_gpu.sbatch
#   DATA=data/v1 EXTRA="--max-episodes 2000" OUT=runs/sim2k sbatch --account=<account> hpc/pretrain_gpu.sbatch
# Pouring model (README, "Pouring by feel"); TEST, if set, is a held-out dataset that est.weigh evaluates
# the trained model on, next to the static weighing baselines:
#   DATA=data/pour_v1 OUT=runs/pour TEST=data/pour_test EXTRA="--inputs residual --select mass" \
#     sbatch --account=<account> hpc/pretrain_gpu.sbatch
# Memory: 10k episodes at 500 Hz need about 9 GB of GPU memory and ~30 GB of host memory while loading.
set -eo pipefail
ENV=${ENV:-/scratch/$USER/envs/gen3}
DATA=${DATA:-data/v1}
OUT=${OUT:-runs/pretrain}
seed=${SLURM_ARRAY_TASK_ID:-0}
cd "$SLURM_SUBMIT_DIR"
echo "Start: $(date)  host: $(hostname)  seed $seed  data $DATA"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 60 > "slurm/gpu_${SLURM_JOB_ID}.csv" &
PYTHONNOUSERSITE=1 "$ENV/bin/python" -u -m train.pretrain --data "$DATA" --out "$OUT/s$seed" --seed "$seed" ${EXTRA:-}
kill %1 2>/dev/null || true
if [ -n "${TEST:-}" ]; then
  echo "Evaluating on $TEST: $(date)"
  PYTHONNOUSERSITE=1 "$ENV/bin/python" -u -m est.weigh --data "$TEST" --episodes "${TEST_EPISODES:-500}" \
    --model "$OUT/s$seed/model.pt" | tee "$OUT/s$seed/weigh_test.txt"
fi
echo "Finished: $(date)"

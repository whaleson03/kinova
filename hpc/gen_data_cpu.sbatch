#!/bin/bash
#SBATCH --job-name=gen3-simdata
#SBATCH --array=0-9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/%x_%A_%a.out
# Generate the simulated dataset on CPU nodes. MuJoCo runs on the CPU; a GPU would sit idle.
# Each array task makes PER_TASK episodes with its own episode indices, so the whole array is one
# reproducible dataset in $OUT. Pass your account on the command line:
#   mkdir -p slurm && sbatch --account=<account> hpc/gen_data_cpu.sbatch
#   OUT=data/v2 PER_TASK=2000 EXTRA="--log-hz 250" sbatch --account=<account> hpc/gen_data_cpu.sbatch
# Speed: about 20 simulated seconds per second per core. 1000 episodes of 20 s on 48 cores take well under
# a minute of simulation; 1000 episodes at 500 Hz take about 1.4 GB.
set -eo pipefail
ENV=${ENV:-/scratch/$USER/envs/gen3}
OUT=${OUT:-data/v1}
PER_TASK=${PER_TASK:-1000}
cd "$SLURM_SUBMIT_DIR"
start=$(( SLURM_ARRAY_TASK_ID * PER_TASK ))
echo "Start: $(date)  host: $(hostname)  episodes $start..$((start + PER_TASK - 1)) -> $OUT"
OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1 "$ENV/bin/python" -m sim.generate \
  --episodes "$PER_TASK" --start "$start" --workers "${SLURM_CPUS_PER_TASK:-48}" --out "$OUT" ${EXTRA:-}
echo "Finished: $(date)"

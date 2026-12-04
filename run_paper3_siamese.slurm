#!/bin/bash
# Paper 3 clean Siamese cross-session verification array launcher.
#SBATCH --job-name=p3siam
#SBATCH --account=def-czarnuch_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48000M
#SBATCH --time=1:30:00
#SBATCH --output=/scratch/%u/paper3_v2/logs/%x_%A_%a.out
set -euo pipefail
module purge
module load StdEnv/2023 python/3.11 cuda cudnn
source "$HOME/venvs/venv311/bin/activate"
cd "$HOME/projects/def-czarnuch/chenzz/toolbox"
RUNS="${RUNS:-$SCRATCH/paper3_v2/runs_probe.txt}"
LINE="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RUNS")"
[ -n "$LINE" ] || { echo "no line ${SLURM_ARRAY_TASK_ID} in $RUNS"; exit 1; }
echo "[task ${SLURM_ARRAY_TASK_ID}] $LINE"
# shellcheck disable=SC2086
python -u paper3_siamese.py train --prep "$SCRATCH/hiride2/prep" --out "$SCRATCH/paper3_v2/runs" $LINE

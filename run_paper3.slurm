#!/bin/bash
# Paper 3: one line of the run list per array task (see paper3.py).
#   mkdir -p $SCRATCH/paper3/logs
#   for g in all inputs rgbmask folds folds43; do python paper3.py runs $g --net siamese; done \
#       > $SCRATCH/paper3/runs_siamese.txt
#   sbatch --array=1-$(wc -l < $SCRATCH/paper3/runs_siamese.txt) \
#          --export=ALL,RUNS=$SCRATCH/paper3/runs_siamese.txt \
#          --output=$SCRATCH/paper3/logs/%x_%A_%a.out run_paper3.slurm
# Or one other paper3.py command (no array, no commas in it):
#   sbatch --export=ALL,CMD="relief --out $SCRATCH/paper3/runs --prep $SCRATCH/hiride2/prep --E 5" \
#          --output=$SCRATCH/paper3/logs/%x_%j.out run_paper3.slurm
#SBATCH --job-name=p3
#SBATCH --account=def-czarnuch_gpu
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64000M
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/%u/paper3/logs/%x_%A_%a.out
set -euo pipefail
module purge
module load StdEnv/2023 python/3.11 cuda cudnn
source "$HOME/venvs/venv311/bin/activate"
cd "$HOME/projects/def-czarnuch/chenzz/toolbox"
if [ -n "${CMD:-}" ]; then
    echo "[cmd] $CMD"
    # shellcheck disable=SC2086
    exec python -u paper3.py $CMD
fi
RUNS="${RUNS:-$SCRATCH/paper3/runs.txt}"
LINE="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$RUNS")"
[ -n "$LINE" ] || { echo "no line ${SLURM_ARRAY_TASK_ID} in $RUNS"; exit 1; }
echo "[task ${SLURM_ARRAY_TASK_ID}] $LINE"
# shellcheck disable=SC2086
python -u paper3.py train --prep "$SCRATCH/hiride2/prep" --out "$SCRATCH/paper3/runs" $LINE

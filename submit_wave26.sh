#!/bin/bash
# WAVE 26 -- the depth range around the person, re-measured (HIRIDE_HANDOFF 14.29).
#
#     cd ~/toolbox && git fetch && git reset --hard origin/master && bash submit_wave26.sh
#     ...afterwards:  bash collect_wave26.sh
#
# Submits 15 GPU cells (make_runs.py --wave 26: AlexNet-style network from scratch,
# baseline configuration, cross-session, depth, normalised person, --depth-slab-mm
# 1200 / 600 / 300, 5 seeds each, every line --skip-existing) at %8 on 1g.10gb slices --
# 2-6 min each, at most 1.5 GPU-hours -- then one CPU analysis job (afterany) that
# audits the run names, computes the subject-cluster intervals for every cell into
# stats_wave26.json (stats_final.json is NOT overwritten), pairs each narrowed cell
# with the 6,000 mm reference on identical test frames, and reports whether every
# older cell kept its value.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

PREP="${PREP:-$SCRATCH/hiride2/prep}"
RUNS="${RUNS:-$SCRATCH/hiride2/runs}"
RES="${RES:-$SCRATCH/hiride2/results}"
ACC_CPU=def-czarnuch_cpu
ACC_GPU=def-czarnuch_gpu

[ -f "$PREP/prep_meta.json" ] || { echo "no certified prep at $PREP"; exit 1; }
source ~/venvs/venv311/bin/activate
python make_runs.py --wave 26 > runs26.txt
N=$(wc -l < runs26.txt)
[ "$N" -eq 15 ] || { echo "expected 15 cells, make_runs.py --wave 26 gave $N"; exit 1; }
echo "wave 26: $N cells"
# A note, not a check: on a re-submission some cells exist already and
# --skip-existing keeps them. (A glob test, because `ls | grep -q` under pipefail
# reports failure exactly when a match is found.)
if compgen -G "$RUNS/results_*_slab*.json" > /dev/null; then
  echo "note: runs with a _slab tag already exist; --skip-existing will keep them:"
  ls "$RUNS" | grep '_slab.*json$' | head -20 || true
fi

cat > .wave26_analysis.sh <<'INNER'
#!/bin/bash
#SBATCH --job-name=hiride-w26-analysis
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64000M
#SBATCH --output=logs/%x_%j.out
set -uo pipefail
module purge; module load StdEnv/2023 python/3.11
source ~/venvs/venv311/bin/activate
R="$RES"; mkdir -p "$R"
step() { echo; echo "===================== $* ====================="; }

step "retag audit (must report NOTHING to rename)"
python hiride_retag.py --runs "$RUNS"

step "wave 26 run files"
ls "$RUNS" | grep '_slab.*json$' | sort || echo "NONE"

step "the depth-range cells against their reference, paired on identical frames"
python hiride_w26_paired.py --runs "$RUNS" --json "$R/wave26_paired.json" \
  || echo "PAIRED COMPARISON FAILED"

step "subject-cluster CIs over every cell (stats_wave26.json; stats_final.json untouched)"
rm -f "$R/stats_wave26.json"
python hiride_stats.py --runs "$RUNS" --boot 20000 --json "$R/stats_wave26.json" > "$R/stats_wave26.txt" \
  || { echo "STATS FAILED"; exit 1; }
tail -3 "$R/stats_wave26.txt"

step "did any older cell change, appear or vanish"
python - "$R" <<'PY'
import json, sys
R = sys.argv[1]
new = json.load(open(f"{R}/stats_wave26.json"))["cells"]
def key(c):
    return (c["policy"], c.get("guard"), c["modality"], c["arch"], c["condition"],
            c.get("bits", 16), c.get("permuted", False))
try:
    old = {key(c): c for c in json.load(open(f"{R}/stats_final.json"))["cells"]}
except FileNotFoundError:
    old = {}
    print("WARNING: no stats_final.json here, so nothing can be compared")
newk = {key(c): c for c in new}
moved = [(k, old[k]["frame_acc_mean"], c["frame_acc_mean"]) for k, c in newk.items()
         if k in old and abs(old[k]["frame_acc_mean"] - c["frame_acc_mean"]) > 1e-12]
added = [k for k in newk if k not in old]
gone = [k for k in old if k not in newk]
print(f"cells in stats_final.json: {len(old)}; in stats_wave26.json: {len(new)}; "
      f"new: {len(added)}; vanished: {len(gone)}; older cells whose mean changed: {len(moved)}")
for k in added: print("  new:", k)
for k in gone: print("  VANISHED:", k)
for k, a, b in moved[:20]: print("  CHANGED:", k, a, b)
PY
echo; echo "analysis complete -> $R"
INNER

EXP="ALL,PREP=$PREP,RUNS=$RUNS,RES=$RES"
JW26=$(sbatch --parsable --account=$ACC_GPU --time=0:30:00 \
       --array=1-${N}%8 \
       --export="$EXP,RUNS_FILE=$PWD/runs26.txt,OUT=$RUNS" run_hiride.slurm)
JANA=$(sbatch --parsable --account=$ACC_CPU --dependency=afterany:$JW26 \
       --export="$EXP" .wave26_analysis.sh)

cat <<EOT

submitted:
  $JW26  wave 26   (GPU array $N cells, %8, 30 min limit per cell)
  $JANA  ANALYSIS  (CPU, afterany wave 26)

afterwards:  bash collect_wave26.sh
EOT

cat > collect_wave26.sh <<'INNER'
#!/bin/bash
cd "$(dirname "$0")"
echo "=================== job states (anything not COMPLETED is a problem) ==================="
sacct -u "$USER" -S $(date -d '-3 days' +%F) -X --format=JobID%16,JobName%22,State%12,Elapsed \
  | grep -E "hiride|JobID" | tail -30
echo
f=$(ls -t logs/hiride-w26-analysis_*.out 2>/dev/null | head -1)
if [ -n "$f" ]; then
  echo "--- $f"
  grep -v "oneDNN\|cuInit\|TF-TRT\|To enable\|cpu_feature\|^$" "$f"
else
  echo "analysis log not written yet"
fi
INNER
chmod +x collect_wave26.sh

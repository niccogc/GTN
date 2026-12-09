#!/bin/bash
#BSUB -q hpc
#BSUB -J "params_time_sweep[1-16]%16"
#BSUB -W 12:00
#BSUB -n 4
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o logs/%J_%I_params_time.out
#BSUB -e logs/%J_%I_params_time.err

# =============================================================================
# Full parameter/time-vs-accuracy sweep on CPU (LSF / bsub)
# =============================================================================
#
# Grid (kept in sync with paper_scripts/params_time_vs_accuracy.py):
#   tasks     : regression -> abalone, classification -> winequalityc
#   models    : CPD, MPS (= MPO2), LMPO2, MMPO2
#   trainers  : N = NTN (Newton), G = GTN (gradient)
#   L         : 2, 3, 4
#   R (bond)  : 2, 4, 6, 8; for CPD the actual rank is R**2
#   seeds     : 42, 10090, 32874
#
# Each array task owns one (model, trainer, task) block and runs its
# 3 L x 4 R x 3 seeds = 36 configurations sequentially. 16 blocks in total.
#
# Submit:
#   bsub < submit_missing/submit_params_time_cpu.sh
#
# Override the grid at submit time, e.g.:
#   L_VALUES=2,3 R_VALUES=2,3 SEEDS=42 bsub < submit_missing/submit_params_time_cpu.sh
#   REGRESSION_DATASET=concrete CLASSIFICATION_DATASET=iris \
#       bsub < submit_missing/submit_params_time_cpu.sh
#   OUTPUT_ROOT=$HOME/GTN/param_time_plots_runs bsub < submit_missing/submit_params_time_cpu.sh
# Re-run configurations even if results.json exists:
#   FORCE=1 bsub < submit_missing/submit_params_time_cpu.sh
#
# After the array has finished, build both figures on the login node with:
#   source .venv/bin/activate
#   python paper_scripts/params_time_vs_accuracy.py
# =============================================================================

set -euo pipefail

cd "$HOME/GTN"
source .venv/bin/activate

if [ -f missing.env ]; then
    source missing.env
fi

mkdir -p logs

# One entry per array task: "<model> <trainer> <task>".
COMBINATIONS=(
    "CPD   N regression"
    "CPD   G regression"
    "MPS   N regression"
    "MPS   G regression"
    "LMPO2 N regression"
    "LMPO2 G regression"
    "MMPO2 N regression"
    "MMPO2 G regression"
    "CPD   N classification"
    "CPD   G classification"
    "MPS   N classification"
    "MPS   G classification"
    "LMPO2 N classification"
    "LMPO2 G classification"
    "MMPO2 N classification"
    "MMPO2 G classification"
)

NUM_EXPERIMENTS=${#COMBINATIONS[@]}

if [ -z "${LSB_JOBINDEX:-}" ]; then
    echo "This script is meant to run as an LSF array (bsub)." >&2
    echo "Set LSB_JOBINDEX=1..${NUM_EXPERIMENTS} to run a single block." >&2
    exit 1
fi

IDV=$((LSB_JOBINDEX - 1))
if (( IDV < 0 || IDV >= NUM_EXPERIMENTS )); then
    echo "Array index ${LSB_JOBINDEX} outside 1..${NUM_EXPERIMENTS}" >&2
    exit 1
fi

read -r MODEL TRAINER TASK <<< "${COMBINATIONS[$IDV]}"
echo "Task ${LSB_JOBINDEX}/${NUM_EXPERIMENTS}: model=${MODEL} trainer=${TRAINER} task=${TASK}"

# Full grid by default; override from the environment if needed.
SEEDS="${SEEDS:-42,10090,32874}"
L_VALUES="${L_VALUES:-2,3,4}"
R_VALUES="${R_VALUES:-2,4,6}"
REGRESSION_DATASET="${REGRESSION_DATASET:-obesity}"
CLASSIFICATION_DATASET="${CLASSIFICATION_DATASET:-car_evaluation}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/GTN/param_time_plots_runs}"
if [[ "$MODEL" == "CPD" ]]; then
    R_VALUES="${CPD_R_VALUES:-4,16,32}"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

python paper_scripts/params_time_vs_accuracy.py \
    --run --jobs 1 --no-plot \
    --models "$MODEL" \
    --trainers "$TRAINER" \
    --tasks "$TASK" \
    --regression-dataset "$REGRESSION_DATASET" \
    --classification-dataset "$CLASSIFICATION_DATASET" \
    --seeds "$SEEDS" \
    --L "$L_VALUES" \
    --R "$R_VALUES" \
    --output-root "$OUTPUT_ROOT" \
    ${FORCE:+--force}

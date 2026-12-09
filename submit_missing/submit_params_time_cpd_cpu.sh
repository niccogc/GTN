#!/bin/bash
#BSUB -q hpc
#BSUB -J "params_time_cpd[1-4]%4"
#BSUB -W 24:00
#BSUB -n 10
#BSUB -R "rusage[mem=8GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o logs/%J_%I_params_time_cpd.out
#BSUB -e logs/%J_%I_params_time_cpd.err

# =============================================================================
# CPD-only parameter/time sweep on CPU (LSF / bsub)
# =============================================================================
#
# Runs only CPD, with the new rank semantics: model.bond_dim = R**2.
# 4 array tasks = 2 trainers x 2 tasks:
#   regression      -> abalone
#   classification  -> winequalityc
#
# Each task runs L x R x seeds = 3 x 4 x 3 = 36 configurations sequentially.
# Existing CPD results with the old rank=R are automatically considered
# incomplete by params_time_vs_accuracy.py.
#
# Submit:
#   bsub < submit_missing/submit_params_time_cpd_cpu.sh
# Force a complete CPD re-run:
#   FORCE=1 bsub < submit_missing/submit_params_time_cpd_cpu.sh
#
# After the array finishes, rebuild the figures with:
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
    "CPD N regression"
    "CPD G regression"
    "CPD N classification"
    "CPD G classification"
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

SEEDS="${SEEDS:-42,10090,32874}"
L_VALUES="${L_VALUES:-2,3,4}"
R_VALUES="${R_VALUES:-2,4,6,8}"
REGRESSION_DATASET="${REGRESSION_DATASET:-abalone}"
CLASSIFICATION_DATASET="${CLASSIFICATION_DATASET:-winequalityc}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/GTN/param_time_plots_runs}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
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

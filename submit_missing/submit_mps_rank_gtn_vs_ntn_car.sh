#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "mps_rank_car_evaluation[1-2]%2"
#BSUB -W 12:00
#BSUB -n 4
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o logs/%J_%I_mps_rank_car_evaluation.out
#BSUB -e logs/%J_%I_mps_rank_car_evaluation.err
#BSUB -gpu "num=1:mode=exclusive_process"

# =============================================================================
# MPS (MPO2) rank sweep on GPU: NTN vs GTN on car_evaluation Marketing
# =============================================================================
#
# Same grid as the Abalone submission, but with the classification dataset
# ``car_evaluation`` (UCI car_evaluation Marketing):
#   model    : MPS (Hydra model=mpo2)
#   dataset  : car_evaluation (classification)
#   L        : 3
#   ranks    : 2, 4, 6, ..., 48 (step 2)
#   trainers : ntn (N) and gtn (G)
#   seeds    : 42, 10090, 32874
#
# Two array tasks only:
#   task 1 = NTN, all 12 ranks x 3 seeds = 36 sequential runs
#   task 2 = GTN, all 12 ranks x 3 seeds = 36 sequential runs
#
# Timings are written under ``param_time_plots_runs_gpu`` (dataset subfolder
# ``car_evaluation``), so they do not mix with the CPU results in
# ``param_time_plots_runs``.
#
# Submit:
#   bsub < submit_missing/submit_mps_rank_gtn_vs_ntn_car_evaluation.sh
#
# Override at submit time, e.g.:
#   SEEDS=42 RANKS=10,12 bsub < submit_missing/submit_mps_rank_gtn_vs_ntn_car_evaluation.sh
# Re-run already-finished configurations:
#   FORCE=1 bsub < submit_missing/submit_mps_rank_gtn_vs_ntn_car_evaluation.sh
#
# After the array has finished, build the figures on the login node with:
#   source .venv/bin/activate
#   python paper_scripts/mps_rank_gtn_vs_ntn.py            # both side by side
#   python paper_scripts/mps_rank_gtn_vs_ntn.py --dataset car_evaluation   # car_evaluation only
# =============================================================================

set -euo pipefail

cd "$HOME/GTN"
source .venv/bin/activate

if [ -f missing.env ]; then
    source missing.env
fi

mkdir -p logs

TRAINERS=(ntn gtn)
NUM_EXPERIMENTS=${#TRAINERS[@]}

if [ -z "${LSB_JOBINDEX:-}" ]; then
    echo "This script is meant to run as an LSF array (bsub)." >&2
    echo "Set LSB_JOBINDEX=1..${NUM_EXPERIMENTS} to run a single job." >&2
    exit 1
fi

IDV=$((LSB_JOBINDEX - 1))
if (( IDV < 0 || IDV >= NUM_EXPERIMENTS )); then
    echo "Array index ${LSB_JOBINDEX} outside 1..${NUM_EXPERIMENTS}" >&2
    exit 1
fi

TRAINER=${TRAINERS[$IDV]}

DATASET="${DATASET:-car_evaluation}"
SEEDS="${SEEDS:-42,10090,32874}"
RANKS="${RANKS:-2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/GTN/param_time_plots_runs_gpu}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

echo "Task ${LSB_JOBINDEX}/${NUM_EXPERIMENTS}: dataset=${DATASET} trainer=${TRAINER} ranks=${RANKS} seeds=${SEEDS}"

python paper_scripts/mps_rank_gtn_vs_ntn.py \
    --run --no-plot --jobs 1 \
    --dataset "$DATASET" \
    --trainers "$TRAINER" \
    --ranks "$RANKS" \
    --seeds "$SEEDS" \
    --output-root "$OUTPUT_ROOT" \
    ${FORCE:+--force}

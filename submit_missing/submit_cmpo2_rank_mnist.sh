#!/bin/bash
#BSUB -q gpua100
#BSUB -J "cmpo2_rank_mnist[1-2]%2"
#BSUB -W 12:00
#BSUB -n 4
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o logs/%J_%I_cmpo2_rank_mnist.out
#BSUB -e logs/%J_%I_cmpo2_rank_mnist.err
#BSUB -gpu "num=1:mode=exclusive_process"

# =============================================================================
# CMPO2 rank sweep on GPU: NTN vs GTN on MNIST
# =============================================================================
#
# Grid:
#   model       : CMPO2 (Hydra model=cmpo2)
#   dataset     : _mnist (label MNIST, classification)
#   L           : 3
#   n_patches   : 7
#   rank_patch  : 7 (fixed)
#   rank_pixel  : 2, 6, 10, 14, 18 (swept)
#   trainers    : ntn (N) and gtn (G)
#   seeds       : 42, 10090, 32874
#
# Two array tasks only:
#   task 1 = NTN, all 5 ranks x 3 seeds = 15 sequential runs
#   task 2 = GTN, all 5 ranks x 3 seeds = 15 sequential runs
#
# Results go under:
#   param_time_plots_runs_gpu/{trainer}/MNIST/cmpo2/L3_rp{R}_rpa7_seed{seed}
#
# Submit:
#   bsub < submit_missing/submit_cmpo2_rank_mnist.sh
#
# Override at submit time, e.g.:
#   SEEDS=42 RANKS=2,6 bsub < submit_missing/submit_cmpo2_rank_mnist.sh
#   DATA_DIR=/path/to/mnist_data bsub < submit_missing/submit_cmpo2_rank_mnist.sh
# Re-run already-finished configurations:
#   FORCE=1 bsub < submit_missing/submit_cmpo2_rank_mnist.sh
#
# After the array has finished, build the figures on the login node with:
#   source .venv/bin/activate
#   python paper_scripts/cmpo2_rank_gtn_vs_ntn.py --dataset MNIST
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

SEEDS="${SEEDS:-42,10090,32874}"
RANKS="${RANKS:-2,6,10,14,18}"
DATA_DIR="${DATA_DIR:-$HOME/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/GTN/param_time_plots_runs_gpu}"

mkdir -p "$DATA_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export NTN_MEMORY_CAP="${NTN_MEMORY_CAP:-60}"

echo "Task ${LSB_JOBINDEX}/${NUM_EXPERIMENTS}: trainer=${TRAINER} ranks=${RANKS} seeds=${SEEDS} data=${DATA_DIR}"

python paper_scripts/cmpo2_rank_gtn_vs_ntn.py \
    --run --no-plot --jobs 1 \
    --dataset MNIST \
    --trainers "$TRAINER" \
    --ranks "$RANKS" \
    --seeds "$SEEDS" \
    --output-root "$OUTPUT_ROOT" \
    --data-dir "$DATA_DIR" \
    ${FORCE:+--force}

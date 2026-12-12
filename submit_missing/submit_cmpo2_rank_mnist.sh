#!/bin/bash
#BSUB -q gpuh100
#BSUB -J "cmpo2_rank_mnist"
#BSUB -W 8:00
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
#   trainers    : ntn (N) only
#   seeds       : 42, 10090, 32874
#
# Single trainer only: NTN, all 5 ranks x 3 seeds = 15 sequential runs.
# This is submitted as a plain (non-array) job; add "gtn" to TRAINERS and
# submit as an array if you also want the GTN sweep.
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

TRAINERS=(ntn)
NUM_EXPERIMENTS=${#TRAINERS[@]}

# LSF sets LSB_JOBINDEX=0 for a plain (non-array) job and leaves it unset
# when run directly, so both map to the first (and only) task.
JOB_INDEX="${LSB_JOBINDEX:-1}"
if [ "$JOB_INDEX" -eq 0 ]; then
    JOB_INDEX=1
fi

if (( JOB_INDEX < 1 || JOB_INDEX > NUM_EXPERIMENTS )); then
    echo "Array index ${JOB_INDEX} outside 1..${NUM_EXPERIMENTS}" >&2
    exit 1
fi

IDV=$((JOB_INDEX - 1))
TRAINER=${TRAINERS[$IDV]}

SEEDS="${SEEDS:-42,10090,32874}"
RANKS="${RANKS:-2,6,10,14,18}"
DATA_DIR="${DATA_DIR:-$HOME/data}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/GTN/param_time_plots_runs_gpu}"

mkdir -p "$DATA_DIR"

# The NTN task previously hit the 12 h wall limit inside one configuration
# (rp6/seed10090) and never reached the later ranks. Wrap every run in
# `timeout` and cap the contraction-path search so one bad configuration
# cannot block the rest of the sweep.
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
PATIENCE="${PATIENCE:-3}"
export QUIMB_CONTRACT_MAX_TIME="${QUIMB_CONTRACT_MAX_TIME:-120}"
export PYTHONUNBUFFERED=1

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-10}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export NTN_MEMORY_CAP="${NTN_MEMORY_CAP:-60}"

DATASET_LABEL="MNIST"
DATASET_CFG="_mnist"
MODEL_CFG="cmpo2"
L_VALUE=3
N_PATCHES=7
RANK_PATCH=7

is_complete() {
    local results="$1/results.json"
    [ -f "$results" ] || return 1
    python - "$results" <<'PY' >/dev/null 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = (d.get("success") or d.get("singular")) and d.get("test_quality") is not None
raise SystemExit(0 if ok else 1)
PY
}

echo "Task ${JOB_INDEX}/${NUM_EXPERIMENTS}: trainer=${TRAINER} ranks=${RANKS} seeds=${SEEDS} data=${DATA_DIR}"
echo "Per-run timeout: ${RUN_TIMEOUT}s | NTN patience: ${PATIENCE} | path cap: ${QUIMB_CONTRACT_MAX_TIME}s"

for rank in ${RANKS//,/ }; do
    for seed in ${SEEDS//,/ }; do
        out_dir="$OUTPUT_ROOT/$TRAINER/$DATASET_LABEL/$MODEL_CFG/L${L_VALUE}_rp${rank}_rpa${RANK_PATCH}_seed${seed}"
        log_file="$OUTPUT_ROOT/logs/cmpo2_${DATASET_LABEL}_${TRAINER}_rp${rank}_rpa${RANK_PATCH}_seed${seed}.log"

        if [ -z "${FORCE:-}" ] && is_complete "$out_dir"; then
            echo "[skip   ] $TRAINER rp=$rank seed=$seed"
            continue
        fi

        mkdir -p "$out_dir" "$(dirname "$log_file")"

        overrides=(
            model="$MODEL_CFG"
            dataset="$DATASET_CFG"
            trainer="$TRAINER"
            model.L="$L_VALUE"
            model.n_patches="$N_PATCHES"
            model.rank_pixel="$rank"
            model.rank_patch="$RANK_PATCH"
            seed="$seed"
            trainer.evaluate_test=true
            use_best_config=false
            skip_completed=false
            update_tracking=false
            "+data_dir=$DATA_DIR"
        )
        if [ "$TRAINER" = "ntn" ] && [ -n "$PATIENCE" ]; then
            overrides+=("trainer.patience=$PATIENCE")
        fi

        echo "[run    ] $TRAINER rp=$rank seed=$seed"
        set +e
        timeout --signal=TERM --kill-after=30 "$RUN_TIMEOUT" \
            python -u run.py "${overrides[@]}" \
            hydra.run.dir="$out_dir" > "$log_file" 2>&1
        rc=$?
        set -e

        if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            echo "[TIMEOUT ${RUN_TIMEOUT}s] $TRAINER rp=$rank seed=$seed"
            echo "[TIMEOUT] killed after ${RUN_TIMEOUT}s; results.json was not written" >> "$log_file"
        elif [ "$rc" -ne 0 ]; then
            echo "[FAIL rc=$rc] $TRAINER rp=$rank seed=$seed (see $log_file)"
        else
            echo "[done   ] $TRAINER rp=$rank seed=$seed"
        fi
    done
done

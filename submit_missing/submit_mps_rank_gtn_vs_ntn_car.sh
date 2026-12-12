#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "mps_rank_car_evaluation[1-2]%2"
#BSUB -W 24:00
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
# Per-run timeout (seconds) and contraction-path cap:
#   RUN_TIMEOUT=300 QUIMB_CONTRACT_MAX_TIME=60 bsub < submit_missing/submit_mps_rank_gtn_vs_ntn_car.sh
# Re-run already-finished configurations:
#   FORCE=1 bsub < submit_missing/submit_mps_rank_gtn_vs_ntn_car.sh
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

# A single pathological contraction-path search previously ran for >11 h and
# consumed the whole array wall time, so later ranks never started. Each run
# is therefore wrapped in `timeout`: a stuck configuration is killed and the
# sweep continues with the next rank/seed. The hard cap on the path search
# keeps that case bounded without changing the default run.py behaviour for
# other experiments.
RUN_TIMEOUT="${RUN_TIMEOUT:-1800}"
PATIENCE="${PATIENCE:-3}"
export QUIMB_CONTRACT_MAX_TIME="${QUIMB_CONTRACT_MAX_TIME:-120}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export PYTHONUNBUFFERED=1

MODEL_CFG="mpo2"
L_VALUE=3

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

echo "Task ${LSB_JOBINDEX}/${NUM_EXPERIMENTS}: dataset=${DATASET} trainer=${TRAINER} ranks=${RANKS} seeds=${SEEDS}"
echo "Per-run timeout: ${RUN_TIMEOUT}s | NTN patience: ${PATIENCE} | path cap: ${QUIMB_CONTRACT_MAX_TIME}s"

for rank in ${RANKS//,/ }; do
    for seed in ${SEEDS//,/ }; do
        out_dir="$OUTPUT_ROOT/$TRAINER/$DATASET/$MODEL_CFG/L${L_VALUE}_R${rank}_seed${seed}"
        log_file="$OUTPUT_ROOT/logs/mps_rank_${DATASET}_${TRAINER}_R${rank}_seed${seed}.log"

        if [ -z "${FORCE:-}" ] && is_complete "$out_dir"; then
            echo "[skip   ] $TRAINER R=$rank seed=$seed"
            continue
        fi

        mkdir -p "$out_dir" "$(dirname "$log_file")"

        overrides=(
            model="$MODEL_CFG"
            dataset="$DATASET"
            trainer="$TRAINER"
            model.L="$L_VALUE"
            model.bond_dim="$rank"
            seed="$seed"
            trainer.evaluate_test=true
            use_best_config=false
            skip_completed=false
            update_tracking=false
        )
        if [ "$TRAINER" = "ntn" ] && [ -n "$PATIENCE" ]; then
            overrides+=("trainer.patience=$PATIENCE")
        fi

        echo "[run    ] $TRAINER R=$rank seed=$seed"
        set +e
        timeout --signal=TERM --kill-after=30 "$RUN_TIMEOUT" \
            python -u run.py "${overrides[@]}" \
            hydra.run.dir="$out_dir" > "$log_file" 2>&1
        rc=$?
        set -e

        if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            echo "[TIMEOUT ${RUN_TIMEOUT}s] $TRAINER R=$rank seed=$seed"
            echo "[TIMEOUT] killed after ${RUN_TIMEOUT}s; results.json was not written" >> "$log_file"
        elif [ "$rc" -ne 0 ]; then
            echo "[FAIL rc=$rc] $TRAINER R=$rank seed=$seed (see $log_file)"
        else
            echo "[done   ] $TRAINER R=$rank seed=$seed"
        fi
    done
done

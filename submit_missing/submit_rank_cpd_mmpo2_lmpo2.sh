#!/bin/bash
#BSUB -q gpuv100
#BSUB -J "rank_cpd_mmpo2_lmpo2[1-12]%6"
#BSUB -W 12:00
#BSUB -n 4
#BSUB -R "rusage[mem=4GB]"
#BSUB -R "span[hosts=1]"
#BSUB -o logs/%J_%I_rank_family.out
#BSUB -e logs/%J_%I_rank_family.err
#BSUB -gpu "num=1:mode=exclusive_process"

# =============================================================================
# CPD / MMPO2 / LMPO2 rank ablation on GPU: NTN vs GTN on abalone + car_evaluation
# =============================================================================
#
# Same ablation grid as the MPS (MPO2) rank sweep, so all models can be drawn
# on one time-to-best vs trainable-parameters figure:
#   models   : CPD (cpda), MMPO2 (mmpo2), LMPO2 (lmpo2)
#   datasets : abalone (regression), car_evaluation (classification)
#   L        : 3
#   ranks    : 2, 4, 6, ..., 48 (step 2)   [same as MPS]
#   trainers : ntn (N) and gtn (G)
#   seeds    : 42, 10090, 32874            [same as MPS]
#
# Rank semantics match paper_scripts/params_time_vs_accuracy.py: the plotted
# sweep axis is R, and CPD is run with model.bond_dim = R**2 (CPD parameters
# scale as phys_dim * r while MPS scales as phys_dim * r**2, so R**2 puts the
# two models at comparable parameter counts).
#
# 12 array tasks, one per (model, trainer, dataset):
#   task 1..12 = each block runs 24 ranks x 3 seeds = 72 sequential runs.
#
# Timings are written under ``param_time_plots_runs_gpu`` in the layout used
# by params_time_vs_accuracy.py:
#   {trainer}/{dataset}/{model_cfg}/L3_R{R}_seed{seed}/results.json
#
# Submit:
#   bsub < submit_missing/submit_rank_cpd_mmpo2_lmpo2.sh
#
# Override at submit time, e.g.:
#   SEEDS=42 RANKS=2,4,6 bsub < submit_missing/submit_rank_cpd_mmpo2_lmpo2.sh
#   DATASET=car_evaluation bsub < submit_missing/submit_rank_cpd_mmpo2_lmpo2.sh
# Re-run already-finished configurations:
#   FORCE=1 bsub < submit_missing/submit_rank_cpd_mmpo2_lmpo2.sh
#
# After the array has finished, build figures on the login node with:
#   source .venv/bin/activate
#   python paper_scripts/params_time_vs_accuracy.py --no-plot \
#       --output-root "$HOME/GTN/param_time_plots_runs_gpu" \
#       --models CPD,LMPO2,MMPO2 \
#       --regression-dataset abalone --classification-dataset car_evaluation
# =============================================================================

set -euo pipefail

cd "$HOME/GTN"
source .venv/bin/activate

if [ -f missing.env ]; then
    source missing.env
fi

mkdir -p logs

# One entry per array task: "<model cfg> <trainer> <dataset>".
COMBINATIONS=(
    "cpda  ntn abalone"
    "cpda  gtn abalone"
    "cpda  ntn car_evaluation"
    "cpda  gtn car_evaluation"
    "mmpo2 ntn abalone"
    "mmpo2 gtn abalone"
    "mmpo2 ntn car_evaluation"
    "mmpo2 gtn car_evaluation"
    "lmpo2 ntn abalone"
    "lmpo2 gtn abalone"
    "lmpo2 ntn car_evaluation"
    "lmpo2 gtn car_evaluation"
)

NUM_EXPERIMENTS=${#COMBINATIONS[@]}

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

read -r MODEL_CFG TRAINER DATASET <<< "${COMBINATIONS[$IDV]}"

# Same ablation grid as the MPS rank sweep.
SEEDS="${SEEDS:-42,10090,32874}"
RANKS="${RANKS:-2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40,42,44,46,48}"
L_VALUE="${L_VALUE:-3}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HOME/GTN/param_time_plots_runs_gpu}"

# External run controls (same as the MPS/CMPO2 rank submissions). A single
# pathological contraction-path search can otherwise eat the whole array wall
# time, so each run is capped and one bad configuration cannot block the rest.
# NTN patience is 2 for this ablation (tighter than the MPS sweep's 3, which
# matters most on car_evaluation where later epochs tend to go singular).
RUN_TIMEOUT="${RUN_TIMEOUT:-1800}"
PATIENCE="${PATIENCE:-2}"
export QUIMB_CONTRACT_MAX_TIME="${QUIMB_CONTRACT_MAX_TIME:-120}"
export PYTHONUNBUFFERED=1

# LMPO2 only: fixed contraction/reduction factor for this ablation.
LMPO2_REDUCTION_FACTOR="${LMPO2_REDUCTION_FACTOR:-0.5}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

is_complete() {
    local results="$1/results.json"
    local expected_bond="$2"
    [ -f "$results" ] || return 1
    python - "$results" "$expected_bond" <<'PY' >/dev/null 2>&1
import json, sys
d = json.load(open(sys.argv[1]))
ok = (d.get("success") or d.get("singular")) and d.get("test_quality") is not None
if ok:
    stored = d.get("config", {}).get("model", {}).get("bond_dim")
    if stored is not None and int(stored) != int(sys.argv[2]):
        ok = False
raise SystemExit(0 if ok else 1)
PY
}

echo "Task ${LSB_JOBINDEX}/${NUM_EXPERIMENTS}: model=${MODEL_CFG} trainer=${TRAINER} dataset=${DATASET}"
echo "Ranks=${RANKS} seeds=${SEEDS} L=${L_VALUE}"
echo "Per-run timeout: ${RUN_TIMEOUT}s | NTN patience: ${PATIENCE} | path cap: ${QUIMB_CONTRACT_MAX_TIME}s"

for rank in ${RANKS//,/ }; do
    for seed in ${SEEDS//,/ }; do
        # CPD: conceptual rank R -> bond_dim R**2 (see header).
        bond_dim="$rank"
        if [ "$MODEL_CFG" = "cpda" ]; then
            bond_dim=$((rank * rank))
        fi

        out_dir="$OUTPUT_ROOT/$TRAINER/$DATASET/$MODEL_CFG/L${L_VALUE}_R${rank}_seed${seed}"
        log_file="$OUTPUT_ROOT/logs/${MODEL_CFG}_${DATASET}_${TRAINER}_R${rank}_seed${seed}.log"

        if [ -z "${FORCE:-}" ] && is_complete "$out_dir" "$bond_dim"; then
            echo "[skip   ] $TRAINER $MODEL_CFG R=$rank (bd=$bond_dim) seed=$seed"
            continue
        fi

        mkdir -p "$out_dir" "$(dirname "$log_file")"

        overrides=(
            model="$MODEL_CFG"
            dataset="$DATASET"
            trainer="$TRAINER"
            model.L="$L_VALUE"
            model.bond_dim="$bond_dim"
            seed="$seed"
            trainer.evaluate_test=true
            use_best_config=false
            skip_completed=false
            update_tracking=false
        )
        if [ "$MODEL_CFG" = "lmpo2" ]; then
            overrides+=("model.reduction_factor=$LMPO2_REDUCTION_FACTOR")
        fi
        if [ "$TRAINER" = "ntn" ] && [ -n "$PATIENCE" ]; then
            overrides+=("trainer.patience=$PATIENCE")
        fi

        echo "[run    ] $TRAINER $MODEL_CFG R=$rank (bd=$bond_dim) seed=$seed"
        set +e
        timeout --signal=TERM --kill-after=30 "$RUN_TIMEOUT" \
            python -u run.py "${overrides[@]}" \
            hydra.run.dir="$out_dir" > "$log_file" 2>&1
        rc=$?
        set -e

        if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then
            echo "[TIMEOUT ${RUN_TIMEOUT}s] $TRAINER $MODEL_CFG R=$rank (bd=$bond_dim) seed=$seed"
            echo "[TIMEOUT] killed after ${RUN_TIMEOUT}s; results.json was not written" >> "$log_file"
        elif [ "$rc" -ne 0 ]; then
            echo "[FAIL rc=$rc] $TRAINER $MODEL_CFG R=$rank (bd=$bond_dim) seed=$seed (see $log_file)"
        else
            echo "[done   ] $TRAINER $MODEL_CFG R=$rank (bd=$bond_dim) seed=$seed"
        fi
    done
done

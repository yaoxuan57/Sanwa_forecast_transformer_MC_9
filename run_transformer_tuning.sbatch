#!/bin/bash
#SBATCH -A prj0000000262
#SBATCH -p testqueue
#SBATCH -N 1
#SBATCH --gpus=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 10:00:00
#SBATCH -J transformer_tuning
# Slurm default logs disabled; stdout/stderr go under trial_<N>_<target>_job<id>_transformer/ (see TRIAL below).
#SBATCH -o /dev/null
#SBATCH -e /dev/null

set -euo pipefail

# --- Timestamp / window rules (see forecast_sweep_common.compute_timestep_window_start_indices) ---
# Max gap: every consecutive row-to-row Δt inside a window must be ≤ this (seconds). Default 300 = 5 minutes (Sanwa).
MAX_CONSECUTIVE_TIMESTAMP_GAP_SECONDS=${MAX_CONSECUTIVE_TIMESTAMP_GAP_SECONDS:-300}
# Nominal cadence (optional): set REQUIRE_UNIFORM_TIMESTEP=1 to also require each step ≈ UNIFORM_STEP_SECONDS ± UNIFORM_TOL_SECONDS.
# Default 0 = do NOT use nominal spacing; only the max-gap rule above filters windows.
REQUIRE_UNIFORM_TIMESTEP=${REQUIRE_UNIFORM_TIMESTEP:-0}
UNIFORM_STEP_SECONDS=${UNIFORM_STEP_SECONDS:-300}
UNIFORM_TOL_SECONDS=${UNIFORM_TOL_SECONDS:-30}
if [ "${REQUIRE_UNIFORM_TIMESTEP}" = "1" ]; then
  _UNIFORM_FLAGS="--require-uniform-timestep --uniform-step-seconds ${UNIFORM_STEP_SECONDS} --uniform-step-tolerance-seconds ${UNIFORM_TOL_SECONDS}"
else
  _UNIFORM_FLAGS="--no-require-uniform-timestep"
fi
# Sequence lengths for time-series forecasting (input = past, output = future horizon).
# Raw signals (no pre-smoothing): short context 100 → horizon 50.
INPUT_LEN=${INPUT_LEN:-100}
PRED_LEN=${PRED_LEN:-50}
TRAIN_WINDOW_STRIDE=${TRAIN_WINDOW_STRIDE:-1}
VAL_WINDOW_STRIDE=${VAL_WINDOW_STRIDE:-50}
TEST_WINDOW_STRIDE=${TEST_WINDOW_STRIDE:-50}
# No post-smoothing on forecast horizons (--pred-smoothing-window 1).
COMMON_TRAIN="--epochs 500 --batch-size 16 --early-stopping-patience 50 --min-delta 1e-6 --scheduler-patience 6 --input-lens ${INPUT_LEN} --pred-lens ${PRED_LEN} --pred-smoothing-window 1 ${_UNIFORM_FLAGS} --max-consecutive-timestamp-gap-seconds ${MAX_CONSECUTIVE_TIMESTAMP_GAP_SECONDS} --train-window-stride ${TRAIN_WINDOW_STRIDE} --val-window-stride ${VAL_WINDOW_STRIDE} --test-window-stride ${TEST_WINDOW_STRIDE}"
# Tail loss weight: 1.0 = flat (default; prevents tail spikes). Pass LOSS_TAIL_WEIGHT=0.8 to restore the old decay.
LOSS_TAIL_WEIGHT=${LOSS_TAIL_WEIGHT:-1.0}
COMMON_LOSS="--loss-point-weight 0.7 --loss-diff-weight 0.9 --loss-curvature-weight 0.5 --loss-variance-weight 0.2 --loss-tail-weight ${LOSS_TAIL_WEIGHT}"
# AdamW decoupled weight decay (PyTorch --weight-decay). Default 1e-4 is a common starting point for small transformers;
# use 0 to match older runs, or try 1e-3 / 1e-2 if you still see overfit (often pair smaller --lr with larger decay).
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
echo "AdamW weight decay: ${WEIGHT_DECAY} (override: sbatch --export=ALL,WEIGHT_DECAY=1e-3,...)"
# Per-step prediction band (pinball / quantile loss). Saved in best_config model_config for rerun.
# Disable: sbatch --export=ALL,ENABLE_FORECAST_QUANTILES=0 run_transformer_tuning.sbatch
ENABLE_FORECAST_QUANTILES=${ENABLE_FORECAST_QUANTILES:-1}
COMMON_QUANT=()
if [ "${ENABLE_FORECAST_QUANTILES}" != "0" ] && [ "${ENABLE_FORECAST_QUANTILES}" != "no" ]; then
  COMMON_QUANT=(--forecast-quantiles 0.05 0.5 0.95)
  echo "Quantile forecast: ${COMMON_QUANT[*]}"
else
  echo "Quantile forecast: off (point-only; ENABLE_FORECAST_QUANTILES=${ENABLE_FORECAST_QUANTILES})."
fi
# Forecast target column (univariate default). Override: sbatch --export=ALL,TARGET_COLUMN=switchover_position,...
TARGET_COLUMN=${TARGET_COLUMN:-injection_time}
# Trial label for output folder and logs: trial_<TRIAL>_<target>_job<id>_transformer
# Override: sbatch --export=ALL,TRIAL=2 run_transformer_tuning.sbatch
TRIAL=${TRIAL:-1}
# Per-window rolling CSV/PNG under rolling_window_forecasts/ (full series still in all_windows_forecasts.csv).
# Default: write artifacts for every test window. To cap disk use, set e.g.
#   sbatch --export=ALL,ROLLING_WINDOW_ARTIFACT_LIMIT=30 run_transformer_tuning.sbatch
ROLLING_WINDOW_ARTIFACT_LIMIT=${ROLLING_WINDOW_ARTIFACT_LIMIT:-}
COMMON_ROLLING=()
if [ -n "${ROLLING_WINDOW_ARTIFACT_LIMIT}" ] && [ "${ROLLING_WINDOW_ARTIFACT_LIMIT}" -gt 0 ] 2>/dev/null; then
  COMMON_ROLLING=(--rolling-window-artifact-limit "${ROLLING_WINDOW_ARTIFACT_LIMIT}")
  echo "Rolling-window artifact limit: ${ROLLING_WINDOW_ARTIFACT_LIMIT} (evenly spaced PNG+CSV)."
else
  echo "Rolling-window artifacts: all windows (PNG+CSV per window)."
fi

# Stitched full-test interactive HTML (Plotly) under rolling_window_forecasts/stitched_test_forecast.html:
# Shows: input | actual | transformer median | quantile uncertainty band | Ridge variance-match (scale capped).
# Requires plotly + scikit-learn on the compute node.
# Disable HTML: sbatch --export=ALL,SAVE_STITCHED_TEST_HTML=0 ...
# Disable Ridge overlay only: sbatch --export=ALL,STITCHED_RIDGE_VARIANCE=0 ...
SAVE_STITCHED_TEST_HTML=${SAVE_STITCHED_TEST_HTML:-1}
STITCHED_RIDGE_VARIANCE=${STITCHED_RIDGE_VARIANCE:-1}
RIDGE_SCALE_MAX=${RIDGE_SCALE_MAX:-2.0}
STITCH_HTML_FLAGS=()
if [ "${SAVE_STITCHED_TEST_HTML}" != "0" ] && [ "${SAVE_STITCHED_TEST_HTML}" != "no" ]; then
  STITCH_HTML_FLAGS=(--save-stitched-test-html)
  if [ "${STITCHED_RIDGE_VARIANCE}" = "0" ] || [ "${STITCHED_RIDGE_VARIANCE}" = "no" ]; then
    STITCH_HTML_FLAGS+=(--no-stitched-ridge-variance)
    echo "Stitched test HTML: on; Ridge variance-match overlay: off."
  else
    STITCH_HTML_FLAGS+=(--stitched-ridge-variance --ridge-scale-max "${RIDGE_SCALE_MAX}")
    echo "Stitched test HTML: on; Ridge variance-match overlay: on (scale_max=${RIDGE_SCALE_MAX})."
  fi
else
  echo "Stitched test HTML: off."
fi

# Pre-split causal smoothing on --value-column.
# Default OFF: TARGET_SMOOTHING_WINDOW=1 → raw signals into the transformer (no trailing MA).
# Restore old smoothed inputs: sbatch --export=ALL,TARGET_SMOOTHING_WINDOW=150 ...
TARGET_SMOOTHING_WINDOW=${TARGET_SMOOTHING_WINDOW:-1}
TARGET_SMOOTH_FLAGS=(--target-smoothing-window "${TARGET_SMOOTHING_WINDOW}")
if [ "${TARGET_SMOOTHING_WINDOW}" -gt 1 ] 2>/dev/null; then
  echo "Pre-split target smoothing: ON window=${TARGET_SMOOTHING_WINDOW} (causal trailing MA)."
else
  echo "Pre-split target smoothing: OFF (raw inputs; TARGET_SMOOTHING_WINDOW=${TARGET_SMOOTHING_WINDOW})."
fi

# Input feature selection. Two ways to override at submit time:
#   1) INPUT_FEATURES — semicolon-separated column names (so column names with spaces work).
#        sbatch --export=ALL,INPUT_FEATURES="Acceleration RMS;Kurtosis;Battery Voltage" run_transformer_tuning.sbatch
#   2) USE_ALL_NUMERIC_FEATURES=1 uses every numeric column except TIMESTAMP / smoothed target.
#        Set USE_ALL_NUMERIC_FEATURES=0 (and leave INPUT_FEATURES empty) to fall back to TARGET_COLUMN only.
# Empty INPUT_FEATURES = train on --value-column only (injection_time by default).
INPUT_FEATURES=${INPUT_FEATURES:-}
USE_ALL_NUMERIC_FEATURES=${USE_ALL_NUMERIC_FEATURES:-0}
if [ -n "${INPUT_FEATURES}" ]; then
  IFS=';' read -r -a INPUT_FEATURE_ARR <<< "${INPUT_FEATURES}"
  FEATURE_FLAGS=(--feature-columns "${INPUT_FEATURE_ARR[@]}")
  echo "Input features (explicit): ${INPUT_FEATURE_ARR[@]}"
elif [ "${USE_ALL_NUMERIC_FEATURES}" = "1" ]; then
  FEATURE_FLAGS=(--use-all-numeric-features)
  echo "Input features: all numeric columns."
else
  FEATURE_FLAGS=()
  echo "Input features: target column only (${TARGET_COLUMN})."
fi

# Dataset selection (override at submit time).
# Option A — ONE CSV + window ratios: SINGLE_CSV (+ TRAIN_RATIO, VAL_RATIO, optional TEST_RATIO).
# Option B — three files: TRAIN_CSV + VAL_CSV + TEST_CSV (explicit paths or from pre-split below).
#
# Option C — chronological row split saved to disk, then Option B:
#   Default: CSV in data/ → train/val/test CSVs (sorted oldest→newest by create_time):
#        sbatch run_transformer_tuning.sbatch
#   Excel instead: sbatch --export=ALL,SPLIT_SOURCE_XLSX=data/my.xlsx,SPLIT_SOURCE_CSV= run_transformer_tuning.sbatch
#   Other CSV: sbatch --export=ALL,SPLIT_SOURCE_CSV=data/your.csv,SPLIT_SOURCE_XLSX= run_transformer_tuning.sbatch
#      Optional: SPLIT_OUT_DIR=... (default: <repo>/data/splits/<stem>_r0.6_0.2_0.2/)
#      Optional ratios: CHRONO_TRAIN_RATIO, CHRONO_VAL_RATIO, CHRONO_TEST_RATIO (default 0.6 / 0.2 / 0.2)
SPLIT_SOURCE_XLSX=${SPLIT_SOURCE_XLSX:-}
SPLIT_SOURCE_CSV=${SPLIT_SOURCE_CSV:-data/100T-9_History_Data_YX.csv}
SPLIT_OUT_DIR=${SPLIT_OUT_DIR:-}
EXCEL_SHEET_NAME=${EXCEL_SHEET_NAME:-0}
CHRONO_TRAIN_RATIO=${CHRONO_TRAIN_RATIO:-0.6}
CHRONO_VAL_RATIO=${CHRONO_VAL_RATIO:-0.2}
CHRONO_TEST_RATIO=${CHRONO_TEST_RATIO:-0.2}
TIMESTAMP_COLUMN=${TIMESTAMP_COLUMN:-create_time}

# Project root (must contain train_transformer_sweep.py, split_csv_chronological_train_val_test.py, etc.).
# On Slurm the *copy* of this script often lives under .../spool/jobNNNN/ — dirname(BASH_SOURCE) is NOT your repo.
# Fix: (1) submit from the repo:  cd /path/to/Murata_NGYX && sbatch run_transformer_tuning.sbatch  → SLURM_SUBMIT_DIR works
#      (2) or set in this file or via  sbatch --export=ALL,REPO_ROOT=/path/to/Murata_NGYX
REPO_ROOT=${REPO_ROOT:-}
if [ -n "${REPO_ROOT}" ]; then
  SCRIPT_DIR="${REPO_ROOT}"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ]; then
  SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
else
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
cd "${SCRIPT_DIR}" || {
  echo "ERROR: cannot cd to SCRIPT_DIR=${SCRIPT_DIR} (set REPO_ROOT to your Murata_NGYX clone)." >&2
  exit 1
}
echo "Using SCRIPT_DIR=${SCRIPT_DIR}"

# --- Output folder + job logs: trial_<TRIAL>_<target>_job<slurm_id>_transformer/ ---
TARGET_SLUG="$(echo "${TARGET_COLUMN}" | tr ' ' '_' | tr -cd '[:alnum:]_.-')"
if [ -z "${TARGET_SLUG}" ]; then
  TARGET_SLUG="target"
fi
if [ -n "${OUTPUT_RUN_NAME:-}" ]; then
  :
elif [ -n "${SLURM_JOB_ID:-}" ]; then
  OUTPUT_RUN_NAME="trial_${TRIAL}_${TARGET_SLUG}_job${SLURM_JOB_ID}_transformer"
else
  OUTPUT_RUN_NAME="trial_${TRIAL}_${TARGET_SLUG}_local_transformer"
fi
mkdir -p "${SCRIPT_DIR}/${OUTPUT_RUN_NAME}"
_LOG_OUT="${SCRIPT_DIR}/${OUTPUT_RUN_NAME}/${OUTPUT_RUN_NAME}.out"
_LOG_ERR="${SCRIPT_DIR}/${OUTPUT_RUN_NAME}/${OUTPUT_RUN_NAME}.err"
exec >"${_LOG_OUT}" 2>"${_LOG_ERR}"
echo "Job logs: ${_LOG_OUT}"
echo "          ${_LOG_ERR}"
echo "Trial=${TRIAL} | output folder=${OUTPUT_RUN_NAME}"

TRAIN_CSV=${TRAIN_CSV:-}
VAL_CSV=${VAL_CSV:-}
TEST_CSV=${TEST_CSV:-}
SINGLE_CSV=${SINGLE_CSV:-}
TRAIN_RATIO=${TRAIN_RATIO:-0.80}
VAL_RATIO=${VAL_RATIO:-0.10}

if [ -z "${SPLIT_SOURCE_XLSX}" ] && [ -z "${SPLIT_SOURCE_CSV}" ] && [ -z "${SPLIT_OUT_DIR}" ]; then
  _first_xlsx="$(find "${SCRIPT_DIR}/data" -maxdepth 1 -name '*.xlsx' ! -name '~$*' 2>/dev/null | head -1 || true)"
  if [ -n "${_first_xlsx}" ]; then
    SPLIT_SOURCE_XLSX="${_first_xlsx}"
    echo "Auto-selected Excel split source: ${SPLIT_SOURCE_XLSX}"
  fi
fi

if [ -n "${SPLIT_SOURCE_CSV}" ]; then
  echo "CSV split source: ${SPLIT_SOURCE_CSV} (timestamp column: ${TIMESTAMP_COLUMN})"
fi

if [ -n "${SPLIT_SOURCE_XLSX}" ]; then
  if [ -z "${SPLIT_OUT_DIR}" ]; then
    _split_base="$(basename "${SPLIT_SOURCE_XLSX}" .xlsx)"
    SPLIT_OUT_DIR="${SCRIPT_DIR}/data/splits/${_split_base}_r${CHRONO_TRAIN_RATIO}_${CHRONO_VAL_RATIO}_${CHRONO_TEST_RATIO}"
  fi
  mkdir -p "${SPLIT_OUT_DIR}"
  python -u "${SCRIPT_DIR}/split_excel_chronological_train_val_test.py" \
    --input "${SPLIT_SOURCE_XLSX}" \
    --out-dir "${SPLIT_OUT_DIR}" \
    --sheet-name "${EXCEL_SHEET_NAME}" \
    --timestamp-column "${TIMESTAMP_COLUMN}" \
    --train-ratio "${CHRONO_TRAIN_RATIO}" \
    --val-ratio "${CHRONO_VAL_RATIO}" \
    --test-ratio "${CHRONO_TEST_RATIO}"
  TRAIN_CSV="${SPLIT_OUT_DIR}/train.csv"
  VAL_CSV="${SPLIT_OUT_DIR}/val.csv"
  TEST_CSV="${SPLIT_OUT_DIR}/test.csv"
  SINGLE_CSV=""
elif [ -n "${SPLIT_SOURCE_CSV}" ]; then
  if [ -z "${SPLIT_OUT_DIR}" ]; then
    _split_base="$(basename "${SPLIT_SOURCE_CSV}" .csv)"
    SPLIT_OUT_DIR="${SCRIPT_DIR}/data/splits/${_split_base}_r${CHRONO_TRAIN_RATIO}_${CHRONO_VAL_RATIO}_${CHRONO_TEST_RATIO}"
  fi
  mkdir -p "${SPLIT_OUT_DIR}"
  python -u "${SCRIPT_DIR}/split_csv_chronological_train_val_test.py" \
    --input "${SPLIT_SOURCE_CSV}" \
    --out-dir "${SPLIT_OUT_DIR}" \
    --timestamp-column "${TIMESTAMP_COLUMN}" \
    --timestamp-output-column TIMESTAMP \
    --train-ratio "${CHRONO_TRAIN_RATIO}" \
    --val-ratio "${CHRONO_VAL_RATIO}" \
    --test-ratio "${CHRONO_TEST_RATIO}"
  TRAIN_CSV="${SPLIT_OUT_DIR}/train.csv"
  VAL_CSV="${SPLIT_OUT_DIR}/val.csv"
  TEST_CSV="${SPLIT_OUT_DIR}/test.csv"
  SINGLE_CSV=""
elif [ -n "${SPLIT_OUT_DIR}" ] && [ -f "${SPLIT_OUT_DIR}/train.csv" ] && [ -f "${SPLIT_OUT_DIR}/val.csv" ] && [ -f "${SPLIT_OUT_DIR}/test.csv" ]; then
  TRAIN_CSV="${SPLIT_OUT_DIR}/train.csv"
  VAL_CSV="${SPLIT_OUT_DIR}/val.csv"
  TEST_CSV="${SPLIT_OUT_DIR}/test.csv"
  SINGLE_CSV=""
elif [ -n "${TRAIN_CSV}" ] && [ -n "${VAL_CSV}" ] && [ -n "${TEST_CSV}" ]; then
  SINGLE_CSV=""
fi

if [ -n "${TRAIN_CSV}" ] && [ -n "${VAL_CSV}" ] && [ -n "${TEST_CSV}" ]; then
  DATA_FLAGS="--train-csv ${TRAIN_CSV} --val-csv ${VAL_CSV} --test-csv ${TEST_CSV}"
elif [ -n "${SINGLE_CSV}" ]; then
  DATA_FLAGS="--single-csv ${SINGLE_CSV} --train-ratio ${TRAIN_RATIO} --val-ratio ${VAL_RATIO}"
  if [ -n "${TEST_RATIO:-}" ]; then
    DATA_FLAGS="${DATA_FLAGS} --test-ratio ${TEST_RATIO}"
  fi
else
  echo "ERROR: Set one of: SINGLE_CSV, or TRAIN_CSV+VAL_CSV+TEST_CSV, or SPLIT_SOURCE_XLSX / SPLIT_SOURCE_CSV / SPLIT_OUT_DIR." >&2
  exit 1
fi
# OUTPUT_RUN_NAME set above (override: sbatch --export=ALL,OUTPUT_RUN_NAME=my_custom_name)
MODEL_SLUG="transformer"
TRAIN_SCRIPT="train_transformer_sweep.py"
RUN_TAG="${MODEL_SLUG}"

ROOT="${OUTPUT_RUN_NAME}"
RUNS="${ROOT}/runs"
BEST="${ROOT}/best_model"
mkdir -p "${RUNS}" "${BEST}"
# Note: ROOT is relative to SCRIPT_DIR (repo root after cd above).

echo "Output directory root: ${ROOT}"

SWEEP_RUN_TAG="cfg_il${INPUT_LEN}_pl${PRED_LEN}_gap${MAX_CONSECUTIVE_TIMESTAMP_GAP_SECONDS}_lr5e4_wd${WEIGHT_DECAY}"

echo "Forecast setup: INPUT_LEN=${INPUT_LEN} PRED_LEN=${PRED_LEN} | max gap ${MAX_CONSECUTIVE_TIMESTAMP_GAP_SECONDS}s | strides train/val/test=${TRAIN_WINDOW_STRIDE}/${VAL_WINDOW_STRIDE}/${TEST_WINDOW_STRIDE} | target=${TARGET_COLUMN} | smooth=${TARGET_SMOOTHING_WINDOW}"

# 1) Run candidate configs and save window plots for each candidate.
python -u ${TRAIN_SCRIPT} ${COMMON_TRAIN} ${COMMON_LOSS} "${COMMON_QUANT[@]}" "${TARGET_SMOOTH_FLAGS[@]}" --value-column "${TARGET_COLUMN}" "${FEATURE_FLAGS[@]}" ${DATA_FLAGS} --save-window-plots "${STITCH_HTML_FLAGS[@]}" "${COMMON_ROLLING[@]}" --lr 5e-4 --weight-decay "${WEIGHT_DECAY}" --output-dir "${RUNS}/${SWEEP_RUN_TAG}"
 
# 2) Rank all candidate runs and store best config summary.
python -u select_best_sweep_run.py --runs-root "${RUNS}" --out-json "best_run_selection.json"

# 3) Re-run only the selected best candidate with window plots enabled.
if [ -n "${SINGLE_CSV}" ]; then
  RERUN_DATA=(--single-csv "${SINGLE_CSV}" --train-ratio "${TRAIN_RATIO}" --val-ratio "${VAL_RATIO}")
  if [ -n "${TEST_RATIO:-}" ]; then
    RERUN_DATA+=(--test-ratio "${TEST_RATIO}")
  fi
elif [ -n "${TRAIN_CSV}" ] && [ -n "${VAL_CSV}" ] && [ -n "${TEST_CSV}" ]; then
  RERUN_DATA=(--train-csv "${TRAIN_CSV}" --val-csv "${VAL_CSV}" --test-csv "${TEST_CSV}")
else
  echo "ERROR: Rerun step needs single-CSV mode or explicit train/val/test CSVs." >&2
  exit 1
fi
python -u rerun_best_sweep_with_plots.py \
  --selection-json "${RUNS}/best_run_selection.json" \
  --train-script "${TRAIN_SCRIPT}" \
  --output-root "${BEST}" \
  "${RERUN_DATA[@]}" \
  --value-column "${TARGET_COLUMN}" \
  "${FEATURE_FLAGS[@]}" \
  "${STITCH_HTML_FLAGS[@]}" \
  "${COMMON_ROLLING[@]}" \
  ${COMMON_TRAIN} \
  ${COMMON_LOSS} \
  --target-smoothing-window "${TARGET_SMOOTHING_WINDOW}"

python -u select_best_sweep_run.py --runs-root "${BEST}" --out-json "best_model_selection.json"

echo "Transformer tuning completed. Mode=${RUN_TAG}"
echo "Candidates ranking: ${SCRIPT_DIR}/${RUNS}/sweep_run_ranking.csv"
echo "Selected best candidate metadata: ${SCRIPT_DIR}/${RUNS}/best_run_selection.json"
echo ""
echo "=== Forecast plot paths (relative to SCRIPT_DIR above) ==="
echo "Sweep train output dir: ${SCRIPT_DIR}/${RUNS}/${SWEEP_RUN_TAG}/"
echo "Sweep per-window PNGs:  ${SCRIPT_DIR}/${RUNS}/${SWEEP_RUN_TAG}/rolling_window_forecasts/plots/"
echo "Stitched test HTML (if plotly installed): ${SCRIPT_DIR}/${RUNS}/${SWEEP_RUN_TAG}/rolling_window_forecasts/stitched_test_forecast.html"
echo "Best rerun root:        ${SCRIPT_DIR}/${BEST}/"
echo "(Python also prints 'Output directory' and 'Saved artifacts' with absolute paths in the log.)"
if command -v find >/dev/null 2>&1; then
  echo "Best rerun plot dirs found:"
  find "${SCRIPT_DIR}/${BEST}" -type d -path '*/rolling_window_forecasts/plots' 2>/dev/null | head -20 || true
fi

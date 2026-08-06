#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${WORKSPACE:-/data/zhaomy/code/navsim_workspace}"
REPO_ROOT="${REPO_ROOT:-${WORKSPACE}/MeanFuser}"
PYTHON_EXE="${PYTHON_EXE:-/data/zhaomy/conda_env/meanfuser/bin/python}"
TRAIN_DIR="${TRAIN_DIR:-${REPO_ROOT}/exp/meanfuser_training/no_arm_no_rowcol_baseline}"
CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
SWEEP_ROOT="${SWEEP_ROOT:-${REPO_ROOT}/exp/meanfuser_pdms_param_sweep/no_arm_no_rowcol_baseline/${RUN_ID}}"
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/exp/train_logs/pdms_param_sweep/no_arm_no_rowcol_baseline/${RUN_ID}}"

CACHE_NAME="${CACHE_NAME:-traintest_v1_agent_future_cache}"
SPLIT="${SPLIT:-navtest}"
MAX_CKPTS="${MAX_CKPTS:-0}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
DEVICES="${DEVICES:-4}"
PREDICT_SEED="${PREDICT_SEED:-0}"
TOKENS_PER_CHUNK="${TOKENS_PER_CHUNK:-32}"
STOP_ON_FAILURE="${STOP_ON_FAILURE:-1}"

DEFAULT_CONFIGS=(
  "sc12_w64_chunk32:12:64:32"
  "sc12_w96_chunk32:12:96:32"
  "sc12_w128_chunk32:12:128:32"
  "sc16_w64_chunk32:16:64:32"
  "sc16_w96_chunk32:16:96:32"
  "sc16_w128_chunk32:16:128:32"
)

if [[ -n "${CONFIGS_OVERRIDE:-}" ]]; then
  # shellcheck disable=SC2206
  CONFIGS=(${CONFIGS_OVERRIDE})
else
  CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi

mkdir -p "${SWEEP_ROOT}" "${LOG_ROOT}"

SUMMARY_CSV="${SWEEP_ROOT}/pdms_param_sweep_summary.csv"
SUMMARY_MD="${SWEEP_ROOT}/pdms_param_sweep_summary.md"
STATUS_LOG="${LOG_ROOT}/pdms_param_sweep.log"

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-${WORKSPACE}}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${REPO_ROOT}}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${REPO_ROOT}/exp}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/data/xinyao/navsim_workspace/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/data/xinyao/navsim_workspace/dataset/maps}"
export NAVSIM_CACHE_ROOT="${NAVSIM_CACHE_ROOT:-${WORKSPACE}/cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PDM_SCORE_SORT_BEFORE_AVERAGE="${PDM_SCORE_SORT_BEFORE_AVERAGE:-1}"

write_headers() {
  cat > "${SUMMARY_CSV}" <<'EOF'
tag,score_concurrency,score_max_workers,tokens_per_chunk,return_code,start_time,end_time,wall_seconds,resident_predict_seconds,first_pkl_seconds,last_pkl_seconds,first_score_done_seconds,last_score_done_seconds,pkl_count,csv_count,ok_count,failed_count,best_ckpt,best_score,avg_score,log_file,output_dir
EOF
  cat > "${SUMMARY_MD}" <<'EOF'
# PDMS Parameter Sweep Summary

| tag | sc | workers | chunk | rc | wall_s | predict_s | first_pkl_s | last_pkl_s | first_score_s | last_score_s | pkls | csvs | ok | failed | best_score | best_ckpt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
EOF
}

extract_metric() {
  local pattern="$1"
  local file="$2"
  grep -E "${pattern}" "${file}" 2>/dev/null || true
}

summarize_run() {
  local tag="$1"
  local sc="$2"
  local workers="$3"
  local chunk="$4"
  local rc="$5"
  local start_epoch="$6"
  local start_iso="$7"
  local end_epoch="$8"
  local end_iso="$9"
  local run_log="${10}"
  local output_dir="${11}/no_arm_no_rowcol_baseline_all_ckpt_pdms"

  local wall_seconds=$((end_epoch - start_epoch))
  local resident_predict_seconds=""
  local first_pkl_seconds=""
  local last_pkl_seconds=""
  local first_score_done_seconds=""
  local last_score_done_seconds=""

  resident_predict_seconds=$(extract_metric 'RESIDENT PREDICT done elapsed=' "${run_log}" | tail -n 1 | sed -E 's/.*elapsed=([0-9.]+)s.*/\1/' || true)
  first_pkl_seconds=$(extract_metric 'RESIDENT PREDICT pkl ready' "${run_log}" | head -n 1 | sed -E 's/.*elapsed=([0-9.]+)s.*/\1/' || true)
  last_pkl_seconds=$(extract_metric 'RESIDENT PREDICT pkl ready' "${run_log}" | tail -n 1 | sed -E 's/.*elapsed=([0-9.]+)s.*/\1/' || true)
  first_score_done_seconds=$(extract_metric 'SCORE done' "${run_log}" | head -n 1 | sed -E 's/.*elapsed=([0-9.]+)s.*/\1/' || true)
  last_score_done_seconds=$(extract_metric 'SCORE done' "${run_log}" | tail -n 1 | sed -E 's/.*elapsed=([0-9.]+)s.*/\1/' || true)

  local pkl_count=0
  local csv_count=0
  if [[ -d "${output_dir}" ]]; then
    pkl_count=$(find "${output_dir}" -maxdepth 1 -type f -name '*.pkl' 2>/dev/null | wc -l)
    csv_count=$(find "${output_dir}" -mindepth 2 -maxdepth 2 -type f -name '*.csv' 2>/dev/null | wc -l)
  fi

  local summary_csv="${output_dir}/all_ckpt_pdms_summary.csv"
  local ok_count=0
  local failed_count=0
  local best_ckpt=""
  local best_score=""
  local avg_score=""
  if [[ -f "${summary_csv}" ]]; then
    read -r ok_count failed_count best_ckpt best_score avg_score < <("${PYTHON_EXE}" - "${summary_csv}" <<'PY'
import csv
import sys
path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
ok = [row for row in rows if row.get("status") == "ok" and row.get("average_score")]
failed = [row for row in rows if row.get("status") != "ok"]
if ok:
    best = max(ok, key=lambda row: float(row["average_score"]))
    avg = sum(float(row["average_score"]) for row in ok) / len(ok)
    print(len(ok), len(failed), best["ckpt_name"], f'{float(best["average_score"]):.12f}', f"{avg:.12f}")
else:
    print(0, len(failed), "", "", "")
PY
)
  fi

  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
    "${tag}" "${sc}" "${workers}" "${chunk}" "${rc}" "${start_iso}" "${end_iso}" \
    "${wall_seconds}" "${resident_predict_seconds}" "${first_pkl_seconds}" "${last_pkl_seconds}" \
    "${first_score_done_seconds}" "${last_score_done_seconds}" "${pkl_count}" "${csv_count}" \
    "${ok_count}" "${failed_count}" "${best_ckpt}" "${best_score}" "${avg_score}" \
    "${run_log}" "${output_dir}" >> "${SUMMARY_CSV}"

  printf '| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n' \
    "${tag}" "${sc}" "${workers}" "${chunk}" "${rc}" "${wall_seconds}" \
    "${resident_predict_seconds:-NA}" "${first_pkl_seconds:-NA}" "${last_pkl_seconds:-NA}" \
    "${first_score_done_seconds:-NA}" "${last_score_done_seconds:-NA}" "${pkl_count}" "${csv_count}" \
    "${ok_count}" "${failed_count}" "${best_score:-NA}" "${best_ckpt:-NA}" >> "${SUMMARY_MD}"
}

write_headers

{
  echo "================================================================================"
  echo "PDMS parameter sweep"
  echo "Run ID:       ${RUN_ID}"
  echo "Train dir:    ${TRAIN_DIR}"
  echo "Sweep root:   ${SWEEP_ROOT}"
  echo "Log root:     ${LOG_ROOT}"
  echo "CUDA GPUs:    ${CUDA_DEVICES}"
  echo "Max ckpts:    ${MAX_CKPTS}"
  echo "Predict seed: ${PREDICT_SEED}"
  echo "Configs:      ${CONFIGS[*]}"
  echo "================================================================================"
} | tee -a "${STATUS_LOG}"

for spec in "${CONFIGS[@]}"; do
  IFS=":" read -r tag sc workers chunk <<< "${spec}"
  run_output_root="${SWEEP_ROOT}/${tag}"
  run_log_root="${LOG_ROOT}/${tag}"
  run_log="${run_log_root}/orchestrator.log"
  mkdir -p "${run_output_root}" "${run_log_root}"

  start_epoch=$(date +%s)
  start_iso=$(date '+%F %T')
  echo "[$(date '+%F %T')] START ${tag}: sc=${sc}, workers=${workers}, chunk=${chunk}" | tee -a "${STATUS_LOG}"
  set +e
  "${PYTHON_EXE}" "${REPO_ROOT}/scripts/evaluation/run_all_train_ckpt_pdms_acceleration.py" \
    "${TRAIN_DIR}" \
    --workspace "${WORKSPACE}" \
    --output-root "${run_output_root}" \
    --log-root "${run_log_root}" \
    --cuda-devices "${CUDA_DEVICES}" \
    --cache-name "${CACHE_NAME}" \
    --split "${SPLIT}" \
    --devices "${DEVICES}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --prefetch-factor "${PREFETCH_FACTOR}" \
    --score-concurrency "${sc}" \
    --score-max-workers "${workers}" \
    --tokens-per-chunk "${chunk}" \
    --max-ckpts "${MAX_CKPTS}" \
    --resident-predict \
    --no-reuse-predictions \
    --predict-seed "${PREDICT_SEED}" \
    --agent-config-override +agent.config.score_loss_weight=2.0 \
    --agent-config-override +agent.config.use_row_wise_interaction=False \
    --agent-config-override +agent.config.use_col_wise_interaction=False \
    --agent-config-override +agent.config.row_col_interaction_layers=1 \
    --agent-config-override +agent.config.agent_trajectory_weight=0.2 \
    --agent-config-override +agent.config.use_independent_agent_branch=True \
    --agent-config-override +agent.config.agent_aux_layers=3 \
    --agent-config-override +agent.config.agent_detach_memory=True \
    --agent-config-override +agent.config.use_m2a=False \
    > "${run_log}" 2>&1
  rc=$?
  set -e
  end_epoch=$(date +%s)
  end_iso=$(date '+%F %T')
  summarize_run "${tag}" "${sc}" "${workers}" "${chunk}" "${rc}" "${start_epoch}" "${start_iso}" "${end_epoch}" "${end_iso}" "${run_log}" "${run_output_root}"
  echo "[$(date '+%F %T')] DONE ${tag}: rc=${rc}, wall=$((end_epoch - start_epoch))s" | tee -a "${STATUS_LOG}"
  if [[ "${rc}" -ne 0 && "${STOP_ON_FAILURE}" != "0" ]]; then
    echo "[$(date '+%F %T')] STOP after failure in ${tag}. See ${run_log}" | tee -a "${STATUS_LOG}"
    exit "${rc}"
  fi
done

echo "[$(date '+%F %T')] Sweep complete" | tee -a "${STATUS_LOG}"
echo "Summary CSV: ${SUMMARY_CSV}" | tee -a "${STATUS_LOG}"
echo "Summary MD:  ${SUMMARY_MD}" | tee -a "${STATUS_LOG}"
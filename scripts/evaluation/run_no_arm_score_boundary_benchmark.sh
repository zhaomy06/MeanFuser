#!/bin/bash
set -euo pipefail

NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-/data/zhaomy/code/navsim_workspace}"
REPO_ROOT="${REPO_ROOT:-${NAVSIM_WORKSPACE}/MeanFuser}"
PYTHON_BIN="${PYTHON_BIN:-/data/zhaomy/conda_env/meanfuser/bin/python}"

TRAIN_DIR="${TRAIN_DIR:-${REPO_ROOT}/exp/meanfuser_training/no_arm_no_rowcol_baseline}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT_BASE="${OUTPUT_ROOT_BASE:-${REPO_ROOT}/exp/meanfuser_pdms_boundary_benchmark/no_arm_no_rowcol_baseline/${RUN_ID}}"
LOG_ROOT_BASE="${LOG_ROOT_BASE:-${REPO_ROOT}/exp/train_logs/score_boundary_benchmark/no_arm_no_rowcol_baseline/${RUN_ID}}"

CUDA_DEVICES="${CUDA_DEVICES:-0,1,2,3}"
MAX_CKPTS="${MAX_CKPTS:-20}"
SCORE_CONCURRENCIES="${SCORE_CONCURRENCIES:-8 12 16 20 24}"
SCORE_MAX_WORKERS="${SCORE_MAX_WORKERS:-64}"
TOKENS_PER_CHUNK="${TOKENS_PER_CHUNK:-32}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
DEVICES="${DEVICES:-4}"

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-${REPO_ROOT}}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${REPO_ROOT}/exp}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/data/xinyao/navsim_workspace/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}"
export NAVSIM_CACHE_ROOT="${NAVSIM_CACHE_ROOT:-${NAVSIM_WORKSPACE}/cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "[ERROR] Python not found or not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

if [[ ! -d "${TRAIN_DIR}" ]]; then
    echo "[ERROR] Training directory not found: ${TRAIN_DIR}" >&2
    exit 1
fi

mkdir -p "${OUTPUT_ROOT_BASE}" "${LOG_ROOT_BASE}"

cd "${REPO_ROOT}"

summary_log="${LOG_ROOT_BASE}/boundary_summary.log"
{
    echo "run_id=${RUN_ID}"
    echo "train_dir=${TRAIN_DIR}"
    echo "output_root_base=${OUTPUT_ROOT_BASE}"
    echo "log_root_base=${LOG_ROOT_BASE}"
    echo "cuda_devices=${CUDA_DEVICES}"
    echo "max_ckpts=${MAX_CKPTS}"
    echo "score_concurrencies=${SCORE_CONCURRENCIES}"
    echo "score_max_workers=${SCORE_MAX_WORKERS}"
    echo "tokens_per_chunk=${TOKENS_PER_CHUNK}"
    echo "started_at=$(date '+%F %T')"
} | tee "${summary_log}"

for score_concurrency in ${SCORE_CONCURRENCIES}; do
    tag="sc${score_concurrency}_w${SCORE_MAX_WORKERS}_chunk${TOKENS_PER_CHUNK}_top${MAX_CKPTS}"
    output_root="${OUTPUT_ROOT_BASE}/${tag}"
    log_root="${LOG_ROOT_BASE}/${tag}"
    start_ts=$(date +%s)

    echo "===== ${tag} START $(date '+%F %T') =====" | tee -a "${summary_log}"

    set +e
    "${PYTHON_BIN}" scripts/evaluation/run_all_train_ckpt_pdms_acceleration.py "${TRAIN_DIR}" \
        --workspace "${NAVSIM_WORKSPACE}" \
        --output-root "${output_root}" \
        --log-root "${log_root}" \
        --cuda-devices "${CUDA_DEVICES}" \
        --cache-name traintest_v1_agent_future_cache \
        --split navtest \
        --devices "${DEVICES}" \
        --batch-size "${BATCH_SIZE}" \
        --num-workers "${NUM_WORKERS}" \
        --prefetch-factor "${PREFETCH_FACTOR}" \
        --score-concurrency "${score_concurrency}" \
        --score-max-workers "${SCORE_MAX_WORKERS}" \
        --tokens-per-chunk "${TOKENS_PER_CHUNK}" \
        --max-ckpts "${MAX_CKPTS}" \
        --resident-predict \
        --agent-config-override +agent.config.score_loss_weight=2.0 \
        --agent-config-override +agent.config.use_row_wise_interaction=False \
        --agent-config-override +agent.config.use_col_wise_interaction=False \
        --agent-config-override +agent.config.row_col_interaction_layers=1 \
        --agent-config-override +agent.config.agent_trajectory_weight=0.2 \
        --agent-config-override +agent.config.use_independent_agent_branch=True \
        --agent-config-override +agent.config.agent_aux_layers=3 \
        --agent-config-override +agent.config.agent_detach_memory=True \
        --agent-config-override +agent.config.use_m2a=False
    rc=$?
    set -e

    end_ts=$(date +%s)
    elapsed=$((end_ts - start_ts))
    result_dir="${output_root}/$(basename "${TRAIN_DIR}")_all_ckpt_pdms"
    pkls=$(find "${result_dir}" -maxdepth 1 -type f -name '*.pkl' 2>/dev/null | wc -l)
    csvs=$(find "${result_dir}" -mindepth 2 -maxdepth 2 -type f -name '*.csv' 2>/dev/null | wc -l)

    {
        echo "tag=${tag}"
        echo "return_code=${rc}"
        echo "elapsed_seconds=${elapsed}"
        echo "pkls=${pkls}"
        echo "csvs=${csvs}"
        echo "output_root=${output_root}"
        echo "log_root=${log_root}"
        echo "finished_at=$(date '+%F %T')"
        echo "===== ${tag} END rc=${rc} elapsed=${elapsed}s pkls=${pkls} csvs=${csvs} ====="
    } | tee -a "${summary_log}"

    if [[ "${rc}" -ne 0 ]]; then
        echo "[ERROR] ${tag} failed; stopping boundary sweep." | tee -a "${summary_log}"
        exit "${rc}"
    fi
done

echo "All score boundary configs completed at $(date '+%F %T')." | tee -a "${summary_log}"
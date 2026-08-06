#!/bin/bash
set -euo pipefail

NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-/data/zhaomy/code/navsim_workspace}"
REPO_ROOT="${REPO_ROOT:-${NAVSIM_WORKSPACE}/MeanFuser}"
PYTHON_BIN="${PYTHON_BIN:-/data/zhaomy/conda_env/meanfuser/bin/python}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-no_arm_no_rowcol_baseline}"
TRAIN_DIR="${TRAIN_DIR:-${REPO_ROOT}/exp/meanfuser_training/${EXPERIMENT_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/exp/evaluation_meanfuser_new_0805}"
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/exp/train_logs/all_ckpt_pdms_acceleration}"

CUDA_DEVICES="${CUDA_DEVICES:-4,5,6,7}"
SPLIT="${SPLIT:-navtest}"
CACHE_NAME="${CACHE_NAME:-traintest_v1_agent_future_cache}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PREFETCH_FACTOR="${PREFETCH_FACTOR:-2}"
DEVICES="${DEVICES:-4}"
SCORE_CONCURRENCY="${SCORE_CONCURRENCY:-16}"
SCORE_MAX_WORKERS="${SCORE_MAX_WORKERS:-64}"
TOKENS_PER_CHUNK="${TOKENS_PER_CHUNK:-32}"
MAX_CKPTS="${MAX_CKPTS:-0}"
PRECISION="${PRECISION:-32}"
PROPOSAL_PDMS_ONLY="${PROPOSAL_PDMS_ONLY:-0}"
PROPOSAL_PDMS_PKL="${PROPOSAL_PDMS_PKL:-${OUTPUT_ROOT}/${EXPERIMENT_NAME}_all_ckpt_pdms/epoch=00-val_loss=1.2691.pkl}"
PROPOSAL_PDMS_OUTPUT="${PROPOSAL_PDMS_OUTPUT:-${OUTPUT_ROOT}/${EXPERIMENT_NAME}_all_ckpt_pdms/$(basename "${PROPOSAL_PDMS_PKL}" .pkl)_meanflow_proposal_pdms.csv}"
PROPOSAL_PDMS_WORKERS="${PROPOSAL_PDMS_WORKERS:-16}"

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

# Training runs may be nested under a timestamp directory. Preserve the
# experiment name for the output directory while passing the checkpoint
# directory to the Python evaluator.
BATCH_NAME="${BATCH_NAME:-$(basename "${TRAIN_DIR}")}"
if ! compgen -G "${TRAIN_DIR}/*.ckpt" > /dev/null; then
    mapfile -t TRAIN_SUBDIRS < <(find "${TRAIN_DIR}" -mindepth 1 -maxdepth 1 -type d -print | sort)
    if [[ "${#TRAIN_SUBDIRS[@]}" -eq 1 ]] && compgen -G "${TRAIN_SUBDIRS[0]}/*.ckpt" > /dev/null; then
        TRAIN_DIR="${TRAIN_SUBDIRS[0]}"
    fi
fi

cd "${REPO_ROOT}"

echo "[INFO] train_dir=${TRAIN_DIR}"
echo "[INFO] output_root=${OUTPUT_ROOT}"
echo "[INFO] log_root=${LOG_ROOT}"
echo "[INFO] cuda_devices=${CUDA_DEVICES}"
echo "[INFO] acceleration=resident_predict,score_concurrency=${SCORE_CONCURRENCY},score_max_workers=${SCORE_MAX_WORKERS},tokens_per_chunk=${TOKENS_PER_CHUNK}"

if [[ "${PROPOSAL_PDMS_ONLY}" == "1" ]]; then
    echo "[INFO] proposal_pdms_pkl=${PROPOSAL_PDMS_PKL}"
    echo "[INFO] proposal_pdms_output=${PROPOSAL_PDMS_OUTPUT}"
    "${PYTHON_BIN}" scripts/evaluation/compute_meanflow_proposal_pdms.py \
        --prediction-pkl "${PROPOSAL_PDMS_PKL}" \
        --metric-cache-path "${NAVSIM_CACHE_ROOT}/${SPLIT}_v1_metric_cache" \
        --output-csv "${PROPOSAL_PDMS_OUTPUT}" \
        --workers "${PROPOSAL_PDMS_WORKERS}" \
        "$@"
    exit 0
fi

"${PYTHON_BIN}" scripts/evaluation/run_all_train_ckpt_pdms_acceleration.py \
    "${TRAIN_DIR}" \
    --workspace "${NAVSIM_WORKSPACE}" \
    --output-root "${OUTPUT_ROOT}" \
    --log-root "${LOG_ROOT}" \
    --cuda-devices "${CUDA_DEVICES}" \
    --cache-name "${CACHE_NAME}" \
    --split "${SPLIT}" \
    --devices "${DEVICES}" \
    --batch-size "${BATCH_SIZE}" \
    --num-workers "${NUM_WORKERS}" \
    --prefetch-factor "${PREFETCH_FACTOR}" \
    --score-concurrency "${SCORE_CONCURRENCY}" \
    --score-max-workers "${SCORE_MAX_WORKERS}" \
    --tokens-per-chunk "${TOKENS_PER_CHUNK}" \
    --precision "${PRECISION}" \
    --max-ckpts "${MAX_CKPTS}" \
    --batch-name "${BATCH_NAME}" \
    --resident-predict \
    "$@"
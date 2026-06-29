#!/bin/bash
set -euo pipefail

export HYDRA_FULL_ERROR=1

NAVSIM_WORKSPACE="/data/zhaomy/code/navsim_workspace"
CONDA_ENV_ROOT="/data/zhaomy/conda_env/meanfuser"
PYTHON_BIN="${CONDA_ENV_ROOT}/bin/python"

if [ ! -x "${PYTHON_BIN}" ]; then
    echo "[ERROR] Python not found or not executable: ${PYTHON_BIN}" >&2
    exit 1
fi

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_WORKSPACE}/MeanFuser"
export NAVSIM_EXP_ROOT="${NAVSIM_WORKSPACE}/MeanFuser/exp"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"
export PATH="${CONDA_ENV_ROOT}/bin:${PATH}"
export OPENSCENE_DATA_ROOT="/data/xinyao/navsim_workspace/dataset"
export NUPLAN_MAPS_ROOT="${OPENSCENE_DATA_ROOT}/maps"
export NAVSIM_CACHE_ROOT="${NAVSIM_WORKSPACE}/cache"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

experiment_project="${EXPERIMENT_PROJECT:-meanfuser_training}"
experiment_name="${EXPERIMENT_NAME:-meanfuser_qcnext_style_colonly}"
output_dir="${NAVSIM_EXP_ROOT}/${experiment_project}/${experiment_name}"

lr="${LR:-2e-4}"
batch_size="${BATCH_SIZE:-8}"
max_epochs="${MAX_EPOCHS:-100}"
devices="${DEVICES:-4}"
num_workers="${NUM_WORKERS:-8}"
prefetch_factor="${PREFETCH_FACTOR:-2}"
eval_batch_size="${EVAL_BATCH_SIZE:-32}"
eval_num_workers="${EVAL_NUM_WORKERS:-8}"
eval_prefetch_factor="${EVAL_PREFETCH_FACTOR:-2}"
score_concurrency="${SCORE_CONCURRENCY:-16}"
score_max_workers="${SCORE_MAX_WORKERS:-64}"
tokens_per_chunk="${TOKENS_PER_CHUNK:-32}"
max_ckpts="${MAX_CKPTS:-0}"
interaction_distance="${INTERACTION_DISTANCE:-8.0}"
agent_aux_layers="${AGENT_AUX_LAYERS:-3}"
agent_trajectory_weight="${AGENT_TRAJECTORY_WEIGHT:-0.2}"
agent_state_weight="${AGENT_STATE_WEIGHT:-0.2}"
qcnext_interaction_layers="${QCNEXT_INTERACTION_LAYERS:-2}"
qcnext_num_freq_bands="${QCNEXT_NUM_FREQ_BANDS:-64}"

pdms_output_root="${PDMS_OUTPUT_ROOT:-${NAVSIM_EXP_ROOT}/meanfuser_pdms_my_train}"
pdms_log_root="${PDMS_LOG_ROOT:-${NAVSIM_EXP_ROOT}/train_logs/all_ckpt_pdms_acceleration}"
pdms_result_dir="${pdms_output_root}/${experiment_name}_all_ckpt_pdms"

printf '[INFO] experiment_project=%s\n' "${experiment_project}"
printf '[INFO] experiment_name=%s\n' "${experiment_name}"
printf '[INFO] training_output_dir=%s\n' "${output_dir}"
printf '[INFO] pdms_output_dir=%s\n' "${pdms_result_dir}"
printf '[INFO] pdms_log_root=%s\n' "${pdms_log_root}/${experiment_name}_all_ckpt_pdms"
printf '[INFO] python=%s\n' "${PYTHON_BIN}"
printf '[INFO] CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES}"
printf '[INFO] use_row_wise_interaction=False\n'
printf '[INFO] use_col_wise_interaction=True\n'
printf '[INFO] qcnext_interaction_layers=%s\n' "${qcnext_interaction_layers}"
printf '[INFO] max_epochs=%s max_ckpts=%s\n' "${max_epochs}" "${max_ckpts}"
mkdir -p "${output_dir}"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py" \
    --config-name=default_training \
    trainer.params.num_nodes=1 \
    agent=meanfuser_agent \
    experiment_name="${experiment_project}" \
    experiment_uid="${experiment_name}" \
    train_test_split=navtrain \
    dataloader.params.batch_size="${batch_size}" \
    dataloader.params.num_workers="${num_workers}" \
    dataloader.params.prefetch_factor="${prefetch_factor}" \
    +dataloader.params.persistent_workers=True \
    +trainer.params.devices="${devices}" \
    trainer.params.max_epochs="${max_epochs}" \
    agent.config.ckpt_path="${NAVSIM_EXP_ROOT}/resnet34_model.bin" \
    +agent.config.scheduler_type=warmup_cos \
    +agent.config.weight_decay=0.1 \
    +agent.config.backbone_wd=0.1 \
    agent.config.num_proposals=8 \
    +agent.config.num_sample_steps=1 \
    +agent.config.tf_d_model=128 \
    agent.config.trajectory_sampling.time_horizon=4 \
    agent.config.trajectory_sampling.interval_length=0.5 \
    agent.config.noise_type=multi_gaussian \
    +agent.config.score_loss_weight=2.0 \
    +agent.config.use_row_wise_interaction=False \
    +agent.config.use_col_wise_interaction=True \
    +agent.config.qcnext_interaction_layers="${qcnext_interaction_layers}" \
    +agent.config.qcnext_num_freq_bands="${qcnext_num_freq_bands}" \
    +agent.config.agent_supervision_mode=near_interaction \
    +agent.config.agent_trajectory_weight="${agent_trajectory_weight}" \
    +agent.config.agent_state_weight="${agent_state_weight}" \
    +agent.config.agent_supervision_radius=30.0 \
    +agent.config.agent_interaction_distance="${interaction_distance}" \
    +agent.config.agent_min_valid_steps=3 \
    +agent.config.agent_aux_layers="${agent_aux_layers}" \
    +agent.config.agent_detach_memory=True \
    agent.lr="${lr}" \
    cache_path="${NAVSIM_CACHE_ROOT}/trainval_v1_agent_future_cache" \
    use_cache_without_dataset=True \
    force_cache_computation=False \
    output_dir="${output_dir}"

echo "[INFO] Training finished. Starting all-checkpoint PDMS evaluation."
echo "[INFO] eval train_dir=${output_dir}"
echo "[INFO] eval CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] pdm_score_mode=trajectory (selected trajectory only; no pdms_oracle)"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/scripts/evaluation/run_all_train_ckpt_pdms_acceleration.py" "${output_dir}" \
    --output-root "${pdms_output_root}" \
    --log-root "${pdms_log_root}" \
    --cache-name traintest_v1_agent_future_cache \
    --split navtest \
    --devices "${devices}" \
    --batch-size "${eval_batch_size}" \
    --num-workers "${eval_num_workers}" \
    --prefetch-factor "${eval_prefetch_factor}" \
    --score-concurrency "${score_concurrency}" \
    --score-max-workers "${score_max_workers}" \
    --tokens-per-chunk "${tokens_per_chunk}" \
    --max-ckpts "${max_ckpts}" \
    --agent-config-override agent.config.num_proposals=8 \
    --agent-config-override agent.config.noise_type=multi_gaussian \
    --agent-config-override +agent.config.use_row_wise_interaction=False \
    --agent-config-override +agent.config.use_col_wise_interaction=True \
    --agent-config-override +agent.config.qcnext_interaction_layers="${qcnext_interaction_layers}" \
    --agent-config-override +agent.config.qcnext_num_freq_bands="${qcnext_num_freq_bands}" \
    --agent-config-override +agent.config.agent_aux_layers="${agent_aux_layers}" \
    --agent-config-override +agent.config.agent_detach_memory=True \
    --skip-existing

echo "[INFO] Done."
echo "[INFO] Training outputs: ${output_dir}"
echo "[INFO] PDMS outputs:     ${pdms_result_dir}"
echo "[INFO] PDMS summary:     ${pdms_result_dir}/all_ckpt_pdms_summary.md"

#!/bin/bash
set -e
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
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH}"
export PATH="${CONDA_ENV_ROOT}/bin:${PATH}"
export OPENSCENE_DATA_ROOT="/data/xinyao/navsim_workspace/dataset"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NAVSIM_CACHE_ROOT="${NAVSIM_WORKSPACE}/cache"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

experiment_project="meanfuser_training"
experiment_name="no_arm_no_rowcol_baseline"
output_dir="${NAVSIM_EXP_ROOT}/${experiment_project}/${experiment_name}"

lr=2e-4
batch_size=8
max_epochs=100
devices=4
num_workers="${NUM_WORKERS:-24}"
prefetch_factor="${PREFETCH_FACTOR:-4}"
eval_num_workers="${EVAL_NUM_WORKERS:-24}"
eval_prefetch_factor="${EVAL_PREFETCH_FACTOR:-4}"
interaction_distance="${INTERACTION_DISTANCE:-8.0}"
agent_aux_layers="${AGENT_AUX_LAYERS:-3}"
agent_trajectory_weight="${AGENT_TRAJECTORY_WEIGHT:-0.2}"

printf '[INFO] experiment_name=%s\n' "${experiment_name}"
printf '[INFO] output_dir=%s\n' "${output_dir}"
printf '[INFO] python=%s\n' "${PYTHON_BIN}"
printf '[INFO] CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES}"
printf '[INFO] use_row_wise_interaction=False\n'
printf '[INFO] use_col_wise_interaction=False\n'
printf '[INFO] num_workers=%s\n' "${num_workers}"
printf '[INFO] prefetch_factor=%s\n' "${prefetch_factor}"
mkdir -p "${output_dir}"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py" \
    --config-name=default_training \
    trainer.params.num_nodes=1 \
    agent=meanfuser_agent \
    experiment_name=${experiment_project} \
    experiment_uid=${experiment_name} \
    train_test_split=navtrain \
    dataloader.params.batch_size=${batch_size} \
    dataloader.params.num_workers=${num_workers} \
    dataloader.params.prefetch_factor=${prefetch_factor} \
    +dataloader.params.persistent_workers=True \
    +trainer.params.devices=${devices} \
    trainer.params.max_epochs=${max_epochs} \
    agent.config.ckpt_path=${NAVSIM_EXP_ROOT}/resnet34_model.bin \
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
    +agent.config.use_col_wise_interaction=False \
    +agent.config.row_col_interaction_layers=1 \
    +agent.config.agent_supervision_mode=near_interaction \
    +agent.config.agent_trajectory_weight=${agent_trajectory_weight} \
    +agent.config.agent_supervision_radius=30.0 \
    +agent.config.agent_interaction_distance=${interaction_distance} \
    +agent.config.agent_min_valid_steps=3 \
    +agent.config.use_independent_agent_branch=True \
    +agent.config.agent_aux_layers=${agent_aux_layers} \
    +agent.config.agent_detach_memory=True \
    +agent.config.use_m2a=False \
    agent.lr=${lr} \
    cache_path=${NAVSIM_CACHE_ROOT}/trainval_v1_agent_future_cache \
    use_cache_without_dataset=True \
    force_cache_computation=False \
    output_dir=${output_dir}

echo "[INFO] Training finished. Starting all-checkpoint PDMS evaluation."
echo "[INFO] eval train_dir=${output_dir}"
echo "[INFO] eval CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/scripts/evaluation/run_all_train_ckpt_pdms.py" \
    --train-dir "${output_dir}" \
    --cache-name traintest_v1_agent_future_cache \
    --split navtest \
    --devices ${devices} \
    --batch-size 32 \
    --num-workers ${eval_num_workers} \
    --prefetch-factor ${eval_prefetch_factor} \
    --agent-config-override +agent.config.score_loss_weight=2.0 \
    --agent-config-override +agent.config.use_row_wise_interaction=False \
    --agent-config-override +agent.config.use_col_wise_interaction=False \
    --agent-config-override +agent.config.row_col_interaction_layers=1 \
    --agent-config-override +agent.config.agent_trajectory_weight=${agent_trajectory_weight} \
    --agent-config-override +agent.config.use_independent_agent_branch=True \
    --agent-config-override +agent.config.agent_aux_layers=${agent_aux_layers} \
    --agent-config-override +agent.config.agent_detach_memory=True \
    --agent-config-override +agent.config.use_m2a=False \
    --skip-existing

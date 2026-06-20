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
export CUDA_VISIBLE_DEVICES="4,5,6,7"

experiment_project="meanfuser_training"
experiment_name="agent_future_trajectory_near_front_auxiliary_supervision"
output_dir=${NAVSIM_EXP_ROOT}/${experiment_project}/${experiment_name}


lr=2e-4
batch_size=8  # 4-GPU setup: keep global batch close to official (8 GPUs * 4 = 32)
max_epochs=100
devices=4

echo "[INFO] experiment_name=${experiment_name}"
echo "[INFO] output_dir=${output_dir}"
echo "[INFO] python=${PYTHON_BIN}"
mkdir -p "${output_dir}"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py" \
    --config-name=default_training \
    trainer.params.num_nodes=1 \
    agent=meanfuser_agent \
    experiment_name=${experiment_project} \
    experiment_uid=${experiment_name} \
    train_test_split=navtrain \
    dataloader.params.batch_size=${batch_size} \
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
    +agent.config.agent_supervision_mode=near_front \
    +agent.config.agent_trajectory_weight=0.2 \
    +agent.config.agent_supervision_radius=30.0 \
    +agent.config.agent_front_x_min=-5.0 \
    +agent.config.agent_front_y_abs=12.0 \
    +agent.config.agent_min_valid_steps=3 \
    agent.lr=${lr} \
    cache_path=${NAVSIM_CACHE_ROOT}/trainval_v1_agent_future_cache \
    use_cache_without_dataset=True \
    force_cache_computation=False \
    output_dir=${output_dir}
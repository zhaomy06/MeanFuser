#!/bin/bash
set -e
export HYDRA_FULL_ERROR=1

NAVSIM_WORKSPACE="/data/zhaomy/code/navsim_workspace"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_WORKSPACE}/MeanFuser"
export NAVSIM_EXP_ROOT="${NAVSIM_WORKSPACE}/MeanFuser/exp"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH}"
export OPENSCENE_DATA_ROOT="/data/xinyao/navsim_workspace/dataset"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NAVSIM_CACHE_ROOT="${NAVSIM_WORKSPACE}/cache"
export CUDA_VISIBLE_DEVICES="0,1,2,3"

experiment_name="meanfuser_training"
experiment_uid=$(date +%Y.%m.%d.%H.%M.%S)
# experiment_uid="05102250"
output_dir=${NAVSIM_EXP_ROOT}/meanfuser_training/${experiment_name}/${experiment_uid}

lr=2e-4
batch_size=8  # 4-GPU setup: keep global batch close to official (8 GPUs * 4 = 32)
max_epochs=100
devices=4

echo "[INFO] experiment_uid=${experiment_uid}"
echo "[INFO] output_dir=${output_dir}"
mkdir -p "${output_dir}"

python "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py" \
    --config-name=default_training \
    trainer.params.num_nodes=1 \
    agent=meanfuser_agent \
    experiment_name=${experiment_name} \
    experiment_uid=${experiment_uid} \
    train_test_split=navtrain \
    dataloader.params.batch_size=${batch_size} \
    +trainer.params.devices=${devices} \
    trainer.params.max_epochs=${max_epochs} \
    agent.config.ckpt_path=${NAVSIM_EXP_ROOT}/resnet34_model.bin \
    +agent.config.scheduler_type=warmup_cos \
    +agent.config.weight_decay=0.1 \
    +agent.config.backbone_wd=0.1 \
    agent.config.num_proposals=1 \
    +agent.config.pure_noise_ratio=0.6 \
    +agent.config.num_sample_steps=1 \
    +agent.config.tf_d_model=128 \
    agent.config.trajectory_sampling.time_horizon=4 \
    agent.config.trajectory_sampling.interval_length=0.5 \
    agent.config.noise_type=multi_gaussian \
    agent.lr=${lr} \
    cache_path=${NAVSIM_CACHE_ROOT}/trainval_v1_cache \
    use_cache_without_dataset=True \
    force_cache_computation=False \
    output_dir=${output_dir}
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
interaction_distance="${INTERACTION_DISTANCE:-8.0}"
agent_aux_layers="${AGENT_AUX_LAYERS:-6}"
agent_trajectory_weight="${AGENT_TRAJECTORY_WEIGHT:-0.5}"
experiment_name="agent_future_trajectory_m2a_stronger_agent_aux${agent_aux_layers}_w${agent_trajectory_weight}_scalar_gate_c2_${interaction_distance}m"
output_dir=${NAVSIM_EXP_ROOT}/${experiment_project}/${experiment_name}

lr=2e-4
batch_size=8
max_epochs=100
devices=4

echo "[INFO] experiment_name=${experiment_name}"
echo "[INFO] output_dir=${output_dir}"
echo "[INFO] python=${PYTHON_BIN}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] interaction_distance=${interaction_distance}"
echo "[INFO] agent_aux_layers=${agent_aux_layers}"
echo "[INFO] agent_trajectory_weight=${agent_trajectory_weight}"
echo "[INFO] m2a_gate_mode=scalar"
echo "[INFO] m2a_gate_lr_mult=1.0"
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
    +agent.config.agent_supervision_mode=near_interaction \
    +agent.config.agent_trajectory_weight=${agent_trajectory_weight} \
    +agent.config.agent_supervision_radius=30.0 \
    +agent.config.agent_interaction_distance=${interaction_distance} \
    +agent.config.agent_min_valid_steps=3 \
    +agent.config.use_independent_agent_branch=True \
    +agent.config.agent_aux_layers=${agent_aux_layers} \
    +agent.config.agent_detach_memory=True \
    +agent.config.use_m2a=True \
    +agent.config.m2a_detach_agent_query=True \
    +agent.config.m2a_gate_mode=scalar \
    +agent.config.m2a_gate_init=0.0 \
    +agent.config.m2a_gate_lr_mult=1.0 \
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
    --num-workers 8 \
    --prefetch-factor 4 \
    --agent-config-override +agent.config.agent_trajectory_weight=${agent_trajectory_weight} \
    --agent-config-override +agent.config.use_independent_agent_branch=True \
    --agent-config-override +agent.config.agent_aux_layers=${agent_aux_layers} \
    --agent-config-override +agent.config.agent_detach_memory=True \
    --agent-config-override +agent.config.use_m2a=True \
    --agent-config-override +agent.config.m2a_detach_agent_query=True \
    --agent-config-override +agent.config.m2a_gate_mode=scalar \
    --agent-config-override +agent.config.m2a_gate_init=0.0 \
    --agent-config-override +agent.config.m2a_gate_lr_mult=1.0 \
    --skip-existing
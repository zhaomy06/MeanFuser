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
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

split=navtest
checkpoint_path=${NAVSIM_EXP_ROOT}/meanfuser_training/agent_future_trajectory_independent_agent_branch_c2_8.0m_detach_memory/epoch=64-val_loss=1.1946.ckpt
checkpoint_path_escaped=${checkpoint_path//=/\\=}
output_dir=${NAVSIM_EXP_ROOT}/meanfuser_pdms_my_train/zero_impact_m2a_gate0_eval/

echo "[INFO] zero-impact checkpoint=${checkpoint_path}"
echo "[INFO] output_dir=${output_dir}"
echo "[INFO] precision=16-mixed"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_gpu_v1.py" \
    agent=meanfuser_agent \
    dataloader.params.batch_size=32 \
    agent.checkpoint_path=${checkpoint_path_escaped} \
    agent.config.num_proposals=8 \
    agent.config.noise_type=multi_gaussian \
    trainer.params.precision=16-mixed \
    +trainer.params.devices=4 \
    output_dir=${output_dir} \
    cache_path=${NAVSIM_CACHE_ROOT}/traintest_v1_agent_future_cache \
    metric_cache_path=${NAVSIM_CACHE_ROOT}/${split}_v1_metric_cache \
    train_test_split=${split} \
    worker=single_machine_thread_pool \
    worker.max_workers=32 \
    worker.use_process_pool=True \
    +agent.config.use_independent_agent_branch=True \
    +agent.config.agent_aux_layers=3 \
    +agent.config.agent_detach_memory=True \
    +agent.config.use_m2a=True \
    +agent.config.m2a_detach_agent_query=True \
    +agent.config.m2a_gate_init=0.0
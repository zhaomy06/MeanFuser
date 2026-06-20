export HYDRA_FULL_ERROR=1

NAVSIM_WORKSPACE="/data/zhaomy/code/navsim_workspace"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_WORKSPACE}/MeanFuser"
export NAVSIM_EXP_ROOT="${NAVSIM_WORKSPACE}/MeanFuser/exp"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH}"
export OPENSCENE_DATA_ROOT="/data/xinyao/navsim_workspace/dataset"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NAVSIM_CACHE_ROOT="${NAVSIM_WORKSPACE}/cache"

split=navtest

checkpoint_path=${NAVSIM_EXP_ROOT}/meanfuser_pdms_89.0.ckpt
output_dir=${NAVSIM_EXP_ROOT}/meanfuser_pdms_89.0_eval/

python ${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_pdm_score_gpu_v1.py \
    agent=meanfuser_agent \
    dataloader.params.batch_size=32 \
    agent.checkpoint_path=${checkpoint_path} \
    agent.config.num_proposals=8 \
    agent.config.noise_type=multi_gaussian \
    trainer.params.precision=32 \
    output_dir=${output_dir} \
    cache_path=${NAVSIM_CACHE_ROOT}/traintest_v1_agent_future_cache \
    metric_cache_path=${NAVSIM_CACHE_ROOT}/${split}_v1_metric_cache \
    train_test_split=${split}

#!/bin/bash
set -e

NAVSIM_WORKSPACE="/data/zhaomy/code/navsim_workspace"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_WORKSPACE}/MeanFuser"
export NAVSIM_EXP_ROOT="${NAVSIM_WORKSPACE}/MeanFuser/exp"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH}"
export OPENSCENE_DATA_ROOT="/data/xinyao/navsim_workspace/dataset"
export NUPLAN_MAPS_ROOT="$OPENSCENE_DATA_ROOT/maps"
export NAVSIM_CACHE_ROOT="${NAVSIM_WORKSPACE}/cache"


TRAIN_TEST_SPLIT=navtest  # or navtrain

python "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_dataset_caching.py" \
	train_test_split=$TRAIN_TEST_SPLIT \
	agent=meanfuser_agent \
	experiment_name=debug \
	cache_path=${NAVSIM_CACHE_ROOT}/traintest_v1_cache \
	output_dir=${NAVSIM_EXP_ROOT}/debug
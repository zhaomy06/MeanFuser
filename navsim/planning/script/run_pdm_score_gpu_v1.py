# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import pickle
import random
import traceback
import uuid
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

import hydra
import numpy as np
import pandas as pd
from dataclasses import asdict
import pytorch_lightning as pl
import torch
import torch.distributed as dist
from hydra.utils import instantiate
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.script.builders.logging_builder import build_logger
from nuplan.planning.utils.multithreading.worker_utils import worker_map
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import PDMResults, SensorConfig
from navsim.common.dataloader import MetricCacheLoader, SceneFilter, SceneLoader
from navsim.common.enums import SceneFrameType
from navsim.evaluate.pdm_score import pdm_score, pdm_score_full_v1
from navsim.planning.script.builders.worker_pool_builder import build_worker
# from navsim.planning.script.run_pdm_score import create_scene_aggregators, calculate_individual_mapping_scores, compute_final_scores
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
from navsim.planning.training.agent_lightning_module import AgentLightningModule
from navsim.planning.training.dataset import CacheOnlyDataset


logger = logging.getLogger(__name__)

CONFIG_PATH = "config/pdm_scoring"
CONFIG_NAME = "default_run_pdm_score"
DEFAULT_SCORE_TOKENS_PER_CHUNK = 32
DEFAULT_SCORE_LOG_EVERY = 0
PDM_ORACLE_METRIC_NAMES = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
    "score",
]


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return int(value)


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _build_score_data_points(
    cfg: DictConfig,
    scene_loader: SceneLoader,
    merged_predictions: Dict[str, Any],
    tokens_per_chunk: int,
) -> List[Dict[str, Any]]:
    chunks: List[Tuple[int, str, List[str]]] = []
    for log_file, tokens_list in scene_loader.get_tokens_list_per_log().items():
        if tokens_per_chunk <= 0:
            chunks.append((0, log_file, tokens_list))
            continue
        for chunk_idx, start in enumerate(range(0, len(tokens_list), tokens_per_chunk)):
            chunks.append((chunk_idx, log_file, tokens_list[start : start + tokens_per_chunk]))

    if tokens_per_chunk > 0:
        chunks.sort(key=lambda chunk: (chunk[0], chunk[1]))

    return [
        {
            "cfg": cfg,
            "log_file": log_file,
            "tokens": tokens_subset,
            "model_trajectory": merged_predictions,
        }
        for _, log_file, tokens_subset in chunks
    ]


def _should_log_score_progress(idx: int, total: int, log_every: int) -> bool:
    if log_every <= 0:
        return False
    current = idx + 1
    return current == 1 or current == total or current % log_every == 0


def _get_pipeline_mode(cfg: DictConfig) -> str:
    mode = str(cfg.get("pipeline_mode", "full"))
    if mode not in {"full", "predict_only", "score_only"}:
        raise ValueError(f"Unsupported pipeline_mode={mode}")
    return mode


def _prediction_dump_path(cfg: DictConfig) -> Path:
    configured_path = cfg.get("prediction_pkl_path", None)
    if configured_path:
        return Path(str(configured_path))
    ckpt_stem = cfg.agent.checkpoint_path.split("/")[-1].split(".ckpt")[-2]
    return Path(os.path.dirname(cfg.output_dir)) / f"{ckpt_stem}.pkl"


def _reset_predict_seed(cfg: DictConfig) -> None:
    seed = cfg.get("predict_seed", None)
    if seed is None:
        return
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _get_pdm_score_mode(cfg: DictConfig) -> str:
    mode = str(cfg.get("pdm_score_mode", "trajectory"))
    if mode not in {"trajectory", "pdms_oracle"}:
        raise ValueError(f"Unsupported pdm_score_mode={mode}")
    return mode


def _score_pdms_oracle(
    metric_cache: Any,
    prediction: Dict[str, Any],
    simulator: PDMSimulator,
    scorer: PDMScorer,
) -> Dict[str, Any]:
    proposals = prediction.get("pred_trajectorys_array", None)
    if proposals is None:
        raise KeyError("Prediction does not contain pred_trajectorys_array for pdms_oracle scoring")

    proposal_metrics = np.asarray(
        pdm_score_full_v1(
            metric_cache=metric_cache,
            vocab_trajectories=proposals,
            future_sampling=simulator.proposal_sampling,
            simulator=simulator,
            scorer=scorer,
        )
    )
    proposal_scores = proposal_metrics[:, PDM_ORACLE_METRIC_NAMES.index("score")]
    best_idx = int(np.argmax(proposal_scores))
    best_metrics = proposal_metrics[best_idx]

    score_row = {name: float(value) for name, value in zip(PDM_ORACLE_METRIC_NAMES, best_metrics)}
    score_row["pdms_oracle_index"] = best_idx
    for proposal_idx, proposal_score in enumerate(proposal_scores):
        score_row[f"pdms_proposal_score_{proposal_idx}"] = float(proposal_score)
    if "score_argmax_index" in prediction:
        score_idx = int(prediction["score_argmax_index"])
        score_row["score_argmax_index"] = score_idx
        score_row["pdms_score_argmax"] = float(proposal_scores[score_idx])
        score_row["pdms_oracle_gap"] = float(proposal_scores[best_idx] - proposal_scores[score_idx])
        score_row["score_argmax_pdms_rank"] = int(np.sum(proposal_scores > proposal_scores[score_idx]) + 1)
    if "scores_array" in prediction:
        model_scores = np.asarray(prediction["scores_array"])
        for proposal_idx, model_score in enumerate(model_scores):
            score_row[f"model_proposal_score_{proposal_idx}"] = float(model_score)
    return score_row


def _score_predictions(
    cfg: DictConfig,
    scene_loader: SceneLoader,
    merged_predictions: Dict[str, Any],
) -> None:
    score_tokens_per_chunk = _env_int("PDM_SCORE_TOKENS_PER_CHUNK", DEFAULT_SCORE_TOKENS_PER_CHUNK)
    score_sort_before_average = _env_bool("PDM_SCORE_SORT_BEFORE_AVERAGE", True)
    data_points = _build_score_data_points(cfg, scene_loader, merged_predictions, score_tokens_per_chunk)
    logger.info(
        f"Built {len(data_points)} score data points with "
        f"PDM_SCORE_TOKENS_PER_CHUNK={score_tokens_per_chunk}."
    )

    worker = build_worker(cfg)
    score_rows: List[pd.DataFrame] = worker_map(worker, run_pdm_score, data_points)

    pdm_score_df = pd.DataFrame(score_rows)
    if score_sort_before_average:
        pdm_score_df = pdm_score_df.sort_values("token", kind="stable").reset_index(drop=True)
    num_sucessful_scenarios = pdm_score_df["valid"].sum()
    num_failed_scenarios = len(pdm_score_df) - num_sucessful_scenarios
    average_row = pdm_score_df.drop(columns=["token", "valid"]).mean(skipna=True)
    average_row["token"] = "average"
    average_row["valid"] = pdm_score_df["valid"].all()
    pdm_score_df.loc[len(pdm_score_df)] = average_row

    save_path = Path(cfg.output_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y.%m.%d.%H.%M.%S")
    pdm_score_df.to_csv(save_path / f"{timestamp}.csv")

    logger.info(
        f"""
        Finished running evaluation.
            Number of successful scenarios: {num_sucessful_scenarios}.
            Number of failed scenarios: {num_failed_scenarios}.
            Final pdm score of valid results: {pdm_score_df["score"].mean()}.
            Results are stored in: {save_path / f"{timestamp}.csv"}.
        """
    )


def run_pdm_score(args: List[Dict[str, Union[List[str], DictConfig]]]) -> List[pd.DataFrame]:
    """
    Helper function to run PDMS evaluation in.
    :param args: input arguments
    """
    node_id = int(os.environ.get("NODE_RANK", 0))
    thread_id = str(uuid.uuid4())
    logger.info(f"Starting worker in thread_id={thread_id}, node_id={node_id}")

    log_names = [a["log_file"] for a in args]
    tokens = [t for a in args for t in a["tokens"]]
    cfg: DictConfig = args[0]["cfg"]
    model_trajectory = args[0]['model_trajectory']
    pdm_score_mode = _get_pdm_score_mode(cfg)

    simulator: PDMSimulator = instantiate(cfg.simulator)
    scorer: PDMScorer = instantiate(cfg.scorer)
    assert (
            simulator.proposal_sampling == scorer.proposal_sampling
    ), "Simulator and scorer proposal sampling has to be identical"
    # agent: AbstractAgent = instantiate(cfg.agent)
    # agent.initialize()

    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))
    scene_filter: SceneFilter = instantiate(cfg.train_test_split.scene_filter)
    scene_filter.log_names = log_names
    scene_filter.tokens = tokens
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=None,
    )

    metric_tokens = set(metric_cache_loader.tokens)
    scene_tokens = set(scene_loader.tokens)
    tokens_to_evaluate = [token for token in tokens if token in scene_tokens and token in metric_tokens]
    pdm_results: List[pd.DataFrame] = []
    score_log_every = _env_int("PDM_SCORE_LOG_EVERY", DEFAULT_SCORE_LOG_EVERY)
    for idx, (token) in enumerate(tokens_to_evaluate):
        if _should_log_score_progress(idx, len(tokens_to_evaluate), score_log_every):
            logger.info(
                f"Processing scenario {idx + 1} / {len(tokens_to_evaluate)} "
                f"in thread_id={thread_id}, node_id={node_id}"
            )
        score_row: Dict[str, Any] = {"token": token, "valid": True}
        try:
            metric_cache = metric_cache_loader.get_from_token(token)
            prediction = model_trajectory[token]
            if pdm_score_mode == "pdms_oracle":
                score_row.update(_score_pdms_oracle(metric_cache, prediction, simulator, scorer))
            else:
                trajectory = prediction['trajectory']
                pdm_result = pdm_score(
                    metric_cache=metric_cache,
                    model_trajectory=trajectory,
                    future_sampling=simulator.proposal_sampling,
                    simulator=simulator,
                    scorer=scorer,
                )
                score_row.update(asdict(pdm_result))
        except Exception as e:
            logger.warning(f"----------- Agent failed for token {token}:")
            traceback.print_exc()
            score_row["valid"] = False

        pdm_results.append(score_row)

    return pdm_results


@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME, version_base=None)
def main(cfg: DictConfig) -> None:
    """
    Main entrypoint for running PDMS evaluation.
    :param cfg: omegaconf dictionary
    """
    build_logger(cfg)
    pipeline_mode = _get_pipeline_mode(cfg)

    scene_loader = SceneLoader(
        sensor_blobs_path=None,
        data_path=Path(cfg.navsim_log_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=SensorConfig.build_no_sensors(),
    )
    metric_cache_loader = MetricCacheLoader(Path(cfg.metric_cache_path))

    if pipeline_mode == "score_only":
        dump_path = _prediction_dump_path(cfg)
        logger.info(f"Loading predictions from: {dump_path}")
        with dump_path.open("rb") as f:
            merged_predictions = pickle.load(f)
        _score_predictions(cfg, scene_loader, merged_predictions)
        return None

    # gpu inference
    agent: AbstractAgent = instantiate(cfg.agent)
    agent.initialize()

    # Extract scenes based on scene-loader to know which tokens to distribute across workers
    scene_filter = instantiate(cfg.train_test_split.scene_filter)

    dataset = CacheOnlyDataset(
            cache_path=cfg.cache_path,
            feature_builders=agent.get_feature_builders(),
            target_builders=agent.get_target_builders(),
            log_names=scene_filter.log_names,
            is_training=False,
        )
    dataloader = DataLoader(dataset, **cfg.dataloader.params, shuffle=False)
    
    tokens_to_evaluate = list(set(scene_loader.tokens) & set(metric_cache_loader.tokens))
    num_missing_metric_cache_tokens = len(set(scene_loader.tokens) - set(metric_cache_loader.tokens))
    num_unused_metric_cache_tokens = len(set(metric_cache_loader.tokens) - set(scene_loader.tokens))
    if num_missing_metric_cache_tokens > 0:
        logger.warning(f"Missing metric cache for {num_missing_metric_cache_tokens} tokens. Skipping these tokens.")
    if num_unused_metric_cache_tokens > 0:
        logger.warning(f"Unused metric cache for {num_unused_metric_cache_tokens} tokens. Skipping these tokens.")
    logger.info(f"Starting pdm scoring of {len(tokens_to_evaluate)} scenarios...")

    trainer = pl.Trainer(**cfg.trainer.params, callbacks=agent.get_training_callbacks(), logger=False)
    _reset_predict_seed(cfg)
    predictions = trainer.predict(
        AgentLightningModule(
            agent=agent,
        ),
        dataloader,
        return_predictions=True
    )

    dist.barrier()
    all_predictions = [None for _ in range(dist.get_world_size())]

    if dist.is_initialized():
        dist.all_gather_object(all_predictions, predictions)
    else:
        all_predictions.append(predictions)

    if dist.get_rank() != 0:
        return None

    merged_predictions = {}
    for proc_prediction in all_predictions:
        for d in proc_prediction:
            merged_predictions.update(d)

    dump_path = _prediction_dump_path(cfg)
    dump_path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(merged_predictions, open(dump_path, 'wb'))
    print(f'Subscore/Trajectories saved to {dump_path}')

    if pipeline_mode == "predict_only":
        logger.info("pipeline_mode=predict_only finished after writing predictions.")
        return None

    _score_predictions(cfg, scene_loader, merged_predictions)


if __name__ == "__main__":
    main()

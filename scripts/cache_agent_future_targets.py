#!/usr/bin/env python

from __future__ import annotations

import argparse
import pickle
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch
from tqdm import tqdm

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.meanfuser_features import MFTargetBuilder
from navsim.common.dataclasses import Scene, SensorConfig
from navsim.planning.training.dataset import dump_feature_target_to_pickle, load_feature_target_from_pickle


DEFAULT_WORKSPACE_ROOT = Path("/data/zhaomy/code/navsim_workspace")
DEFAULT_DATA_ROOT = Path("/data/xinyao/navsim_workspace/dataset")

DEFAULT_JOBS = {
    "trainval": {
        "raw_split": "trainval",
        "old_cache": DEFAULT_WORKSPACE_ROOT / "cache/trainval_v1_cache",
        "new_cache": DEFAULT_WORKSPACE_ROOT / "cache/trainval_v1_agent_future_cache",
        "frame_interval": 1,
    },
    "navtest": {
        "raw_split": "test",
        "old_cache": DEFAULT_WORKSPACE_ROOT / "cache/traintest_v1_cache",
        "new_cache": DEFAULT_WORKSPACE_ROOT / "cache/traintest_v1_agent_future_cache",
        "frame_interval": 1,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Copy existing MeanFuser features and regenerate targets with future agent trajectories."
    )
    parser.add_argument("--job", choices=sorted(DEFAULT_JOBS), required=True)
    parser.add_argument("--old-cache", type=Path, default=None)
    parser.add_argument("--new-cache", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--num-history-frames", type=int, default=4)
    parser.add_argument("--num-future-frames", type=int, default=10)
    parser.add_argument("--frame-interval", type=int, default=None)
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def collect_cached_tokens(cache_path: Path) -> Dict[str, Set[str]]:
    tokens_per_log: Dict[str, Set[str]] = {}
    for log_path in sorted(path for path in cache_path.iterdir() if path.is_dir()):
        token_paths = [path for path in log_path.iterdir() if path.is_dir()]
        tokens = {
            token_path.name
            for token_path in token_paths
            if (token_path / "transfuser_feature.gz").is_file()
        }
        if tokens:
            tokens_per_log[log_path.name] = tokens
    return tokens_per_log


def split_scenes(
    scene_dict_list: List[Dict[str, Any]],
    num_frames: int,
    frame_interval: int,
    num_history_frames: int,
    target_tokens: Optional[Set[str]] = None,
) -> Iterable[Tuple[str, List[Dict[str, Any]]]]:
    current_frame_idx = num_history_frames - 1
    for start_idx in range(0, len(scene_dict_list), frame_interval):
        frame_list = scene_dict_list[start_idx : start_idx + num_frames]
        if len(frame_list) < num_frames:
            continue
        if len(frame_list[current_frame_idx]["roadblock_ids"]) == 0:
            continue
        token = frame_list[current_frame_idx]["token"]
        if target_tokens is None or token in target_tokens:
            yield token, frame_list


def build_scene_without_sensors(
    frame_list: List[Dict[str, Any]],
    sensor_blobs_path: Path,
    num_history_frames: int,
    num_future_frames: int,
) -> Scene:
    return Scene.from_scene_dict_list(
        frame_list,
        sensor_blobs_path=sensor_blobs_path,
        num_history_frames=num_history_frames,
        num_future_frames=num_future_frames,
        sensor_config=SensorConfig.build_no_sensors(),
    )


def validate_target(target: Dict[str, torch.Tensor]) -> None:
    expected_shapes = {
        "trajectory": (8, 3),
        "agent_states": (30, 5),
        "agent_labels": (30,),
        "agent_trajectories": (30, 8, 3),
        "agent_trajectory_labels": (30, 8),
        "bev_semantic_map": (128, 256),
    }
    for key, shape in expected_shapes.items():
        if key not in target:
            raise KeyError(f"Missing target key: {key}")
        if tuple(target[key].shape) != shape:
            raise ValueError(f"Unexpected shape for {key}: {tuple(target[key].shape)} != {shape}")


def compute_agent_future_target(
    target_builder: MFTargetBuilder,
    scene: Scene,
    horizon: int,
) -> Dict[str, torch.Tensor]:
    frame_idx = scene.scene_metadata.num_history_frames - 1
    annotations = scene.frames[frame_idx].annotations
    _, _, agent_track_tokens = target_builder._compute_agent_targets(annotations)
    agent_trajectories, agent_trajectory_labels = target_builder._compute_agent_trajectory_targets(
        scene, frame_idx, agent_track_tokens, horizon
    )
    return {
        "agent_trajectories": agent_trajectories,
        "agent_trajectory_labels": agent_trajectory_labels,
    }


def write_cache_item(
    old_cache: Path,
    new_cache: Path,
    log_name: str,
    token: str,
    target: Dict[str, torch.Tensor],
    overwrite: bool,
) -> bool:
    old_token_path = old_cache / log_name / token
    new_token_path = new_cache / log_name / token
    new_feature_path = new_token_path / "transfuser_feature.gz"
    new_target_path = new_token_path / "transfuser_target.gz"

    if not overwrite and new_feature_path.is_file() and new_target_path.is_file():
        return False

    old_feature_path = old_token_path / "transfuser_feature.gz"
    if not old_feature_path.is_file():
        raise FileNotFoundError(f"Missing old feature cache: {old_feature_path}")

    new_token_path.mkdir(parents=True, exist_ok=True)
    shutil.copy2(old_feature_path, new_feature_path)
    dump_feature_target_to_pickle(new_target_path, target)
    return True


def run_job(args: argparse.Namespace) -> None:
    job_defaults = DEFAULT_JOBS[args.job]
    old_cache: Path = args.old_cache or job_defaults["old_cache"]
    new_cache: Path = args.new_cache or job_defaults["new_cache"]
    raw_split: str = job_defaults["raw_split"]
    frame_interval: Optional[int] = args.frame_interval
    if frame_interval is None:
        frame_interval = job_defaults["frame_interval"]
    num_frames = args.num_history_frames + args.num_future_frames
    if frame_interval is None:
        frame_interval = num_frames

    if not old_cache.is_dir():
        raise FileNotFoundError(f"Old cache directory does not exist: {old_cache}")

    raw_log_path = args.data_root / "navsim_logs" / raw_split
    sensor_blobs_path = args.data_root / "sensor_blobs" / raw_split
    if not raw_log_path.is_dir():
        raise FileNotFoundError(f"Raw log directory does not exist: {raw_log_path}")

    target_builder = MFTargetBuilder(config=MeanfuserConfig())
    Scene._build_map_api = classmethod(lambda cls, map_name: None)
    raw_log_files = sorted(raw_log_path.glob("*.pkl"))
    written = 0
    skipped = 0
    cache_items_found = 0
    raw_logs_scanned = 0

    print(f"job={args.job}")
    print(f"old_cache={old_cache}")
    print(f"new_cache={new_cache}")
    print(f"raw_log_path={raw_log_path}")
    print(f"raw logs={len(raw_log_files)}")

    progress_total = args.max_scenes
    with tqdm(total=progress_total, desc=f"Caching {args.job}", unit="scene") as progress:
        for log_pickle_path in raw_log_files:
            log_name = log_pickle_path.stem
            if not (old_cache / log_name).is_dir():
                continue

            reached_max_scenes = False
            raw_logs_scanned += 1

            with open(log_pickle_path, "rb") as file:
                scene_dict_list = pickle.load(file)

            for token, frame_list in split_scenes(
                scene_dict_list, num_frames, frame_interval, args.num_history_frames
            ):
                if args.max_scenes is not None and written + skipped >= args.max_scenes:
                    reached_max_scenes = True
                    break

                old_token_path = old_cache / log_name / token
                old_feature_path = old_token_path / "transfuser_feature.gz"
                old_target_path = old_token_path / "transfuser_target.gz"
                if not old_feature_path.is_file() or not old_target_path.is_file():
                    continue

                cache_items_found += 1
                scene = build_scene_without_sensors(
                    frame_list,
                    sensor_blobs_path=sensor_blobs_path,
                    num_history_frames=args.num_history_frames,
                    num_future_frames=args.num_future_frames,
                )
                target = load_feature_target_from_pickle(old_target_path)
                target.update(compute_agent_future_target(target_builder, scene, target["trajectory"].shape[0]))
                validate_target(target)
                did_write = write_cache_item(old_cache, new_cache, log_name, token, target, args.overwrite)
                if did_write:
                    written += 1
                else:
                    skipped += 1
                progress.update(1)

            if reached_max_scenes:
                break
            if args.max_scenes is not None and written + skipped >= args.max_scenes:
                break

    print(f"raw_logs_scanned={raw_logs_scanned}")
    print(f"cache_items_found={cache_items_found}")
    print(f"written={written}")
    print(f"skipped_existing={skipped}")
    print(f"new_cache={new_cache}")


if __name__ == "__main__":
    run_job(parse_args())
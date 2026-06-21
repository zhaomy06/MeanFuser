#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Tuple

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import BoundingBox2DIndex
from navsim.planning.training.dataset import load_feature_target_from_pickle


DEFAULT_CACHE_PATH = Path("/data/zhaomy/code/navsim_workspace/cache/trainval_v1_agent_future_cache")


@dataclass
class MaskStats:
    samples: int = 0
    valid_agents: int = 0
    selected_agents: int = 0
    zero_selected_samples: int = 0
    valid_agent_samples: int = 0
    total_selected_per_sample: int = 0
    total_valid_per_sample: int = 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze MeanFuser agent supervision mask coverage.")
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--mode", default="near_front", choices=["all", "near_front", "near_interaction"])
    parser.add_argument("--radius", type=float, default=30.0)
    parser.add_argument("--front-x-min", type=float, default=-5.0)
    parser.add_argument("--front-y-abs", type=float, default=12.0)
    parser.add_argument("--interaction-distance", type=float, default=8.0)
    parser.add_argument("--min-valid-steps", type=int, default=3)
    parser.add_argument("--latent", action="store_true", help="Also apply the latent camera-view angular filter.")
    parser.add_argument("--latent-rad-thresh", type=float, default=4 * torch.pi / 9)
    parser.add_argument("--max-samples", type=int, default=0, help="Analyze at most N samples. 0 means all.")
    return parser.parse_args()


def iter_target_paths(cache_path: Path, max_samples: int = 0) -> Iterator[Path]:
    seen = 0
    for target_path in cache_path.glob("*/*/transfuser_target.gz"):
        yield target_path
        seen += 1
        if max_samples > 0 and seen >= max_samples:
            break


def compute_selected_agent_mask(targets: Dict[str, torch.Tensor], config: MeanfuserConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    gt_states = targets["agent_states"]
    gt_agent_valid = targets["agent_labels"].bool()
    gt_step_valid = targets["agent_trajectory_labels"].bool()

    valid_steps = gt_step_valid.sum(dim=-1)
    selected_agent = torch.logical_and(gt_agent_valid, valid_steps >= config.agent_min_valid_steps)

    if config.latent:
        rad_to_ego = torch.arctan2(
            gt_states[..., BoundingBox2DIndex.Y],
            gt_states[..., BoundingBox2DIndex.X],
        )
        in_latent_rad_thresh = torch.logical_and(
            -config.latent_rad_thresh <= rad_to_ego,
            rad_to_ego <= config.latent_rad_thresh,
        )
        selected_agent = torch.logical_and(in_latent_rad_thresh, selected_agent)

    if config.agent_supervision_mode == "all":
        pass
    elif config.agent_supervision_mode == "near_front":
        agent_x = gt_states[..., BoundingBox2DIndex.X]
        agent_y = gt_states[..., BoundingBox2DIndex.Y]
        current_distance = torch.linalg.norm(gt_states[..., BoundingBox2DIndex.POINT], dim=-1)
        near_mask = current_distance <= config.agent_supervision_radius
        front_mask = torch.logical_and(
            agent_x >= config.agent_front_x_min,
            agent_y.abs() <= config.agent_front_y_abs,
        )
        selected_agent = selected_agent & near_mask & front_mask
    elif config.agent_supervision_mode == "near_interaction":
        ego_xy = targets["trajectory"][..., :2]
        agent_future_xy = targets["agent_trajectories"][..., :2]
        current_distance = torch.linalg.norm(gt_states[..., BoundingBox2DIndex.POINT], dim=-1)
        near_mask = current_distance <= config.agent_supervision_radius
        if ego_xy.dim() == 2:
            future_distance = torch.linalg.norm(ego_xy[None, :, :] - agent_future_xy, dim=-1)
        else:
            future_distance = torch.linalg.norm(ego_xy[:, None, :, :] - agent_future_xy, dim=-1)
        future_distance = future_distance.masked_fill(~gt_step_valid, 1e6)
        min_future_distance = future_distance.amin(dim=-1)
        interaction_mask = min_future_distance <= config.agent_interaction_distance
        selected_agent = selected_agent & near_mask & interaction_mask
    else:
        raise ValueError(f"Unsupported agent supervision mode: {config.agent_supervision_mode}")

    valid_agent = torch.logical_and(gt_agent_valid, valid_steps >= config.agent_min_valid_steps)
    return selected_agent, valid_agent


def main() -> int:
    args = parse_args()
    if not args.cache_path.is_dir():
        raise FileNotFoundError(f"Cache path not found: {args.cache_path}")

    config = MeanfuserConfig()
    config.agent_supervision_mode = args.mode
    config.agent_supervision_radius = args.radius
    config.agent_front_x_min = args.front_x_min
    config.agent_front_y_abs = args.front_y_abs
    config.agent_interaction_distance = args.interaction_distance
    config.agent_min_valid_steps = args.min_valid_steps
    config.latent = args.latent
    config.latent_rad_thresh = args.latent_rad_thresh

    stats = MaskStats()

    progress_total = args.max_samples if args.max_samples > 0 else None
    for target_path in tqdm(iter_target_paths(args.cache_path, args.max_samples), total=progress_total, desc="Analyzing agent mask"):
        targets = load_feature_target_from_pickle(target_path)
        selected_agent, valid_agent = compute_selected_agent_mask(targets, config)

        selected_count = int(selected_agent.sum().item())
        valid_count = int(valid_agent.sum().item())

        stats.samples += 1
        stats.selected_agents += selected_count
        stats.valid_agents += valid_count
        stats.total_selected_per_sample += selected_count
        stats.total_valid_per_sample += valid_count
        if selected_count == 0:
            stats.zero_selected_samples += 1
        if valid_count > 0:
            stats.valid_agent_samples += 1

    if stats.samples == 0:
        raise RuntimeError(f"No target files found under: {args.cache_path}")

    avg_selected = stats.total_selected_per_sample / stats.samples
    avg_valid = stats.total_valid_per_sample / stats.samples
    coverage = stats.selected_agents / stats.valid_agents if stats.valid_agents else 0.0
    zero_rate = stats.zero_selected_samples / stats.samples
    valid_sample_rate = stats.valid_agent_samples / stats.samples

    print("=" * 80)
    print(f"cache_path: {args.cache_path}")
    print(f"mode: {config.agent_supervision_mode}")
    print(f"radius: {config.agent_supervision_radius}")
    print(f"front_x_min: {config.agent_front_x_min}")
    print(f"front_y_abs: {config.agent_front_y_abs}")
    print(f"interaction_distance: {config.agent_interaction_distance}")
    print(f"min_valid_steps: {config.agent_min_valid_steps}")
    print(f"latent_filter: {config.latent}")
    print("=" * 80)
    print(f"samples: {stats.samples}")
    print(f"valid_agent_samples: {stats.valid_agent_samples} ({valid_sample_rate:.2%})")
    print(f"all_valid_agents: {stats.valid_agents}")
    print(f"selected_agents: {stats.selected_agents}")
    print(f"avg_valid_agents_per_sample: {avg_valid:.4f}")
    print(f"avg_selected_agents_per_sample: {avg_selected:.4f}")
    print(f"selected_over_valid_agent_ratio: {coverage:.2%}")
    print(f"zero_selected_samples: {stats.zero_selected_samples} ({zero_rate:.2%})")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

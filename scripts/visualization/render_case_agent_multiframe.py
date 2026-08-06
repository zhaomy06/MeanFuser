#!/usr/bin/env python3
"""Render selected cases with supervised agent boxes/trajectories and ego multi-modal proposals."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.visualization.render_case_comparison import (  # noqa: E402
    active_experiments,
    as_numpy_trajectory,
    hydra_compose,
    import_navsim_components,
    initialize_experiment_agents,
    initialize_scene_resources,
    load_config,
    load_pdms_by_token,
    parse_float,
    read_csv_rows,
    resolve_path,
    setup_environment,
)
from scripts.visualization.render_case_frames import (  # noqa: E402
    add_ego_box,
    add_gt_trace,
    add_metric_text,
    add_observations,
    add_state_trace,
    add_trajectory_legend,
    local_states_from_global,
    metric_cache_path,
    simulated_states_for_trajectory,
    state_to_ego_geometry,
)


EGO_GT_COLOR = "#EF4444"
GT_AGENT_BOX_COLOR = "#16A34A"
GT_AGENT_TRAJ_COLOR = "#0891B2"
PRED_AGENT_BOX_COLOR = "#7C3AED"
PRED_AGENT_TRAJ_COLOR = "#E11D48"
AGENT_STATE_CONNECTOR_COLOR = "#64748B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render agent-aware multi-frame BEV case visualizations.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("scripts/visualization/case_comparison_config.yaml"),
        help="YAML config shared with render_case_comparison.py.",
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        required=True,
        help="Existing case directory, e.g. exp/case_visualization/.../0001_<token>.",
    )
    parser.add_argument(
        "--output-dir-name",
        type=str,
        default="agent_multiframe",
        help="Output directory name inside case-dir.",
    )
    parser.add_argument("--frame-ext", type=str, default="png", choices=["png", "jpg", "jpeg"])
    parser.add_argument("--max-experiments", type=int, default=3)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--panel-width", type=float, default=5.4)
    parser.add_argument("--panel-height", type=float, default=5.6)
    parser.add_argument("--top-k-agents", type=int, default=30, help="Maximum supervised agents to draw.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def case_token_from_dir(case_dir: Path) -> str:
    match = re.match(r"^\d{4}_(?P<token>.+)$", case_dir.name)
    if not match:
        raise ValueError(f"Cannot parse token from case directory name: {case_dir}")
    return match.group("token")


def to_numpy(value: Any) -> np.ndarray:
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    import torch

    def move(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        return value

    return {key: move(value) for key, value in batch.items()}


def load_prediction_by_token(path: Path) -> dict[str, Any]:
    import pickle

    with path.open("rb") as file:
        predictions = pickle.load(file)
    if not isinstance(predictions, dict):
        raise ValueError(f"Prediction pkl must contain a token-indexed dict: {path}")
    return predictions


def ego_predictions_from_cached_item(item: dict[str, Any]) -> dict[str, Any]:
    predictions = {}
    if "trajectory" in item:
        trajectory = item["trajectory"]
        predictions["trajectory"] = trajectory.poses if hasattr(trajectory, "poses") else trajectory
    if "pred_trajectorys_array" in item:
        predictions["pred_trajectorys"] = item["pred_trajectorys_array"]
    if "scores_array" in item:
        predictions["scores"] = item["scores_array"]
    return predictions


def add_batch_dim(batch: dict[str, Any]) -> dict[str, Any]:
    import torch

    def add(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.unsqueeze(0) if value.dim() > 0 else value
        if isinstance(value, list):
            return [add(item) for item in value]
        if isinstance(value, tuple):
            return tuple(add(item) for item in value)
        if isinstance(value, dict):
            return {key: add(item) for key, item in value.items()}
        return value

    return {key: add(value) for key, value in batch.items()}


def run_full_prediction(agent: Any, agent_inputs: dict[str, Any], targets: dict[str, Any]) -> dict[str, Any]:
    import torch

    model = agent.meanfuser_model if hasattr(agent, "meanfuser_model") else agent
    device = next(model.parameters()).device
    model.eval()
    features = batch_to_device(add_batch_dim(agent_inputs), device)
    target_batch = batch_to_device(add_batch_dim(targets), device)
    with torch.no_grad():
        predictions = model(features, target_batch)
    return {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value for key, value in predictions.items()}


def supervised_agent_mask(targets: dict[str, Any], config: Any) -> np.ndarray:
    import torch
    from navsim.agents.meanfuser.utils import BoundingBox2DIndex

    gt_states = targets["agent_states"]
    gt_agent_valid = targets["agent_labels"].bool()
    gt_trajectories_xy = targets["agent_trajectories"][..., :2]
    gt_step_valid = targets["agent_trajectory_labels"].bool()

    if not isinstance(gt_states, torch.Tensor):
        gt_states = torch.as_tensor(gt_states)
        gt_agent_valid = torch.as_tensor(gt_agent_valid)
        gt_trajectories_xy = torch.as_tensor(gt_trajectories_xy)
        gt_step_valid = torch.as_tensor(gt_step_valid)

    if gt_states.dim() == 3:
        gt_states = gt_states[0]
        gt_agent_valid = gt_agent_valid[0]
        gt_trajectories_xy = gt_trajectories_xy[0]
        gt_step_valid = gt_step_valid[0]

    valid_steps = gt_step_valid.sum(dim=-1)
    selected_agent = torch.logical_and(gt_agent_valid, valid_steps >= config.agent_min_valid_steps)

    if config.latent:
        rad_to_ego = torch.arctan2(gt_states[..., BoundingBox2DIndex.Y], gt_states[..., BoundingBox2DIndex.X])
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
        front_mask = torch.logical_and(agent_x >= config.agent_front_x_min, agent_y.abs() <= config.agent_front_y_abs)
        selected_agent = selected_agent & near_mask & front_mask
    elif config.agent_supervision_mode == "near_interaction":
        ego_xy = targets["trajectory"][..., :2]
        if not isinstance(ego_xy, torch.Tensor):
            ego_xy = torch.as_tensor(ego_xy)
        if ego_xy.dim() == 3:
            ego_xy = ego_xy[0]
        current_distance = torch.linalg.norm(gt_states[..., BoundingBox2DIndex.POINT], dim=-1)
        near_mask = current_distance <= config.agent_supervision_radius
        future_distance = torch.linalg.norm(ego_xy[None, :, :] - gt_trajectories_xy, dim=-1)
        future_distance = future_distance.masked_fill(~gt_step_valid, 1e6)
        min_future_distance = future_distance.amin(dim=-1)
        interaction_mask = min_future_distance <= config.agent_interaction_distance
        selected_agent = selected_agent & near_mask & interaction_mask
    else:
        raise ValueError(f"Unsupported agent supervision mode: {config.agent_supervision_mode}")

    return selected_agent.detach().cpu().numpy().astype(bool)


def pick_agent_indices(mask: np.ndarray, targets: dict[str, Any], top_k: int) -> np.ndarray:
    from navsim.agents.meanfuser.utils import BoundingBox2DIndex

    indices = np.flatnonzero(mask)
    if len(indices) <= top_k:
        return indices
    states = to_numpy(targets["agent_states"])
    if states.ndim == 3:
        states = states[0]
    distances = np.linalg.norm(states[indices][:, BoundingBox2DIndex.POINT], axis=-1)
    return indices[np.argsort(distances)[:top_k]]


def add_local_box(ax: Any, state: np.ndarray, color: str, alpha: float, linewidth: float, linestyle: str, zorder: int, label: str | None = None) -> None:
    from navsim.agents.meanfuser.utils import BoundingBox2DIndex
    from navsim.visualization.bev import add_oriented_box_to_bev_ax
    from nuplan.common.actor_state.oriented_box import OrientedBox
    from nuplan.common.actor_state.state_representation import StateSE2

    length = float(state[BoundingBox2DIndex.LENGTH])
    width = float(state[BoundingBox2DIndex.WIDTH])
    if length <= 0.0 or width <= 0.0:
        return
    box = OrientedBox(
        StateSE2(float(state[BoundingBox2DIndex.X]), float(state[BoundingBox2DIndex.Y]), float(state[BoundingBox2DIndex.HEADING])),
        length,
        width,
        1.0,
    )
    config = {
        "fill_color": color,
        "fill_color_alpha": alpha,
        "line_color": color,
        "line_color_alpha": min(alpha + 0.35, 1.0),
        "line_width": linewidth,
        "line_style": linestyle,
        "zorder": zorder,
    }
    artist = add_oriented_box_to_bev_ax(ax, box, config, add_heading=True)
    if label and artist is not None:
        try:
            artist.set_label(label)
        except AttributeError:
            pass


def strip_batch_dim(value: Any) -> np.ndarray:
    array = to_numpy(value)
    return array[0] if array.ndim > 0 and array.shape[0] == 1 else array


def add_xy_trace(
    ax: Any,
    xy: np.ndarray,
    color: str,
    label: str | None,
    linewidth: float,
    alpha: float,
    linestyle: str,
    zorder: int,
    start_xy: np.ndarray | None = None,
    marker_size: float = 10.0,
) -> None:
    if xy.size == 0:
        return
    valid = np.isfinite(xy).all(axis=-1)
    if valid.sum() == 0:
        return
    xy = xy[valid]
    if start_xy is not None and np.isfinite(start_xy).all():
        poses = np.concatenate([start_xy[None, :2].astype(xy.dtype, copy=False), xy[:, :2]], axis=0)
    else:
        poses = xy[:, :2]
    ax.plot(poses[:, 1], poses[:, 0], color=color, linewidth=linewidth, alpha=alpha, linestyle=linestyle, zorder=zorder, label=label)
    ax.scatter(poses[-1, 1], poses[-1, 0], s=marker_size, color=color, alpha=alpha, zorder=zorder + 1)


def add_agent_index_label(ax: Any, xy: np.ndarray, text: str, color: str, zorder: int) -> None:
    if not np.isfinite(xy).all():
        return
    ax.text(
        float(xy[1]),
        float(xy[0]),
        text,
        color=color,
        fontsize=7,
        fontweight="bold",
        ha="center",
        va="center",
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.0},
        zorder=zorder,
    )


def add_ego_gt_trace(ax: Any, scene: Any, color: str = EGO_GT_COLOR) -> None:
    gt = scene.get_future_trajectory()
    poses = np.concatenate([np.array([[0.0, 0.0, 0.0]]), gt.poses[:, :3]], axis=0)
    ax.plot(
        poses[:, 1],
        poses[:, 0],
        color=color,
        alpha=1.0,
        linewidth=1.8,
        linestyle="-",
        zorder=30,
        label="GT ego",
    )
    ax.scatter(poses[-1, 1], poses[-1, 0], s=16, color=color, alpha=1.0, zorder=31)


def supervised_agent_mask_without_latent_filter(targets: dict[str, Any], config: Any) -> np.ndarray:
    original_latent = config.latent
    config.latent = False
    try:
        return supervised_agent_mask(targets, config)
    finally:
        config.latent = original_latent


def add_agent_predictions(
    ax: Any,
    targets: dict[str, Any],
    predictions: dict[str, Any] | None,
    agent_indices: np.ndarray,
    is_baseline: bool,
    time_idx: int | None,
) -> None:
    from navsim.agents.meanfuser.utils import BoundingBox2DIndex

    gt_states = strip_batch_dim(targets["agent_states"])
    gt_traj = strip_batch_dim(targets["agent_trajectories"])
    gt_valid = strip_batch_dim(targets["agent_trajectory_labels"]).astype(bool)

    pred_xy = None if predictions is None or "agent_trajectories_xy" not in predictions else strip_batch_dim(predictions["agent_trajectories_xy"])
    pred_state_xy = None if predictions is None or "agent_state_xy" not in predictions else strip_batch_dim(predictions["agent_state_xy"])
    pred_heading_vec = None if predictions is None or "agent_state_heading_vec" not in predictions else strip_batch_dim(predictions["agent_state_heading_vec"])

    for draw_idx, agent_idx in enumerate(agent_indices):
        label_prefix = "agent" if draw_idx == 0 else None
        add_local_box(
            ax,
            gt_states[agent_idx],
            color=GT_AGENT_BOX_COLOR,
            alpha=0.46,
            linewidth=1.4,
            linestyle="-",
            zorder=11,
            label="GT agent box" if label_prefix else None,
        )
        if label_prefix:
            ax.plot([], [], color=GT_AGENT_BOX_COLOR, linewidth=1.4, linestyle="-", label="GT agent box")

        valid_steps = gt_valid[agent_idx]
        current_xy = gt_states[agent_idx, BoundingBox2DIndex.POINT]
        ax.scatter(current_xy[1], current_xy[0], s=20, color=GT_AGENT_BOX_COLOR, edgecolor="white", linewidth=0.4, zorder=12)
        add_agent_index_label(ax, current_xy, f"GT A{agent_idx}", "#166534", 14)
        add_xy_trace(
            ax,
            gt_traj[agent_idx, valid_steps, :2],
            color=GT_AGENT_TRAJ_COLOR,
            label="GT agent traj" if label_prefix else None,
            linewidth=1.1,
            alpha=0.80,
            linestyle="-",
            zorder=6,
            start_xy=current_xy,
        )

        if is_baseline or pred_xy is None:
            continue

        pred_steps = pred_xy[agent_idx]

        if pred_state_xy is not None and pred_heading_vec is not None:
            heading = np.arctan2(pred_heading_vec[agent_idx, 1], pred_heading_vec[agent_idx, 0])
            pred_state = gt_states[agent_idx].copy()
            pred_state[BoundingBox2DIndex.X] = pred_state_xy[agent_idx, 0]
            pred_state[BoundingBox2DIndex.Y] = pred_state_xy[agent_idx, 1]
            pred_state[BoundingBox2DIndex.HEADING] = heading
            add_local_box(
                ax,
                pred_state,
                color=PRED_AGENT_BOX_COLOR,
                alpha=0.42,
                linewidth=1.4,
                linestyle="--",
                zorder=13,
                label="pred agent box" if label_prefix else None,
            )
            add_agent_index_label(ax, pred_state[BoundingBox2DIndex.POINT], f"Pred A{agent_idx}", "#5B21B6", 15)
            ax.plot(
                [current_xy[1], pred_state_xy[agent_idx, 1]],
                [current_xy[0], pred_state_xy[agent_idx, 0]],
                color=AGENT_STATE_CONNECTOR_COLOR,
                alpha=0.45,
                linewidth=0.7,
                linestyle=":",
                zorder=6,
            )
            if label_prefix:
                ax.plot([], [], color=PRED_AGENT_BOX_COLOR, linewidth=1.4, linestyle="--", label="pred agent box")

        add_xy_trace(
            ax,
            pred_steps,
            color=PRED_AGENT_TRAJ_COLOR,
            label="pred agent future traj" if label_prefix else None,
            linewidth=1.1,
            alpha=0.82,
            linestyle="-",
            zorder=7,
        )


def add_ego_predictions(ax: Any, scene: Any, targets: dict[str, Any], predictions: dict[str, Any], color: str) -> None:
    proposals = None
    if "pred_trajectorys" in predictions:
        proposals = strip_batch_dim(predictions["pred_trajectorys"])
    if proposals is not None:
        for proposal_idx, proposal in enumerate(proposals):
            add_xy_trace(
                ax,
                proposal[:, :2],
                color=color,
                label="ego proposals" if proposal_idx == 0 else None,
                linewidth=0.75,
                alpha=0.18,
                linestyle="-",
                zorder=6,
                start_xy=np.array([0.0, 0.0], dtype=proposal.dtype),
                marker_size=7.0,
            )

    best = strip_batch_dim(predictions["trajectory"]) if "trajectory" in predictions else None
    if best is not None:
        add_xy_trace(
            ax,
            best[:, :2],
            color=color,
            label="ego best",
            linewidth=1.6,
            alpha=0.90,
            linestyle="-",
            zorder=9,
            start_xy=np.array([0.0, 0.0], dtype=best.dtype),
            marker_size=12.0,
        )

    add_ego_gt_trace(ax, scene, color=EGO_GT_COLOR)


def add_legend(ax: Any) -> None:
    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    unique_handles = []
    unique_labels = []
    for handle, label in zip(handles, labels):
        if label.startswith("_") or label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)
    if unique_handles:
        ax.legend(unique_handles, unique_labels, loc="upper right", fontsize=7, framealpha=0.86)


def render_panel(
    ax: Any,
    components: dict[str, Any],
    scene: Any,
    name: str,
    result: dict[str, Any],
    targets: dict[str, Any],
    agent_indices: np.ndarray,
    is_baseline: bool,
    time_idx: int | None,
) -> None:
    frame_idx = scene.scene_metadata.num_history_frames - 1
    components["add_configured_bev_on_ax"](ax, scene.map_api, scene.frames[frame_idx], add_ego=False)
    components["add_icon"](ax)
    add_agent_predictions(ax, targets, result.get("predictions"), agent_indices, is_baseline, time_idx)
    if result.get("predictions") is not None:
        add_ego_predictions(ax, scene, targets, result["predictions"], result["color"])
    add_metric_text(ax, result.get("metrics"), name)
    add_legend(ax)
    components["configure_bev_ax"](ax)
    components["configure_ax"](ax)
    ax.set_title(name, fontsize=10)


def render_overview(
    path: Path,
    components: dict[str, Any],
    scene: Any,
    experiment_results: dict[str, dict[str, Any]],
    targets: dict[str, Any],
    agent_indices: np.ndarray,
    baseline_name: str,
    agent_selection_debug: str,
    dpi: int,
    panel_width: float,
    panel_height: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_panels = len(experiment_results)
    fig, axes = plt.subplots(1, num_panels, figsize=(panel_width * num_panels, panel_height), dpi=dpi, squeeze=False)
    for ax, (name, result) in zip(axes[0], experiment_results.items()):
        render_panel(ax, components, scene, name, result, targets, agent_indices, name == baseline_name, None)
    fig.suptitle(
        f"{scene.scene_metadata.scene_token} | drawn agents: {len(agent_indices)} | {agent_selection_debug}",
        fontsize=10,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1, dpi=dpi)
    plt.close(fig)


def render_frames(
    output_dir: Path,
    components: dict[str, Any],
    scene: Any,
    metric_cache: Any,
    experiment_results: dict[str, dict[str, Any]],
    targets: dict[str, Any],
    agent_indices: np.ndarray,
    baseline_name: str,
    agent_selection_debug: str,
    frame_stride: int,
    frame_ext: str,
    dpi: int,
    panel_width: float,
    panel_height: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from nuplan.common.actor_state.state_representation import StateSE2

    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob(f"*.{frame_ext}"):
        old_frame.unlink()

    num_panels = len(experiment_results)
    frame_idx = scene.scene_metadata.num_history_frames - 1
    origin = StateSE2(*scene.frames[frame_idx].ego_status.ego_pose)
    vehicle_parameters = metric_cache.ego_state.car_footprint.vehicle_parameters
    video_config = {"frame_stride": frame_stride, "dpi": dpi, "panel_width": panel_width, "panel_height": panel_height}
    max_frames = len(next(iter(experiment_results.values()))["simulated_states"])
    time_indices = list(range(0, max_frames, max(frame_stride, 1)))
    fig, axes = plt.subplots(1, num_panels, figsize=(panel_width * num_panels, panel_height), dpi=dpi, squeeze=False)
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.04, top=0.90, wspace=0.12)
    canvas = FigureCanvasAgg(fig)
    try:
        for frame_number, time_idx in enumerate(time_indices):
            for ax, (name, result) in zip(axes[0], experiment_results.items()):
                ax.clear()
                components["add_configured_bev_on_ax"](ax, scene.map_api, scene.frames[frame_idx], add_ego=False)

                global_state = result["simulated_states"][time_idx]
                ego_geometry = state_to_ego_geometry(global_state, vehicle_parameters)
                add_observations(ax, metric_cache, time_idx, origin, ego_geometry, video_config)
                add_state_trace(ax, result["local_states"], time_idx, result["color"])
                add_ego_box(ax, result["local_states"][time_idx], result["color"], vehicle_parameters)

                agent_future_idx = min(max(int(round((time_idx + 1) * 0.1 / 0.5)) - 1, 0), 7)
                add_agent_predictions(ax, targets, result.get("predictions"), agent_indices, name == baseline_name, agent_future_idx)
                add_ego_gt_trace(ax, scene, color=EGO_GT_COLOR)
                add_metric_text(ax, result.get("metrics"), name)
                add_trajectory_legend(ax, result["color"], EGO_GT_COLOR)
                add_legend(ax)
                components["configure_bev_ax"](ax)
                components["configure_ax"](ax)
                ax.set_title(name, fontsize=10)

            fig.suptitle(f"{scene.scene_metadata.scene_token} | t = {time_idx * 0.1:.1f}s | drawn agents: {len(agent_indices)} | {agent_selection_debug}", fontsize=10)
            canvas.draw()
            if frame_number == 0:
                frame = np.asarray(canvas.buffer_rgba())[:, :, :3]
                print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}, frames: {len(time_indices)}")
            frame_path = output_dir / f"frame_{frame_number:04d}_t{time_idx * 0.1:04.1f}s.{frame_ext}"
            fig.savefig(frame_path, dpi=dpi)
    finally:
        plt.close(fig)


def select_agent_indices(
    targets: dict[str, Any],
    initialized_experiments: dict[str, dict[str, Any]],
    baseline_name: str,
    top_k: int,
) -> tuple[np.ndarray, str]:
    candidate_names = [name for name in initialized_experiments if name != baseline_name] + [baseline_name]
    debug_parts = []
    for name in candidate_names:
        config = initialized_experiments[name]["agent"]._config
        strict_mask = supervised_agent_mask(targets, config)
        strict_indices = pick_agent_indices(strict_mask, targets, top_k)
        debug_parts.append(f"{name}:strict={len(strict_indices)}")
        if len(strict_indices) > 0:
            return strict_indices, "; ".join(debug_parts)

        relaxed_mask = supervised_agent_mask_without_latent_filter(targets, config)
        relaxed_indices = pick_agent_indices(relaxed_mask, targets, top_k)
        debug_parts.append(f"{name}:no_latent={len(relaxed_indices)}")
        if len(relaxed_indices) > 0:
            return relaxed_indices, "; ".join(debug_parts)

    return np.array([], dtype=np.int64), "; ".join(debug_parts)


def limited_experiments(config: dict[str, Any], max_experiments: int) -> dict[str, dict[str, Any]]:
    experiments = active_experiments(config)
    baseline_name = config.get("baseline_experiment", next(iter(experiments)))
    ordered_names = [baseline_name] + [name for name in experiments if name != baseline_name]
    selected_names = ordered_names[: max(max_experiments, 1)]
    return {name: experiments[name] for name in selected_names}


def experiments_requiring_model(experiments: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        name: spec
        for name, spec in experiments.items()
        if not spec.get("predictions_by_token") or spec.get("draw_model_agent_predictions", False)
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_environment(config)

    case_dir = args.case_dir if args.case_dir.is_absolute() else REPO_ROOT / args.case_dir
    token = case_token_from_dir(case_dir)
    experiments = limited_experiments(config, args.max_experiments)
    baseline_name = config.get("baseline_experiment", next(iter(experiments)))
    if baseline_name not in experiments:
        raise ValueError(f"baseline_experiment={baseline_name} is not enabled.")

    for name, spec in experiments.items():
        spec["checkpoint_path"] = str(resolve_path(spec["checkpoint_path"]))
        spec["pdms_csv"] = str(resolve_path(spec["pdms_csv"]))
        spec["pdms_by_token"] = load_pdms_by_token(Path(spec["pdms_csv"]))
        if spec.get("prediction_pkl"):
            spec["prediction_pkl"] = str(resolve_path(spec["prediction_pkl"]))
            spec["predictions_by_token"] = load_prediction_by_token(Path(spec["prediction_pkl"]))

    print("case_dir:", case_dir)
    print("token:", token)
    print("experiments:", ", ".join(experiments.keys()))
    print("metric_cache_path:", metric_cache_path(config))
    if args.dry_run:
        return

    components = import_navsim_components()
    from navsim.common.dataloader import MetricCacheLoader

    model_experiments = experiments_requiring_model(experiments)
    if not model_experiments:
        raise ValueError("At least one experiment must require model initialization for scene resource loading.")
    initialized_experiments, cfg = initialize_experiment_agents(components, config, model_experiments)
    first_agent = next(iter(initialized_experiments.values()))["agent"]
    scene_loader, dataset = initialize_scene_resources(components, cfg, first_agent, config)
    metric_loader = MetricCacheLoader(metric_cache_path(config))
    metric_cache = metric_loader.get_from_token(token)
    instantiate = components["instantiate"]
    scene = scene_loader.get_scene_from_token(token)
    from nuplan.common.actor_state.state_representation import StateSE2

    frame_idx = scene.scene_metadata.num_history_frames - 1
    scene_origin = StateSE2(*scene.frames[frame_idx].ego_status.ego_pose)
    agent_inputs, targets = dataset._load_scene_with_token(token)

    selection_baseline_name = baseline_name if baseline_name in initialized_experiments else next(iter(initialized_experiments))
    agent_indices, agent_selection_debug = select_agent_indices(targets, initialized_experiments, selection_baseline_name, args.top_k_agents)
    print("agent_selection:", agent_selection_debug)
    print("selected_agent_indices:", agent_indices.tolist())
    baseline_metrics = experiments[baseline_name]["pdms_by_token"].get(token)

    experiment_results = {}
    for name, experiment_config in experiments.items():
        spec = initialized_experiments.get(name, experiment_config)
        metrics = experiments[name]["pdms_by_token"].get(token)
        cached_item = experiments[name].get("predictions_by_token", {}).get(token)
        if cached_item is None:
            predictions = run_full_prediction(spec["agent"], agent_inputs, targets)
        else:
            predictions = ego_predictions_from_cached_item(cached_item)
            if experiments[name].get("draw_model_agent_predictions", False):
                model_predictions = run_full_prediction(spec["agent"], agent_inputs, targets)
                model_predictions.update(predictions)
                predictions = model_predictions
        trajectory = strip_batch_dim(predictions["trajectory"])
        simulated_states = simulated_states_for_trajectory(trajectory, metric_cache, cfg, instantiate)
        score = parse_float(metrics.get("score", "")) if metrics else float("nan")
        baseline_score = parse_float(baseline_metrics.get("score", "")) if baseline_metrics else float("nan")
        title = name
        if score == score:
            title += f" score={score:.3f}"
            if baseline_score == baseline_score:
                title += f" ({score - baseline_score:+.3f})"
        experiment_results[name] = {
            "predictions": predictions,
            "trajectory": trajectory,
            "simulated_states": simulated_states,
            "local_states": local_states_from_global(simulated_states, scene_origin),
            "metrics": metrics,
            "color": spec.get("color", "#2563EB"),
            "title": title,
        }

    output_dir = case_dir / args.output_dir_name
    render_overview(
        output_dir / f"overview.{args.frame_ext}",
        components,
        scene,
        experiment_results,
        targets,
        agent_indices,
        baseline_name,
        agent_selection_debug,
        args.dpi,
        args.panel_width,
        args.panel_height,
    )
    render_frames(
        output_dir / "frames",
        components,
        scene,
        metric_cache,
        experiment_results,
        targets,
        agent_indices,
        baseline_name,
        agent_selection_debug,
        args.frame_stride,
        args.frame_ext,
        args.dpi,
        args.panel_width,
        args.panel_height,
    )
    print("Done:", output_dir)


if __name__ == "__main__":
    main()

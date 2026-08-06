#!/usr/bin/env python3
"""Render dynamic BEV comparison frame sequences for selected bad cases."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
from shapely import affinity
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.visualization.render_case_comparison import (  # noqa: E402
    active_experiments,
    as_numpy_trajectory,
    format_metric,
    hydra_compose,
    import_navsim_components,
    initialize_experiment_agents,
    initialize_scene_resources,
    load_config,
    load_pdms_by_token,
    metric_title,
    parse_float,
    read_csv_rows,
    resolve_path,
    setup_environment,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render dynamic selected-case BEV comparison frame sequences.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("scripts/visualization/case_comparison_config.yaml"),
        help="YAML config shared with render_case_comparison.py.",
    )
    parser.add_argument(
        "--case-dir",
        type=Path,
        default=None,
        help="Render one existing case directory, e.g. .../0001_<token>.",
    )
    parser.add_argument("--token", type=str, default=None, help="Render one token from selected_cases.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional number of cases to render.")
    parser.add_argument(
        "--frames-dir-name",
        type=str,
        default="frames",
        help="Directory name inside each case dir for rendered PNG frames.",
    )
    parser.add_argument("--frame-ext", type=str, default="png", choices=["png", "jpg", "jpeg"], help="Frame image format.")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without loading models or rendering.")
    return parser.parse_args()


def case_token_from_dir(case_dir: Path) -> str:
    match = re.match(r"^\d{4}_(?P<token>.+)$", case_dir.name)
    if not match:
        raise ValueError(f"Cannot parse token from case directory name: {case_dir}")
    return match.group("token")


def output_dir_for_case(config: dict[str, Any], case: dict[str, str]) -> Path:
    output_dir = resolve_path(config["output_dir"])
    primary_reason = case.get("primary_reason", "unknown") or "unknown"
    rank = int(case.get("rank", "1"))
    return output_dir / primary_reason / f"{rank:04d}_{case['token']}"


def select_cases(config: dict[str, Any], args: argparse.Namespace) -> list[tuple[dict[str, str], Path]]:
    selected_cases = read_csv_rows(resolve_path(config["selected_cases"]))
    by_token = {case["token"]: case for case in selected_cases}

    if args.case_dir is not None:
        case_dir = args.case_dir if args.case_dir.is_absolute() else REPO_ROOT / args.case_dir
        token = case_token_from_dir(case_dir)
        case = by_token.get(token, {"rank": "1", "token": token, "primary_reason": case_dir.parent.name})
        return [(case, case_dir)]

    if args.token is not None:
        if args.token not in by_token:
            raise ValueError(f"Token {args.token} not found in selected_cases.")
        case = by_token[args.token]
        return [(case, output_dir_for_case(config, case))]

    max_cases = args.max_cases
    if max_cases is None:
        max_cases = (config.get("video") or {}).get("max_cases")
    if max_cases:
        selected_cases = selected_cases[: int(max_cases)]
    return [(case, output_dir_for_case(config, case)) for case in selected_cases]


def metric_cache_path(config: dict[str, Any]) -> Path:
    video_config = dict(config.get("video") or {})
    path = video_config.get("metric_cache_path") or config.get("metric_cache_path")
    if path:
        return resolve_path(path, REPO_ROOT.parent)
    cache_root = config.get("navsim_cache_root") or REPO_ROOT.parent / "cache"
    return resolve_path(cache_root, REPO_ROOT.parent) / "navtest_v1_metric_cache"


def limited_experiments(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    experiments = active_experiments(config)
    baseline_name = config.get("baseline_experiment", next(iter(experiments)))
    ordered_names = [baseline_name] + [name for name in experiments if name != baseline_name]
    max_panels = int((config.get("video") or {}).get("max_experiments", 3))
    max_panels = min(max(max_panels, 1), 3)
    selected_names = ordered_names[:max_panels]
    if len(ordered_names) > max_panels:
        print(f"Rendering first {max_panels} enabled experiments only: {', '.join(selected_names)}")
    return {name: experiments[name] for name in selected_names}


def geometry_to_local(geometry: Any, origin: Any) -> Any:
    a = np.cos(origin.heading)
    b = np.sin(origin.heading)
    d = -np.sin(origin.heading)
    e = np.cos(origin.heading)
    translated = affinity.affine_transform(geometry, [1, 0, 0, 1, -origin.x, -origin.y])
    return affinity.affine_transform(translated, [a, b, d, e, 0, 0])


def iter_polygons(geometry: Any):
    if geometry.is_empty:
        return
    if isinstance(geometry, Polygon):
        yield geometry
    elif isinstance(geometry, (MultiPolygon, GeometryCollection)):
        for child in geometry.geoms:
            yield from iter_polygons(child)


def add_local_polygon(
    ax: Any,
    polygon: Polygon,
    fill_color: str,
    line_color: str,
    alpha: float,
    linewidth: float,
    zorder: int,
) -> None:
    exterior_x, exterior_y = polygon.exterior.xy
    ax.fill(exterior_y, exterior_x, color=fill_color, alpha=alpha, zorder=zorder)
    ax.plot(exterior_y, exterior_x, color=line_color, alpha=min(alpha + 0.2, 1.0), linewidth=linewidth, zorder=zorder)


def add_observations(ax: Any, metric_cache: Any, time_idx: int, origin: Any, ego_geometry: Any, video_config: dict[str, Any]) -> None:
    occupancy_map = metric_cache.observation[time_idx]
    red_light_token = metric_cache.observation.red_light_token
    agent_fill = video_config.get("agent_fill_color", "#64748B")
    agent_edge = video_config.get("agent_line_color", "#334155")
    collision_fill = video_config.get("collision_fill_color", "#EF4444")
    red_light_fill = video_config.get("red_light_fill_color", "#F97316")

    for token in occupancy_map.tokens:
        geometry = occupancy_map[token]
        is_collision = bool(ego_geometry.intersects(geometry))
        is_red_light = red_light_token in token
        fill_color = collision_fill if is_collision else red_light_fill if is_red_light else agent_fill
        line_color = collision_fill if is_collision else agent_edge
        alpha = 0.55 if is_collision else 0.22 if is_red_light else 0.35
        linewidth = 1.4 if is_collision else 0.7
        for polygon in iter_polygons(geometry_to_local(geometry, origin)):
            add_local_polygon(ax, polygon, fill_color, line_color, alpha, linewidth, zorder=4 if is_collision else 3)


def local_states_from_global(states: np.ndarray, origin: Any) -> np.ndarray:
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import convert_absolute_to_relative_se2_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    return convert_absolute_to_relative_se2_array(origin, states[:, StateIndex.STATE_SE2])


def state_to_ego_geometry(state: np.ndarray, vehicle_parameters: Any) -> Any:
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.state_representation import StateSE2
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import StateIndex

    footprint = CarFootprint.build_from_rear_axle(
        rear_axle_pose=StateSE2(*state[StateIndex.STATE_SE2]),
        vehicle_parameters=vehicle_parameters,
    )
    return footprint.geometry


def add_ego_box(ax: Any, local_state: np.ndarray, color: str, vehicle_parameters: Any, alpha: float = 0.45) -> None:
    from nuplan.common.actor_state.car_footprint import CarFootprint
    from nuplan.common.actor_state.state_representation import StateSE2

    footprint = CarFootprint.build_from_rear_axle(StateSE2(*local_state[:3]), vehicle_parameters=vehicle_parameters)
    config = {
        "fill_color": color,
        "fill_color_alpha": alpha,
        "line_color": color,
        "line_color_alpha": 1.0,
        "line_width": 1.8,
        "line_style": "-",
        "zorder": 6,
    }
    from navsim.visualization.bev import add_oriented_box_to_bev_ax

    add_oriented_box_to_bev_ax(ax, footprint.oriented_box, config, add_heading=True)


def add_state_trace(ax: Any, local_states: np.ndarray, time_idx: int, color: str) -> None:
    xy = local_states[:, :2]
    ax.plot(xy[:, 1], xy[:, 0], color=color, alpha=0.65, linewidth=1.25, linestyle="-", zorder=5, label="planned ego")
    ax.plot(xy[: time_idx + 1, 1], xy[: time_idx + 1, 0], color=color, alpha=0.95, linewidth=1.45, zorder=7, label="simulated ego")


def add_gt_trace(ax: Any, scene: Any, color: str = "#FF6249") -> None:
    gt = scene.get_future_trajectory()
    poses = np.concatenate([np.array([[0.0, 0.0, 0.0]]), gt.poses[:, :3]], axis=0)
    ax.plot(poses[:, 1], poses[:, 0], color=color, alpha=0.9, linewidth=1.35, linestyle="-", zorder=5, label="GT")


PDMS_METRIC_LABELS = [
    ("score", "score"),
    ("no_at_fault_collisions", "collision"),
    ("drivable_area_compliance", "drivable"),
    ("ego_progress", "progress"),
    ("time_to_collision_within_bound", "ttc"),
    ("comfort", "comfort"),
    ("driving_direction_compliance", "direction"),
]


def add_metric_text(ax: Any, metrics: dict[str, str] | None, name: str) -> None:
    x = 0.02
    y = 0.98
    line_gap = 0.047
    bbox = {"facecolor": "white", "alpha": 0.84, "edgecolor": "none", "pad": 3}

    ax.text(
        x,
        y,
        name,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        color="black",
        bbox=bbox,
        zorder=20,
    )
    if not metrics:
        ax.text(
            x,
            y - line_gap,
            "missing PDMS",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            color="#DC2626",
            bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "none", "pad": 2},
            zorder=20,
        )
        return

    for row_idx, (metric_key, label) in enumerate(PDMS_METRIC_LABELS, start=1):
        value = parse_float(metrics.get(metric_key, ""))
        is_zero = value == 0.0
        ax.text(
            x,
            y - line_gap * row_idx,
            f"{label}: {format_metric(value)}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            color="#DC2626" if is_zero else "black",
            bbox={"facecolor": "white", "alpha": 0.84, "edgecolor": "none", "pad": 2},
            zorder=20,
        )


def add_trajectory_legend(ax: Any, result_color: str, gt_color: str) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([0], [0], color=result_color, linewidth=1.45, label="simulated ego"),
        Line2D([0], [0], color=result_color, linewidth=1.25, linestyle="-", alpha=0.65, label="planned ego"),
        Line2D([0], [0], color=gt_color, linewidth=1.35, linestyle="-", label="GT ego"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.82)


def render_frames(
    output_dir: Path,
    components: dict[str, Any],
    scene: Any,
    metric_cache: Any,
    experiment_results: dict[str, dict[str, Any]],
    video_config: dict[str, Any],
    frame_ext: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from nuplan.common.actor_state.state_representation import StateSE2

    frame_idx = scene.scene_metadata.num_history_frames - 1
    origin = StateSE2(*scene.frames[frame_idx].ego_status.ego_pose)
    vehicle_parameters = metric_cache.ego_state.car_footprint.vehicle_parameters

    num_panels = len(experiment_results)
    frame_stride = int(video_config.get("frame_stride", 1))
    dpi = int(video_config.get("dpi", 150))
    fig_width = float(video_config.get("panel_width", 5.2)) * num_panels
    fig_height = float(video_config.get("panel_height", 5.4))
    time_indices = list(range(0, len(next(iter(experiment_results.values()))["simulated_states"]), frame_stride))
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_frame in output_dir.glob(f"*.{frame_ext}"):
        old_frame.unlink()

    fig, axes = plt.subplots(1, num_panels, figsize=(fig_width, fig_height), dpi=dpi, squeeze=False)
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
                gt_color = video_config.get("gt_color", "#FF6249")
                add_gt_trace(ax, scene, color=gt_color)
                add_state_trace(ax, result["local_states"], time_idx, result["color"])
                add_ego_box(ax, result["local_states"][time_idx], result["color"], vehicle_parameters)
                add_metric_text(ax, result.get("metrics"), name)
                add_trajectory_legend(ax, result["color"], gt_color)

                components["configure_bev_ax"](ax)
                components["configure_ax"](ax)
                ax.set_title(name, fontsize=10)

            fig.suptitle(f"{scene.scene_metadata.scene_token}  |  t = {time_idx * 0.1:.1f}s", fontsize=11)
            canvas.draw()
            if frame_number == 0:
                frame = np.asarray(canvas.buffer_rgba())[:, :, :3]
                print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}, frames: {len(time_indices)}")
            frame_path = output_dir / f"frame_{frame_number:04d}_t{time_idx * 0.1:04.1f}s.{frame_ext}"
            fig.savefig(frame_path, dpi=dpi)
    finally:
        plt.close(fig)


def simulated_states_for_trajectory(trajectory: np.ndarray, metric_cache: Any, cfg: Any, instantiate: Any) -> np.ndarray:
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory

    simulator = instantiate(cfg.simulator)
    proposal_sampling = instantiate(cfg.proposal_sampling)
    navsim_trajectory = Trajectory(np.asarray(trajectory, dtype=np.float32))
    transformed = transform_trajectory(navsim_trajectory, metric_cache.ego_state)
    states = get_trajectory_as_array(transformed, proposal_sampling, metric_cache.ego_state.time_point)
    return simulator.simulate_proposals(states[None, ...], metric_cache.ego_state)[0]


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_environment(config)

    cases = select_cases(config, args)
    experiments = limited_experiments(config)
    baseline_name = config.get("baseline_experiment", next(iter(experiments)))
    if baseline_name not in experiments:
        raise ValueError(f"baseline_experiment={baseline_name} is not enabled for video rendering.")

    for name, spec in experiments.items():
        spec["checkpoint_path"] = str(resolve_path(spec["checkpoint_path"]))
        spec["pdms_csv"] = str(resolve_path(spec["pdms_csv"]))
        spec["pdms_by_token"] = load_pdms_by_token(Path(spec["pdms_csv"]))

    print("cases:", len(cases))
    print("experiments:", ", ".join(experiments.keys()))
    print("metric_cache_path:", metric_cache_path(config))
    if args.dry_run:
        return

    import torch
    from navsim.common.dataloader import MetricCacheLoader

    components = import_navsim_components()
    setup_environment(config)
    initialized_experiments, cfg = initialize_experiment_agents(components, config, experiments)
    first_agent = next(iter(initialized_experiments.values()))["agent"]
    scene_loader, dataset = initialize_scene_resources(components, cfg, first_agent, config)
    metric_loader = MetricCacheLoader(metric_cache_path(config))
    instantiate = components["instantiate"]

    video_config = dict(config.get("video") or {})
    for case, case_dir in cases:
        token = case["token"]
        scene = scene_loader.get_scene_from_token(token)
        metric_cache = metric_loader.get_from_token(token)
        baseline_metrics = experiments[baseline_name]["pdms_by_token"].get(token)
        frame_idx = scene.scene_metadata.num_history_frames - 1

        from nuplan.common.actor_state.state_representation import StateSE2

        scene_origin = StateSE2(*scene.frames[frame_idx].ego_status.ego_pose)

        experiment_results = {}
        for name, spec in initialized_experiments.items():
            agent_inputs, targets = dataset._load_scene_with_token(token)
            metrics = experiments[name]["pdms_by_token"].get(token)
            with torch.no_grad():
                agent_output = spec["agent"].compute_trajectory(agent_inputs, targets)
            trajectory = as_numpy_trajectory(agent_output)
            simulated_states = simulated_states_for_trajectory(trajectory, metric_cache, cfg, instantiate)
            experiment_results[name] = {
                "trajectory": trajectory,
                "simulated_states": simulated_states,
                "local_states": local_states_from_global(simulated_states, scene_origin),
                "metrics": metrics,
                "color": spec.get("color", "#0AD0BF"),
                "title": metric_title(name, metrics, baseline_metrics),
            }

        output_dir = case_dir / args.frames_dir_name
        print("Rendering frames:", output_dir)
        render_frames(output_dir, components, scene, metric_cache, experiment_results, video_config, args.frame_ext)

    print("Done")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""Render BEV comparison panels for selected bad cases."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING

from omegaconf import OmegaConf
from tqdm import tqdm

if TYPE_CHECKING:
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

PDMS_COLUMNS = [
    "valid",
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "comfort",
    "driving_direction_compliance",
    "score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render selected bad-case BEV comparison figures.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("scripts/visualization/case_comparison_config.yaml"),
        help="YAML config describing selected cases, output path, and experiments.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional override for the number of cases to render.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and inputs without loading models or rendering figures.",
    )
    return parser.parse_args()


def resolve_path(path: str | Path, base_dir: Path = REPO_ROOT) -> Path:
    path = Path(path)
    return path if path.is_absolute() else base_dir / path


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_float(value: Any) -> float:
    value = str(value).strip()
    if value.lower() == "true":
        return 1.0
    if value.lower() == "false":
        return 0.0
    try:
        return float(value)
    except ValueError:
        return float("nan")


def format_metric(value: float | None) -> str:
    if value is None or value != value:
        return ""
    return f"{value:.6g}"


def as_numpy_trajectory(agent_output: dict[str, Any]) -> np.ndarray:
    import numpy as np
    import torch

    trajectory = agent_output["trajectory"]
    if isinstance(trajectory, torch.Tensor):
        trajectory = trajectory.detach().cpu().numpy()
    else:
        trajectory = np.asarray(trajectory)
    if trajectory.ndim == 3:
        trajectory = trajectory[0]
    return trajectory


def load_pdms_by_token(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv_rows(path)
    return {row["token"]: row for row in rows if row.get("token")}


def setup_environment(config: dict[str, Any]) -> None:
    navsim_workspace = config.get("navsim_workspace")
    navsim_cache_root = config.get("navsim_cache_root")
    openscene_data_root = config.get("openscene_data_root")
    nuplan_maps_root = config.get("nuplan_maps_root")

    if navsim_workspace:
        os.environ["NAVSIM_WORKSPACE"] = str(resolve_path(navsim_workspace, REPO_ROOT.parent))
    else:
        os.environ.setdefault("NAVSIM_WORKSPACE", str(REPO_ROOT.parent))

    if navsim_cache_root:
        os.environ["NAVSIM_CACHE_ROOT"] = str(resolve_path(navsim_cache_root, REPO_ROOT.parent))
    else:
        os.environ.setdefault("NAVSIM_CACHE_ROOT", str(Path(os.environ["NAVSIM_WORKSPACE"]) / "cache"))

    if openscene_data_root:
        os.environ["OPENSCENE_DATA_ROOT"] = str(resolve_path(openscene_data_root, REPO_ROOT.parent))
    else:
        os.environ.setdefault("OPENSCENE_DATA_ROOT", str(Path(os.environ["NAVSIM_WORKSPACE"]) / "dataset"))

    if nuplan_maps_root:
        os.environ["NUPLAN_MAPS_ROOT"] = str(resolve_path(nuplan_maps_root, REPO_ROOT.parent))
    else:
        os.environ.setdefault("NUPLAN_MAPS_ROOT", str(Path(os.environ["OPENSCENE_DATA_ROOT"]) / "maps"))


def import_navsim_components():
    import hydra
    from hydra.core.global_hydra import GlobalHydra
    from hydra.utils import instantiate
    from navsim.agents.abstract_agent import AbstractAgent
    from navsim.common.dataloader import SceneFilter, SceneLoader
    from navsim.planning.training.dataset import CacheOnlyDataset
    from navsim.visualization.bev import add_configured_bev_on_ax
    from navsim.visualization.config import BEV_PLOT_CONFIG
    from tools.visualization.visualization_navtest_scenes import add_icon, configure_ax, configure_bev_ax

    return {
        "hydra": hydra,
        "GlobalHydra": GlobalHydra,
        "instantiate": instantiate,
        "AbstractAgent": AbstractAgent,
        "SceneFilter": SceneFilter,
        "SceneLoader": SceneLoader,
        "CacheOnlyDataset": CacheOnlyDataset,
        "add_configured_bev_on_ax": add_configured_bev_on_ax,
        "BEV_PLOT_CONFIG": BEV_PLOT_CONFIG,
        "add_icon": add_icon,
        "configure_ax": configure_ax,
        "configure_bev_ax": configure_bev_ax,
    }


def hydra_compose(
    components: dict[str, Any],
    config: dict[str, Any],
    checkpoint_path: Path,
    experiment_overrides: list[str] | None = None,
):
    hydra = components["hydra"]
    GlobalHydra = components["GlobalHydra"]

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    config_dir = resolve_path(config.get("hydra_config_path", "navsim/planning/script/config/pdm_scoring"))
    hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None)

    checkpoint_override = str(checkpoint_path).replace("'", "\\'")
    cache_path_override = str(resolve_path(config["cache_path"], REPO_ROOT.parent)).replace("'", "\\'")
    overrides = [
        f"train_test_split={config.get('train_test_split', 'navtest')}",
        f"agent={config.get('agent_name', 'meanfuser_agent')}",
        "agent.config.num_proposals=8",
        f"agent.checkpoint_path='{checkpoint_override}'",
        f"cache_path='{cache_path_override}'",
    ]
    overrides.extend(config.get("hydra_overrides", []) or [])
    overrides.extend(experiment_overrides or [])
    return hydra.compose(config_name=config.get("hydra_config_name", "default_run_pdm_score"), overrides=overrides)


def initialize_experiment_agents(components: dict[str, Any], config: dict[str, Any], experiments: dict[str, Any]):
    instantiate = components["instantiate"]
    initialized = {}
    first_cfg = None
    for name, spec in experiments.items():
        checkpoint_path = resolve_path(spec["checkpoint_path"])
        cfg = hydra_compose(components, config, checkpoint_path, spec.get("agent_config_overrides") or [])
        agent = instantiate(cfg.agent)
        agent.initialize()
        initialized[name] = {"agent": agent, "cfg": cfg, **spec}
        if first_cfg is None:
            first_cfg = cfg
    return initialized, first_cfg


def initialize_scene_resources(components: dict[str, Any], cfg: Any, agent: Any, config: dict[str, Any]):
    instantiate = components["instantiate"]
    SceneLoader = components["SceneLoader"]
    CacheOnlyDataset = components["CacheOnlyDataset"]

    scene_filter = instantiate(cfg.train_test_split.scene_filter)
    scene_loader = SceneLoader(
        sensor_blobs_path=Path(cfg.sensor_blobs_path),
        data_path=Path(cfg.navsim_log_path),
        scene_filter=scene_filter,
        sensor_config=agent.get_sensor_config(),
    )
    dataset = CacheOnlyDataset(
        cache_path=resolve_path(config["cache_path"], REPO_ROOT.parent),
        feature_builders=agent.get_feature_builders(),
        target_builders=agent.get_target_builders(),
        log_names=scene_filter.log_names,
        is_training=False,
    )
    return scene_loader, dataset


def add_trajectory_line(
    ax: Any,
    trajectory: np.ndarray,
    color: str,
    label: str,
    linewidth: float = 2.0,
    zorder: int = 5,
    alpha: float = 1.0,
) -> "Line2D | LineCollection":
    import numpy as np
    from matplotlib.collections import LineCollection

    poses = np.concatenate([np.array([[0.0, 0.0]]), trajectory[:, :2]])
    xy = poses[:, [1, 0]]
    if len(xy) < 2:
        return ax.plot(xy[:, 0], xy[:, 1], color=color, linewidth=linewidth, alpha=alpha, zorder=zorder, label=label)[0]

    segments = np.stack([xy[:-1], xy[1:]], axis=1)
    line_collection = LineCollection(segments, colors=color, linewidths=linewidth, alpha=alpha, zorder=zorder)
    line_collection.set_label(label)
    ax.add_collection(line_collection)
    return line_collection


def legend_line(color: str, label: str, linewidth: float = 2.0) -> "Line2D":
    from matplotlib.lines import Line2D

    return Line2D([0], [0], color=color, linewidth=linewidth, label=label)


def add_gt_trajectory(ax: Any, scene: Any, color: str = "#FF6249") -> "Line2D":
    import numpy as np

    human_trajectory = scene.get_future_trajectory()
    poses = np.concatenate([np.array([[0.0, 0.0]]), human_trajectory.poses[:8, :2]])
    return ax.plot(poses[:, 1], poses[:, 0], color=color, alpha=1.0, linewidth=2.0, zorder=4, label="GT ego")[0]


def metric_title(name: str, metrics: dict[str, str] | None, baseline_metrics: dict[str, str] | None) -> str:
    if metrics is None:
        return f"{name}\nmissing PDMS"
    score = parse_float(metrics.get("score", ""))
    baseline_score = parse_float(baseline_metrics.get("score", "")) if baseline_metrics else float("nan")
    delta = score - baseline_score if score == score and baseline_score == baseline_score else float("nan")

    line_1 = f"{name}"
    line_2 = f"score {format_metric(score)}"
    if delta == delta:
        line_2 += f" ({delta:+.3f})"
    line_3 = (
        f"coll {format_metric(parse_float(metrics.get('no_at_fault_collisions', '')))} "
        f"driv {format_metric(parse_float(metrics.get('drivable_area_compliance', '')))} "
        f"prog {format_metric(parse_float(metrics.get('ego_progress', '')))}"
    )
    line_4 = (
        f"ttc {format_metric(parse_float(metrics.get('time_to_collision_within_bound', '')))} "
        f"comf {format_metric(parse_float(metrics.get('comfort', '')))} "
        f"dir {format_metric(parse_float(metrics.get('driving_direction_compliance', '')))}"
    )
    return "\n".join([line_1, line_2, line_3, line_4])


def draw_single_panel(
    ax: Any,
    components: dict[str, Any],
    scene: Any,
    trajectory: np.ndarray | None,
    color: str,
    title: str,
) -> None:
    frame_idx = scene.scene_metadata.num_history_frames - 1
    components["add_configured_bev_on_ax"](ax, scene.map_api, scene.frames[frame_idx], add_ego=False)
    components["add_icon"](ax)

    handles = []
    if trajectory is not None:
        handles.append(add_trajectory_line(ax, trajectory, color=color, label="prediction", linewidth=2.0, zorder=5))
    handles.append(add_gt_trajectory(ax, scene))

    components["configure_bev_ax"](ax)
    components["configure_ax"](ax)
    ax.set_title(title, fontsize=9)
    ax.legend(handles=handles, loc="upper right", fontsize=7)


def render_comparison_figure(
    path: Path,
    components: dict[str, Any],
    scene: Any,
    experiment_results: dict[str, dict[str, Any]],
    render_config: dict[str, Any],
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=components["BEV_PLOT_CONFIG"]["figure_size"])
    frame_idx = scene.scene_metadata.num_history_frames - 1
    components["add_configured_bev_on_ax"](ax, scene.map_api, scene.frames[frame_idx], add_ego=False)
    components["add_icon"](ax)

    gt_color = render_config.get("gt_color", "#FF6249")
    add_gt_trajectory(ax, scene, color=gt_color)
    handles = [legend_line(gt_color, "GT ego")]
    title_lines = []
    for name, result in experiment_results.items():
        trajectory = result.get("trajectory")
        if trajectory is not None:
            add_trajectory_line(ax, trajectory, color=result["color"], label=name, linewidth=2.0, zorder=5)
            handles.append(legend_line(result["color"], name))
        title_lines.append(result["title"].replace("\n", " | "))

    components["configure_bev_ax"](ax)
    components["configure_ax"](ax)
    if render_config.get("show_metric_title", True):
        ax.set_title("\n".join(title_lines), fontsize=8)
    else:
        ax.set_title("Ego trajectory comparison", fontsize=10)
    ax.legend(handles=handles, loc="upper right", fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1, dpi=int(render_config.get("dpi", 220)))
    plt.close(fig)


def render_overlay_figure(
    path: Path,
    components: dict[str, Any],
    scene: Any,
    experiment_results: dict[str, dict[str, Any]],
    render_config: dict[str, Any],
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=components["BEV_PLOT_CONFIG"]["figure_size"])
    frame_idx = scene.scene_metadata.num_history_frames - 1
    components["add_configured_bev_on_ax"](ax, scene.map_api, scene.frames[frame_idx], add_ego=False)
    components["add_icon"](ax)

    gt_color = render_config.get("gt_color", "#FF6249")
    add_gt_trajectory(ax, scene, color=gt_color)
    handles = [legend_line(gt_color, "GT ego")]
    for name, result in experiment_results.items():
        trajectory = result.get("trajectory")
        if trajectory is None:
            continue
        add_trajectory_line(ax, trajectory, color=result["color"], label=name, linewidth=2.0, zorder=5)
        handles.append(legend_line(result["color"], name))

    components["configure_bev_ax"](ax)
    components["configure_ax"](ax)
    ax.set_title("Overlay ego trajectories", fontsize=10)
    ax.legend(handles=handles, loc="upper right", fontsize=7)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.1, dpi=int(render_config.get("dpi", 220)))
    plt.close(fig)


def build_case_metrics_rows(
    token: str,
    experiment_results: dict[str, dict[str, Any]],
    baseline_name: str,
) -> list[dict[str, Any]]:
    baseline_metrics = experiment_results[baseline_name].get("metrics")
    rows = []
    for name, result in experiment_results.items():
        metrics = result.get("metrics")
        row = {"experiment": name, "token": token}
        for column in PDMS_COLUMNS:
            value = parse_float(metrics.get(column, "")) if metrics else float("nan")
            baseline_value = parse_float(baseline_metrics.get(column, "")) if baseline_metrics else float("nan")
            row[column] = format_metric(value)
            row[f"delta_{column}"] = format_metric(value - baseline_value)
        rows.append(row)
    return rows


def build_summary_row(case: dict[str, str], experiment_results: dict[str, dict[str, Any]], baseline_name: str) -> dict[str, Any]:
    row = {
        "rank": case.get("rank", ""),
        "token": case["token"],
        "primary_reason": case.get("primary_reason", ""),
        "all_reasons": case.get("all_reasons", ""),
    }
    baseline_score = parse_float(experiment_results[baseline_name].get("metrics", {}).get("score", ""))
    best_name = ""
    best_score = float("-inf")
    for name, result in experiment_results.items():
        metrics = result.get("metrics")
        score = parse_float(metrics.get("score", "")) if metrics else float("nan")
        row[f"{name}_score"] = format_metric(score)
        row[f"{name}_delta_score"] = format_metric(score - baseline_score)
        if score == score and score > best_score:
            best_score = score
            best_name = name
    row["best_experiment"] = best_name
    return row


def load_config(config_path: Path) -> dict[str, Any]:
    config_path = resolve_path(config_path)
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")
    return config


def active_experiments(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    experiments = {}
    for name, spec in (config.get("experiments") or {}).items():
        spec = dict(spec)
        if spec.get("enabled", True):
            experiments[name] = spec
    if not experiments:
        raise ValueError("No enabled experiments found in config.")
    return experiments


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    setup_environment(config)

    selected_cases_path = resolve_path(config["selected_cases"])
    output_dir = resolve_path(config["output_dir"])
    render_config = dict(config.get("render") or {})
    max_cases = args.max_cases if args.max_cases is not None else render_config.get("max_cases")

    selected_cases = read_csv_rows(selected_cases_path)
    if max_cases:
        selected_cases = selected_cases[: int(max_cases)]

    experiments = active_experiments(config)
    baseline_name = config.get("baseline_experiment", next(iter(experiments)))
    if baseline_name not in experiments:
        raise ValueError(f"baseline_experiment={baseline_name} is not in enabled experiments.")

    for name, spec in experiments.items():
        spec["checkpoint_path"] = str(resolve_path(spec["checkpoint_path"]))
        spec["pdms_csv"] = str(resolve_path(spec["pdms_csv"]))
        spec["pdms_by_token"] = load_pdms_by_token(Path(spec["pdms_csv"]))

    print("selected_cases:", selected_cases_path)
    print("output_dir:", output_dir)
    print("num_cases:", len(selected_cases))
    print("experiments:", ", ".join(experiments.keys()))
    if args.dry_run:
        return

    import torch

    components = import_navsim_components()
    setup_environment(config)
    initialized_experiments, cfg = initialize_experiment_agents(components, config, experiments)
    first_agent = next(iter(initialized_experiments.values()))["agent"]
    scene_loader, dataset = initialize_scene_resources(components, cfg, first_agent, config)

    summary_rows = []
    for case in tqdm(selected_cases, desc="Rendering cases"):
        token = case["token"]
        primary_reason = case.get("primary_reason", "unknown") or "unknown"
        rank = int(case.get("rank", len(summary_rows) + 1))
        case_dir = output_dir / primary_reason / f"{rank:04d}_{token}"

        scene = scene_loader.get_scene_from_token(token)

        experiment_results = {}
        baseline_metrics = experiments[baseline_name]["pdms_by_token"].get(token)
        for name, spec in initialized_experiments.items():
            agent_inputs, targets = dataset._load_scene_with_token(token)
            metrics = experiments[name]["pdms_by_token"].get(token)
            title = metric_title(name, metrics, baseline_metrics)
            with torch.no_grad():
                agent_output = spec["agent"].compute_trajectory(agent_inputs, targets)
            experiment_results[name] = {
                "trajectory": as_numpy_trajectory(agent_output),
                "metrics": metrics,
                "color": spec.get("color", "#0AD0BF"),
                "title": title,
            }

        render_comparison_figure(case_dir / "comparison.png", components, scene, experiment_results, render_config)
        if render_config.get("draw_overlay", False):
            render_overlay_figure(case_dir / "overlay_ego_trajectories.png", components, scene, experiment_results, render_config)

        metrics_rows = build_case_metrics_rows(token, experiment_results, baseline_name)
        metrics_fieldnames = list(metrics_rows[0].keys()) if metrics_rows else []
        write_csv(case_dir / "metrics.csv", metrics_rows, metrics_fieldnames)
        summary_rows.append(build_summary_row(case, experiment_results, baseline_name))

    if summary_rows:
        summary_fieldnames = list(summary_rows[0].keys())
        write_csv(output_dir / "case_comparison_summary.csv", summary_rows, summary_fieldnames)

    print("Done:", output_dir)


if __name__ == "__main__":
    main()
"""
Visualize 16-anchor Gaussian Mixture Noise samples.

Generates two figures:
  1. Grid of repeated sampling sets (like 12_gmn_noise_b_multiple_samples_grid.png)
  2. Per-component overlay showing variability (like 13_gmn_noise_b_component_variation_overlay.png)

Usage:
    /data/zhaomy/conda_env/meanfuser/bin/python tools/visualize_16_anchor.py
"""

from pathlib import Path
import sys
import pickle
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path("/data/zhaomy/code/navsim_workspace/MeanFuser")
sys.path.insert(0, str(REPO_ROOT))

# Inline constants to avoid nuplan import chain
HORIZON = 8
ACTION_DIM_DELTA = 4

x_diff_min = -1.2698211669921875
x_diff_max = 7.475563049316406
x_diff_mean = 2.950225591659546
y_diff_min = -5.012081146240234
y_diff_max = 4.8563690185546875
y_diff_mean = 0.0607292577624321


def cumsum_traj(norm_trajs):
    B, L, _ = norm_trajs.shape
    sin_values = norm_trajs[..., 2:3]
    cos_values = norm_trajs[..., 3:4]
    heading = torch.atan2(sin_values, cos_values)
    x_diff_range = max(abs(x_diff_max - x_diff_mean), abs(x_diff_min - x_diff_mean))
    x_diff = norm_trajs[..., 0:1] * x_diff_range + x_diff_mean
    y_diff_range = max(abs(y_diff_max - y_diff_mean), abs(y_diff_min - y_diff_mean))
    y_diff = norm_trajs[..., 1:2] * y_diff_range + y_diff_mean
    x = x_diff.cumsum(dim=1)
    y = y_diff.cumsum(dim=1)
    return torch.cat([x, y, heading], -1)


def setup_xy_axis(axis, title):
    axis.axhline(0, color="0.82", linewidth=0.8)
    axis.axvline(0, color="0.82", linewidth=0.8)
    axis.grid(True, linestyle="--", alpha=0.25)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x forward (m)")
    axis.set_ylabel("y lateral (m)")
    axis.set_title(title)


def main():
    src = REPO_ROOT / "exp" / "navtrain_16_mean_std.pkl"
    out_dir = REPO_ROOT / "exp" / "vis_16_anchor"
    out_dir.mkdir(parents=True, exist_ok=True)

    with src.open("rb") as file:
        data = pickle.load(file)

    center_points = data["center_points"]  # [K, 4]
    center_std = data["center_std"]        # [K, 4]
    cluster_trajs = data["cluster_trajs"]  # [K, 8, 3]

    # Handle both tensor and numpy
    if isinstance(center_points, torch.Tensor):
        center_points = center_points.float()
        center_std = center_std.float()
    else:
        center_points = torch.tensor(center_points, dtype=torch.float32)
        center_std = torch.tensor(center_std, dtype=torch.float32)

    gaussian_mean = center_points * 0.5   # same scaling as in MeanFlowHead
    gaussian_std = center_std

    num_sets = 12
    num_components = gaussian_mean.shape[0]  # 16
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260806)

    mean = gaussian_mean.unsqueeze(0).unsqueeze(2)  # [1, K, 1, 4]
    std = gaussian_std.unsqueeze(0).unsqueeze(2)    # [1, K, 1, 4]
    noise = torch.randn(
        (num_sets, num_components, HORIZON, ACTION_DIM_DELTA),
        generator=generator,
    ) * std + mean

    noise_trajs = cumsum_traj(
        noise.view(num_sets * num_components, HORIZON, ACTION_DIM_DELTA)
    )
    noise_trajs = noise_trajs.view(num_sets, num_components, HORIZON, 3).numpy()

    # Use tab20 colormap for 16 components
    colors = plt.cm.tab20(np.linspace(0, 1, max(num_components, 20)))[:num_components]

    # ── Figure 1: Grid of repeated sampling sets ──
    fig, axes = plt.subplots(3, 4, figsize=(20, 14), sharex=True, sharey=True)
    axes = axes.ravel()
    for sample_index, axis in enumerate(axes):
        for component in range(num_components):
            traj = noise_trajs[sample_index, component]
            axis.plot(traj[:, 0], traj[:, 1], color=colors[component],
                      linewidth=1.5, marker="o", markersize=2.5)
            axis.text(traj[-1, 0], traj[-1, 1], f" {component}",
                      color=colors[component], fontsize=6, weight="bold")
        setup_xy_axis(axis, f"noise sample set {sample_index:02d}")
    fig.suptitle(f"16-Anchor GMN: {num_sets} repeated noise samples (cumsum_traj(e))",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    grid_path = out_dir / "16_anchor_noise_grid.png"
    fig.savefig(grid_path, dpi=180)
    plt.close(fig)
    print(f"saved {grid_path}")

    # ── Figure 2: Per-component overlay ──
    fig, axes = plt.subplots(4, 4, figsize=(20, 16), sharex=True, sharey=True)
    axes = axes.ravel()
    for component, axis in enumerate(axes):
        for sample_index in range(num_sets):
            traj = noise_trajs[sample_index, component]
            axis.plot(traj[:, 0], traj[:, 1], color=colors[component],
                      linewidth=1.0, alpha=0.35)
            axis.scatter(traj[-1, 0], traj[-1, 1], color=colors[component],
                         s=8, alpha=0.45)
        mean_traj = noise_trajs[:, component].mean(axis=0)
        axis.plot(mean_traj[:, 0], mean_traj[:, 1], color="black",
                  linewidth=2.0, marker="o", markersize=3, label="sample mean")
        # Also plot the cluster center trajectory for reference
        if isinstance(cluster_trajs, torch.Tensor):
            ct = cluster_trajs[component].numpy()
        else:
            ct = cluster_trajs[component]
        axis.plot(ct[:, 0], ct[:, 1], color="red", linewidth=1.5,
                  linestyle="--", marker="x", markersize=4, label="cluster center")
        setup_xy_axis(axis, f"component {component}")
        if component == 0:
            axis.legend(fontsize=7)
    fig.suptitle(f"16-Anchor GMN: per-component variability ({num_sets} samples each)",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    overlay_path = out_dir / "16_anchor_per_component_overlay.png"
    fig.savefig(overlay_path, dpi=180)
    plt.close(fig)
    print(f"saved {overlay_path}")

    # ── Figure 3: Cluster centers overview ──
    fig, ax = plt.subplots(figsize=(12, 10))
    if isinstance(cluster_trajs, torch.Tensor):
        ct_np = cluster_trajs.numpy()
    else:
        ct_np = cluster_trajs
    for component in range(num_components):
        ax.plot(ct_np[component, :, 0], ct_np[component, :, 1],
                color=colors[component], linewidth=2.5, marker="o", markersize=4,
                label=f"comp {component}")
        ax.text(ct_np[component, -1, 0], ct_np[component, -1, 1],
                f" {component}", color=colors[component], fontsize=9, weight="bold")
    setup_xy_axis(ax, "16-Anchor cluster center trajectories")
    ax.legend(fontsize=7, ncol=4, loc="upper left")
    fig.suptitle("16-Anchor GMM: cluster center trajectories (absolute space)",
                 fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    centers_path = out_dir / "16_anchor_cluster_centers.png"
    fig.savefig(centers_path, dpi=180)
    plt.close(fig)
    print(f"saved {centers_path}")


if __name__ == "__main__":
    main()

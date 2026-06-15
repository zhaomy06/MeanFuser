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

from navsim.agents.meanfuser.utils import cumsum_traj, HORIZON, ACTION_DIM_DELTA


def setup_xy_axis(axis, title):
    axis.axhline(0, color="0.82", linewidth=0.8)
    axis.axvline(0, color="0.82", linewidth=0.8)
    axis.grid(True, linestyle="--", alpha=0.25)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x forward (m)")
    axis.set_ylabel("y lateral (m)")
    axis.set_title(title)


def main():
    src = REPO_ROOT / "tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl"
    out_dir = REPO_ROOT / "tools/gaussian_mixed_noise/vis_gaussian_mixed_noise"
    out_dir.mkdir(parents=True, exist_ok=True)

    with src.open("rb") as file:
        data = pickle.load(file)

    center_points = data["center_points"].detach().cpu().float()
    center_std = data["center_std"].detach().cpu().float()
    gaussian_mean = center_points * 0.5
    gaussian_std = center_std

    num_sets = 12
    num_components = gaussian_mean.shape[0]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(20260612)

    mean = gaussian_mean.unsqueeze(0).unsqueeze(2)
    std = gaussian_std.unsqueeze(0).unsqueeze(2)
    noise = torch.randn(
        (num_sets, num_components, HORIZON, ACTION_DIM_DELTA),
        generator=generator,
    ) * std + mean

    noise_trajs = cumsum_traj(noise.view(num_sets * num_components, HORIZON, ACTION_DIM_DELTA))
    noise_trajs = noise_trajs.view(num_sets, num_components, HORIZON, 3).detach().cpu().numpy()

    colors = plt.cm.tab10(np.linspace(0, 1, num_components))

    # Figure 1: each panel is one fresh B-figure style sampling result.
    fig, axes = plt.subplots(3, 4, figsize=(18, 12), sharex=True, sharey=True)
    axes = axes.ravel()
    for sample_index, axis in enumerate(axes):
        for component in range(num_components):
            traj = noise_trajs[sample_index, component]
            axis.plot(traj[:, 0], traj[:, 1], color=colors[component], linewidth=1.7, marker="o", markersize=3)
            axis.text(traj[-1, 0], traj[-1, 1], f" {component}", color=colors[component], fontsize=8, weight="bold")
        setup_xy_axis(axis, f"noise sample set {sample_index:02d}")
    fig.suptitle("Repeated GMN noise samples visualized like Figure 10-B: cumsum_traj(e)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    grid_path = out_dir / "12_gmn_noise_b_multiple_samples_grid.png"
    fig.savefig(grid_path, dpi=180)
    plt.close(fig)

    # Figure 2: for each component, overlay multiple repeated noise samples.
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    axes = axes.ravel()
    for component, axis in enumerate(axes):
        for sample_index in range(num_sets):
            traj = noise_trajs[sample_index, component]
            axis.plot(traj[:, 0], traj[:, 1], color=colors[component], linewidth=1.1, alpha=0.35)
            axis.scatter(traj[-1, 0], traj[-1, 1], color=colors[component], s=10, alpha=0.45)
        mean_traj = noise_trajs[:, component].mean(axis=0)
        axis.plot(mean_traj[:, 0], mean_traj[:, 1], color="black", linewidth=2.2, marker="o", markersize=3, label="sample mean")
        setup_xy_axis(axis, f"component {component}: {num_sets} sampled noise trajectories")
        if component == 0:
            axis.legend(fontsize=8)
    fig.suptitle("GMN noise variability per component, each curve is cumsum_traj(e)", fontsize=14, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    overlay_path = out_dir / "13_gmn_noise_b_component_variation_overlay.png"
    fig.savefig(overlay_path, dpi=180)
    plt.close(fig)

    print(f"saved {grid_path}")
    print(f"saved {overlay_path}")


if __name__ == "__main__":
    main()

from pathlib import Path
import sys
import gzip
import pickle
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

REPO_ROOT = Path("/data/zhaomy/code/navsim_workspace/MeanFuser")
sys.path.insert(0, str(REPO_ROOT))

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.meanfuser_model import MeanfuserModel
from navsim.agents.meanfuser.utils import cumsum_traj, HORIZON, ACTION_DIM_DELTA


def load_cached_sample(token_dir: Path):
    with gzip.open(token_dir / "transfuser_feature.gz", "rb") as file:
        features_raw = pickle.load(file)
    with gzip.open(token_dir / "transfuser_target.gz", "rb") as file:
        targets_raw = pickle.load(file)

    features = {
        "camera_feature": features_raw["camera_feature"][-1].unsqueeze(0),
        "lidar_feature": features_raw["lidar_feature"].unsqueeze(0),
        "status_feature": features_raw["status_feature"][-1].unsqueeze(0),
    }
    targets = {
        key: (value.unsqueeze(0) if torch.is_tensor(value) else value)
        for key, value in targets_raw.items()
    }
    return features, targets


def setup_xy_axis(axis, title):
    axis.axhline(0, color="0.8", linewidth=1)
    axis.axvline(0, color="0.8", linewidth=1)
    axis.grid(True, linestyle="--", alpha=0.3)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x forward (m)")
    axis.set_ylabel("y lateral (m)")
    axis.set_title(title)


def main():
    repo = Path("/data/zhaomy/code/navsim_workspace/MeanFuser")
    out_dir = repo / "tools/gaussian_mixed_noise/vis_gaussian_mixed_noise"
    out_dir.mkdir(parents=True, exist_ok=True)

    cache = Path("/data/zhaomy/code/navsim_workspace/cache/traintest_v1_cache")
    ckpt_path = repo / "exp/meanfuser_training/meanfuser_training_alignment/2026.05.10.15.46.01/epoch=99-val_loss=0.8738.ckpt"
    token_dir = next(path for path in sorted(cache.glob("*/*")) if path.is_dir())

    features, targets = load_cached_sample(token_dir)

    config = MeanfuserConfig()
    config.navtrain_mean_std_path = str(repo / "tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl")
    config.resnet34_ckpt_path = str(repo / "exp/resnet34_model.bin")
    config.num_proposals = 8
    config.num_sample_steps = 1
    config.noise_type = "multi_gaussian"
    config.lidar_seq_len = 4

    model = MeanfuserModel(config)
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state = {
        key.replace("agent.meanfuser_model.", ""): value
        for key, value in checkpoint["state_dict"].items()
        if key.startswith("agent.meanfuser_model.")
    }
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"missing={len(missing)} unexpected={len(unexpected)}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    model.to(device).eval()
    features = {key: value.to(device) for key, value in features.items()}
    targets = {key: (value.to(device) if torch.is_tensor(value) else value) for key, value in targets.items()}

    torch.manual_seed(20260612)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20260612)

    with torch.no_grad():
        encoder_output = model.encoder(features, targets)
        head = model._meanflow_head
        bev_query = encoder_output["bev_query"]
        context_query = encoder_output.get("context_query", None)
        batch_size = bev_query.shape[0]
        num_proposals = config.num_proposals

        bev_query = bev_query.repeat_interleave(num_proposals, dim=0)
        if context_query is not None:
            context_query = context_query.repeat_interleave(num_proposals, dim=0)

        repeat_num = num_proposals // head.gaussian_mean.shape[0]
        mean = head.gaussian_mean.unsqueeze(0).unsqueeze(2).to(device).repeat_interleave(repeat_num, dim=1)
        std = head.gaussian_std.unsqueeze(0).unsqueeze(2).to(device).repeat_interleave(repeat_num, dim=1)
        noise = torch.randn((batch_size, num_proposals, HORIZON, ACTION_DIM_DELTA), device=device) * std + mean
        noise_flat = noise.view(batch_size * num_proposals, HORIZON, ACTION_DIM_DELTA)

        r = torch.zeros(batch_size * num_proposals, device=device)
        t = torch.ones(batch_size * num_proposals, device=device)
        velocity = head.model(noise_flat, r, t, bev_query, context_query, training=False)
        meanflow_delta = noise_flat - velocity

        noise_trajs = cumsum_traj(noise_flat).view(batch_size, num_proposals, HORIZON, 3)
        proposal_trajs = cumsum_traj(meanflow_delta).view(batch_size, num_proposals, HORIZON, 3)
        arm_output = model._arm_model_head(
            {"pred_diff_traj": meanflow_delta.view(batch_size, num_proposals, HORIZON, ACTION_DIM_DELTA)},
            encoder_output,
        )
        final_traj = arm_output["trajectory"]

    noise_np = noise_trajs[0].detach().cpu().numpy()
    proposal_np = proposal_trajs[0].detach().cpu().numpy()
    final_np = final_traj[0].detach().cpu().numpy()
    gt_np = targets["trajectory"][0].detach().cpu().numpy()
    cluster_np = head.cluster_trajs.detach().cpu().numpy()
    raw_center_np = (head.gaussian_mean.detach().cpu().numpy() / 0.5)
    used_mean_np = head.gaussian_mean.detach().cpu().numpy()
    used_std_np = head.gaussian_std.detach().cpu().numpy()
    noise_action_np = noise[0].detach().cpu().numpy()
    meanflow_delta_np = meanflow_delta.view(batch_size, num_proposals, HORIZON, ACTION_DIM_DELTA)[0].detach().cpu().numpy()

    colors = plt.cm.tab10(np.linspace(0, 1, num_proposals))
    fig = plt.figure(figsize=(18, 11))
    grid = GridSpec(2, 3, figure=fig, height_ratios=[1, 1.05])
    axes = [fig.add_subplot(grid[row, col]) for row in range(2) for col in range(3)]

    for index in range(num_proposals):
        axes[0].plot(cluster_np[index, :, 0], cluster_np[index, :, 1], color=colors[index], linewidth=2, marker="o", label=f"comp {index}")
        axes[0].text(cluster_np[index, -1, 0], cluster_np[index, -1, 1], f" {index}", color=colors[index], weight="bold")
    setup_xy_axis(axes[0], "A. cluster_trajs: component semantics")
    axes[0].legend(fontsize=8, ncol=2)

    for index in range(num_proposals):
        axes[1].plot(noise_np[index, :, 0], noise_np[index, :, 1], color=colors[index], linewidth=2, marker="o")
        axes[1].text(noise_np[index, -1, 0], noise_np[index, -1, 1], f" {index}", color=colors[index], weight="bold")
    setup_xy_axis(axes[1], "B. sampled GMN noise e, visualized via cumsum_traj")

    for index in range(num_proposals):
        axes[2].plot(proposal_np[index, :, 0], proposal_np[index, :, 1], color=colors[index], linewidth=2, marker="o")
        axes[2].text(proposal_np[index, -1, 0], proposal_np[index, -1, 1], f" {index}", color=colors[index], weight="bold")
    setup_xy_axis(axes[2], "C. MeanFlow one-step proposals x0 = e - u")

    for index in range(num_proposals):
        axes[3].plot(noise_np[index, :, 0], noise_np[index, :, 1], color=colors[index], linewidth=1.3, linestyle="--", alpha=0.6)
        axes[3].plot(proposal_np[index, :, 0], proposal_np[index, :, 1], color=colors[index], linewidth=2.1)
        axes[3].annotate("", xy=proposal_np[index, -1, :2], xytext=noise_np[index, -1, :2], arrowprops={"arrowstyle": "->", "color": colors[index], "lw": 1.2, "alpha": 0.8})
    setup_xy_axis(axes[3], "D. endpoint movement: noise dashed -> proposal solid")

    for index in range(num_proposals):
        axes[4].plot(proposal_np[index, :, 0], proposal_np[index, :, 1], color=colors[index], linewidth=1.6, alpha=0.55)
    axes[4].plot(final_np[:, 0], final_np[:, 1], color="black", linewidth=3, marker="o", label="ARM final")
    axes[4].plot(gt_np[:, 0], gt_np[:, 1], color="red", linewidth=2.5, marker="x", label="GT")
    setup_xy_axis(axes[4], "E. ARM reconstruction from proposals")
    axes[4].legend(fontsize=9)

    axes[5].axis("off")
    headers = ["comp", "mean0", "mean1", "mean2", "mean3", "std", "proposal end x/y"]
    rows = []
    for index in range(num_proposals):
        rows.append([
            index,
            f"{used_mean_np[index, 0]:.3f}",
            f"{used_mean_np[index, 1]:.3f}",
            f"{used_mean_np[index, 2]:.3f}",
            f"{used_mean_np[index, 3]:.3f}",
            f"{used_std_np[index, 0]:.1f}",
            f"{proposal_np[index, -1, 0]:.1f}, {proposal_np[index, -1, 1]:.1f}",
        ])
    table = axes[5].table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8.2)
    table.scale(1, 1.45)
    axes[5].set_title("F. GMN means used by code: center_points * 0.5", pad=18)

    fig.suptitle(
        f"GMN noise to trajectory transition on one cached sample\nToken: {token_dir.name} | Checkpoint: {ckpt_path.name}",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    main_figure = out_dir / "10_gmn_noise_to_output_trajectory.png"
    fig.savefig(main_figure, dpi=180)
    plt.close(fig)

    time = np.arange(HORIZON) * 0.5 + 0.5
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes = axes.ravel()
    for component in range(num_proposals):
        axis = axes[component]
        for dimension in range(4):
            axis.plot(time, noise_action_np[component, :, dimension], linestyle="--", linewidth=1.4, alpha=0.7, label=f"e dim{dimension}" if component == 0 else None)
            axis.plot(time, meanflow_delta_np[component, :, dimension], linewidth=1.8, alpha=0.9, label=f"x0 dim{dimension}" if component == 0 else None)
        axis.set_title(f"component {component}: noise e dashed, MeanFlow x0 solid")
        axis.grid(True, linestyle="--", alpha=0.25)
    for axis in axes[-2:]:
        axis.set_xlabel("future time (s)")
    axes[0].legend(fontsize=7, ncol=4)
    fig.tight_layout()
    action_figure = out_dir / "11_gmn_noise_to_x0_action_dims.png"
    fig.savefig(action_figure, dpi=180)
    plt.close(fig)

    summary = {
        "token_dir": str(token_dir),
        "checkpoint": str(ckpt_path),
        "device": str(device),
        "main_figure": str(main_figure),
        "action_figure": str(action_figure),
        "raw_center_points": raw_center_np.tolist(),
        "gaussian_mean_used_by_code": used_mean_np.tolist(),
        "gaussian_std": used_std_np.tolist(),
        "sampled_noise_e_shape": list(noise_action_np.shape),
        "meanflow_x0_shape": list(meanflow_delta_np.shape),
        "proposal_trajectories_shape": list(proposal_np.shape),
        "final_trajectory": final_np.tolist(),
        "gt_trajectory": gt_np.tolist(),
    }
    summary_path = out_dir / "10_gmn_noise_to_output_trajectory_summary.json"
    with summary_path.open("w") as file:
        json.dump(summary, file, indent=2)

    print(f"saved {main_figure}")
    print(f"saved {action_figure}")
    print(f"saved {summary_path}")
    print(f"final endpoint {final_np[-1].tolist()} gt endpoint {gt_np[-1].tolist()}")


if __name__ == "__main__":
    main()

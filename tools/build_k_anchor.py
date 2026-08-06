"""
Build K-component Gaussian Mixture Noise anchors from NAVSIM training cache.

Usage:
    /data/yyz/conda_env/yyz/bin/python tools/build_k_anchor.py \
        --cache_dir /data/zhaomy/code/navsim_workspace/cache/trainval_v1_cache \
        --num_components 16 \
        --output_path exp/navtrain_16_mean_std.pkl

Outputs a pickle with:
    cluster_trajs:  [K, HORIZON, 3]   — cluster center trajectories (absolute x,y,heading)
    center_points:  [K, 4]            — GMM means in delta-normalized space (averaged over timesteps)
    center_std:     [K, 4]            — GMM stds  in delta-normalized space (per-component, per-dim)
"""

import argparse
import gzip
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from sklearn.mixture import GaussianMixture

# ── Inline constants & helpers from utils.py to avoid nuplan import chain ──
HORIZON = 8
ACTION_DIM_DELTA = 4

x_diff_min = -1.2698211669921875
x_diff_max = 7.475563049316406
x_diff_mean = 2.950225591659546
y_diff_min = -5.012081146240234
y_diff_max = 4.8563690185546875
y_diff_mean = 0.0607292577624321


def diff_traj(traj):
    B, L, _ = traj.shape
    sin = traj[..., -1:].sin()
    cos = traj[..., -1:].cos()
    zero_pad = torch.zeros((B, 1, 1), dtype=traj.dtype, device=traj.device)
    x_diff = traj[..., 0:1].diff(n=1, dim=1, prepend=zero_pad)
    x_diff = x_diff - x_diff_mean
    x_diff_range = max(abs(x_diff_max - x_diff_mean), abs(x_diff_min - x_diff_mean))
    x_diff_norm = x_diff / x_diff_range

    zero_pad = torch.zeros((B, 1, 1), dtype=traj.dtype, device=traj.device)
    y_diff = traj[..., 1:2].diff(n=1, dim=1, prepend=zero_pad)
    y_diff = y_diff - y_diff_mean
    y_diff_range = max(abs(y_diff_max - y_diff_mean), abs(y_diff_min - y_diff_mean))
    y_diff_norm = y_diff / y_diff_range

    return torch.cat([x_diff_norm, y_diff_norm, sin, cos], -1)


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


def _load_token_dir(token_dir_path: str):
    """Worker function: load all trajectories from a single token dir."""
    token_dir = Path(token_dir_path)
    local_trajs = []
    local_skipped = 0
    hash_dirs = sorted([p for p in token_dir.iterdir() if p.is_dir()])
    for hash_dir in hash_dirs:
        target_path = hash_dir / "transfuser_target.gz"
        if not target_path.exists():
            local_skipped += 1
            continue
        try:
            with gzip.open(target_path, "rb") as f:
                targets = pickle.load(f)
            traj = targets["trajectory"]
            if isinstance(traj, torch.Tensor):
                traj = traj.float()
            else:
                traj = torch.tensor(traj, dtype=torch.float32)
            if traj.shape[0] != HORIZON:
                local_skipped += 1
                continue
            local_trajs.append(traj)
        except Exception:
            local_skipped += 1
            continue
    return local_trajs, local_skipped


def load_all_gt_trajectories(cache_dir: Path, num_workers: int = None):
    """Load all GT trajectories from the training cache using multiprocessing."""
    if num_workers is None:
        num_workers = min(os.cpu_count() or 1, 64)  # cap at 64 to avoid overhead
    
    token_dirs = sorted([p for p in cache_dir.iterdir() if p.is_dir()])
    print(f"Found {len(token_dirs)} token dirs in {cache_dir}")
    print(f"Using {num_workers} workers for parallel loading...")

    all_trajs = []
    total_loaded = 0
    total_skipped = 0
    done_count = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {
            executor.submit(_load_token_dir, str(td)): td
            for td in token_dirs
        }
        for future in as_completed(futures):
            local_trajs, local_skipped = future.result()
            all_trajs.extend(local_trajs)
            total_loaded += len(local_trajs)
            total_skipped += local_skipped
            done_count += 1
            if done_count % 200 == 0 or done_count == len(token_dirs):
                print(f"  processed {done_count}/{len(token_dirs)} token dirs, loaded={total_loaded}, skipped={total_skipped}")

    trajs = torch.stack(all_trajs, dim=0)  # [N, HORIZON, 3]
    print(f"Loaded {trajs.shape[0]} trajectories, shape={trajs.shape}, skipped={total_skipped}")
    return trajs


def fit_gmm_anchors(trajectories: torch.Tensor, num_components: int, random_state: int = 42):
    """
    Fit a GMM on the delta-normalized trajectory representation.

    Returns:
        cluster_trajs:  [K, HORIZON, 3]  — absolute-space cluster centers
        center_points:  [K, 4]           — GMM means in delta-norm space (averaged over HORIZON)
        center_std:     [K, 4]           — GMM stds  in delta-norm space (averaged over HORIZON)
    """
    # Convert to delta-normalized representation: [N, HORIZON, 4]
    delta_trajs = diff_traj(trajectories)  # [N, 8, 4]
    N = delta_trajs.shape[0]

    # Flatten each trajectory to a single vector for GMM clustering
    # [N, HORIZON * 4] = [N, 32]
    flat = delta_trajs.view(N, -1).numpy()

    print(f"Fitting GMM with {num_components} components on {N} samples, dim={flat.shape[1]} ...")
    gmm = GaussianMixture(
        n_components=num_components,
        covariance_type="diag",  # diagonal covariance → per-dim std
        max_iter=300,
        n_init=10,
        random_state=random_state,
        verbose=1,
    )
    gmm.fit(flat)

    # Extract GMM parameters
    # means: [K, 32], covariances: [K, 32] (diagonal)
    means_flat = gmm.means_                        # [K, HORIZON*4]
    stds_flat = np.sqrt(gmm.covariances_)          # [K, HORIZON*4]

    # Reshape back to [K, HORIZON, 4]
    means_delta = means_flat.reshape(num_components, HORIZON, ACTION_DIM_DELTA)
    stds_delta = stds_flat.reshape(num_components, HORIZON, ACTION_DIM_DELTA)

    # For center_points and center_std, average across HORIZON timesteps to get [K, 4].
    # This is consistent with the original code where center_points is [K, 4]
    # and gaussian_mean = center_points * 0.5
    center_points = means_delta.mean(axis=1)   # [K, 4]
    center_std = stds_delta.mean(axis=1)       # [K, 4]

    # Compute cluster center trajectories in absolute space for nearest-neighbor matching
    means_delta_tensor = torch.tensor(means_delta, dtype=torch.float32)  # [K, 8, 4]
    cluster_trajs = cumsum_traj(means_delta_tensor)  # [K, 8, 3]

    # Print summary
    print(f"\n=== GMM Summary ===")
    print(f"Components: {num_components}")
    print(f"BIC: {gmm.bic(flat):.2f}")
    print(f"AIC: {gmm.aic(flat):.2f}")
    print(f"Converged: {gmm.converged_}")
    print(f"center_points range: [{center_points.min():.4f}, {center_points.max():.4f}]")
    print(f"center_std range:    [{center_std.min():.4f}, {center_std.max():.4f}]")
    print(f"center_std mean per dim: {center_std.mean(axis=0)}")

    # Assignment stats
    labels = gmm.predict(flat)
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Cluster sizes: min={counts.min()}, max={counts.max()}, median={np.median(counts):.0f}")
    print(f"Empty clusters: {num_components - len(unique)}")

    # Pairwise distance analysis
    cp_dist = np.linalg.norm(center_points[:, None] - center_points[None, :], axis=-1)
    np.fill_diagonal(cp_dist, np.inf)
    print(f"Min pairwise center dist: {cp_dist.min():.4f}")
    print(f"Mean pairwise center dist: {cp_dist[cp_dist < np.inf].mean():.4f}")

    ct_dist = np.linalg.norm(cluster_trajs[:, None] - cluster_trajs[None, :], axis=-1).mean(-1)
    np.fill_diagonal(ct_dist, np.inf)
    print(f"Min pairwise traj mean L2: {ct_dist.min():.4f}")
    print(f"Mean pairwise traj mean L2: {ct_dist[ct_dist < np.inf].mean():.4f}")

    return (
        torch.tensor(cluster_trajs.numpy(), dtype=torch.float32),
        torch.tensor(center_points, dtype=torch.float32),
        torch.tensor(center_std, dtype=torch.float32),
    )


def main():
    parser = argparse.ArgumentParser(description="Build K-anchor Gaussian Mixture Noise")
    parser.add_argument("--cache_dir", type=str, required=True, help="Path to training cache dir")
    parser.add_argument("--num_components", type=int, default=16, help="Number of GMM components")
    parser.add_argument("--output_path", type=str, required=True, help="Output pkl path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers (default: min(cpu_count, 64))")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load trajectories
    trajectories = load_all_gt_trajectories(cache_dir, num_workers=args.workers)

    # Fit GMM
    cluster_trajs, center_points, center_std = fit_gmm_anchors(
        trajectories, args.num_components, args.seed
    )

    # Save
    result = {
        "cluster_trajs": cluster_trajs,    # [K, 8, 3]
        "center_points": center_points,    # [K, 4]
        "center_std": center_std,          # [K, 4]
    }
    with open(output_path, "wb") as f:
        pickle.dump(result, f)

    print(f"\nSaved to {output_path}")
    print(f"  cluster_trajs: {cluster_trajs.shape}")
    print(f"  center_points: {center_points.shape}")
    print(f"  center_std:    {center_std.shape}")


if __name__ == "__main__":
    main()

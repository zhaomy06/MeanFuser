# Gaussian Mixture Noise Visualization

Source: `/data/zhaomy/code/navsim_workspace/MeanFuser/tools/gaussian_mixed_noise/navtrain_8_mean_std.pkl`

Tensor shapes:
- `cluster_trajs`: `[8, 8, 3]`. Eight trajectory centers, each with eight future waypoints and three values `[x, y, heading]`.
- `center_points`: `[8, 4]`. Eight Gaussian means in the four-dimensional delta-action space from the pkl.
- `center_std`: `[8, 4]`. Eight Gaussian standard deviations; all entries are 0.1 in this file.

Important code detail: `MeanFlowHead` uses `center_points * 0.5` as `gaussian_mean`, while `center_std` is used directly.

Generated figures:
- `01_cluster_trajs_xy.png`
- `02_cluster_trajs_components.png`
- `03_center_points_raw_heatmap.png`
- `04_center_points_used_by_code_heatmap.png`
- `05_center_std_heatmap.png`
- `06_gaussian_centers_scatter.png`
- `07_gmn_noise_samples_dim0_dim1.png`
- `08_gmn_cumulative_noise_toy_samples.png`
- `09_component_summary_table.png`

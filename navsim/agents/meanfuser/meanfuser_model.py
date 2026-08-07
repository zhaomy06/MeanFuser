import math
import os
import pickle
from typing import Dict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.backends.cuda import sdp_kernel
from torch.nn.attention import SDPBackend, sdpa_kernel

# from torch.nn.attention import sdpa_kernel as sdp_kernel

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import cumsum_traj, diff_traj
from navsim.agents.meanfuser.utils import HORIZON, ACTION_DIM_DELTA, ACTION_DIM_ORI
from navsim.agents.meanfuser.modules import SimpleDiffusionTransformer, SemanticMapHead
from navsim.agents.meanfuser.meanfuser_backbone import ResNetBackbone


def _sigmoid_focal_loss(
    pred: torch.Tensor, target: torch.Tensor, gamma: float = 2.0, alpha: float = 0.25
) -> torch.Tensor:
    """Sigmoid focal loss treating K anchors as K independent binary classifiers."""
    p = pred.sigmoid()
    pt = (1 - p) * target + p * (1 - target)
    w = (alpha * target + (1 - alpha) * (1 - target)) * pt.pow(gamma)
    return (
        F.binary_cross_entropy_with_logits(pred, target, reduction="none") * w
    ).mean()


class ModeSelectionHead(nn.Module):
    """
    Anchor-aware mode selection head.
    Each anchor trajectory independently cross-attends BEV and context features,
    acquiring scene information along its own path before being scored.
    """

    def __init__(self, config: MeanfuserConfig, cluster_trajs: torch.Tensor):
        super().__init__()
        d = config.tf_d_model  # 128

        # cluster_trajs [K, H, 3] stored as non-trainable buffer
        self.register_buffer("cluster_trajs", cluster_trajs.detach().clone())

        # Encode each anchor trajectory [H*3] → [d]
        self.anchor_encoder = nn.Sequential(
            nn.Linear(HORIZON * ACTION_DIM_ORI, d),
            nn.ReLU(inplace=True),
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.ReLU(inplace=True),
            nn.LayerNorm(d),
        )

        # Each anchor cross-attends BEV features
        self.bev_cross_attn = nn.MultiheadAttention(
            d, config.tf_num_head, dropout=0.0, batch_first=True
        )
        self.bev_norm = nn.LayerNorm(d)

        # Each anchor cross-attends context features
        self.ctx_cross_attn = nn.MultiheadAttention(
            d, config.tf_num_head, dropout=0.0, batch_first=True
        )
        self.ctx_norm = nn.LayerNorm(d)

        # Score head: anchor scene feature + ego status → scalar logit
        self.score_head = nn.Sequential(
            nn.Linear(d * 2, d),
            nn.ReLU(inplace=True),
            nn.LayerNorm(d),
            nn.Linear(d, 1),
        )

        # Suppress false positives early: sigmoid(log(0.01/0.99)) ≈ 0.01
        nn.init.constant_(self.score_head[-1].bias, math.log(0.01 / 0.99))

    def forward(self, encoder_output: dict) -> torch.Tensor:
        """
        Returns logits [B, K], one scalar per anchor.
        """
        B = encoder_output["bev_query"].shape[0]
        device = encoder_output["bev_query"].device

        # Encode K anchors: [K, H*3] → [K, d] → [B, K, d]
        anchor_flat = self.cluster_trajs.view(
            self.cluster_trajs.shape[0], -1
        )  # [K, H*3]
        anchor_feat = self.anchor_encoder(anchor_flat)  # [K, d]
        anchor_feat = anchor_feat.unsqueeze(0).expand(B, -1, -1)  # [B, K, d]

        # Cross-attend BEV: each anchor sees the scene along its path
        bev = encoder_output["bev_query"]  # [B, 1024, d]
        attn_out, _ = self.bev_cross_attn(anchor_feat, bev, bev)
        anchor_feat = self.bev_norm(anchor_feat + attn_out)  # [B, K, d]

        # Cross-attend context (agent/map tokens)
        ctx = encoder_output["context_query"]  # [B, 30, d]
        attn_out, _ = self.ctx_cross_attn(anchor_feat, ctx, ctx)
        anchor_feat = self.ctx_norm(anchor_feat + attn_out)  # [B, K, d]

        # Concat ego status and produce scalar logit per anchor
        status = encoder_output["status_query"].expand(
            -1, anchor_feat.shape[1], -1
        )  # [B, K, d]
        logits = self.score_head(torch.cat([anchor_feat, status], dim=-1)).squeeze(
            -1
        )  # [B, K]
        return logits


def compute_anchor_labels(trajectories, cluster_trajs):
    """
    Compute GT anchor labels by nearest-neighbor in trajectory space [H, 3].
    This matches the original MeanFlowHead.forward logic exactly:
        min_index = ||traj[:,None] - cluster_centers||.mean(dim=-1).argmin(dim=-1)

    Args:
        trajectories:  [B, HORIZON, 3]  GT trajectories (absolute x, y, heading)
        cluster_trajs: [K, HORIZON, 3]  anchor center trajectories (absolute space)
    Returns:
        hard_label: [B]  argmin index
    """
    # trajectories: [B, H, 3], cluster_trajs: [K, H, 3]
    # dist: [B, K]
    dist = torch.norm(
        trajectories[:, None, :, :] - cluster_trajs[None, :, :, :],  # [B, K, H, 3]
        dim=-1,
    ).mean(
        dim=-1
    )  # [B, K]
    return dist.argmin(dim=-1)  # [B]


class MeanFlowHead(nn.Module):
    def __init__(
        self,
        config: MeanfuserConfig,
        # New parameters
        time_sampler="logit_normal",  # Time sampling strategy: "uniform" or "logit_normal"
        time_mu=-0.4,  # Mean parameter for logit_normal distribution
        time_sigma=1.0,  # Std parameter for logit_normal distribution
        ratio_r_not_equal_t=0.5,  # Ratio of samples where r≠t
        adaptive_p=1.0,  # Power param for adaptive weighting
        label_dropout_prob=0.1,  # Drop out label
        # CFG related params
        cfg_omega=2.0,  # CFG omega param, default 1.0 means no CFG
        cfg_kappa=0.0,  # CFG kappa param for mixing class-cond and uncond u
        cfg_min_t=0.0,  # Minium CFG trigger time
        cfg_max_t=0.8,  # Maximum CFG trigger time
        jvp_api="autograd",
    ):
        super().__init__()

        # Time sampling config
        self.time_sampler = time_sampler
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.ratio_r_not_equal_t = ratio_r_not_equal_t
        self.label_dropout_prob = label_dropout_prob
        # Adaptive weight config
        self.adaptive_p = adaptive_p

        # CFG config
        self.cfg_omega = cfg_omega
        self.cfg_kappa = cfg_kappa
        self.cfg_min_t = cfg_min_t
        self.cfg_max_t = cfg_max_t

        obs_len = 1024 + 30
        self.model = SimpleDiffusionTransformer(
            config.tf_d_model,
            config.decoder_nhead,
            config.tf_d_ffn,
            config.decoder_layers,
            input_dim=ACTION_DIM_DELTA * HORIZON,
            obs_len=obs_len,
        )
        self.config = config

        assert jvp_api in [
            "funtorch",
            "autograd",
        ], "jvp_api must be 'funtorch' or 'autograd'"
        if jvp_api == "funtorch":
            self.jvp_fn = torch.func.jvp
            self.create_graph = False
        elif jvp_api == "autograd":
            self.jvp_fn = torch.autograd.functional.jvp
            self.create_graph = True

        if self.config.noise_type == "multi_gaussian":
            with open(self.config.navtrain_mean_std_path, "rb") as f:
                mean_std = pickle.load(f)
            self.cluster_trajs = nn.Parameter(
                mean_std["cluster_trajs"], requires_grad=False
            )  # shape: [8, 8, 3]
            # 训练集里统计/聚类出来的 8 类典型未来轨迹模式
            self.gaussian_mean = (
                nn.Parameter(mean_std["center_points"], requires_grad=False) * 0.5
            )
            #  表示空间里的 8 个高斯中心
            self.gaussian_std = nn.Parameter(
                mean_std["center_std"], requires_grad=False
            )

    def sample_time_steps(self, batch_size, device):
        """Sample time steps (r, t) according to the configured sampler"""
        # Step1: Sample two time points
        if self.time_sampler == "uniform":
            time_samples = torch.rand(batch_size, 2, device=device)
        elif self.time_sampler == "logit_normal":
            normal_samples = torch.randn(batch_size, 2, device=device)
            normal_samples = normal_samples * self.time_sigma + self.time_mu
            time_samples = torch.sigmoid(normal_samples)
        else:
            raise ValueError(f"Unknown time sampler: {self.time_sampler}")

        # Step2: Ensure t > r by sorting
        sorted_samples, _ = torch.sort(time_samples, dim=1)
        r, t = sorted_samples[:, 0], sorted_samples[:, 1]

        # Step3: Control the proportion of r=t samples
        fraction_equal = (
            1.0 - self.ratio_r_not_equal_t
        )  # e.g., 0.75 means 75% of samples have r=t
        # Create a mask for samples where r should equal t
        equal_mask = torch.rand(batch_size, device=device) < fraction_equal
        # Apply the mask: where equal_mask is True, set r=t (replace)
        r = torch.where(equal_mask, t, r)

        return r, t

    def forward(self, outputs, trajectories, selected_anchor_index=None):
        """
        Compute MeanFlow loss for trajectory data (shape: [batch, num_points, features])

        Args:
            outputs: encoder_output dict
            trajectories: GT trajectories [B, HORIZON, 3] (absolute x, y, heading)
            selected_anchor_index: [B] anchor indices for noise sampling.
                If None, falls back to GT nearest-neighbor (original behavior).
        """
        batch_size = trajectories.shape[0]
        trajectories = trajectories.float()  # 真值轨迹[8, 8, 3]
        device = trajectories.device
        dtype = trajectories.dtype

        x_t = diff_traj(trajectories)  # 转成 delta 表示  x_t [8, 8, 4]
        # 先看每条真值轨迹最接近哪一个 cluster_trajs，然后用同索引的 gaussian_mean 和 gaussian_std 来生成噪声 e。
        if self.config.noise_type == "gaussian":
            e = torch.randn_like(x_t) * self.config.noise_std
        elif self.config.noise_type == "multi_gaussian":
            # Use provided anchor index or fall back to GT nearest-neighbor
            if selected_anchor_index is not None:
                anchor_index = selected_anchor_index.to(device)
            else:
                cluster_centers = self.cluster_trajs.unsqueeze(0).to(device)
                anchor_index = (
                    torch.norm(
                        trajectories[
                            :,
                            None,
                        ]
                        - cluster_centers,
                        dim=-1,
                    )
                    .mean(dim=-1)
                    .argmin(dim=-1)
                )

            # Sample noise in delta-normalized space [H, 4] using the selected anchor's gaussian_mean/std
            mean = (
                self.gaussian_mean.unsqueeze(0).unsqueeze(2).to(device)
            )  # [1, K, 1, 4]
            std = self.gaussian_std.unsqueeze(0).unsqueeze(2).to(device)  # [1, K, 1, 4]
            size = (batch_size, mean.shape[1], HORIZON, ACTION_DIM_DELTA)
            e = torch.randn(size, device=device) * std + mean  # [B, K, H, 4]
            e = (
                e.gather(
                    1,
                    anchor_index[:, None, None, None].expand(
                        -1, 1, HORIZON, ACTION_DIM_DELTA
                    ),
                )
                .squeeze(1)
                .to(dtype)
            )
            # e after gather: [B, 1, H, 4] -> [B, H, 4]
        else:
            raise ValueError(f"Unknown noise type: {self.config.noise_type}")

        # conditions
        bev_query = outputs["bev_query"].contiguous()
        context_query = outputs.get("context_query", None)

        # Sample time steps
        r, t = self.sample_time_steps(batch_size, device)
        r, t = r.view(-1, 1, 1), t.view(-1, 1, 1)
        # r [8, 1, 1]
        # t [8, 1, 1]
        z_t = (1 - t) * x_t + t * e
        v_t = e - x_t
        # z_t [8, 8, 4]
        # v_t [8, 8, 4]
        drdt = torch.zeros_like(r)
        dtdt = torch.ones_like(t)

        v_hat = v_t

        def fn_current(z, cur_r, cur_t):
            return self.model(
                z, cur_r.view(-1), cur_t.view(-1), bev_query, context_query
            )

        primals = (z_t, r, t)
        tangents = (v_hat, drdt, dtdt)  # _ 0 1

        if self.create_graph:
            # Enable the Math or Efficient attention backends
            with sdpa_kernel(
                [
                    SDPBackend.MATH,
                ]
            ):
                u, dudt = self.jvp_fn(fn_current, primals, tangents, create_graph=True)
            # with sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False) :
            #     u, dudt = self.jvp_fn(fn_current, primals, tangents, create_graph=True)
        else:
            u, dudt = self.jvp_fn(fn_current, primals, tangents)

        # u_target = v_hat - (t - r) * dudt[0]
        # error = u[0] - u_target.detach()

        v_pred = u[0] + (t - r) * dudt[0].detach()
        # v_pred的含义是在t时刻的瞬时速度，与r无关
        error = v_hat - v_pred
        meanflow_loss = F.l1_loss(v_pred, v_hat)

        return meanflow_loss

    @torch.no_grad()
    def sample(self, encoder_output, gt_trajectorys=None, selected_anchor_index=None):
        """
        Sample trajectories via MeanFlow.

        Args:
            encoder_output: encoder output dict
            gt_trajectorys: unused (kept for API compatibility)
            selected_anchor_index: [B] anchor indices for noise sampling.
                If None, falls back to original multi-proposal sampling (all anchors).
        Returns:
            result dict with pred_diff_traj and pred_trajectorys
        """
        result = {}

        bev_query = encoder_output["bev_query"]  # [B, 1024, 128]
        context_query = encoder_output.get("context_query", None)  # [B, 30, 128]
        device = bev_query.device
        dtype = bev_query.dtype

        BS = bev_query.shape[0]

        if selected_anchor_index is not None:
            # ── Single-anchor mode: one noise per sample ──
            # Sample noise in delta-normalized space [H, 4] using selected anchor's gaussian_mean/std
            mean = self.gaussian_mean.to(device)  # [K, 4]
            std = self.gaussian_std.to(device)  # [K, 4]
            idx = selected_anchor_index.to(device)  # [B]
            e_mean = mean[idx].unsqueeze(1)  # [B, 1, 4]
            e_std = std[idx].unsqueeze(1)  # [B, 1, 4]
            e = (
                torch.randn((BS, HORIZON, ACTION_DIM_DELTA), device=device) * e_std
                + e_mean
            )
            e = e.to(dtype)  # [B, H, 4]

            if self.config.num_sample_steps == 1:
                r = torch.zeros(BS, device=device)
                t = torch.ones(BS, device=device)
                u = self.model(e, r, t, bev_query, context_query, training=False)
                x0 = e - u  # [B, H, 4]
            elif self.config.num_sample_steps > 1:
                z = e
                time_steps = torch.linspace(
                    1, 0, self.config.num_sample_steps + 1, device=device
                )
                for i in range(self.config.num_sample_steps):
                    t_cur = time_steps[i]
                    t_next = time_steps[i + 1]
                    t = torch.full((BS,), t_cur, device=device)
                    r = torch.full((BS,), t_next, device=device)
                    u = self.model(z, r, t, bev_query, context_query, training=False)
                    z = z - (t_cur - t_next) * u
                x0 = z
            else:
                raise ValueError(
                    f"Unsupported number of sample steps: {self.config.num_sample_steps}"
                )

            traj = cumsum_traj(x0)  # [B, H, 3]
            result["pred_diff_traj"] = x0.view(BS, 1, HORIZON, -1)  # [B, 1, H, 4]
            result["pred_trajectorys"] = traj.view(
                BS, 1, HORIZON, ACTION_DIM_ORI
            )  # [B, 1, H, 3]

        else:
            # ── Original multi-proposal mode (backward compatible) ──
            NUM_PROPOSALS = self.config.num_proposals

            bev_query = bev_query.repeat_interleave(NUM_PROPOSALS, dim=0)
            if context_query is not None:
                context_query = context_query.repeat_interleave(NUM_PROPOSALS, dim=0)
            size = (BS * NUM_PROPOSALS, HORIZON, ACTION_DIM_DELTA)
            if self.config.noise_type == "gaussian":
                e = torch.randn(size, device=device) * self.config.noise_std
            elif self.config.noise_type == "multi_gaussian":
                assert (
                    self.config.num_proposals % self.gaussian_mean.shape[0] == 0
                ), "gaussian_mean must be divisible by num_proposals"
                repeat_num = self.config.num_proposals // self.gaussian_mean.shape[0]
                mean = (
                    self.gaussian_mean.unsqueeze(0)
                    .unsqueeze(2)
                    .to(device)
                    .repeat_interleave(repeat_num, dim=1)
                )
                std = (
                    self.gaussian_std.unsqueeze(0)
                    .unsqueeze(2)
                    .to(device)
                    .repeat_interleave(repeat_num, dim=1)
                )
                e = (
                    torch.randn(
                        (BS, NUM_PROPOSALS, HORIZON, ACTION_DIM_DELTA), device=device
                    )
                    * std
                    + mean
                )
                e = e.view(size).to(dtype)
            if self.config.num_sample_steps == 1:
                r = torch.zeros(BS * NUM_PROPOSALS, device=device)
                t = torch.ones(BS * NUM_PROPOSALS, device=device)
                u = self.model(e, r, t, bev_query, context_query, training=False)
                x0 = e - u
            elif self.config.num_sample_steps > 1:
                z = e
                time_steps = torch.linspace(
                    1, 0, self.config.num_sample_steps + 1, device=device
                )
                for i in range(self.config.num_sample_steps):
                    t_cur = time_steps[i]
                    t_next = time_steps[i + 1]
                    t = torch.full((BS * NUM_PROPOSALS,), t_cur, device=device)
                    r = torch.full((BS * NUM_PROPOSALS,), t_next, device=device)
                    u = self.model(z, r, t, bev_query, context_query, training=False)
                    z = z - (t_cur - t_next) * u
                x0 = z
            else:
                raise ValueError(
                    f"Unsupported number of sample steps: {self.config.num_sample_steps}"
                )

            traj = cumsum_traj(x0)
            result["pred_diff_traj"] = x0.view(BS, NUM_PROPOSALS, HORIZON, -1)
            result["pred_trajectorys"] = traj.view(
                BS, NUM_PROPOSALS, HORIZON, ACTION_DIM_ORI
            )

        return result


class MeanfuserModel(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self._config = config

        self._backbone = ResNetBackbone(config)
        self._status_encoding = nn.Linear(
            (4 + 2 + 2) * config.num_ego_status, config.tf_d_model
        )

        self._bev_downscale = nn.Conv2d(512, config.tf_d_model, kernel_size=1)
        self.bev_proj = nn.Sequential(
            nn.Linear(config.tf_d_model + 64, config.tf_d_model),
            nn.ReLU(inplace=True),
            nn.LayerNorm(config.tf_d_model),
        )

        self._query_splits = [
            1,
            config.num_bounding_boxes,
        ]
        self._query_embedding = nn.Embedding(
            config.num_bounding_boxes + 1, config.tf_d_model
        )
        self._keyval_embedding = nn.Embedding(64 + 1, config.tf_d_model)

        tf_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self._tf_decoder = nn.TransformerDecoder(tf_decoder_layer, config.tf_num_layers)

        self._meanflow_head = MeanFlowHead(config)
        self._semantic_map_head = SemanticMapHead(config)

        # Mode Selection Head (only when using multi_gaussian noise)
        if config.noise_type == "multi_gaussian":
            self._mode_selection_head = ModeSelectionHead(
                config, self._meanflow_head.cluster_trajs.data
            )
        else:
            self._mode_selection_head = None

        self.use_beyonddrive = os.environ.get("USE_BEYONDDRIVE", None)

    def encoder(self, features, targets):
        camera_feature: torch.Tensor = features["camera_feature"]
        status_feature: torch.Tensor = features["status_feature"]

        if isinstance(camera_feature, list):
            camera_feature = camera_feature[-1]  # [8, 3, 256, 1024]
        if isinstance(status_feature, list):
            status_feature = status_feature[-1]  # [8, 8]
        if self._config.latent:  # latent为true
            lidar_feature = None
        else:
            lidar_feature: torch.Tensor = features["lidar_feature"]

        batch_size = status_feature.shape[0]
        encoder_output = {}

        bev_feature_upscale, bev_feature, _ = self._backbone(
            camera_feature, lidar_feature
        )
        # bev_feature_upscale  [8, 64, 64, 64]  用于 BEV semantic head 的高分辨率 BEV 特征图
        # bev_feature          [8, 512, 8, 8]  用于 transformer key/value 的低分辨率 BEV 表征
        encoder_output["bev_feature_upscale"] = bev_feature_upscale.clone()
        cross_bev_feature = bev_feature_upscale  # [8, 64, 64, 64]
        bev_spatial_shape = bev_feature_upscale.shape[2:]
        concat_cross_bev_shape = bev_feature.shape[2:]

        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1).permute(0, 2, 1)
        # bev_feature [8, 512, 8, 8] -> [8, 128, 8, 8] -> [8, 128, 64] -> [8, 64, 128]
        # status_feature[:,:4] *= 0
        status_encoding = self._status_encoding(status_feature).unsqueeze(1)
        # status_encoding  [8, 1, 128]
        keyval = torch.concatenate([bev_feature, status_encoding], dim=1)
        # keyval [8, 65, 128]
        keyval = keyval + self._keyval_embedding.weight[None, ...]

        concat_cross_bev = (
            keyval[:, :-1]
            .permute(0, 2, 1)
            .contiguous()
            .view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        )
        concat_cross_bev = F.interpolate(
            concat_cross_bev,
            size=bev_spatial_shape,
            mode="bilinear",
            align_corners=False,
        )
        # [8, 128, 64, 64]
        cross_bev_feature = torch.cat(
            [concat_cross_bev, cross_bev_feature], dim=1
        )  #  [8, 192, 64, 64]
        cross_bev_feature = F.interpolate(
            cross_bev_feature, scale_factor=0.5
        )  # 空间降采样
        cross_bev_feature = self.bev_proj(
            cross_bev_feature.flatten(-2, -1).permute(0, 2, 1)
        )
        # cross_bev_feature [8, 1024, 128]
        query = self._query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        # query [8, 31, 128]
        query_out = self._tf_decoder(query, keyval)
        # query_out [8, 31, 128]
        trajectory_query, context_query = query_out.split(self._query_splits, dim=1)
        # trajectory_query [8, 1, 128]
        # context_query    [8, 30, 128]
        encoder_output["status_query"] = status_encoding.clone()
        encoder_output["bev_query"] = cross_bev_feature
        encoder_output["trajectory_query"] = trajectory_query.clone()
        encoder_output["context_query"] = context_query.clone()
        return encoder_output
        # encoder_output["bev_feature_upscale"]  [8, 64, 64, 64]  给 BEV semantic loss 用
        # encoder_output["status_query"]         [8, 1, 128]
        # encoder_output["bev_query"]            [8, 1024, 128]  给 MeanFlow / ModeSelectionHead 用
        # encoder_output["trajectory_query"]     [8, 1, 128]   给 ModeSelectionHead 用
        # encoder_output["context_query"]        [8, 30, 128]  给 MeanFlow / ModeSelectionHead 用

    def get_meanfuser_loss(self, predictions, targets, current_epoch=0):
        results = {}
        encoder_output = predictions.pop("encoder_output")

        # ── Mode Selection: compute anchor index with warmup schedule ──
        selected_anchor_index = None
        mode_loss = torch.tensor(0.0, device=encoder_output["bev_query"].device)
        mode_top1_acc = torch.tensor(0.0, device=encoder_output["bev_query"].device)

        if self._mode_selection_head is not None and self._config.use_mode_selection:
            mode_logits = predictions.pop("mode_logits")  # [B, K]

            # GT anchor label: nearest-neighbor in trajectory space [H, 3]
            cluster_trajs = self._meanflow_head.cluster_trajs.to(
                targets["trajectory"].device
            )
            anchor_label = compute_anchor_labels(
                targets["trajectory"], cluster_trajs
            )  # [B]

            # Focal Loss: K independent binary classifiers, suppresses easy negatives
            target_onehot = F.one_hot(anchor_label, mode_logits.shape[1]).float()
            mode_loss = _sigmoid_focal_loss(mode_logits, target_onehot)
            with torch.no_grad():
                mode_top1_acc = (
                    (mode_logits.argmax(dim=-1) == anchor_label).float().mean()
                )

            # Always use GT oracle anchor for MeanFlow — two heads train independently
            selected_anchor_index = anchor_label

        # ── MeanFlow loss (with selected anchor or fallback to GT nearest) ──
        meanflow_loss = self._meanflow_head(
            encoder_output,
            targets["trajectory"],
            selected_anchor_index=selected_anchor_index,
        )

        bev_semantic_loss, bev_semantic_map = self._semantic_map_head(
            encoder_output["bev_feature_upscale"], targets
        )

        loss = (
            self._config.meanflow_loss_weight * meanflow_loss
            + self._config.mode_selection_weight * mode_loss
            + self._config.bev_semantic_loss_weight * bev_semantic_loss
        )

        results.update(
            {
                "loss": loss,
                "meanflow_loss": self._config.meanflow_loss_weight * meanflow_loss,
                "mode_loss": self._config.mode_selection_weight * mode_loss,
                "mode_top1_acc": mode_top1_acc,
                "bev_semantic_loss": self._config.bev_semantic_loss_weight
                * bev_semantic_loss,
            }
        )

        return results

    def forward(self, features, targets) -> Dict[str, torch.Tensor]:
        results = {}

        # Context Encoder
        encoder_output = self.encoder(features, targets)
        results["encoder_output"] = encoder_output

        # Mode Selection (if enabled)
        selected_anchor_index = None
        if self._mode_selection_head is not None and self._config.use_mode_selection:
            mode_logits = self._mode_selection_head(encoder_output)  # [B, K]
            results["mode_logits"] = mode_logits

            # Always use predicted top-1 anchor for single-trajectory output
            # Training: get_meanfuser_loss uses its own schedule for MeanFlow loss noise,
            #           but forward() always outputs single-trajectory for consistency
            # Inference: same single-anchor path
            selected_anchor_index = mode_logits.argmax(dim=-1)  # [B]

        # Sample trajectories (single-anchor when mode selection is active)
        trajectorys = self._meanflow_head.sample(
            encoder_output,
            targets["trajectory"],
            selected_anchor_index=selected_anchor_index,
        )
        results.update(trajectorys)

        # Provide "trajectory" key as the final single-modal output [B, H, 3]
        # pred_trajectorys is [B, 1, H, 3] in single-anchor mode
        results["trajectory"] = trajectorys["pred_trajectorys"].squeeze(1)

        return results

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
from scipy.optimize import linear_sum_assignment

# from torch.nn.attention import sdpa_kernel as sdp_kernel

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import cumsum_traj, diff_traj
from navsim.agents.meanfuser.utils import HORIZON, ACTION_DIM_DELTA, ACTION_DIM_ORI
from navsim.agents.meanfuser.utils import BoundingBox2DIndex
from navsim.agents.meanfuser.modules import SimpleDiffusionTransformer, SemanticMapHead, AgentHead
from navsim.agents.meanfuser.meanfuser_backbone import ResNetBackbone
from navsim.agents.meanfuser.arm_model import ARMModel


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
            # 8行2列  服从标准正态分布 N(0, 1)
            normal_samples = normal_samples * self.time_sigma + self.time_mu
            time_samples = torch.sigmoid(normal_samples)
        else:
            raise ValueError(f"Unknown time sampler: {self.time_sampler}")

        # Step2: Ensure t > r by sorting
        sorted_samples, _ = torch.sort(time_samples, dim=1)
        r, t = sorted_samples[:, 0], sorted_samples[:, 1]
        # Example values:
        # r         t
        # 0.265	0.699
        # 0.212	0.488
        # Step3: Control the proportion of r=t samples
        fraction_equal = 1.0 - self.ratio_r_not_equal_t
        # e.g., 0.75 means 75% of samples have r=t
        # Create a mask for samples where r should equal t
        equal_mask = torch.rand(batch_size, device=device) < fraction_equal
        # Apply the mask: where equal_mask is True, set r=t (replace)
        r = torch.where(equal_mask, t, r)
        # r = [0.265, 0.488, 0.168, 0.627, 0.366, 0.713, 0.217, 0.512]
        # t = [0.699, 0.488, 0.545, 0.627, 0.657, 0.713, 0.438, 0.512]
        return r, t

    def forward(self, outputs, trajectories):
        """
        Compute MeanFlow loss for trajectory data (shape: [batch, num_points, features])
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
            cluster_centers = self.cluster_trajs.unsqueeze(0).to(device)
            # 典型轨迹  [1,num_proposals,8,3]
            min_index = (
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
            # 举例：
            # min_index = [2, 0, 7, 1, 1, 4, 3, 2]
            # 第 0 个样本最像 cluster 2
            # 第 1 个样本最像 cluster 0
            # 第 2 个样本最像 cluster 7
            mean = (
                self.gaussian_mean.unsqueeze(0).unsqueeze(2).to(device)
            )  # [1, num_proposals, 1, 4]
            # [8, 4] -> [1, 8, 1, 4]
            std = self.gaussian_std.unsqueeze(0).unsqueeze(2).to(device)
            size = (batch_size, mean.shape[1], HORIZON, ACTION_DIM_DELTA)
            e = torch.randn(size, device=device) * std + mean  # [8, 8, 8, 4]
            e = (
                e.gather(
                    1,
                    min_index[:, None, None, None].expand(
                        -1, 1, HORIZON, ACTION_DIM_DELTA
                    ),
                )
                .squeeze(1)
                .to(dtype)
            )
            # e  gather 后： [8, 1, 8, 4]   然后 -> [8, 8, 4]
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


        z_tangent = v_hat

        primals = (z_t, r, t)
        tangents = (z_tangent, drdt, dtdt)  # _ 0 1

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
    def sample(self, encoder_output, gt_trajectorys=None):
        result = {}

        bev_query = encoder_output["bev_query"]  # [8, 1024, 128]
        context_query = encoder_output.get("context_query", None)  # [8, 30, 128]
        device = bev_query.device
        dtype = bev_query.dtype

        BS = bev_query.shape[0]  # 8
        NUM_PROPOSALS = self.config.num_proposals  # 8

        bev_query = bev_query.repeat_interleave(NUM_PROPOSALS, dim=0)
        if context_query is not None:
            context_query = context_query.repeat_interleave(NUM_PROPOSALS, dim=0)
        # bev_query     [8, 1024, 128] -> [64, 1024, 128]
        # context_query [8, 30, 128]   -> [64, 30, 128]
        size = (BS * NUM_PROPOSALS, HORIZON, ACTION_DIM_DELTA)  # [64, 8, 4]
        # 4 : [x_diff_norm, y_diff_norm, sin(heading), cos(heading)]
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
            # mean [1, 8, 1, 4]
            # std  [1, 8, 1, 4]
            e = (
                torch.randn(
                    (BS, NUM_PROPOSALS, HORIZON, ACTION_DIM_DELTA), device=device
                )
                * std
                + mean
            )
            # e [8, 8, 8, 4]
            e = e.view(size).to(dtype)
            # e [64, 8, 4]
        if self.config.num_sample_steps == 1:
            r = torch.zeros(BS * NUM_PROPOSALS, device=device)  # 64
            t = torch.ones(BS * NUM_PROPOSALS, device=device)  # 64
            u = self.model(e, r, t, bev_query, context_query, training=False)
            x0 = e - u
            # [64, 8, 4]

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
                # Update z: z_r = z_t - (t-r)*u(z_t, r, t)
                z = z - (t_cur - t_next) * u
            x0 = z
        else:
            raise ValueError(
                f"Unsupported number of sample steps: {self.config.num_sample_steps}"
            )

        traj = cumsum_traj(x0)
        # traj [64, 8, 3]    [x, y, heading]
        result["pred_diff_traj"] = x0.view(
            BS, NUM_PROPOSALS, HORIZON, -1
        )  # [8, 8, 8, 4] 每条 8 个未来点，每点是 delta 表示
        result["pred_trajectorys"] = traj.view(
            BS, NUM_PROPOSALS, HORIZON, ACTION_DIM_ORI
        )  # [8, 8, 8, 3]

        return result


def _agent_loss(targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: MeanfuserConfig):
    gt_states, gt_valid = targets["agent_states"], targets["agent_labels"]
    pred_states, pred_logits = predictions["agent_states"], predictions["agent_labels"]

    if config.latent:
        rad_to_ego = torch.arctan2(
            gt_states[..., BoundingBox2DIndex.Y],
            gt_states[..., BoundingBox2DIndex.X],
        )

        in_latent_rad_thresh = torch.logical_and(
            -config.latent_rad_thresh <= rad_to_ego,
            rad_to_ego <= config.latent_rad_thresh,
        )
        gt_valid = torch.logical_and(in_latent_rad_thresh, gt_valid)

    batch_dim = pred_states.shape[0]
    num_gt_instances = gt_valid.sum()
    num_gt_instances = num_gt_instances if num_gt_instances > 0 else num_gt_instances + 1

    ce_cost = _get_ce_cost(gt_valid, pred_logits)
    l1_cost = _get_l1_cost(gt_states, pred_states, gt_valid)

    cost = config.agent_class_weight * ce_cost + config.agent_box_weight * l1_cost
    cost = cost.cpu()

    indices = [linear_sum_assignment(c) for c in cost]
    matching = [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]
    idx = _get_src_permutation_idx(matching)

    pred_states_idx = pred_states[idx]
    gt_states_idx = torch.cat([t[i] for t, (_, i) in zip(gt_states, indices)], dim=0)

    pred_valid_idx = pred_logits[idx]
    gt_valid_idx = torch.cat([t[i] for t, (_, i) in zip(gt_valid, indices)], dim=0).float()

    l1_loss = F.l1_loss(pred_states_idx, gt_states_idx, reduction="none")
    l1_loss = l1_loss.sum(-1) * gt_valid_idx
    l1_loss = l1_loss.view(batch_dim, -1).sum() / num_gt_instances

    ce_loss = F.binary_cross_entropy_with_logits(pred_valid_idx, gt_valid_idx, reduction="none")
    ce_loss = ce_loss.view(batch_dim, -1).mean()

    return ce_loss, l1_loss


@torch.no_grad()
def _get_ce_cost(gt_valid: torch.Tensor, pred_logits: torch.Tensor) -> torch.Tensor:
    gt_valid_expanded = gt_valid[:, :, None].detach().float()
    pred_logits_expanded = pred_logits[:, None, :].detach()

    max_val = torch.relu(-pred_logits_expanded)
    helper_term = max_val + torch.log(torch.exp(-max_val) + torch.exp(-pred_logits_expanded - max_val))
    ce_cost = (1 - gt_valid_expanded) * pred_logits_expanded + helper_term
    ce_cost = ce_cost.permute(0, 2, 1)

    return ce_cost


@torch.no_grad()
def _get_l1_cost(gt_states: torch.Tensor, pred_states: torch.Tensor, gt_valid: torch.Tensor) -> torch.Tensor:
    gt_states_expanded = gt_states[:, :, None, :2].detach()
    pred_states_expanded = pred_states[:, None, :, :2].detach()
    l1_cost = gt_valid[..., None].float() * (gt_states_expanded - pred_states_expanded).abs().sum(dim=-1)
    l1_cost = l1_cost.permute(0, 2, 1)
    return l1_cost


def _get_src_permutation_idx(indices):
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    return batch_idx, src_idx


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
        self._arm_model_head = ARMModel(config)
        self._agent_head = AgentHead(config.tf_d_model)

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
        # encoder_output["bev_query"]            [8, 1024, 128]  给 MeanFlow trajectory sampler 用
        # encoder_output["trajectory_query"]     [8, 1, 128]
        # encoder_output["context_query"]        [8, 30, 128]  给 ARM refinement 用

    def get_meanfuser_loss(self, predictions, targets):
        results = {}
        encoder_output = predictions.pop("encoder_output")

        meanflow_loss = self._meanflow_head(encoder_output, targets["trajectory"])
        arm_loss = self._arm_model_head.get_arm_loss(predictions, targets)
        agent_class_loss, agent_box_loss = _agent_loss(targets, predictions, self._config)
        bev_semantic_loss, bev_semantic_map = self._semantic_map_head(
            encoder_output["bev_feature_upscale"], targets
        )

        if self.use_beyonddrive is not None:
            negative_index = targets["negative_trajectory"].sum(-1).sum(-1) > 0
            delta_negative_trajectory = diff_traj(targets["negative_trajectory"])
            negative_loss = (
                (predictions["diff_trajectory"] - delta_negative_trajectory)
                .abs()
                .mean(-1)
                .mean(-1)
            )[negative_index].mean()
            negative_loss = -negative_loss
        else:
            negative_loss = 0.0

        loss = (
            self._config.meanflow_loss_weight * meanflow_loss
            + self._config.arm_loss_weight * arm_loss
            + self._config.agent_class_weight * agent_class_loss
            + self._config.agent_box_weight * agent_box_loss
            + self._config.bev_semantic_loss_weight * bev_semantic_loss
        )

        results.update(
            {
                "loss": loss,
                "meanflow_loss": self._config.meanflow_loss_weight * meanflow_loss,
                "arm_loss": self._config.arm_loss_weight * arm_loss,
                "agent_class_loss": self._config.agent_class_weight * agent_class_loss,
                "agent_box_loss": self._config.agent_box_weight * agent_box_loss,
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
        # encoder_output["bev_feature_upscale"]  [8, 64, 64, 64]  给 BEV semantic loss 用
        # encoder_output["status_query"]         [8, 1, 128]
        # encoder_output["bev_query"]            [8, 1024, 128]  给 MeanFlow trajectory sampler 用
        # encoder_output["trajectory_query"]     [8, 1, 128]
        # encoder_output["context_query"]        [8, 30, 128]  给 ARM refinement 用

        # Multi-modal Sample
        trajectorys = self._meanflow_head.sample(encoder_output, targets["trajectory"])
        results.update(trajectorys)
        # "pred_diff_traj": [8, 8, 8, 4],
        # "pred_trajectorys": [8, 8, 8, 3],

        arm_model_output = self._arm_model_head(trajectorys, encoder_output)
        results.update(arm_model_output)
        # prediction["trajectory"]       [8, 8, 3]
        # prediction["diff_trajectory"]  [8, 8, 4]

        agent_output = self._agent_head(encoder_output["context_query"])
        results.update(agent_output)
        # prediction["agent_states"]      [8, 30, 5]
        # prediction["agent_labels"]      [8, 30]

        return results

import math
import os
import pickle
from typing import Dict, Optional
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
from navsim.agents.meanfuser.meanfuser_backbone import ResNetBackbone


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class QCNextDenseAttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int, dropout: float, has_pos_emb: bool):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.has_pos_emb = has_pos_emb
        self.scale = head_dim ** -0.5

        self.to_q = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_k = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.to_v = nn.Linear(hidden_dim, head_dim * num_heads)
        if has_pos_emb:
            self.to_k_r = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
            self.to_v_r = nn.Linear(hidden_dim, head_dim * num_heads)
            self.attn_prenorm_r = nn.LayerNorm(hidden_dim)
        self.to_s = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_g = nn.Linear(head_dim * num_heads + hidden_dim, head_dim * num_heads)
        self.to_out = nn.Linear(head_dim * num_heads, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_prenorm_x = nn.LayerNorm(hidden_dim)
        self.attn_postnorm = nn.LayerNorm(hidden_dim)
        self.ff_prenorm = nn.LayerNorm(hidden_dim)
        self.ff_postnorm = nn.LayerNorm(hidden_dim)
        self.ff_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        r: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_tokens, hidden_dim = x.shape
        x_norm = self.attn_prenorm_x(x)
        q = self.to_q(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        k = self.to_k(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        v = self.to_v(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)

        k_pair = k[:, None].expand(-1, num_tokens, -1, -1, -1)
        v_pair = v[:, None].expand(-1, num_tokens, -1, -1, -1)
        if self.has_pos_emb and r is not None:
            r = self.attn_prenorm_r(r)
            k_pair = k_pair + self.to_k_r(r).view(batch_size, num_tokens, num_tokens, self.num_heads, self.head_dim)
            v_pair = v_pair + self.to_v_r(r).view(batch_size, num_tokens, num_tokens, self.num_heads, self.head_dim)

        sim = (q[:, :, None] * k_pair).sum(dim=-1) * self.scale
        if valid_mask is not None:
            src_mask = valid_mask[:, None, :, None]
            dst_mask = valid_mask[:, :, None, None]
            sim = sim.masked_fill(~src_mask, -1e4)
            sim = sim.masked_fill(~dst_mask, -1e4)
        attn = torch.softmax(sim, dim=2)
        attn = self.attn_drop(attn)
        message = (v_pair * attn[..., None]).sum(dim=2).reshape(batch_size, num_tokens, -1)

        gate = torch.sigmoid(self.to_g(torch.cat([message, x_norm], dim=-1)))
        attn_out = message + gate * (self.to_s(x_norm) - message)
        x = x + self.attn_postnorm(self.to_out(attn_out))
        x = x + self.ff_postnorm(self.ff_mlp(self.ff_prenorm(x)))
        return x


class QCNextEgoAgentCrossAttentionLayer(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, head_dim: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        self.to_q = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_k = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.to_v = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_s = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_g = nn.Linear(head_dim * num_heads + hidden_dim, head_dim * num_heads)
        self.to_out = nn.Linear(head_dim * num_heads, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.ego_prenorm = nn.LayerNorm(hidden_dim)
        self.agent_prenorm = nn.LayerNorm(hidden_dim)
        self.attn_postnorm = nn.LayerNorm(hidden_dim)
        self.ff_prenorm = nn.LayerNorm(hidden_dim)
        self.ff_postnorm = nn.LayerNorm(hidden_dim)
        self.ff_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

    def forward(
        self,
        ego_tokens: torch.Tensor,
        agent_tokens: torch.Tensor,
        agent_valid: torch.Tensor,
    ) -> torch.Tensor:
        input_ego_tokens = ego_tokens
        batch_size, num_proposals, hidden_dim = ego_tokens.shape
        num_agents = agent_tokens.shape[2]
        ego_norm = self.ego_prenorm(ego_tokens)
        agent_norm = self.agent_prenorm(agent_tokens)

        q = self.to_q(ego_norm).view(batch_size, num_proposals, self.num_heads, self.head_dim)
        k = self.to_k(agent_norm).view(batch_size, num_proposals, num_agents, self.num_heads, self.head_dim)
        v = self.to_v(agent_norm).view(batch_size, num_proposals, num_agents, self.num_heads, self.head_dim)

        sim = (q[:, :, None] * k).sum(dim=-1) * self.scale
        sim = sim.masked_fill(~agent_valid[:, None, :, None].bool(), -1e4)
        attn = torch.softmax(sim, dim=2)
        attn = self.attn_drop(attn)
        message = (v * attn[..., None]).sum(dim=2).reshape(batch_size, num_proposals, -1)

        gate = torch.sigmoid(self.to_g(torch.cat([message, ego_norm], dim=-1)))
        attn_out = message + gate * (self.to_s(ego_norm) - message)
        ego_tokens = ego_tokens + self.attn_postnorm(self.to_out(attn_out))
        ego_tokens = ego_tokens + self.ff_postnorm(self.ff_mlp(self.ff_prenorm(ego_tokens)))
        has_valid_agent = agent_valid.bool().any(dim=1).view(batch_size, 1, 1)
        return torch.where(has_valid_agent, ego_tokens, input_ego_tokens)


class QCNextMeanFlowInteractionLayer(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        head_dim = config.tf_d_model // config.decoder_nhead
        self.config = config
        self.row_attn = QCNextEgoAgentCrossAttentionLayer(
            config.tf_d_model,
            config.decoder_nhead,
            head_dim,
            config.tf_dropout,
        )
        self.col_attn = QCNextDenseAttentionLayer(
            config.tf_d_model,
            config.decoder_nhead,
            head_dim,
            config.tf_dropout,
            has_pos_emb=False,
        )

    def forward(self, latent: torch.Tensor, token_valid: torch.Tensor) -> torch.Tensor:
        if self.config.use_row_wise_interaction:
            ego_tokens = self.row_attn(latent[:, :, 0], latent[:, :, 1:], token_valid[:, 1:])
            latent = torch.cat([ego_tokens[:, :, None], latent[:, :, 1:]], dim=2)
        if self.config.use_col_wise_interaction:
            ego_tokens = self.col_attn(latent[:, :, 0], None, None)
            latent = torch.cat([ego_tokens[:, :, None], latent[:, :, 1:]], dim=2)
        return latent


class QCNextMeanFlowInteraction(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self.config = config
        self.mode_emb = nn.Embedding(config.num_proposals, config.tf_d_model)
        self.layers = nn.ModuleList([QCNextMeanFlowInteractionLayer(config) for _ in range(config.qcnext_interaction_layers)])
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(config.tf_d_model),
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.SiLU(),
            nn.Linear(config.tf_d_ffn, HORIZON * ACTION_DIM_DELTA),
        )

    def forward(
        self,
        mode_latent: torch.Tensor,
        agent_tokens: torch.Tensor,
        agent_valid: torch.Tensor,
        batch_size: int,
        num_proposals: int,
    ) -> torch.Tensor:
        if agent_tokens is None or agent_valid is None:
            raise ValueError("QCNextMeanFlowInteraction requires GT agent tokens and valid mask")

        hidden_dim = mode_latent.shape[-1]
        num_agents = agent_tokens.shape[1]
        ego_tokens = mode_latent.view(batch_size, num_proposals, hidden_dim)
        ego_tokens = ego_tokens + self.mode_emb.weight[None]

        agent_tokens = agent_tokens[:, None].expand(batch_size, num_proposals, num_agents, hidden_dim)
        agent_tokens = agent_tokens + self.mode_emb.weight[None, :, None]
        latent = torch.cat([ego_tokens[:, :, None], agent_tokens], dim=2)

        ego_valid = torch.ones(batch_size, 1, dtype=torch.bool, device=agent_valid.device)
        token_valid = torch.cat([ego_valid, agent_valid.bool()], dim=1)

        for layer in self.layers:
            latent = layer(latent, token_valid)

        ego_tokens = latent[:, :, 0]
        return self.velocity_head(ego_tokens).view(batch_size * num_proposals, HORIZON, ACTION_DIM_DELTA)


class SimpleDiffusionTransformer(nn.Module):
    def __init__(self, config, input_dim, obs_len):
        super().__init__()
        d_model = config.tf_d_model
        nhead = config.decoder_nhead
        d_ffn = config.tf_d_ffn
        dp_nlayers = config.decoder_layers

        self.blocks = nn.ModuleList(
            [
                nn.TransformerDecoder(
                    nn.TransformerDecoderLayer(
                        d_model, nhead, d_ffn, dropout=0.0, batch_first=True
                    ),
                    dp_nlayers,
                )
            ]
        )
        self.input_emb = nn.Linear(input_dim, d_model)
        self.time_t_emb = SinusoidalPosEmb(d_model)
        self.time_r_emb = SinusoidalPosEmb(d_model)
        self.ln_f = nn.LayerNorm(d_model)
        self.cond_pos_emb = nn.Parameter(torch.zeros(1, obs_len + 1, d_model))
        self.pos_emb = nn.Parameter(torch.zeros(1, 1, d_model))
        self.apply(self._init_weights)
        self.interaction_model = QCNextMeanFlowInteraction(config)
        self.num_proposals = config.num_proposals

    def _init_weights(self, module):
        ignore_types = (
            nn.Dropout,
            SinusoidalPosEmb,
            nn.TransformerEncoderLayer,
            nn.TransformerDecoderLayer,
            nn.TransformerEncoder,
            nn.TransformerDecoder,
            nn.SiLU,
            nn.Mish,
            nn.Sequential,
        )
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.ModuleList):
            for submodule in module:
                self._init_weights(submodule)
        elif isinstance(module, nn.MultiheadAttention):
            for name in ["in_proj_weight", "q_proj_weight", "k_proj_weight", "v_proj_weight"]:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)
            for name in ["in_proj_bias", "bias_k", "bias_v"]:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        elif isinstance(module, SimpleDiffusionTransformer):
            torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
        elif isinstance(module, ignore_types):
            pass
        else:
            raise RuntimeError("Unaccounted module {}".format(module))

    def forward(
        self,
        sample,
        time_r,
        time_t,
        bev_query=None,
        context_query=None,
        agent_tokens=None,
        agent_valid=None,
        batch_size=None,
        num_proposals=None,
        training=True,
    ):
        B, horizon, dim = sample.shape
        sample = sample.view(B, -1).float()
        input_emb = self.input_emb(sample)

        timesteps_t = time_t
        timesteps_r = time_r
        if not torch.is_tensor(timesteps_t):
            timesteps_t = torch.tensor([timesteps_t], dtype=torch.long, device=sample.device)
            timesteps_r = torch.tensor([timesteps_r], dtype=torch.long, device=sample.device)
        elif torch.is_tensor(timesteps_t) and len(timesteps_t.shape) == 0:
            timesteps_t = timesteps_t[None].to(sample.device)
            timesteps_r = timesteps_r[None].to(sample.device)
        timesteps_t = timesteps_t.expand(sample.shape[0])
        timesteps_r = timesteps_r.expand(sample.shape[0])

        time_t_emb = self.time_t_emb(timesteps_t).unsqueeze(1)
        time_r_emb = self.time_r_emb(timesteps_t - timesteps_r).unsqueeze(1)
        time_emb = time_t_emb + time_r_emb

        cond_embeddings = time_emb
        if bev_query is not None:
            cond_embeddings = torch.cat([time_emb, bev_query], dim=1)
        if context_query is not None:
            cond_embeddings = torch.cat([cond_embeddings, context_query], dim=1)
        c = cond_embeddings + self.cond_pos_emb[:, : cond_embeddings.shape[1], :]

        x = input_emb.unsqueeze(1) + self.pos_emb[:, :1, :]
        for block in self.blocks:
            if isinstance(block, nn.MultiheadAttention):
                x = block(x, c, c)[0]
            elif isinstance(block, nn.TransformerDecoder):
                x = block(tgt=x, memory=c)
            else:
                raise ValueError(f"Unknown block type: {type(block)}")
        trajectory_proposal_feature = self.ln_f(x).flatten(1)
        if num_proposals is None:
            num_proposals = self.num_proposals
        if batch_size is None:
            batch_size = B // num_proposals
        return self.interaction_model(
            trajectory_proposal_feature,
            agent_tokens,
            agent_valid,
            batch_size,
            num_proposals,
        )


class SemanticMapHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self._config = config
        self._bev_semantic_head = nn.Sequential(
            nn.Conv2d(
                config.bev_features_channels,
                config.bev_features_channels,
                kernel_size=(3, 3),
                stride=1,
                padding=(1, 1),
                bias=True,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                config.bev_features_channels,
                config.num_bev_classes,
                kernel_size=(1, 1),
                stride=1,
                padding=0,
                bias=True,
            ),
            nn.Upsample(
                size=(
                    config.lidar_resolution_height // 2,
                    config.lidar_resolution_width,
                ),
                mode="bilinear",
                align_corners=False,
            ),
        )

    def forward(self, bev_feature, targets):
        bev_semantic_map = self._bev_semantic_head(bev_feature)
        bev_semantic_loss = F.cross_entropy(
            bev_semantic_map, targets["bev_semantic_map"].long()
        )
        return bev_semantic_loss, bev_semantic_map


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

        self.model = SimpleDiffusionTransformer(
            config,
            input_dim=ACTION_DIM_DELTA * HORIZON,
            obs_len=1024 + 30,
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
            #  表示空间里的 8 个高斯中心  # [8, 4]
            self.gaussian_std = nn.Parameter(
                mean_std["center_std"], requires_grad=False
            )# [8, 4]

    def sample_time_steps(self, batch_size, device):
        """Sample time steps (r, t) according to the configured sampler"""
        # Step1: Sample two time points
        if self.time_sampler == "uniform":
            time_samples = torch.rand(batch_size, 2, device=device)
            # [64, 2]
        elif self.time_sampler == "logit_normal":
            normal_samples = torch.randn(batch_size, 2, device=device)
            # [64, 2]
            # 8行2列  服从标准正态分布 N(0, 1)
            normal_samples = normal_samples * self.time_sigma + self.time_mu
            # [64, 2]
            time_samples = torch.sigmoid(normal_samples)
            # [64, 2]
        else:
            raise ValueError(f"Unknown time sampler: {self.time_sampler}")

        # Step2: Ensure t > r by sorting
        sorted_samples, _ = torch.sort(time_samples, dim=1)
        # [64, 2]
        r, t = sorted_samples[:, 0], sorted_samples[:, 1]
        # r [64], t [64]
        # Example values:
        # r         t
        # 0.265	0.699
        # 0.212	0.488
        # Step3: Control the proportion of r=t samples
        fraction_equal = 1.0 - self.ratio_r_not_equal_t
        # e.g., 0.75 means 75% of samples have r=t
        # Create a mask for samples where r should equal t
        equal_mask = torch.rand(batch_size, device=device) < fraction_equal
        # [64]
        # Apply the mask: where equal_mask is True, set r=t (replace)
        r = torch.where(equal_mask, t, r)
        # [64]
        # r = [0.265, 0.488, 0.168, 0.627, 0.366, 0.713, 0.217, 0.512]
        # t = [0.699, 0.488, 0.545, 0.627, 0.657, 0.713, 0.438, 0.512]
        return r, t

    def forward(self, outputs, trajectories, agent_output=None):
        """
        Compute MeanFlow loss for trajectory data (shape: [batch, num_points, features])
        """
        # outputs["bev_query"]      [B, 1024, 128]
        # outputs["context_query"]  [B, 30, 128]
        # trajectories              [B, 8, 3]
        batch_size = trajectories.shape[0]
        # 8
        trajectories = trajectories.float()  # 真值轨迹[B, 8, 3]
        # [8, 8, 3]
        device = trajectories.device
        dtype = trajectories.dtype
        num_proposals = self.config.num_proposals
        # 8

        x_t = diff_traj(trajectories)  # 转成 delta 表示  x_t [B, 8, 4]
        # [8, 8, 3] -> [8, 8, 4]
        # [x_diff_norm, y_diff_norm, sin_heading, cos_heading]
        # 先看每条真值轨迹最接近哪一个 cluster_trajs，然后用同索引的 gaussian_mean 和 gaussian_std 来生成噪声 e。
        if self.config.noise_type == "gaussian":
            size = (batch_size, num_proposals, HORIZON, ACTION_DIM_DELTA)
            # [8, 8, 8, 4]
            e = torch.randn(size, device=device, dtype=dtype) * self.config.noise_std
            # [8, 8, 8, 4]
            winner_idx = ((e - x_t[:, None]).abs().mean(dim=(-1, -2))).argmin(dim=-1)
            # [8]
        elif self.config.noise_type == "multi_gaussian":
            cluster_centers = self.cluster_trajs.unsqueeze(0).to(device)
            # [1, 8, 8, 3]
            winner_idx = (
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
            # [8]
            # 举例：
            # min_index = [2, 0, 7, 1, 1, 4, 3, 2]
            # 第 0 个样本最像 cluster 2
            # 第 1 个样本最像 cluster 0
            # 第 2 个样本最像 cluster 7
            assert (
                num_proposals % self.gaussian_mean.shape[0] == 0
            ), "num_proposals must be divisible by gaussian_mean count"
            repeat_num = num_proposals // self.gaussian_mean.shape[0]
            # 1
            mean = (
                self.gaussian_mean.unsqueeze(0).unsqueeze(2).to(device)
                .repeat_interleave(repeat_num, dim=1)
            )
            # [8, 4] -> [1, num_proposals, 1, 4]
            std = (
                self.gaussian_std.unsqueeze(0).unsqueeze(2).to(device)
                .repeat_interleave(repeat_num, dim=1)
            )
            # std:           [1, 8, 1, 4]
            size = (batch_size, num_proposals, HORIZON, ACTION_DIM_DELTA)
            # [8, 8, 8, 4]
            e = torch.randn(size, device=device) * std + mean  # [B, 8, 8, 4]
            # [8, 8, 8, 4]
            e = e.to(dtype)
            # [8, 8, 8, 4]
            winner_idx = winner_idx * repeat_num
            # [8]
        else:
            raise ValueError(f"Unknown noise type: {self.config.noise_type}")

        # conditions
        bev_query = outputs["bev_query"].contiguous().repeat_interleave(num_proposals, dim=0)
        # [8, 1024, 128] -> [64, 1024, 128]
        context_query = outputs.get("context_query", None)
        # [8, 30, 128]
        agent_tokens = None if agent_output is None else agent_output.get("agent_tokens", None)
        # [8, 30, 128]
        agent_valid = None if agent_output is None else agent_output.get("agent_valid", None)
        # [8, 30]
        if context_query is not None:
            context_query = context_query.contiguous().repeat_interleave(num_proposals, dim=0)
            # [8, 30, 128] -> [64, 30, 128]

        x_t = x_t[:, None].expand(-1, num_proposals, -1, -1).reshape(
            batch_size * num_proposals, HORIZON, ACTION_DIM_DELTA
        )
        # [8, 8, 4] -> [8, 8, 8, 4] -> [64, 8, 4]
        e = e.reshape(batch_size * num_proposals, HORIZON, ACTION_DIM_DELTA)
        # [8, 8, 8, 4] -> [64, 8, 4]

        # Sample time steps
        r, t = self.sample_time_steps(batch_size * num_proposals, device)
        # r [64], t [64]
        r, t = r.view(-1, 1, 1), t.view(-1, 1, 1)
        # r: [B] -> [B, 1, 1]
        # t: [B] -> [B, 1, 1]
        z_t = (1 - t) * x_t + t * e
        # [64, 8, 4]
        v_t = e - x_t
        # [64, 8, 4]
        # x_t:   [64, 8, 4]
        # e:     [64, 8, 4]
        drdt = torch.zeros_like(r)
        # [64, 1, 1]
        dtdt = torch.ones_like(t)
        # [64, 1, 1]

        v_hat = v_t
        # [64, 8, 4]

        def fn_current(z, cur_r, cur_t):
            velocity = self.model(
                z,
                cur_r.view(-1),
                cur_t.view(-1),
                bev_query,
                context_query,
                agent_tokens,
                agent_valid,
                batch_size,
                num_proposals,
            )
            return velocity
            # z:             [B, 8, 4]
            # cur_r.view:    [B]
            # cur_t.view:    [B]
            # bev_query:     [B, 1024, 128]
            # context_query: [B, 30, 128]

        z_tangent = v_hat
        # [64, 8, 4]

        primals = (z_t, r, t)
        # ([64, 8, 4], [64, 1, 1], [64, 1, 1])
        tangents = (z_tangent, drdt, dtdt)  # _ 0 1
        # ([64, 8, 4], [64, 1, 1], [64, 1, 1])

        if self.create_graph:
            # Enable the Math or Efficient attention backends
            with sdpa_kernel(
                [
                    SDPBackend.MATH,
                ]
            ):
                u, dudt = self.jvp_fn(fn_current, primals, tangents, create_graph=True)
                # u       = final interacted velocity [B, 8, 4]
                # dudt    = final interacted velocity 对输入方向的 JVP [B, 8, 4]
                # u [64, 8, 4], dudt [64, 8, 4]


            # with sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False) :
            #     u, dudt = self.jvp_fn(fn_current, primals, tangents, create_graph=True)
        else:
            u, dudt = self.jvp_fn(fn_current, primals, tangents)
            # u [64, 8, 4], dudt [64, 8, 4]

        velocity = u
        v_pred = u + (t - r) * dudt.detach()
        # v_pred的含义是在t时刻的瞬时速度，与r无关
        # [64, 8, 4]
        mode_error = (v_pred - v_hat).abs().view(batch_size, num_proposals, HORIZON, ACTION_DIM_DELTA)
        # [64, 8, 4] -> [8, 8, 8, 4]
        mode_loss = mode_error.mean(dim=(-1, -2))
        # [8, 8]  每一行是一个 batch 样本，每一列是一条轨迹速度场的loss
        meanflow_loss = mode_loss.gather(1, winner_idx[:, None]).mean()
        # scalar

        x0_pred = z_t - t * velocity
        # [64, 8, 4]
        traj_pred = cumsum_traj(x0_pred).view(
            batch_size, num_proposals, HORIZON, ACTION_DIM_ORI
        )
        # [64, 8, 4] -> [8, 8, 8, 3]

        proposal_ade = (
            (traj_pred[..., :2] - trajectories[:, None, :, :2]).norm(dim=-1).mean(dim=-1)
        )
        # [8, 8]
        winner_decoded = proposal_ade.detach().argmin(dim=1)
        # [8]

        batch_idx = torch.arange(batch_size, device=device)
        # [8]
        selected_traj = traj_pred[batch_idx, winner_decoded]
        # [8, 8, 3]
        gt_loss = F.l1_loss(selected_traj[..., :2], trajectories[..., :2])
        # scalar

        return meanflow_loss, gt_loss

    @torch.no_grad()
    def sample(self, encoder_output, gt_trajectorys=None, agent_output=None):
        result = {}

        bev_query = encoder_output["bev_query"]
        # [8, 1024, 128]
        context_query = encoder_output.get("context_query", None)
        # [8, 30, 128]
        agent_tokens = None if agent_output is None else agent_output.get("agent_tokens", None)
        # [8, 30, 128]
        agent_valid = None if agent_output is None else agent_output.get("agent_valid", None)
        # [8, 30]
        device = bev_query.device
        dtype = bev_query.dtype

        BS = bev_query.shape[0]
        # 8
        NUM_PROPOSALS = self.config.num_proposals
        # 8

        bev_query = bev_query.repeat_interleave(NUM_PROPOSALS, dim=0)
        # [8, 1024, 128] -> [64, 1024, 128]
        if context_query is not None:
            context_query = context_query.repeat_interleave(NUM_PROPOSALS, dim=0)
            # [8, 30, 128] -> [64, 30, 128]
        size = (BS * NUM_PROPOSALS, HORIZON, ACTION_DIM_DELTA)
        # [64, 8, 4]
        # 4 : [x_diff_norm, y_diff_norm, sin(heading), cos(heading)]
        if self.config.noise_type == "gaussian":
            e = torch.randn(size, device=device) * self.config.noise_std
            # [64, 8, 4]
        elif self.config.noise_type == "multi_gaussian":
            assert (
                self.config.num_proposals % self.gaussian_mean.shape[0] == 0
            ), "gaussian_mean must be divisible by num_proposals"
            repeat_num = self.config.num_proposals // self.gaussian_mean.shape[0]
            # 1
            mean = (
                self.gaussian_mean.unsqueeze(0)
                .unsqueeze(2)
                .to(device)
                .repeat_interleave(repeat_num, dim=1)
            )
            # [1, 8, 1, 4]
            std = (
                self.gaussian_std.unsqueeze(0)
                .unsqueeze(2)
                .to(device)
                .repeat_interleave(repeat_num, dim=1)
            )
            # [1, 8, 1, 4]
            e = (
                torch.randn(
                    (BS, NUM_PROPOSALS, HORIZON, ACTION_DIM_DELTA), device=device
                )
                * std
                + mean
            )
            # [8, 8, 8, 4]
            e = e.view(size).to(dtype)
            # [64, 8, 4]
        if self.config.num_sample_steps == 1:
            r = torch.zeros(BS * NUM_PROPOSALS, device=device)
            # [64]
            t = torch.ones(BS * NUM_PROPOSALS, device=device)
            # [64]
            u = self.model(
                e,
                r,
                t,
                bev_query,
                context_query,
                agent_tokens,
                agent_valid,
                BS,
                NUM_PROPOSALS,
                training=True,
            )
            # u [64, 8, 4]
            x0 = e - u
            # [64, 8, 4]

        elif self.config.num_sample_steps > 1:
            z = e
            # [64, 8, 4]
            latent = None

            time_steps = torch.linspace(
                1, 0, self.config.num_sample_steps + 1, device=device
            )
            # [num_sample_steps + 1]

            for i in range(self.config.num_sample_steps):
                t_cur = time_steps[i]
                t_next = time_steps[i + 1]

                t = torch.full((BS * NUM_PROPOSALS,), t_cur, device=device)
                # [64]
                r = torch.full((BS * NUM_PROPOSALS,), t_next, device=device)
                # [64]

                u = self.model(
                    z,
                    r,
                    t,
                    bev_query,
                    context_query,
                    agent_tokens,
                    agent_valid,
                    BS,
                    NUM_PROPOSALS,
                    training=True,
                )
                # u [64, 8, 4]
                # Update z: z_r = z_t - (t-r)*u(z_t, r, t)
                z = z - (t_cur - t_next) * u
                # [64, 8, 4]
            x0 = z
            # [64, 8, 4]
        else:
            raise ValueError(
                f"Unsupported number of sample steps: {self.config.num_sample_steps}"
            )

        traj = cumsum_traj(x0)
        # [64, 8, 3]
        result["pred_diff_traj"] = x0.view(
            BS, NUM_PROPOSALS, HORIZON, -1
        )
        # [8, 8, 8, 4] 每条 8 个未来点，每点是 delta 表示
        result["pred_trajectorys"] = traj.view(
            BS, NUM_PROPOSALS, HORIZON, ACTION_DIM_ORI
        )
        # [8, 8, 8, 3]
        if gt_trajectorys is None:
            best_idx = torch.zeros(BS, dtype=torch.long, device=device)
        else:
            proposal_ade = (
                (result["pred_trajectorys"][..., :2] - gt_trajectorys[:, None, :, :2].to(device)).norm(dim=-1).mean(dim=-1)
            )
            best_idx = proposal_ade.argmin(dim=1)
        batch_idx = torch.arange(BS, device=device)
        # [8]
        result["ade_oracle_index"] = best_idx
        # [8]
        result["diff_trajectory"] = result["pred_diff_traj"][batch_idx, best_idx]
        # [8, 8, 4]
        result["trajectory"] = result["pred_trajectorys"][batch_idx, best_idx]
        # [8, 8, 3]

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
        agent_gt_dim = 5 + HORIZON * 2 + HORIZON
        self._agent_gt_encoder = nn.Sequential(
            nn.Linear(agent_gt_dim, config.tf_d_model),
            nn.ReLU(inplace=True),
            nn.LayerNorm(config.tf_d_model),
        )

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
        self.use_beyonddrive = os.environ.get("USE_BEYONDDRIVE", None)

    def encoder(self, features, targets):
        camera_feature: torch.Tensor = features["camera_feature"]
        # [8, 3, 256, 1024]
        status_feature: torch.Tensor = features["status_feature"]
        # [8, 8]

        if isinstance(camera_feature, list):
            camera_feature = camera_feature[-1]  # [8, 3, 256, 1024]
            # [8, 3, 256, 1024]
        if isinstance(status_feature, list):
            status_feature = status_feature[-1]  # [8, 8]
            # [8, 8]
        if self._config.latent:  # latent为true
            lidar_feature = None
        else:
            lidar_feature: torch.Tensor = features["lidar_feature"]
            # [8, C, H, W]

        batch_size = status_feature.shape[0]
        # 8
        encoder_output = {}

        bev_feature_upscale, bev_feature, _ = self._backbone(
            camera_feature, lidar_feature
        )
        # bev_feature_upscale  [8, 64, 64, 64]  用于 BEV semantic head 的高分辨率 BEV 特征图
        # bev_feature          [8, 512, 8, 8]  用于 transformer key/value 的低分辨率 BEV 表征
        encoder_output["bev_feature_upscale"] = bev_feature_upscale.clone()
        # [8, 64, 64, 64]
        cross_bev_feature = bev_feature_upscale
        # [8, 64, 64, 64]
        bev_spatial_shape = bev_feature_upscale.shape[2:]
        # (64, 64)
        concat_cross_bev_shape = bev_feature.shape[2:]
        # (8, 8)

        bev_feature = self._bev_downscale(bev_feature).flatten(-2, -1).permute(0, 2, 1)
        # bev_feature [8, 512, 8, 8] -> [8, 128, 8, 8] -> [8, 128, 64] -> [8, 64, 128]
        # status_feature[:,:4] *= 0
        status_encoding = self._status_encoding(status_feature).unsqueeze(1)
        # status_encoding  [8, 1, 128]
        keyval = torch.concatenate([bev_feature, status_encoding], dim=1)
        # keyval [8, 65, 128]
        keyval = keyval + self._keyval_embedding.weight[None, ...]
        # [8, 65, 128]

        concat_cross_bev = (
            keyval[:, :-1]
            .permute(0, 2, 1)
            .contiguous()
            .view(batch_size, -1, concat_cross_bev_shape[0], concat_cross_bev_shape[1])
        )
        # [8, 64, 128] -> [8, 128, 64] -> [8, 128, 8, 8]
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
        # [8, 128, 64, 64] + [8, 64, 64, 64] -> [8, 192, 64, 64]
        cross_bev_feature = F.interpolate(
            cross_bev_feature, scale_factor=0.5
        )  # 空间降采样
        # [8, 192, 64, 64] -> [8, 192, 32, 32]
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
        # [8, 1, 128]
        encoder_output["bev_query"] = cross_bev_feature
        # [8, 1024, 128]
        encoder_output["trajectory_query"] = trajectory_query.clone()
        # [8, 1, 128]
        encoder_output["context_query"] = context_query.clone()
        # [8, 30, 128]

        return encoder_output
        # encoder_output["bev_feature_upscale"]  [8, 64, 64, 64]  给 BEV semantic loss 用
        # encoder_output["status_query"]         [8, 1, 128]
        # encoder_output["bev_query"]            [8, 1024, 128]  给 MeanFlow trajectory sampler 用
        # encoder_output["trajectory_query"]     [8, 1, 128]
        # encoder_output["context_query"]        [8, 30, 128]  给 ARM refinement 用

    def _build_gt_agent_output(self, targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        agent_states = targets["agent_states"].float()
        agent_valid = targets["agent_labels"].bool()
        agent_future_xy = targets["agent_trajectories"][..., :2].float()
        agent_future_valid = targets["agent_trajectory_labels"].bool()
        future_xy = agent_future_xy.masked_fill(~agent_future_valid[..., None], 0.0)
        agent_features = torch.cat(
            [
                agent_states,
                future_xy.flatten(start_dim=2),
                agent_future_valid.float(),
            ],
            dim=-1,
        )
        agent_tokens = self._agent_gt_encoder(agent_features)
        return {
            "agent_tokens": agent_tokens,
            "agent_valid": agent_valid,
        }

    def get_meanfuser_loss(self, predictions, targets):
        results = {}
        encoder_output = predictions.pop("encoder_output")
        # encoder_output keys: bev_feature_upscale [8, 64, 64, 64], bev_query [8, 1024, 128], context_query [8, 30, 128]

        meanflow_agent_output = self._build_gt_agent_output(targets)
        meanflow_loss, gt_loss = self._meanflow_head(
            encoder_output, targets["trajectory"], agent_output=meanflow_agent_output
        )
        # scalar, scalar, scalar
        bev_semantic_loss, bev_semantic_map = self._semantic_map_head(
            encoder_output["bev_feature_upscale"], targets
        )
        # scalar, [8, 7, 128, 256]

        if self.use_beyonddrive is not None:
            negative_index = targets["negative_trajectory"].sum(-1).sum(-1) > 0
            # [8]
            delta_negative_trajectory = diff_traj(targets["negative_trajectory"])
            # [8, 8, 4]
            negative_loss = (
                (predictions["diff_trajectory"] - delta_negative_trajectory)
                .abs()
                .mean(-1)
                .mean(-1)
            )[negative_index].mean()
            # scalar
            negative_loss = -negative_loss
            # scalar
        else:
            negative_loss = 0.0

        loss = (
            self._config.meanflow_loss_weight * meanflow_loss
            + self._config.trajectory_gt_loss_weight * gt_loss
            + self._config.bev_semantic_loss_weight * bev_semantic_loss
        )
        # scalar

        results.update(
            {
                "loss": loss,
                "meanflow_loss": self._config.meanflow_loss_weight * meanflow_loss,
                "trajectory_gt_loss": self._config.trajectory_gt_loss_weight * gt_loss,
                "trajectory_raw_gt_loss": gt_loss,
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

        agent_output = self._build_gt_agent_output(targets)

        # Multi-modal Sample
        trajectorys = self._meanflow_head.sample(
            encoder_output, targets["trajectory"], agent_output=agent_output
        )
        # targets["trajectory"]  [8, 8, 3]
        results.update(trajectorys)
        # results["pred_diff_traj"]     [8, 8, 8, 4]
        # results["pred_trajectorys"]   [8, 8, 8, 3]
        # results["trajectory"]         [8, 8, 3]
        # results["diff_trajectory"]    [8, 8, 4]
        # results["ade_oracle_index"]   [8]

        return results

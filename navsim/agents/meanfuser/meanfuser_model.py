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
from navsim.agents.meanfuser.utils import BoundingBox2DIndex
from navsim.agents.meanfuser.modules import (
    AgentTrajectoryHead,
    SemanticMapHead,
    SimpleDiffusionTransformer,
)
from navsim.agents.meanfuser.meanfuser_backbone import ResNetBackbone


class FourierEmbedding(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_freq_bands: int):
        super().__init__()
        self.input_dim = input_dim#3
        self.freqs = nn.Embedding(input_dim, num_freq_bands)#3    64
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(num_freq_bands * 2 + 1, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(input_dim)
            ]
        )
        self.to_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, continuous_inputs: torch.Tensor) -> torch.Tensor:
        x = continuous_inputs.unsqueeze(-1) * self.freqs.weight * 2 * math.pi
        # [240, 3] -> [240, 3, 64]
        x = torch.cat([x.cos(), x.sin(), continuous_inputs.unsqueeze(-1)], dim=-1)
        # [240, 3, 64] -> [240, 3, 129]
        embs = [self.mlps[i](x[:, i]) for i in range(self.input_dim)]
        # 得到 3个 [240, 128]
        return self.to_out(torch.stack(embs).sum(dim=0))
        # [240, 128]  得到每个 agent 相对 ego 的几何关系 token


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
        # x [8, 8, 128]
        x_norm = self.attn_prenorm_x(x)
        # [8, 8, 128]
        q = self.to_q(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        # [8, 8, 8, 16]
        k = self.to_k(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        # [8, 8, 8, 16]
        v = self.to_v(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        # [8, 8, 8, 16]

        k_pair = k[:, None].expand(-1, num_tokens, -1, -1, -1)
        # [8, 8, 8, 8, 16]
        v_pair = v[:, None].expand(-1, num_tokens, -1, -1, -1)
        # [8, 8, 8, 8, 16]
        if self.has_pos_emb and r is not None:
            r = self.attn_prenorm_r(r)
            # [8, 8, 8, 128]
            k_pair = k_pair + self.to_k_r(r).view(batch_size, num_tokens, num_tokens, self.num_heads, self.head_dim)
            # [8, 8, 8, 8, 16]
            v_pair = v_pair + self.to_v_r(r).view(batch_size, num_tokens, num_tokens, self.num_heads, self.head_dim)
            # [8, 8, 8, 8, 16]

        sim = (q[:, :, None] * k_pair).sum(dim=-1) * self.scale
        # [8, 8, 8, 8]
        if valid_mask is not None:
            src_mask = valid_mask[:, None, :, None]
            # [8, 1, 8, 1]
            dst_mask = valid_mask[:, :, None, None]
            # [8, 8, 1, 1]
            sim = sim.masked_fill(~src_mask, -1e4)
            # [8, 8, 8, 8]
            sim = sim.masked_fill(~dst_mask, -1e4)
            # [8, 8, 8, 8]
        attn = torch.softmax(sim, dim=2)
        # [8, 8, 8, 8]
        attn = self.attn_drop(attn)
        message = (v_pair * attn[..., None]).sum(dim=2).reshape(batch_size, num_tokens, -1)
        # [8, 8, 128]

        gate = torch.sigmoid(self.to_g(torch.cat([message, x_norm], dim=-1)))
        # [8, 8, 128]
        attn_out = message + gate * (self.to_s(x_norm) - message)
        # [8, 8, 128]
        x = x + self.attn_postnorm(self.to_out(attn_out))
        # [8, 8, 128]
        x = x + self.ff_postnorm(self.ff_mlp(self.ff_prenorm(x)))
        # [8, 8, 128]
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
        self.to_k_r = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.to_v_r = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_s = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_g = nn.Linear(head_dim * num_heads + hidden_dim, head_dim * num_heads)
        self.to_out = nn.Linear(head_dim * num_heads, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.ego_prenorm = nn.LayerNorm(hidden_dim)
        self.agent_prenorm = nn.LayerNorm(hidden_dim)
        self.rel_prenorm = nn.LayerNorm(hidden_dim)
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
        rel_emb: torch.Tensor,
        agent_valid: torch.Tensor,
    ) -> torch.Tensor:
        input_ego_tokens = ego_tokens
        batch_size, num_proposals, hidden_dim = ego_tokens.shape
        # ego_tokens [8, 8, 128]
        num_agents = agent_tokens.shape[2]
        # 30
        ego_norm = self.ego_prenorm(ego_tokens)
        # [8, 8, 128]
        agent_norm = self.agent_prenorm(agent_tokens)
        # [8, 8, 30, 128]
        rel_norm = self.rel_prenorm(rel_emb)
        # [8, 8, 30, 128]

        q = self.to_q(ego_norm).view(batch_size, num_proposals, self.num_heads, self.head_dim)
        # [8, 8, 8, 16]
        k = self.to_k(agent_norm).view(batch_size, num_proposals, num_agents, self.num_heads, self.head_dim)
        # [8, 8, 30, 8, 16]
        v = self.to_v(agent_norm).view(batch_size, num_proposals, num_agents, self.num_heads, self.head_dim)
        # [8, 8, 30, 8, 16]
        k = k + self.to_k_r(rel_norm).view(batch_size, num_proposals, num_agents, self.num_heads, self.head_dim)
        # [8, 8, 30, 8, 16]
        v = v + self.to_v_r(rel_norm).view(batch_size, num_proposals, num_agents, self.num_heads, self.head_dim)
        # [8, 8, 30, 8, 16]

        sim = (q[:, :, None] * k).sum(dim=-1) * self.scale
        # [8, 8, 30, 8]
        sim = sim.masked_fill(~agent_valid[:, None, :, None].bool(), -1e4)
        # agent_valid [8, 30] -> sim [8, 8, 30, 8]
        attn = torch.softmax(sim, dim=2)
        # [8, 8, 30, 8]
        attn = self.attn_drop(attn)
        message = (v * attn[..., None]).sum(dim=2).reshape(batch_size, num_proposals, -1)
        # [8, 8, 128]

        gate = torch.sigmoid(self.to_g(torch.cat([message, ego_norm], dim=-1)))
        # [8, 8, 128]
        attn_out = message + gate * (self.to_s(ego_norm) - message)
        # attn_out=  (1−gate) ⋅ message + gate ⋅ self.to_s(ego_norm)
        # [8, 8, 128]
        ego_tokens = ego_tokens + self.attn_postnorm(self.to_out(attn_out))
        # [8, 8, 128]
        ego_tokens = ego_tokens + self.ff_postnorm(self.ff_mlp(self.ff_prenorm(ego_tokens)))
        # [8, 8, 128]
        has_valid_agent = agent_valid.bool().any(dim=1).view(batch_size, 1, 1)
        # [8, 1, 1]
        ego_tokens = torch.where(has_valid_agent, ego_tokens, input_ego_tokens)
        # [8, 8, 128]
        return ego_tokens


class AttentivePooling(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        attn_logits = self.score(tokens).squeeze(-1)
        # tokens [8, 8, 31, 128] -> attn_logits [8, 8, 31]
        # 第 b 个场景、第 p 条 proposal 下，第 n 个 token 的重要性打分
        if mask is not None:
            if mask.dim() == 2:
                mask = mask[:, None]
                # [8, 31] -> [8, 1, 31]
            attn_logits = attn_logits.masked_fill(~mask, -1e4)
            # [8, 8, 31]
        attn = torch.softmax(attn_logits, dim=-1)
        # [8, 8, 31]
        return (tokens * attn[..., None]).sum(dim=2)
        # [8, 8, 128]  每个 batch、每个 proposal，都得到一个汇聚后的 128 维场景交互向量


class AgentStateHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self._mlp_state = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, 5),
        )

    def forward(self, agent_query: torch.Tensor) -> Dict[str, torch.Tensor]:
        raw = self._mlp_state(agent_query)
        # [8, 30, 128] -> [8, 30, 5]
        heading_vec = F.normalize(raw[..., 2:4], dim=-1, eps=1e-6)
        # [8, 30, 2]
        return {
            "agent_state_xy": raw[..., :2],
            # [8, 30, 2]
            "agent_state_heading_vec": heading_vec,
            # [8, 30, 2]
            "agent_state_heading": torch.atan2(heading_vec[..., 1], heading_vec[..., 0]),
            # [8, 30]
            "agent_state_logit": raw[..., 4],
            # [8, 30]
        }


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

    def forward(self, latent: torch.Tensor, row_r: Optional[torch.Tensor], token_valid: torch.Tensor) -> torch.Tensor:
        batch_size, num_proposals, num_tokens, hidden_dim = latent.shape
        # latent [8, 8, 31, 128]
        # row_r [8, 8, 30, 128]
        # token_valid [8, 31]
        if self.config.use_row_wise_interaction:
            if row_r is None:
                raise ValueError("row_r is required when row-wise interaction is enabled")
            ego_tokens = self.row_attn(latent[:, :, 0], latent[:, :, 1:], row_r, token_valid[:, 1:])
            # [8, 8, 128]
            latent = torch.cat([ego_tokens[:, :, None], latent[:, :, 1:]], dim=2)
            # [8, 8, 31, 128]
        if self.config.use_col_wise_interaction:
            ego_tokens = self.col_attn(latent[:, :, 0], None, None)
            # [8, 8, 128]
            latent = torch.cat([ego_tokens[:, :, None], latent[:, :, 1:]], dim=2)
            # [8, 8, 31, 128]
        return latent


class QCNextMeanFlowInteraction(nn.Module):
    def __init__(self, config: MeanfuserConfig):
        super().__init__()
        self.config = config
        self.mode_emb = nn.Embedding(config.num_proposals, config.tf_d_model)
        self.agent_future_emb = nn.Sequential(
            nn.Linear(HORIZON * 2, config.tf_d_model),
            nn.LayerNorm(config.tf_d_model),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, config.tf_d_model),
        )
        self.agent_state_emb = nn.Sequential(
            nn.Linear(4, config.tf_d_model),
            nn.LayerNorm(config.tf_d_model),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, config.tf_d_model),
        )
        self.row_rel_emb = FourierEmbedding(3, config.tf_d_model, config.qcnext_num_freq_bands)
        self.layers = nn.ModuleList([QCNextMeanFlowInteractionLayer(config) for _ in range(config.qcnext_interaction_layers)])
        self.velocity_residual_head = nn.Sequential(
            nn.LayerNorm(config.tf_d_model),
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.SiLU(),
            nn.Linear(config.tf_d_ffn, HORIZON * ACTION_DIM_DELTA),
        )
        nn.init.zeros_(self.velocity_residual_head[-1].weight)
        nn.init.zeros_(self.velocity_residual_head[-1].bias)
        self.score_pool = AttentivePooling(config.tf_d_model)
        self.score_proj = nn.Linear(config.tf_d_model, config.tf_d_model)
        nn.init.zeros_(self.score_proj.weight)
        nn.init.zeros_(self.score_proj.bias)

    @staticmethod
    def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(angle.sin(), angle.cos())

    def _build_row_relative_embeddings(
        self,
        agent_state_xy: torch.Tensor,
        agent_heading: torch.Tensor,
        batch_size: int,
        num_proposals: int,
    ) -> torch.Tensor:
        num_agents = agent_state_xy.shape[1]
        # 30
        hidden_dim = self.config.tf_d_model
        # 128
        x = agent_state_xy[..., 0]
        # [8, 30]
        y = agent_state_xy[..., 1]
        # [8, 30]
        distance = torch.sqrt(x * x + y * y + 1e-6)
        # [8, 30]
        bearing = torch.atan2(y, x)
        # [8, 30]
        ego_to_agent = torch.stack([distance, bearing, self._wrap_angle(agent_heading)], dim=-1)
        # [8, 30, 3]
        #   distance,      # ego 到 agent 的距离
        #   bearing,       # ego 看 agent 的方向
        #   agent_heading  # agent 自身朝向
        ego_to_agent_emb = self.row_rel_emb(ego_to_agent.reshape(batch_size * num_agents, 3)).view(
            batch_size, num_agents, hidden_dim
        )
        # [240, 3] -> [8, 30, 128]
        return ego_to_agent_emb[:, None].expand(batch_size, num_proposals, num_agents, hidden_dim)
        # [8, 8, 30, 128]

    def forward(
        self,
        velocity: torch.Tensor,
        mode_latent: torch.Tensor,
        agent_query: torch.Tensor,
        agent_future_xy: torch.Tensor,
        agent_state_xy: torch.Tensor,
        agent_state_heading_vec: torch.Tensor,
        agent_valid: torch.Tensor,
        batch_size: int,
        num_proposals: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.config.use_row_wise_interaction and not self.config.use_col_wise_interaction:
            return velocity, mode_latent
        if agent_query is None or agent_future_xy is None or agent_state_xy is None or agent_state_heading_vec is None:
            raise ValueError("QCNextMeanFlowInteraction requires agent query, future trajectory, and current state")

        hidden_dim = mode_latent.shape[-1]
        # 128
        num_agents = agent_query.shape[1]
        # 30
        ego_tokens = mode_latent.view(batch_size, num_proposals, hidden_dim)
        # [64, 128] -> [8, 8, 128]
        ego_tokens = ego_tokens + self.mode_emb.weight[None]
        # [8, 8, 128]

        future_emb = self.agent_future_emb(agent_future_xy.detach().reshape(batch_size, num_agents, HORIZON * 2))
        # [8, 30, 8, 2] -> [8, 30, 16] -> [8, 30, 128]
        state_input = torch.cat([agent_state_xy.detach(), agent_state_heading_vec.detach()], dim=-1)
        # [8, 30, 2] + [8, 30, 2] -> [8, 30, 4]
        state_emb = self.agent_state_emb(state_input)
        # [8, 30, 128]
        agent_content = agent_query.detach() + future_emb + state_emb
        # [8, 30, 128]
        agent_tokens = agent_content[:, None].expand(batch_size, num_proposals, num_agents, hidden_dim)
        # [8, 30, 128] -> [8, 8, 30, 128]
        agent_tokens = agent_tokens + self.mode_emb.weight[None, :, None]
        # [8, 8, 30, 128]
        latent = torch.cat([ego_tokens[:, :, None], agent_tokens], dim=2)
        # [8, 8, 1, 128] + [8, 8, 30, 128] -> [8, 8, 31, 128]

        row_r = None
        if self.config.use_row_wise_interaction:
            agent_heading = torch.atan2(agent_state_heading_vec[..., 1], agent_state_heading_vec[..., 0])
            # [8, 30]
            row_r = self._build_row_relative_embeddings(
                agent_state_xy.detach(), agent_heading.detach(), batch_size, num_proposals
            )
            # [8, 8, 30, 128]
        ego_valid = torch.ones(batch_size, 1, dtype=torch.bool, device=agent_valid.device)
        # [8, 1]
        token_valid = torch.cat([ego_valid, agent_valid.bool()], dim=1)
        # [8, 1] + [8, 30] -> [8, 31]

        for layer in self.layers:
            latent = layer(latent, row_r, token_valid)
            # [8, 8, 31, 128]

        ego_tokens = latent[:, :, 0]
        # [8, 8, 128]
        velocity_delta = self.velocity_residual_head(ego_tokens).view(batch_size * num_proposals, HORIZON, ACTION_DIM_DELTA)
        # [8, 8, 128] -> [8, 8, 32] -> [64, 8, 4]
        velocity = velocity + velocity_delta
        # [64, 8, 4]
        pooled = self.score_pool(latent, token_valid)
        # [8, 8, 128]
        score_latent = ego_tokens + self.score_proj(pooled)
        # [8, 8, 128]
        return velocity, score_latent.reshape(batch_size * num_proposals, hidden_dim)
        # velocity [64, 8, 4], score_latent [64, 128]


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
        self.score_head = nn.Sequential(
            nn.Linear(config.tf_d_model, config.tf_d_model),
            nn.SiLU(),
            nn.Linear(config.tf_d_model, 1),
        )
        self.trajectory_interaction = QCNextMeanFlowInteraction(config)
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

    @staticmethod
    def _last_mode_latent(latent: torch.Tensor) -> torch.Tensor:
        if latent.dim() == 3:
            return latent[-1]
        if latent.dim() == 2:
            return latent
        raise ValueError(f"Unsupported mode latent shape: {latent.shape}")

    @staticmethod
    def _agent_tokens(outputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        return outputs.get("agent_query", outputs.get("context_query", None))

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
        agent_tokens = self._agent_tokens(outputs)
        # [8, 30, 128]
        agent_future_xy = None if agent_output is None else agent_output.get("agent_trajectories_xy", None)
        # [8, 30, 8, 2]
        agent_state_xy = None if agent_output is None else agent_output.get("agent_state_xy", None)
        # [8, 30, 2]
        agent_state_heading_vec = None if agent_output is None else agent_output.get("agent_state_heading_vec", None)
        # [8, 30, 2]
        agent_valid = None if agent_output is None else agent_output.get("agent_state_valid", None)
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
            velocity, latent = self.model(
                z, cur_r.view(-1), cur_t.view(-1), bev_query, context_query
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
                # u       = base velocity [B, 8, 4]
                # dudt    = base velocity 对输入方向的 JVP [B, 8, 4]
                # u [64, 8, 4], dudt [64, 8, 4]


            # with sdp_kernel(enable_math=True, enable_flash=False, enable_mem_efficient=False) :
            #     u, dudt = self.jvp_fn(fn_current, primals, tangents, create_graph=True)
        else:
            u, dudt = self.jvp_fn(fn_current, primals, tangents)
            # u [64, 8, 4], dudt [64, 8, 4]

        base_velocity = u
        # [64, 8, 4]
        _, latent = self.model(
            z_t, r.view(-1), t.view(-1), bev_query, context_query
        )
        # latent:      [1, 64, 128]
        # mode_latent: [64, 128]
        mode_latent = self._last_mode_latent(latent)
        # [64, 128]
        velocity, score_latent = self.trajectory_interaction(
            base_velocity,
            mode_latent,
            agent_tokens,
            agent_future_xy,
            agent_state_xy,
            agent_state_heading_vec,
            agent_valid,
            batch_size,
            num_proposals,
        )
        # velocity [64, 8, 4], score_latent [64, 128]

        v_pred = base_velocity + (t - r) * dudt.detach()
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

        scores = self.score_head(score_latent).view(batch_size, num_proposals)
        # [64, 128] -> [8, 8]
        score_loss = F.cross_entropy(scores, winner_decoded)
        # scalar

        batch_idx = torch.arange(batch_size, device=device)
        # [8]
        selected_traj = traj_pred[batch_idx, winner_decoded]
        # [8, 8, 3]
        gt_loss = F.l1_loss(selected_traj[..., :2], trajectories[..., :2])
        # scalar

        return meanflow_loss, score_loss, gt_loss

    @torch.no_grad()
    def sample(self, encoder_output, gt_trajectorys=None, agent_output=None):
        result = {}

        bev_query = encoder_output["bev_query"]
        # [8, 1024, 128]
        context_query = encoder_output.get("context_query", None)
        # [8, 30, 128]
        agent_tokens = self._agent_tokens(encoder_output)
        # [8, 30, 128]
        agent_future_xy = None if agent_output is None else agent_output.get("agent_trajectories_xy", None)
        # [8, 30, 8, 2]
        agent_state_xy = None if agent_output is None else agent_output.get("agent_state_xy", None)
        # [8, 30, 2]
        agent_state_heading_vec = None if agent_output is None else agent_output.get("agent_state_heading_vec", None)
        # [8, 30, 2]
        agent_valid = None if agent_output is None else agent_output.get("agent_state_valid", None)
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
            u, latent = self.model(e, r, t, bev_query, context_query, training=True)
            # u [64, 8, 4], latent [1, 64, 128]
            mode_latent = self._last_mode_latent(latent)
            # [64, 128]
            u, score_latent = self.trajectory_interaction(
                u,
                mode_latent,
                agent_tokens,
                agent_future_xy,
                agent_state_xy,
                agent_state_heading_vec,
                agent_valid,
                BS,
                NUM_PROPOSALS,
            )
            # u [64, 8, 4], score_latent [64, 128]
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

                u, latent = self.model(z, r, t, bev_query, context_query, training=True)
                # u [64, 8, 4], latent [1, 64, 128]
                mode_latent = self._last_mode_latent(latent)
                # [64, 128]
                u, score_latent = self.trajectory_interaction(
                    u,
                    mode_latent,
                    agent_tokens,
                    agent_future_xy,
                    agent_state_xy,
                    agent_state_heading_vec,
                    agent_valid,
                    BS,
                    NUM_PROPOSALS,
                )
                # u [64, 8, 4], score_latent [64, 128]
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
        scores = self.score_head(score_latent).view(BS, NUM_PROPOSALS)
        # [8, 8]
        best_idx = scores.argmax(dim=1)
        # [8]
        batch_idx = torch.arange(BS, device=device)
        # [8]
        result["scores"] = scores
        # [8, 8]
        result["diff_trajectory"] = result["pred_diff_traj"][batch_idx, best_idx]
        # [8, 8, 4]
        result["trajectory"] = result["pred_trajectorys"][batch_idx, best_idx]
        # [8, 8, 3]

        return result


def _agent_trajectory_loss(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: MeanfuserConfig
) -> torch.Tensor:
    return _agent_trajectory_metrics(targets, predictions, config)["raw_loss"]


def _agent_trajectory_metrics(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor], config: MeanfuserConfig
) -> Dict[str, torch.Tensor]:
    gt_states = targets["agent_states"]
    # [8, 30, state_dim]
    gt_agent_valid = targets["agent_labels"]
    # [8, 30]
    gt_trajectories_xy = targets["agent_trajectories"][..., :2]
    # [8, 30, 8, 2]
    gt_step_valid = targets["agent_trajectory_labels"]
    # [8, 30, 8]
    pred_trajectories_xy = predictions["agent_trajectories_xy"]
    # [8, 30, 8, 2]

    valid_steps = gt_step_valid.sum(dim=-1)
    # [8, 30]
    selected_agent = torch.logical_and(gt_agent_valid, valid_steps >= config.agent_min_valid_steps)
    # [8, 30]
    if config.latent:
        rad_to_ego = torch.arctan2(
            gt_states[..., BoundingBox2DIndex.Y],
            gt_states[..., BoundingBox2DIndex.X],
        )
        # [8, 30]
        in_latent_rad_thresh = torch.logical_and(
            -config.latent_rad_thresh <= rad_to_ego,
            rad_to_ego <= config.latent_rad_thresh,
        )
        # [8, 30]
        selected_agent = torch.logical_and(in_latent_rad_thresh, selected_agent)
        # [8, 30]

    if config.agent_supervision_mode == "all":
        pass
    elif config.agent_supervision_mode == "near_front":
        agent_x = gt_states[..., BoundingBox2DIndex.X]
        # [8, 30]
        agent_y = gt_states[..., BoundingBox2DIndex.Y]
        # [8, 30]
        current_distance = torch.linalg.norm(gt_states[..., BoundingBox2DIndex.POINT], dim=-1)
        # [8, 30]
        near_mask = current_distance <= config.agent_supervision_radius
        # [8, 30]
        front_mask = torch.logical_and(
            agent_x >= config.agent_front_x_min,
            agent_y.abs() <= config.agent_front_y_abs,
        )
        # [8, 30]
        selected_agent = selected_agent & near_mask & front_mask
        # [8, 30]
    elif config.agent_supervision_mode == "near_interaction":
        ego_xy = targets["trajectory"][..., :2]
        # [8, 8, 2]
        current_distance = torch.linalg.norm(gt_states[..., BoundingBox2DIndex.POINT], dim=-1)
        # [8, 30]
        near_mask = current_distance <= config.agent_supervision_radius
        # [8, 30]
        future_distance = torch.linalg.norm(ego_xy[:, None, :, :] - gt_trajectories_xy, dim=-1)
        # [8, 30, 8]
        future_distance = future_distance.masked_fill(~gt_step_valid, 1e6)
        # [8, 30, 8]
        min_future_distance = future_distance.amin(dim=-1)
        # [8, 30]
        interaction_mask = min_future_distance <= config.agent_interaction_distance
        # [8, 30]
        selected_agent = selected_agent & near_mask & interaction_mask
        # [8, 30]
    else:
        raise ValueError(f"Unsupported agent supervision mode: {config.agent_supervision_mode}")

    valid_mask = torch.logical_and(gt_step_valid, selected_agent[..., None]).unsqueeze(-1)
    # [8, 30, 8, 1]
    valid_count = valid_mask.sum() * gt_trajectories_xy.shape[-1]
    # scalar
    selected_agent_count = selected_agent.sum()
    # scalar
    valid_point_count = valid_mask.squeeze(-1).sum()
    # scalar
    if valid_count == 0:
        zero = pred_trajectories_xy.sum() * 0.0
        # scalar
        return {
            "raw_loss": zero,
            "ade": zero,
            "fde": zero,
            "selected_agent_count": selected_agent_count.float(),
            "valid_point_count": valid_point_count.float(),
        }

    l1_loss = (pred_trajectories_xy - gt_trajectories_xy).abs() * valid_mask.float()
    # [8, 30, 8, 2]
    raw_loss = l1_loss.sum() / valid_count.clamp(min=1)
    # scalar

    displacement_error = torch.linalg.norm(pred_trajectories_xy - gt_trajectories_xy, dim=-1)
    # [8, 30, 8]
    valid_step_mask = valid_mask.squeeze(-1)
    # [8, 30, 8]
    ade = (displacement_error * valid_step_mask.float()).sum() / valid_point_count.clamp(min=1)
    # scalar

    last_valid_indices = valid_steps.clamp(min=1).long() - 1
    # [8, 30]
    fde_per_agent = displacement_error.gather(-1, last_valid_indices.unsqueeze(-1)).squeeze(-1)
    # [8, 30]
    fde = (fde_per_agent * selected_agent.float()).sum() / selected_agent_count.clamp(min=1)
    # scalar

    return {
        "raw_loss": raw_loss,
        "ade": ade,
        "fde": fde,
        "selected_agent_count": selected_agent_count.float(),
        "valid_point_count": valid_point_count.float(),
    }


def _agent_state_metrics(
    targets: Dict[str, torch.Tensor], predictions: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    gt_states = targets["agent_states"]
    # [8, 30, state_dim]
    gt_valid = targets["agent_labels"].bool()
    # [8, 30]
    pred_xy = predictions["agent_state_xy"]
    # [8, 30, 2]
    pred_heading_vec = predictions["agent_state_heading_vec"]
    # [8, 30, 2]
    pred_logit = predictions["agent_state_logit"]
    # [8, 30]

    gt_xy = gt_states[..., BoundingBox2DIndex.POINT].to(pred_xy.dtype)
    # [8, 30, 2]
    gt_heading = gt_states[..., BoundingBox2DIndex.HEADING].to(pred_xy.dtype)
    # [8, 30]
    gt_heading_vec = torch.stack([gt_heading.cos(), gt_heading.sin()], dim=-1)
    # [8, 30, 2]

    valid_float = gt_valid.float()
    # [8, 30]
    valid_count = valid_float.sum().clamp(min=1.0)
    # scalar
    xy_loss = ((pred_xy - gt_xy).abs().sum(dim=-1) * valid_float).sum() / (valid_count * 2.0)
    # scalar
    heading_loss = ((pred_heading_vec - gt_heading_vec).abs().sum(dim=-1) * valid_float).sum() / (valid_count * 2.0)
    # scalar
    label_loss = F.binary_cross_entropy_with_logits(pred_logit, gt_valid.float())
    # scalar
    raw_loss = xy_loss + heading_loss + label_loss
    # scalar
    return {
        "raw_loss": raw_loss,
        "xy_loss": xy_loss,
        "heading_loss": heading_loss,
        "label_loss": label_loss,
    }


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
        self._agent_query_embedding = nn.Embedding(
            config.num_bounding_boxes, config.tf_d_model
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
        agent_decoder_layer = nn.TransformerDecoderLayer(
            d_model=config.tf_d_model,
            nhead=config.tf_num_head,
            dim_feedforward=config.tf_d_ffn,
            dropout=config.tf_dropout,
            batch_first=True,
        )
        self._agent_tf_decoder = nn.TransformerDecoder(agent_decoder_layer, config.agent_aux_layers)

        self._meanflow_head = MeanFlowHead(config)
        self._semantic_map_head = SemanticMapHead(config)
        self._agent_trajectory_head = AgentTrajectoryHead(
            config.tf_d_model, horizon=int(config.trajectory_sampling.time_horizon / config.trajectory_sampling.interval_length)
        )
        self._agent_state_head = AgentStateHead(config.tf_d_model)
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

        agent_mem = keyval.detach() if self._config.agent_detach_memory else keyval
        # [8, 65, 128]
        agent_query = self._agent_query_embedding.weight[None, ...].repeat(batch_size, 1, 1)
        # [8, 30, 128]
        agent_query = self._agent_tf_decoder(agent_query, agent_mem)
        # [8, 30, 128]
        encoder_output["agent_query"] = agent_query.clone()
        # [8, 30, 128]

        return encoder_output
        # encoder_output["bev_feature_upscale"]  [8, 64, 64, 64]  给 BEV semantic loss 用
        # encoder_output["status_query"]         [8, 1, 128]
        # encoder_output["bev_query"]            [8, 1024, 128]  给 MeanFlow trajectory sampler 用
        # encoder_output["trajectory_query"]     [8, 1, 128]
        # encoder_output["context_query"]        [8, 30, 128]  给 ARM refinement 用

    def get_meanfuser_loss(self, predictions, targets):
        results = {}
        encoder_output = predictions.pop("encoder_output")
        # encoder_output keys: bev_feature_upscale [8, 64, 64, 64], bev_query [8, 1024, 128], context_query [8, 30, 128], agent_query [8, 30, 128]

        meanflow_agent_output = dict(predictions)
        # predictions keys include trajectory [8, 8, 3], pred_trajectorys [8, 8, 8, 3], agent_trajectories_xy [8, 30, 8, 2]
        meanflow_agent_output["agent_state_valid"] = targets["agent_labels"].bool()
        # [8, 30]
        meanflow_loss, score_loss, gt_loss = self._meanflow_head(
            encoder_output, targets["trajectory"], agent_output=meanflow_agent_output
        )
        # scalar, scalar, scalar
        agent_trajectory_metrics = _agent_trajectory_metrics(targets, predictions, self._config)
        agent_trajectory_loss = agent_trajectory_metrics["raw_loss"]
        # scalar
        agent_state_metrics = _agent_state_metrics(targets, predictions)
        agent_state_loss = agent_state_metrics["raw_loss"]
        # scalar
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
            + self._config.score_loss_weight * score_loss
            + self._config.trajectory_gt_loss_weight * gt_loss
            + self._config.agent_trajectory_weight * agent_trajectory_loss
            + self._config.agent_state_weight * agent_state_loss
            + self._config.bev_semantic_loss_weight * bev_semantic_loss
        )
        # scalar

        results.update(
            {
                "loss": loss,
                "meanflow_loss": self._config.meanflow_loss_weight * meanflow_loss,
                "score_loss": self._config.score_loss_weight * score_loss,
                "trajectory_gt_loss": self._config.trajectory_gt_loss_weight * gt_loss,
                "trajectory_raw_gt_loss": gt_loss,
                "agent_trajectory_loss": self._config.agent_trajectory_weight * agent_trajectory_loss,
                "agent_raw_trajectory_loss": agent_trajectory_loss,
                "agent_state_loss": self._config.agent_state_weight * agent_state_loss,
                "agent_raw_state_loss": agent_state_loss,
                "agent_state_xy_loss": agent_state_metrics["xy_loss"],
                "agent_state_heading_loss": agent_state_metrics["heading_loss"],
                "agent_state_label_loss": agent_state_metrics["label_loss"],
                "agent_ade": agent_trajectory_metrics["ade"],
                "agent_fde": agent_trajectory_metrics["fde"],
                "agent_selected_count": agent_trajectory_metrics["selected_agent_count"],
                "agent_valid_point_count": agent_trajectory_metrics["valid_point_count"],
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

        agent_head_input = encoder_output["agent_query"]
        # [8, 30, 128]
        agent_output = self._agent_trajectory_head(agent_head_input)
        # agent_output["agent_trajectories_xy"]  [8, 30, 8, 2]
        agent_state_output = self._agent_state_head(agent_head_input)
        # agent_state_output["agent_state_xy"]           [8, 30, 2]
        # agent_state_output["agent_state_heading_vec"]  [8, 30, 2]
        # agent_state_output["agent_state_heading"]      [8, 30]
        # agent_state_output["agent_state_logit"]        [8, 30]
        results.update(agent_output)
        results.update(agent_state_output)
        results["agent_state_valid"] = agent_state_output["agent_state_logit"].sigmoid() > 0.5
        # results["agent_state_valid"]  [8, 30]

        # Multi-modal Sample
        trajectorys = self._meanflow_head.sample(
            encoder_output, targets["trajectory"], agent_output=results
        )
        # targets["trajectory"]  [8, 8, 3]
        results.update(trajectorys)
        # results["pred_diff_traj"]     [8, 8, 8, 4]
        # results["pred_trajectorys"]   [8, 8, 8, 3]
        # results["trajectory"]         [8, 8, 3]
        # results["diff_trajectory"]    [8, 8, 4]
        # results["scores"]             [8, 8]

        return results

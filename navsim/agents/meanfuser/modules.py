import math
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from timm.models.vision_transformer import Attention, Mlp

from navsim.agents.meanfuser.meanfuser_config import MeanfuserConfig
from navsim.agents.meanfuser.utils import HORIZON, ACTION_DIM_DELTA


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        # 64
        emb = math.log(10000) / (half_dim - 1)
        # scalar
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        # [64]
        emb = x[:, None] * emb[None, :]
        # [B] -> [B, 64]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        # [B, 64] + [B, 64] -> [B, 128]
        return emb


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
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(config.tf_d_model),
            nn.Linear(config.tf_d_model, config.tf_d_ffn),
            nn.SiLU(),
            nn.Linear(config.tf_d_ffn, HORIZON * ACTION_DIM_DELTA),
        )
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
        mode_latent: torch.Tensor,
        agent_query: torch.Tensor,
        agent_future_xy: torch.Tensor,
        agent_state_xy: torch.Tensor,
        agent_state_heading_vec: torch.Tensor,
        agent_valid: torch.Tensor,
        batch_size: int,
        num_proposals: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        velocity = self.velocity_head(ego_tokens).view(
            batch_size * num_proposals, HORIZON, ACTION_DIM_DELTA
        )
        # [8, 8, 128] -> [8, 8, 32] -> [64, 8, 4]
        pooled = self.score_pool(latent, token_valid)
        # [8, 8, 128]
        score_latent = ego_tokens + self.score_proj(pooled)
        # [8, 8, 128]
        return velocity, score_latent.reshape(batch_size * num_proposals, hidden_dim)
        # velocity [64, 8, 4], score_latent [64, 128]


class SimpleDiffusionTransformer(nn.Module):
    def __init__(self, config, input_dim, obs_len):
        super().__init__()
        d_model = config.tf_d_model
        nhead = config.decoder_nhead
        d_ffn = config.tf_d_ffn
        dp_nlayers = config.decoder_layers

        # 1. use TransformerDecoder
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
        token_len = obs_len + 1

        self.ln_f = nn.LayerNorm(d_model)

        self.cond_pos_emb = nn.Parameter(torch.zeros(1, token_len, d_model))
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
            # nn.ModuleList,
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
            weight_names = [
                "in_proj_weight",
                "q_proj_weight",
                "k_proj_weight",
                "v_proj_weight",
            ]
            for name in weight_names:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(weight, mean=0.0, std=0.02)

            bias_names = ["in_proj_bias", "bias_k", "bias_v"]
            for name in bias_names:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
        elif isinstance(module, SimpleDiffusionTransformer):
            torch.nn.init.normal_(module.pos_emb, mean=0.0, std=0.02)
        elif isinstance(module, ignore_types):
            # no param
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
        agent_future_xy=None,
        agent_state_xy=None,
        agent_state_heading_vec=None,
        agent_valid=None,
        batch_size=None,
        num_proposals=None,
        training=True,
    ):
        B, HORIZON, DIM = sample.shape
        # 训练时: sample [64, 8, 4]
        #   B=64 是展开后的 proposal batch = scene_batch(8) * num_proposals(8)
        #   HORIZON=8, DIM=4(delta_x, delta_y, sin_heading, cos_heading)
        sample = sample.view(B, -1).float()
        # [64, 8, 4] -> [64, 32]
        input_emb = self.input_emb(sample)
        # [64, 32] -> [64, 128]

        timesteps_t = time_t
        timesteps_r = time_r
        # 训练时: time_t/time_r [64]

        if not torch.is_tensor(timesteps_t):
            timesteps_t = torch.tensor(
                [timesteps_t], dtype=torch.long, device=sample.device
            )
            # [1]
            timesteps_r = torch.tensor(
                [timesteps_r], dtype=torch.long, device=sample.device
            )
            # [1]
        elif torch.is_tensor(timesteps_t) and len(timesteps_t.shape) == 0:
            timesteps_t = timesteps_t[None].to(sample.device)
            # [] -> [1]
            timesteps_r = timesteps_r[None].to(sample.device)
            # [] -> [1]
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps_t = timesteps_t.expand(sample.shape[0])
        # [64]
        timesteps_r = timesteps_r.expand(sample.shape[0])
        # [64]

        time_t_emb = self.time_t_emb(timesteps_t).unsqueeze(1)
        time_r_emb = self.time_r_emb(timesteps_t - timesteps_r).unsqueeze(1)
        # time_t_emb: [64] -> [64, 128] -> [64, 1, 128]
        # time_r_emb: [64] -> [64, 128] -> [64, 1, 128]
        # r < t
        time_emb = time_t_emb + time_r_emb
        # [64, 1, 128]
        # time_emb = torch.cat([time_t_emb, time_r_emb], dim=1)

        cond_embeddings = time_emb
        # [64, 1, 128]
        if bev_query is not None:
            cond_embeddings = torch.cat([time_emb, bev_query], dim=1)
            # time_emb [64, 1, 128] + bev_query [64, 1024, 128] -> [64, 1025, 128]
        if context_query is not None:
            cond_embeddings = torch.cat([cond_embeddings, context_query], dim=1)
            # [64, 1025, 128] + context_query [64, 30, 128] -> [64, 1055, 128]
        # cond_embeddings: [64, 1055, 128]
        position_embeddings = self.cond_pos_emb[
            :, : cond_embeddings.shape[1], :
        ]  # each position maps to a (learnable) vector
        # position_embeddings: [1, 1055, 128]
        c = cond_embeddings + position_embeddings
        # c: [64, 1055, 128]

        # decoder
        token_embeddings = input_emb.unsqueeze(1)
        # [64, 128] -> [64, 1, 128]
        position_embeddings = self.pos_emb[
            :, : token_embeddings.shape[1], :
        ]  # each position maps to a (learnable) vector
        # position_embeddings: [1, 1, 128]
        x = token_embeddings + position_embeddings
        # x: [64, 1, 128]

        for block in self.blocks:
            if isinstance(block, nn.MultiheadAttention):
                x = block(x, c, c)[0]
                # query x [64, 1, 128], key/value c [64, 1055, 128] -> [64, 1, 128]
            elif isinstance(block, nn.TransformerDecoder):
                x = block(tgt=x, memory=c)
                # tgt x [64, 1, 128], memory c [64, 1055, 128] -> [64, 1, 128]
            else:
                raise ValueError(f"Unknown block type: {type(block)}")
        x = self.ln_f(x)
        # [64, 1, 128]
        trajectory_proposal_feature = x.flatten(1)
        # [64, 128], 每个展开后的 ego proposal 一个轨迹特征
        if num_proposals is None:
            num_proposals = self.num_proposals
            # 训练时: 8
        if batch_size is None:
            batch_size = B // num_proposals
            # 训练时: 64 // 8 = 8 个真实 scene
        velocity_pred, score_latent = self.interaction_model(
            trajectory_proposal_feature,
            agent_tokens,
            agent_future_xy,
            agent_state_xy,
            agent_state_heading_vec,
            agent_valid,
            batch_size,
            num_proposals,
        )
        # interaction_model 输入:
        #   trajectory_proposal_feature [64, 128]
        #   agent_tokens [8, 30, 128]
        #   agent_future_xy [8, 30, 8, 2]
        #   agent_state_xy [8, 30, 2]
        #   agent_state_heading_vec [8, 30, 2]
        #   agent_valid [8, 30]
        # 输出:
        #   velocity_pred [64, 8, 4]
        #   score_latent [64, 128]
        return velocity_pred, score_latent


class AgentTrajectoryHead(nn.Module):
    def __init__(self, d_model: int, horizon: int = 8):
        super().__init__()
        self._horizon = horizon
        self._mlp_trajectory = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Linear(d_model, horizon * 2),
        )

    def forward(self, context_query: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size, num_agents, _ = context_query.shape
        # [8, 30, 128]
        agent_trajectories_xy = self._mlp_trajectory(context_query).view(batch_size, num_agents, self._horizon, 2)
        # [8, 30, 128] -> [8, 30, 16] -> [8, 30, 8, 2]
        return {"agent_trajectories_xy": agent_trajectories_xy}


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
        # bev_feature [8, 64, 64, 64]
        bev_semantic_map = self._bev_semantic_head(bev_feature)
        # [8, 64, 64, 64] -> [8, 7, 128, 256]
        # pred_bev_semantic_map [8, 7, 128, 256] 7是BEV 语义类别数
        # compute loss
        bev_semantic_loss = F.cross_entropy(
            bev_semantic_map, targets["bev_semantic_map"].long()
        )
        # [8, 7, 128, 256] + [8, 128, 256] -> scalar
        # targets["bev_semantic_map"]        [8, 128, 256]
        return bev_semantic_loss, bev_semantic_map
        # scalar, [8, 7, 128, 256]

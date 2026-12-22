"""Compact action-conditioned latent Diffusion Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.dimension // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half, device=timestep.device, dtype=torch.float32
            )
            / max(half - 1, 1)
        )
        angles = timestep.float().reshape(-1, 1) * frequencies.reshape(1, -1)
        embedding = torch.cat([angles.sin(), angles.cos()], dim=-1)

        if embedding.shape[-1] < self.dimension:
            embedding = nn.functional.pad(
                embedding, (0, self.dimension - embedding.shape[-1])
            )
        return embedding


class ActionEmbedding(nn.Module):
    def __init__(self, action_dim: int, dimension: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, dimension),
            nn.SiLU(),
            nn.Linear(dimension, dimension),
        )

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        return self.net(actions)


class FactorizedAttentionBlock(nn.Module):
    """Spatial attention followed by temporal attention at each patch."""

    def __init__(
        self,
        dimension: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")

        self.spatial_norm = nn.LayerNorm(dimension)
        self.spatial_attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )

        self.temporal_norm = nn.LayerNorm(dimension)
        self.temporal_attention = nn.MultiheadAttention(
            dimension, heads, dropout=dropout, batch_first=True
        )

        self.mlp_norm = nn.LayerNorm(dimension)
        hidden = int(dimension * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dimension, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
            nn.Dropout(dropout),
        )

        self.condition = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dimension, dimension * 6),
        )

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        # x: [B, T, N, D], condition: [B, D]
        shift_s, scale_s, gate_s, shift_t, scale_t, gate_t = (
            self.condition(condition).chunk(6, dim=-1)
        )

        normalized = self.spatial_norm(x)
        normalized = normalized * (1 + scale_s[:, None, None, :])
        normalized = normalized + shift_s[:, None, None, :]
        batch, time, patches, dimension = normalized.shape

        spatial = normalized.reshape(batch * time, patches, dimension)
        spatial, _ = self.spatial_attention(
            spatial, spatial, spatial, need_weights=False
        )
        x = x + gate_s[:, None, None, :] * spatial.reshape(
            batch, time, patches, dimension
        )

        normalized = self.temporal_norm(x)
        normalized = normalized * (1 + scale_t[:, None, None, :])
        normalized = normalized + shift_t[:, None, None, :]

        temporal = normalized.permute(0, 2, 1, 3).reshape(
            batch * patches, time, dimension
        )
        temporal, _ = self.temporal_attention(
            temporal, temporal, temporal, need_weights=False
        )
        temporal = temporal.reshape(
            batch, patches, time, dimension
        ).permute(0, 2, 1, 3)

        x = x + gate_t[:, None, None, :] * temporal
        return x + self.mlp(self.mlp_norm(x))


class ActionConditionedDiT(nn.Module):
    """Predict target-latent noise from latent history and actions."""

    def __init__(
        self,
        latent_channels: int = 16,
        action_dim: int = 22,
        history_length: int = 4,
        patch_size: int = 5,
        dimension: int = 128,
        depth: int = 4,
        heads: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if min(
            latent_channels, action_dim, history_length,
            patch_size, dimension, depth, heads
        ) < 1:
            raise ValueError("Model dimensions must be positive")

        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")

        self.latent_channels = latent_channels
        self.action_dim = action_dim
        self.history_length = history_length
        self.patch_size = patch_size
        self.dimension = dimension

        self.input_projection = nn.Conv2d(
            latent_channels, dimension,
            kernel_size=patch_size, stride=patch_size,
        )
        self.output_projection = nn.Linear(
            dimension, latent_channels * patch_size * patch_size
        )

        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(dimension),
            nn.Linear(dimension, dimension),
            nn.SiLU(),
            nn.Linear(dimension, dimension),
        )

        self.action_embedding = ActionEmbedding(action_dim, dimension)

        self.history_action_embedding = ActionEmbedding(
            action_dim, dimension
        )

        self.blocks = nn.ModuleList([
            FactorizedAttentionBlock(
                dimension, heads, dropout=dropout
            )
            for _ in range(depth)
        ])

        self.final_norm = nn.LayerNorm(dimension)

    def forward(
        self,
        noisy_target: torch.Tensor,
        timestep: torch.Tensor,
        history_latents: torch.Tensor,
        history_actions: torch.Tensor,
        target_action: torch.Tensor,
    ) -> torch.Tensor:
        if noisy_target.ndim != 4:
            raise ValueError("noisy_target must have shape [B,C,H,W]")

        batch, channels, height, width = noisy_target.shape

        if channels != self.latent_channels:
            raise ValueError("Unexpected latent channel count")

        if (
            history_latents.ndim != 5
            or history_latents.shape
            != (
                batch, self.history_length,
                channels, height, width
            )
        ):
            raise ValueError("Invalid history_latents shape")

        if history_actions.shape != (
            batch, self.history_length - 1, self.action_dim
        ):
            raise ValueError("Invalid history_actions shape")

        if target_action.shape != (batch, self.action_dim):
            raise ValueError("Invalid target_action shape")

        if timestep.numel() not in (1, batch):
            raise ValueError("timestep must contain one value or B values")

        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                "Latent height and width must be divisible by patch_size"
            )

        frames = torch.cat(
            [history_latents, noisy_target.unsqueeze(1)], dim=1
        )

        batch, time, channels, height, width = frames.shape

        projected = self.input_projection(
            frames.reshape(batch * time, channels, height, width)
        )

        patch_height, patch_width = projected.shape[-2:]
        patches = projected.flatten(2).transpose(1, 2)
        patches = patches.reshape(
            batch, time, patch_height * patch_width, self.dimension
        )

        time_condition = self.time_embedding(
            timestep.reshape(-1).expand(batch)
        )

        target_condition = self.action_embedding(target_action)

        if self.history_length > 1:
            historical_condition = self.history_action_embedding(
                history_actions
            ).mean(dim=1)
        else:
            historical_condition = torch.zeros_like(target_condition)

        condition = (
            time_condition + target_condition + historical_condition
        )

        for block in self.blocks:
            patches = block(patches, condition)

        patches = self.final_norm(patches[:, -1])

        output = self.output_projection(patches)
        output = output.reshape(
            batch, patch_height, patch_width,
            channels, self.patch_size, self.patch_size,
        )
        output = output.permute(0, 3, 1, 4, 2, 5)
        return output.reshape(batch, channels, height, width)

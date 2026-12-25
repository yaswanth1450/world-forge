"""Per-channel normalization for precomputed VPT latent tensors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from worldforge.latent_index import LatentEpisode


class LatentNormalizer:
    """Normalize latent tensors along their channel dimension (-3)."""

    def __init__(
        self,
        mean: torch.Tensor | list[float],
        std: torch.Tensor | list[float],
    ) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32).flatten()
        self.std = torch.as_tensor(std, dtype=torch.float32).flatten()

        if self.mean.numel() == 0 or self.mean.shape != self.std.shape:
            raise ValueError("mean and std must have the same non-empty shape")
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all():
            raise ValueError("Latent statistics must be finite")
        if (self.std <= 0).any():
            raise ValueError("Latent standard deviations must be positive")

    def _statistics_for(self, tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if tensor.ndim < 3:
            raise ValueError("Latents must have at least 3 dimensions (C,H,W)")
        if tensor.shape[-3] != self.mean.numel():
            raise ValueError(
                f"Expected {self.mean.numel()} latent channels, got {tensor.shape[-3]}"
            )
        mean = self.mean.to(device=tensor.device, dtype=tensor.dtype)
        std = self.std.to(device=tensor.device, dtype=tensor.dtype)
        shape = [1] * tensor.ndim
        shape[-3] = self.mean.numel()
        return mean.reshape(shape), std.reshape(shape)

    def normalize(self, latents: torch.Tensor) -> torch.Tensor:
        mean, std = self._statistics_for(latents)
        return (latents - mean) / std

    def denormalize(self, latents: torch.Tensor) -> torch.Tensor:
        mean, std = self._statistics_for(latents)
        return latents * std + mean

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "channel_dimension": -3,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "LatentNormalizer":
        return cls(state["mean"], state["std"])

    @classmethod
    def load(cls, path: str | Path) -> "LatentNormalizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state_dict(payload)


def compute_latent_stats(
    episodes: list[LatentEpisode],
) -> dict[str, Any]:
    """Compute population statistics with streaming float64 accumulation."""
    if not episodes:
        raise ValueError("At least one training episode is required")

    count = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    expected_shape: tuple[int, int, int] | None = None

    for episode in episodes:
        episode_shape = (
            episode.latent_channels,
            episode.latent_height,
            episode.latent_width,
        )
        if expected_shape is None:
            expected_shape = episode_shape
        elif episode_shape != expected_shape:
            raise ValueError("Latent shapes differ between training episodes")

        for path in episode.latent_files:
            array = np.load(path, allow_pickle=False)
            expected = (
                episode.latent_channels,
                1,
                episode.latent_height,
                episode.latent_width,
            )
            if array.shape != expected:
                raise ValueError(f"Invalid latent shape in {path}: {array.shape}")
            if array.dtype not in (np.float16, np.float32):
                raise ValueError(f"Unsupported latent dtype in {path}: {array.dtype}")
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite latent values in {path}")

            values = array[:, 0].astype(np.float64, copy=False).reshape(
                episode.latent_channels, -1
            )
            batch_count = values.shape[1]
            batch_mean = values.mean(axis=1)
            centered = values - batch_mean[:, None]
            batch_m2 = np.sum(centered * centered, axis=1)

            if mean is None:
                mean = batch_mean
                m2 = batch_m2
                count = batch_count
            else:
                delta = batch_mean - mean
                combined = count + batch_count
                mean = mean + delta * (batch_count / combined)
                m2 = (
                    m2
                    + batch_m2
                    + delta * delta * (count * batch_count / combined)
                )
                count = combined

    if mean is None or m2 is None or expected_shape is None or count == 0:
        raise ValueError("No latent values were processed")

    variance = np.maximum(m2 / count, 0.0)
    std = np.sqrt(variance)
    std = np.where(std > 1e-12, std, 1.0)

    return {
        "format_version": 1,
        "split": "train",
        "episode_ids": [episode.episode_id for episode in episodes],
        "latent_shape": list(expected_shape),
        "count_per_channel": count,
        "variance_convention": "population (ddof=0)",
        "mean": mean.tolist(),
        "std": std.tolist(),
    }

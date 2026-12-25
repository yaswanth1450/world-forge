"""Training utilities for action-conditioned latent diffusion."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from worldforge.dit import ActionConditionedDiT
from worldforge.latent_dataset import LatentSequenceDataset
from worldforge.latent_index import manifest_episode_id
from worldforge.latent_normalization import LatentNormalizer


class ActionNormalizer:
    """Standardize mouse deltas while preserving keyboard action values."""

    def __init__(
        self,
        mouse_mean: torch.Tensor | list[float],
        mouse_std: torch.Tensor | list[float],
    ) -> None:
        mean = torch.as_tensor(mouse_mean, dtype=torch.float32).flatten()
        std = torch.as_tensor(mouse_std, dtype=torch.float32).flatten()

        if mean.shape != (2,) or std.shape != (2,):
            raise ValueError("mouse_mean and mouse_std must each contain 2 values")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("Normalizer statistics must be finite")
        if (std <= 0).any():
            raise ValueError("mouse_std values must be positive")

        self.mouse_mean = mean
        self.mouse_std = std

    @classmethod
    def fit(cls, dataset: LatentSequenceDataset) -> "ActionNormalizer":
        """Fit on valid aggregated transitions from the supplied dataset."""
        valid_actions = []

        for episode in dataset.episodes:
            actions = episode["actions"]
            valid = torch.as_tensor(episode["valid"], dtype=torch.bool)

            if actions.ndim != 2 or actions.shape[1] < 2:
                raise ValueError("Episode actions must have at least 2 dimensions")
            if valid.shape != (actions.shape[0],):
                raise ValueError("Episode validity mask does not match actions")

            selected = actions[valid]
            if selected.numel():
                valid_actions.append(selected[:, :2])

        if not valid_actions:
            raise ValueError("No valid training actions available for normalization")

        mouse = torch.cat(valid_actions, dim=0).float()
        if not torch.isfinite(mouse).all():
            raise ValueError("Training mouse actions contain non-finite values")

        mean = mouse.mean(dim=0)
        std = mouse.std(dim=0, unbiased=False)
        std = torch.where(std > 1e-8, std, torch.ones_like(std))
        return cls(mean, std)

    def normalize(self, actions: torch.Tensor) -> torch.Tensor:
        """Normalize mouse dimensions 0 and 1; preserve remaining dimensions."""
        if actions.ndim < 1 or actions.shape[-1] < 2:
            raise ValueError("Actions must have at least 2 dimensions")

        result = actions.clone()
        mean = self.mouse_mean.to(device=actions.device, dtype=actions.dtype)
        std = self.mouse_std.to(device=actions.device, dtype=actions.dtype)
        result[..., :2] = (result[..., :2] - mean) / std
        return result

    def state_dict(self) -> dict[str, Any]:
        return {
            "mouse_mean": self.mouse_mean.tolist(),
            "mouse_std": self.mouse_std.tolist(),
            "normalized_dimensions": [0, 1],
            "unchanged_dimensions": "2 onward",
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "ActionNormalizer":
        return cls(state["mouse_mean"], state["mouse_std"])


def load_split_episode_ids(splits_path: str | Path, split_name: str) -> list[str]:
    path = Path(splits_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if split_name not in {"train", "validation", "test"}:
        raise ValueError("split_name must be train, validation, or test")
    try:
        rows = payload["splits"][split_name]
        ids = [row["id"] for row in rows]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Invalid split manifest: {path}") from exc
    if not ids or any(not isinstance(x, str) or not x for x in ids):
        raise ValueError(f"Split {split_name!r} is empty or has invalid IDs")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Split {split_name!r} contains duplicate IDs")
    return ids


def available_latent_episode_ids(
    manifest_path: str | Path,
    latent_root: str | Path,
) -> set[str]:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("episodes"), list):
        raise ValueError("Manifest must contain an episodes list")

    root = Path(latent_root)
    available = set()

    for item in manifest["episodes"]:
        if not isinstance(item, dict):
            raise ValueError("Manifest episode entries must be objects")

        episode_id = manifest_episode_id(item)
        composite_metadata = root / episode_id / "metadata.json"
        legacy_metadata = root / item["episode"] / "metadata.json"

        if composite_metadata.is_file():
            available.add(episode_id)
            continue

        if legacy_metadata.is_file():
            try:
                metadata = json.loads(
                    legacy_metadata.read_text(encoding="utf-8")
                )
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError(
                    f"Invalid latent metadata for {episode_id}"
                ) from exc

            source_video = metadata.get("source_video", "")
            expected_suffix = (
                f"/{item.get('group')}/videos/{item.get('chunk')}/"
                f"observation.images/{item['episode']}.mp4"
            )

            if isinstance(source_video, str) and source_video.endswith(
                expected_suffix
            ):
                available.add(episode_id)

    return available


def create_split_datasets(
    manifest_path: str | Path,
    splits_path: str | Path,
    latent_root: str | Path,
    history_length: int = 4,
    exclude_gui: bool = True,
):
    train_ids = set(load_split_episode_ids(splits_path, "train"))
    val_ids = set(load_split_episode_ids(splits_path, "validation"))

    if train_ids & val_ids:
        raise ValueError("Train and validation episode splits overlap")

    available = available_latent_episode_ids(manifest_path, latent_root)
    train_available = sorted(train_ids & available)
    val_available = sorted(val_ids & available)

    if not train_available:
        raise ValueError("No training-split episodes have encoded latents")
    if not val_available:
        raise ValueError("No validation-split episodes have encoded latents")

    common = dict(
        manifest_path=manifest_path,
        latent_root=latent_root,
        history_length=history_length,
        exclude_gui=exclude_gui,
    )

    return (
        LatentSequenceDataset(**common, episode_names=train_available),
        LatentSequenceDataset(**common, episode_names=val_available),
    )


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device):
    return {
        key: value.to(device=device, dtype=torch.float32, non_blocking=True)
        for key, value in batch.items()
    }


def diffusion_loss(
    model: ActionConditionedDiT,
    batch: dict[str, torch.Tensor],
    noise_steps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> torch.Tensor:
    if noise_steps < 2:
        raise ValueError("noise_steps must be >= 2")
    if not 0 < beta_start < beta_end < 1:
        raise ValueError("Require 0 < beta_start < beta_end < 1")

    target = batch["target_latent"]
    size = target.shape[0]
    betas = torch.linspace(beta_start, beta_end, noise_steps, device=target.device)
    alpha_bars = torch.cumprod(1.0 - betas, dim=0)
    timestep = torch.randint(0, noise_steps, (size,), device=target.device)
    noise = torch.randn_like(target)
    alpha = alpha_bars[timestep].view(size, 1, 1, 1)
    noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise

    predicted = model(
        noisy,
        timestep.float() / (noise_steps - 1),
        batch["history_latents"],
        batch["history_actions"],
        batch["target_action"],
    )
    return F.mse_loss(predicted.float(), noise.float())


def _run_epoch(
    model,
    loader,
    optimizer,
    device,
    noise_steps,
    grad_clip,
    action_normalizer: ActionNormalizer | None = None,
    max_batches: int | None = None,
    latent_normalizer: LatentNormalizer | None = None,
    history_noise_std: float = 0.01,
) -> float:
    if not math.isfinite(history_noise_std) or history_noise_std < 0:
        raise ValueError("history_noise_std must be finite and non-negative")

    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    context = torch.enable_grad if training else torch.no_grad

    with context():
        for index, raw in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break

            batch = _move_batch(raw, device)

            if latent_normalizer is not None:
                batch["history_latents"] = latent_normalizer.normalize(
                    batch["history_latents"]
                )
                batch["target_latent"] = latent_normalizer.normalize(
                    batch["target_latent"]
                )

            # Augment only normalized historical latents during training.
            # Target latents and validation inputs remain untouched.
            if training and history_noise_std > 0:
                batch["history_latents"] = (
                    batch["history_latents"]
                    + torch.randn_like(batch["history_latents"]) * history_noise_std
                )

            if action_normalizer is not None:
                batch["history_actions"] = action_normalizer.normalize(
                    batch["history_actions"]
                )
                batch["target_action"] = action_normalizer.normalize(
                    batch["target_action"]
                )

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss = diffusion_loss(model, batch, noise_steps)

            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite diffusion loss")

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            n = batch["target_latent"].shape[0]
            total += float(loss.detach()) * n
            count += n

    if not count:
        raise ValueError("No batches were processed")

    return total / count


def train(
    manifest_path: str | Path,
    splits_path: str | Path,
    latent_root: str | Path,
    output_dir: str | Path,
    epochs: int = 5,
    batch_size: int = 1,
    learning_rate: float = 1e-4,
    history_length: int = 4,
    noise_steps: int = 1000,
    workers: int = 0,
    seed: int = 42,
    exclude_gui: bool = True,
    max_train_batches: int | None = None,
    latent_stats_path: str | Path = "data/processed/vpt/latent_stats.json",
    history_noise_std: float = 0.01,
) -> dict[str, Any]:
    if not math.isfinite(history_noise_std) or history_noise_std < 0:
        raise ValueError("history_noise_std must be finite and non-negative")
    if epochs < 1 or batch_size < 1 or workers < 0:
        raise ValueError("epochs/batch_size must be positive; workers non-negative")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if max_train_batches is not None and max_train_batches < 1:
        raise ValueError("max_train_batches must be positive")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_ids = set(load_split_episode_ids(splits_path, "train"))
    latent_stats_path = Path(latent_stats_path)
    if not latent_stats_path.is_file():
        raise FileNotFoundError(
            f"Latent statistics not found: {latent_stats_path}. "
            "Run scripts/compute_latent_stats.py first."
        )

    stats_payload = json.loads(latent_stats_path.read_text(encoding="utf-8"))
    if stats_payload.get("split") != "train":
        raise ValueError("Latent statistics must be computed from the train split")
    if set(stats_payload.get("episode_ids", [])) != train_ids:
        raise ValueError(
            "Latent statistics episode IDs do not match the current training split"
        )

    latent_normalizer = LatentNormalizer.from_state_dict(stats_payload)

    train_data, val_data = create_split_datasets(
        manifest_path,
        splits_path,
        latent_root,
        history_length,
        exclude_gui,
    )

    action_normalizer = ActionNormalizer.fit(train_data)

    sample = train_data[0]
    channels, height, width = sample["target_latent"].shape
    if latent_normalizer.mean.numel() != channels:
        raise ValueError(
            f"Latent statistics have {latent_normalizer.mean.numel()} channels; "
            f"dataset has {channels}"
        )

    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = ActionConditionedDiT(
        latent_channels=channels,
        action_dim=sample["target_action"].numel(),
        history_length=history_length,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(
            model,
            train_loader,
            optimizer,
            device,
            noise_steps,
            1.0,
            action_normalizer,
            max_train_batches,
            latent_normalizer,
            history_noise_std=history_noise_std,
        )

        val_loss = _run_epoch(
            model,
            val_loader,
            None,
            device,
            noise_steps,
            1.0,
            action_normalizer,
            latent_normalizer=latent_normalizer,
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
        })

        if val_loss < best:
            best = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_config": {
                        "latent_channels": channels,
                        "action_dim": sample["target_action"].numel(),
                        "history_length": history_length,
                    },
                    "action_normalizer": action_normalizer.state_dict(),
                    "latent_normalizer": latent_normalizer.state_dict(),
                    "history_noise_std": history_noise_std,
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "validation_loss": val_loss,
                    "seed": seed,
                },
                out / "best.pt",
            )

        (out / "history.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )

        print(
            f"epoch={epoch} train_loss={train_loss:.6f} "
            f"validation_loss={val_loss:.6f}"
        )

    return {
        "best_validation_loss": best,
        "epochs": epochs,
        "train_samples": len(train_data),
        "validation_samples": len(val_data),
        "checkpoint": str(out / "best.pt"),
        "device": str(device),
        "latent_shape": [channels, height, width],
        "latent_stats": str(latent_stats_path),
        "history_noise_std": history_noise_std,
    }

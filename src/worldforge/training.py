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


def available_latent_episode_ids(manifest_path: str | Path, latent_root: str | Path) -> set[str]:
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


def create_split_datasets(manifest_path: str | Path, splits_path: str | Path,
                          latent_root: str | Path, history_length: int = 4,
                          exclude_gui: bool = True):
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
    common = dict(manifest_path=manifest_path, latent_root=latent_root,
                  history_length=history_length, exclude_gui=exclude_gui)
    return (
        LatentSequenceDataset(**common, episode_names=train_available),
        LatentSequenceDataset(**common, episode_names=val_available),
    )


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device):
    return {k: v.to(device=device, dtype=torch.float32, non_blocking=True)
            for k, v in batch.items()}


def diffusion_loss(model: ActionConditionedDiT, batch: dict[str, torch.Tensor],
                   noise_steps: int = 1000, beta_start: float = 1e-4,
                   beta_end: float = 2e-2) -> torch.Tensor:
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
    predicted = model(noisy, timestep.float() / (noise_steps - 1),
                      batch["history_latents"], batch["history_actions"],
                      batch["target_action"])
    return F.mse_loss(predicted.float(), noise.float())


def _run_epoch(model, loader, optimizer, device, noise_steps, grad_clip,
               max_batches: int | None = None) -> float:
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    context = torch.enable_grad if training else torch.no_grad
    with context():
        for index, raw in enumerate(loader):
            if max_batches is not None and index >= max_batches:
                break
            batch = _move_batch(raw, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16,
                                enabled=device.type == "cuda"):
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


def train(manifest_path: str | Path, splits_path: str | Path,
          latent_root: str | Path, output_dir: str | Path, epochs: int = 5,
          batch_size: int = 1, learning_rate: float = 1e-4,
          history_length: int = 4, noise_steps: int = 1000,
          workers: int = 0, seed: int = 42, exclude_gui: bool = True,
          max_train_batches: int | None = None) -> dict[str, Any]:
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
    train_data, val_data = create_split_datasets(
        manifest_path, splits_path, latent_root, history_length, exclude_gui)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True,
                              num_workers=workers,
                              pin_memory=torch.cuda.is_available())
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False,
                            num_workers=workers,
                            pin_memory=torch.cuda.is_available())
    sample = train_data[0]
    channels, height, width = sample["target_latent"].shape
    model = ActionConditionedDiT(
        latent_channels=channels, action_dim=sample["target_action"].numel(),
        history_length=history_length)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = _run_epoch(model, train_loader, optimizer, device,
                                noise_steps, 1.0, max_train_batches)
        val_loss = _run_epoch(model, val_loader, None, device, noise_steps, 1.0)
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "validation_loss": val_loss})
        if val_loss < best:
            best = val_loss
            torch.save({"model": model.state_dict(),
                        "model_config": {"latent_channels": channels,
                                         "action_dim": sample["target_action"].numel(),
                                         "history_length": history_length},
                        "epoch": epoch, "train_loss": train_loss,
                        "validation_loss": val_loss, "seed": seed},
                       out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2),
                                           encoding="utf-8")
        print(f"epoch={epoch} train_loss={train_loss:.6f} validation_loss={val_loss:.6f}")
    return {"best_validation_loss": best, "epochs": epochs,
            "train_samples": len(train_data), "validation_samples": len(val_data),
            "checkpoint": str(out / "best.pt"), "device": str(device),
            "latent_shape": [channels, height, width]}

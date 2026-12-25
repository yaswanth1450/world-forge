#!/usr/bin/env python3
"""Diagnostic: overfit the action-conditioned DiT on 64 fixed VPT samples."""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from worldforge.dit import ActionConditionedDiT
from worldforge.latent_normalization import LatentNormalizer
from worldforge.training import (
    ActionNormalizer,
    create_split_datasets,
    diffusion_loss,
    load_split_episode_ids,
)


def main() -> None:
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_data, _ = create_split_datasets(
        "data/processed/vpt/manifest.json",
        "data/processed/vpt/splits.json",
        "data/processed/vpt/latents",
        history_length=4,
    )

    if len(train_data) < 64:
        raise RuntimeError("Training dataset contains fewer than 64 samples")

    indices = list(range(64))
    loader = DataLoader(
        Subset(train_data, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    stats_path = "data/processed/vpt/latent_stats.json"
    import json
    from pathlib import Path

    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
    train_ids = set(load_split_episode_ids(
        "data/processed/vpt/splits.json", "train"
    ))
    if stats.get("split") != "train" or set(stats.get("episode_ids", [])) != train_ids:
        raise RuntimeError("Latent statistics do not match the training split")

    latent_normalizer = LatentNormalizer.from_state_dict(stats)
    action_normalizer = ActionNormalizer.fit(train_data)

    sample = train_data[0]
    channels = sample["target_latent"].shape[0]
    action_dim = sample["target_action"].numel()

    if latent_normalizer.mean.numel() != channels:
        raise RuntimeError("Latent statistics channel count mismatch")

    model = ActionConditionedDiT(
        latent_channels=channels,
        action_dim=action_dim,
        history_length=4,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()

    print("Fixed samples: 64")
    print("Batch size: 1")
    print("Learning rate: 1e-4")
    print("Architecture: existing default ActionConditionedDiT")
    print("Noise steps: 1000")
    print("Starting overfit diagnostic...")

    losses = []
    step = 0
    max_steps = 200

    while step < max_steps:
        for raw in loader:
            if step >= max_steps:
                break

            batch = {
                key: value.to(device=device, dtype=torch.float32)
                for key, value in raw.items()
            }

            batch["history_latents"] = latent_normalizer.normalize(
                batch["history_latents"]
            )
            batch["target_latent"] = latent_normalizer.normalize(
                batch["target_latent"]
            )
            batch["history_actions"] = action_normalizer.normalize(
                batch["history_actions"]
            )
            batch["target_action"] = action_normalizer.normalize(
                batch["target_action"]
            )

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                loss = diffusion_loss(model, batch, noise_steps=1000)

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at step {step + 1}: {loss.item()}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            value = float(loss.detach())
            losses.append(value)
            step += 1

            if step == 1 or step % 10 == 0:
                recent = np.mean(losses[-10:])
                print(
                    f"step={step:03d} loss={value:.6f} "
                    f"recent_10_step_mean={recent:.6f}",
                    flush=True,
                )

    first_mean = float(np.mean(losses[:10]))
    last_mean = float(np.mean(losses[-10:]))

    print("\nOVERFIT DIAGNOSTIC SUMMARY")
    print(f"First 10-step mean: {first_mean:.6f}")
    print(f"Last 10-step mean:  {last_mean:.6f}")
    print(f"Final loss:         {losses[-1]:.6f}")
    print(f"Minimum loss:       {min(losses):.6f}")
    print(f"Steps completed:    {step}")

    if last_mean < 1.0 and last_mean < first_mean:
        print("RESULT: PASS — loss is below 1.0 and decreasing.")
    else:
        print("RESULT: FAIL — stop and diagnose before real training.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute per-channel latent statistics from the VPT training split only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from worldforge.latent_index import load_latent_index
from worldforge.training import load_split_episode_ids
from worldforge.latent_normalization import compute_latent_stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/vpt/manifest.json"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/processed/vpt/splits.json"),
    )
    parser.add_argument(
        "--latent-root",
        type=Path,
        default=Path("data/processed/vpt/latents"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/vpt/latent_stats.json"),
    )
    args = parser.parse_args()

    train_ids = set(load_split_episode_ids(args.splits, "train"))
    episodes = load_latent_index(
        args.manifest,
        args.latent_root,
        episode_ids=train_ids,
    )
    resolved_ids = {episode.episode_id for episode in episodes}
    if resolved_ids != train_ids:
        missing = sorted(train_ids - resolved_ids)
        raise RuntimeError(f"Training episodes missing latent data: {missing}")

    stats = compute_latent_stats(episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    print(f"Training episodes: {len(episodes)}/{len(train_ids)}")
    print(f"Latent shape: {stats['latent_shape']}")
    print(f"Values per channel: {stats['count_per_channel']}")
    print(f"Statistics saved: {args.output}")
    print("Channel means:", [round(x, 6) for x in stats["mean"]])
    print("Channel stds:", [round(x, 6) for x in stats["std"]])


if __name__ == "__main__":
    main()

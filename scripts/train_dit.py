#!/usr/bin/env python3
"""Train the WorldForge action-conditioned latent DiT."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from worldforge.training import train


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
        "--latent-stats",
        type=Path,
        default=Path("data/processed/vpt/latent_stats.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/dit"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--history-length", type=int, default=4)
    parser.add_argument("--noise-steps", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-gui", action="store_true")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--history-noise-std", type=float, default=0.01)

    args = parser.parse_args()

    result = train(
        manifest_path=args.manifest,
        splits_path=args.splits,
        latent_root=args.latent_root,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        history_length=args.history_length,
        noise_steps=args.noise_steps,
        workers=args.workers,
        seed=args.seed,
        exclude_gui=not args.include_gui,
        max_train_batches=args.max_train_batches,
        latent_stats_path=args.latent_stats,
        history_noise_std=args.history_noise_std,
    )

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

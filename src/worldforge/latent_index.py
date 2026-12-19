"""Validated index for precomputed VPT Wan-VAE latent episodes."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LatentEpisode:
    name: str
    latent_dir: Path
    latent_files: tuple[Path, ...]
    source_frames: int
    latent_frames: int
    latent_channels: int
    latent_height: int
    latent_width: int
    temporal_group_size: int
    padding_frames: int
    source_fps: float

    @property
    def transition_count(self) -> int:
        """Number of real frame-to-next-frame transitions."""
        return self.source_frames - 1


def load_latent_index(
    manifest_path: str | Path,
    latent_root: str | Path | None = None,
) -> list[LatentEpisode]:
    """Load and validate latent files against a VPT episode manifest.

    The initial latent represents source frame zero. Every subsequent
    latent represents one temporal group after that initial frame.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid manifest JSON: {manifest_path}") from exc

    if not isinstance(manifest, dict) or not isinstance(
        manifest.get("episodes"), list
    ):
        raise ValueError("Manifest must contain an episodes list")

    root = Path(latent_root) if latent_root is not None else (
        manifest_path.parent / "latents"
    )

    result: list[LatentEpisode] = []
    seen: set[str] = set()

    for item in manifest["episodes"]:
        if not isinstance(item, dict):
            raise ValueError("Each manifest episode must be an object")

        name = item.get("episode")
        if not isinstance(name, str) or not name:
            raise ValueError("Manifest episode has an invalid name")
        if name in seen:
            raise ValueError(f"Duplicate episode: {name}")
        seen.add(name)

        source_frames = item.get("frame_count")
        if (
            isinstance(source_frames, bool)
            or not isinstance(source_frames, int)
            or source_frames < 2
        ):
            raise ValueError(f"Invalid frame_count for {name}")

        episode_dir = root / name
        metadata_path = episode_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid metadata for {name}") from exc

        group_size = metadata.get("temporal_group_size")
        if (
            isinstance(group_size, bool)
            or not isinstance(group_size, int)
            or group_size < 1
        ):
            raise ValueError(f"Invalid temporal_group_size for {name}")

        expected_latents = 1 + math.ceil(
            (source_frames - 1) / group_size
        )
        expected_padding = (
            (expected_latents - 1) * group_size - (source_frames - 1)
        )

        checks = {
            "source_frames": source_frames,
            "latent_frames": expected_latents,
            "padding_frames": expected_padding,
        }
        for key, expected in checks.items():
            if metadata.get(key) != expected:
                raise ValueError(
                    f"{name}: metadata {key}={metadata.get(key)!r}, "
                    f"expected {expected}"
                )

        channels = metadata.get("latent_channels")
        height = metadata.get("latent_height")
        width = metadata.get("latent_width")
        fps = metadata.get("source_fps")

        for key, value in (
            ("latent_channels", channels),
            ("latent_height", height),
            ("latent_width", width),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name}: invalid {key}")

        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(fps)
            or fps <= 0
        ):
            raise ValueError(f"{name}: invalid source_fps")

        files = tuple(
            episode_dir / f"latent_{index:06d}.npy"
            for index in range(expected_latents)
        )

        missing = [path for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"{name}: missing {len(missing)} latent files; "
                f"first missing: {missing[0]}"
            )

        actual_files = sorted(episode_dir.glob("latent_*.npy"))
        if len(actual_files) != expected_latents:
            raise ValueError(
                f"{name}: found {len(actual_files)} latent files, "
                f"expected {expected_latents}"
            )

        result.append(
            LatentEpisode(
                name=name,
                latent_dir=episode_dir,
                latent_files=files,
                source_frames=source_frames,
                latent_frames=expected_latents,
                latent_channels=channels,
                latent_height=height,
                latent_width=width,
                temporal_group_size=group_size,
                padding_frames=expected_padding,
                source_fps=float(fps),
            )
        )

    if not result:
        raise ValueError("Manifest contains no episodes")

    return result

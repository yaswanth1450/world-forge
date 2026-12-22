#!/usr/bin/env python3
"""Download and validate the audited VPT Minecraft episode pairs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, hf_hub_download


REPO_ID = "yunncheng/gamewam-minecraft"
REVISION = "80c60ccbc8761131f5b89fb0c1a4dda9614d690f"
MIRROR_ROOT = Path("data/raw/vpt/hf_mirror")

AUDITED_EPISODES = (
    ("10xx", "chunk-000", "episode_000002"),
    ("10xx", "chunk-000", "episode_000334"),
    ("10xx", "chunk-000", "episode_000667"),
    ("10xx", "chunk-000", "episode_000999"),
    ("6xx", "chunk-000", "episode_000000"),
    ("6xx", "chunk-000", "episode_000600"),
    ("6xx", "chunk-001", "episode_001199"),
    ("6xx", "chunk-001", "episode_001799"),
    ("7xx", "chunk-000", "episode_000000"),
    ("7xx", "chunk-000", "episode_000200"),
    ("7xx", "chunk-000", "episode_000399"),
    ("7xx", "chunk-000", "episode_000599"),
    ("8xx", "chunk-000", "episode_000000"),
    ("8xx", "chunk-000", "episode_000200"),
    ("8xx", "chunk-000", "episode_000399"),
    ("8xx", "chunk-000", "episode_000599"),
    ("9xx", "chunk-000", "episode_000000"),
    ("9xx", "chunk-000", "episode_000300"),
    ("9xx", "chunk-000", "episode_000599"),
    ("9xx", "chunk-000", "episode_000899"),
)

# Existing local episodes are included in the final 22-episode validation.
EXISTING_EPISODES = (
    ("10xx", "chunk-000", "episode_000000"),
    ("10xx", "chunk-000", "episode_000001"),
)


@dataclass(frozen=True)
class EpisodePair:
    group: str
    chunk: str
    episode: str
    parquet_size: int
    video_size: int

    @property
    def episode_id(self) -> str:
        return f"{self.group}__{self.chunk}__{self.episode}"

    @property
    def parquet_path(self) -> str:
        return (
            f"vpt_contractor/{self.group}/data/"
            f"{self.chunk}/{self.episode}.parquet"
        )

    @property
    def video_path(self) -> str:
        return (
            f"vpt_contractor/{self.group}/videos/"
            f"{self.chunk}/observation.images/{self.episode}.mp4"
        )


def selected_keys() -> tuple[tuple[str, str, str], ...]:
    return AUDITED_EPISODES + EXISTING_EPISODES


def build_pairs(remote_sizes: dict[str, int]) -> list[EpisodePair]:
    """Build pairs using file sizes reported by the pinned HF revision."""
    pairs = []

    for group, chunk, episode in selected_keys():
        pair = EpisodePair(
            group=group,
            chunk=chunk,
            episode=episode,
            parquet_size=remote_sizes[
                f"vpt_contractor/{group}/data/{chunk}/{episode}.parquet"
            ],
            video_size=remote_sizes[
                f"vpt_contractor/{group}/videos/{chunk}/"
                f"observation.images/{episode}.mp4"
            ],
        )
        pairs.append(pair)

    return pairs


def fetch_remote_sizes(api: HfApi) -> dict[str, int]:
    """Read file sizes from the immutable repository revision."""
    sizes: dict[str, int] = {}

    entries = api.list_repo_tree(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        recursive=True,
    )

    wanted = {
        path
        for group, chunk, episode in selected_keys()
        for path in (
            f"vpt_contractor/{group}/data/{chunk}/{episode}.parquet",
            f"vpt_contractor/{group}/videos/{chunk}/"
            f"observation.images/{episode}.mp4",
        )
    }

    for entry in entries:
        if entry.path in wanted:
            sizes[entry.path] = entry.size

    missing = sorted(wanted - sizes.keys())
    if missing:
        raise RuntimeError(
            f"Repository metadata is missing {len(missing)} files: {missing}"
        )

    return sizes


def validate_pairs(
    pairs: Iterable[EpisodePair],
    mirror_root: Path,
) -> list[dict[str, object]]:
    """Validate files, expected sizes, pairing and episode identities."""
    pair_list = list(pairs)
    ids = [pair.episode_id for pair in pair_list]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate composite episode IDs detected")

    bare_names = [pair.episode for pair in pair_list]
    collisions = {
        name: count for name, count in Counter(bare_names).items()
        if count > 1
    }

    rows = []
    errors = []

    for pair in pair_list:
        parquet = mirror_root / pair.parquet_path
        video = mirror_root / pair.video_path

        parquet_actual = parquet.stat().st_size if parquet.is_file() else None
        video_actual = video.stat().st_size if video.is_file() else None

        parquet_ok = parquet_actual == pair.parquet_size
        video_ok = video_actual == pair.video_size

        if not parquet_ok:
            errors.append(
                f"{pair.episode_id}: parquet size "
                f"{parquet_actual}, expected {pair.parquet_size}"
            )
        if not video_ok:
            errors.append(
                f"{pair.episode_id}: video size "
                f"{video_actual}, expected {pair.video_size}"
            )

        rows.append({
            "id": pair.episode_id,
            "parquet": parquet_actual,
            "video": video_actual,
            "ok": parquet_ok and video_ok,
        })

    if errors:
        raise ValueError("Validation failed:\n" + "\n".join(errors))

    print("\nValidation summary")
    print("-" * 105)
    print(f"{'Composite ID':48} {'Parquet':>14} {'MP4':>14} {'Status':>10}")
    print("-" * 105)
    for row in rows:
        print(
            f"{row['id']:48} "
            f"{row['parquet']:>14,} "
            f"{row['video']:>14,} "
            f"{'PASS':>10}"
        )
    print("-" * 105)
    print(f"Episodes validated: {len(rows)}")
    print(f"Unique composite IDs: {len(set(ids))}")
    print(f"Bare-name collision groups: {len(collisions)}")
    if collisions:
        print("Repeated bare names (safe because IDs are composite):")
        for name, count in sorted(collisions.items()):
            print(f"  {name}: {count} occurrences")

    return rows


def download_file(
    *,
    filename: str,
    expected_size: int,
    mirror_root: Path,
) -> Path:
    """Download one file, skipping an existing correct-sized file."""
    target = mirror_root / filename

    if target.is_file() and target.stat().st_size == expected_size:
        print(f"SKIP  {filename} (size already verified)")
        return target

    if target.exists():
        if not target.is_file():
            raise RuntimeError(f"Expected a file but found another type: {target}")
        print(f"RETRY {filename} (existing size is incorrect)")
        target.unlink()

    target.parent.mkdir(parents=True, exist_ok=True)

    downloaded = Path(hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        repo_type="dataset",
        revision=REVISION,
        local_dir=mirror_root,
        force_download=True,
    ))

    if not downloaded.is_file():
        raise RuntimeError(f"Download did not create expected file: {downloaded}")

    actual_size = downloaded.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {filename}: "
            f"got {actual_size}, expected {expected_size}"
        )

    print(f"DONE  {filename} ({actual_size:,} bytes)")
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate all 22 local episodes without downloading.",
    )
    args = parser.parse_args()

    api = HfApi()
    print(f"Repository: {REPO_ID}")
    print(f"Pinned revision: {REVISION}")
    print("Fetching repository file metadata...")

    remote_sizes = fetch_remote_sizes(api)
    pairs = build_pairs(remote_sizes)

    if not args.validate_only:
        files = [
            (path, remote_sizes[path])
            for pair in pairs[:len(AUDITED_EPISODES)]
            for path in (pair.parquet_path, pair.video_path)
        ]

        total = len(files)
        print(f"\nDownloading {len(AUDITED_EPISODES)} audited pairs ({total} files)")
        for index, (filename, expected_size) in enumerate(files, start=1):
            print(f"\n[{index}/{total}]")
            download_file(
                filename=filename,
                expected_size=expected_size,
                mirror_root=MIRROR_ROOT,
            )

    print("\nChecking all 22 episodes, including the two existing local episodes...")
    validate_pairs(pairs, MIRROR_ROOT)


if __name__ == "__main__":
    main()

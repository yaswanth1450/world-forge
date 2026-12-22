#!/usr/bin/env python3
"""Audit VPT parquet/video pairs and select spread-out new episodes."""

from __future__ import annotations

import re
from collections import defaultdict

from huggingface_hub import HfApi

REPO_ID = "yunncheng/gamewam-minecraft"
REPO_TYPE = "dataset"
CANDIDATES_PER_GROUP = 4

# Already downloaded and encoded locally. Never select these again.
EXCLUDED_KEYS = {
    ("10xx", "chunk-000", "episode_000000"),
    ("10xx", "chunk-000", "episode_000001"),
}

PARQUET_RE = re.compile(
    r"^vpt_contractor/(?P<group>[^/]+)/data/"
    r"(?P<chunk>chunk-\d+)/(?P<episode>episode_\d+)\.parquet$"
)
VIDEO_RE = re.compile(
    r"^vpt_contractor/(?P<group>[^/]+)/videos/"
    r"(?P<chunk>chunk-\d+)/observation\.images/"
    r"(?P<episode>episode_\d+)\.mp4$"
)


def evenly_spaced(items: list, count: int) -> list:
    if len(items) <= count:
        return items
    if count == 1:
        return [items[len(items) // 2]]
    indices = [
        round(i * (len(items) - 1) / (count - 1))
        for i in range(count)
    ]
    return [items[index] for index in indices]


def main() -> None:
    api = HfApi()
    print(f"Repository: {REPO_ID}")
    print("Mode: metadata only; no downloads or encoding")

    entries = api.list_repo_tree(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        recursive=True,
    )

    sizes = {
        entry.path: getattr(entry, "size", None)
        for entry in entries
        if hasattr(entry, "path")
    }

    parquet_by_key = {}
    video_by_key = {}
    duplicate_parquet = set()
    duplicate_video = set()

    for path in sizes:
        match = PARQUET_RE.fullmatch(path)
        if match:
            key = (match["group"], match["chunk"], match["episode"])
            if key in parquet_by_key:
                duplicate_parquet.add(key)
            else:
                parquet_by_key[key] = path

        match = VIDEO_RE.fullmatch(path)
        if match:
            key = (match["group"], match["chunk"], match["episode"])
            if key in video_by_key:
                duplicate_video.add(key)
            else:
                video_by_key[key] = path

    parquet_keys = set(parquet_by_key)
    video_keys = set(video_by_key)
    matched = sorted(parquet_keys & video_keys)
    parquet_only = sorted(parquet_keys - video_keys)
    video_only = sorted(video_keys - parquet_keys)

    by_group = defaultdict(list)
    for key in matched:
        if key not in EXCLUDED_KEYS:
            by_group[key[0]].append(key)

    print("\n=== PAIRING AUDIT ===")
    print(f"Unique parquet keys: {len(parquet_keys)}")
    print(f"Unique video keys: {len(video_keys)}")
    print(f"Exact matched pairs: {len(matched)}")
    print(f"Parquet without pair: {len(parquet_only)}")
    print(f"Video without pair: {len(video_only)}")
    print(f"Duplicate parquet keys: {len(duplicate_parquet)}")
    print(f"Duplicate video keys: {len(duplicate_video)}")
    print(f"Excluded existing local episodes: {len(EXCLUDED_KEYS)}")

    print("\n=== AVAILABLE PAIRS BY GROUP (AFTER EXCLUSION) ===")
    for group in sorted(by_group):
        print(f"{group}: {len(by_group[group])}")

    selected = []
    for group in sorted(by_group):
        group_keys = sorted(
            by_group[group],
            key=lambda key: (key[1], key[2]),
        )
        selected.extend(
            evenly_spaced(group_keys, CANDIDATES_PER_GROUP)
        )

    print("\n=== NEW CANDIDATES ===")
    total_parquet = 0
    total_video = 0
    missing_sizes = []

    for index, key in enumerate(selected, start=1):
        parquet_path = parquet_by_key[key]
        video_path = video_by_key[key]
        parquet_size = sizes.get(parquet_path)
        video_size = sizes.get(video_path)

        print(
            f"\n[{index:02d}] group={key[0]} "
            f"chunk={key[1]} episode={key[2]}"
        )
        print(f"  PARQUET {parquet_size:,} bytes: {parquet_path}"
              if parquet_size is not None
              else f"  PARQUET SIZE UNAVAILABLE: {parquet_path}")
        print(f"  MP4     {video_size:,} bytes: {video_path}"
              if video_size is not None
              else f"  MP4 SIZE UNAVAILABLE: {video_path}")

        if parquet_size is None:
            missing_sizes.append(parquet_path)
        else:
            total_parquet += parquet_size

        if video_size is None:
            missing_sizes.append(video_path)
        else:
            total_video += video_size

    print("\n=== TOTALS ===")
    print(f"Candidate pairs: {len(selected)}")
    print(f"Parquet: {total_parquet:,} bytes")
    print(f"MP4: {total_video:,} bytes")
    print(f"Combined: {total_parquet + total_video:,} bytes")
    print(f"Missing size metadata: {len(missing_sizes)}")

    if missing_sizes:
        for path in missing_sizes:
            print(f"  SIZE UNAVAILABLE: {path}")

    if parquet_only:
        print("\nUnmatched parquet keys:", parquet_only[:10])
    if video_only:
        print("\nUnmatched video keys:", video_only[:10])

    if len(selected) != 20:
        print("\nWARNING: Expected 20 candidates; review selection.")
    if set(selected) & EXCLUDED_KEYS:
        print("\nERROR: An excluded episode was selected.")

    print("\nNo files were downloaded or encoded.")


if __name__ == "__main__":
    main()

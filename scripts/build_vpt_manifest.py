#!/usr/bin/env python3
"""Build a non-destructive, episode-level VPT dataset manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


DEFAULT_ROOT = Path("data/raw/vpt/hf_mirror/vpt_contractor")
DEFAULT_OUTPUT = Path("data/processed/vpt/manifest.json")


def discover_episodes(root: Path) -> list[tuple[str, str, Path, Path]]:
    """Discover Parquet/video pairs under a dataset root or group root."""
    if not root.is_dir():
        raise FileNotFoundError(root)

    candidates = sorted(root.glob("*/data/chunk-*/*.parquet"))
    if not candidates:
        candidates = sorted(root.glob("data/chunk-*/*.parquet"))

    discovered = []
    seen: set[tuple[str, str, str]] = set()

    for parquet_path in candidates:
        chunk = parquet_path.parent.name
        group_root = parquet_path.parents[2]
        group = group_root.name
        episode = parquet_path.stem

        key = (group, chunk, episode)
        if key in seen:
            raise ValueError(f"Duplicate episode identity: {key}")
        seen.add(key)

        video_path = (
            group_root
            / "videos"
            / chunk
            / "observation.images"
            / f"{episode}.mp4"
        )
        discovered.append((group, chunk, parquet_path, video_path))

    if not discovered:
        raise FileNotFoundError(f"No Parquet episodes under {root}")

    return discovered


def validate_video(video_path: Path, expected_frames: int) -> int:
    """Decode the complete video and verify its frame count."""
    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if reported_frames != expected_frames:
            raise ValueError(
                f"Reported video frame count mismatch for {video_path}: "
                f"expected {expected_frames}, got {reported_frames}"
            )

        decoded_frames = 0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            decoded_frames += 1

        if decoded_frames != expected_frames:
            raise ValueError(
                f"Decoded video frame count mismatch for {video_path}: "
                f"expected {expected_frames}, got {decoded_frames}"
            )

        return decoded_frames
    finally:
        capture.release()


def load_episode(parquet_path: Path, video_path: Path) -> dict:
    table = pq.read_table(parquet_path)
    data = table.to_pydict()

    actions = np.asarray(data["action"], dtype=np.float32)
    states = np.asarray(data["observation.state"], dtype=np.float32)
    validity = np.asarray(
        data["observation.state_field_valid"], dtype=bool
    )
    timestamps = np.asarray(
        data["timestamp"], dtype=np.float64
    ).reshape(-1)
    frame_indices = np.asarray(
        data["frame_index"], dtype=np.int64
    ).reshape(-1)

    count = len(actions)

    if actions.shape != (count, 22):
        raise ValueError(f"Invalid action shape in {parquet_path}")
    if states.shape != (count, 6) or validity.shape != states.shape:
        raise ValueError(f"Invalid state shape in {parquet_path}")
    if timestamps.shape != (count,) or frame_indices.shape != (count,):
        raise ValueError(f"Invalid metadata length in {parquet_path}")
    if count < 2:
        raise ValueError(f"Episode too short: {parquet_path}")
    if not np.isfinite(actions).all() or not np.isfinite(states).all():
        raise ValueError(f"Non-finite values in {parquet_path}")
    if not np.isfinite(timestamps).all():
        raise ValueError(f"Non-finite timestamps: {parquet_path}")
    if not np.all(np.diff(timestamps) > 0):
        raise ValueError(f"Non-increasing timestamps: {parquet_path}")
    if len(np.unique(frame_indices)) != count:
        raise ValueError(f"Duplicate frame indices: {parquet_path}")
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    decoded_frames = validate_video(video_path, count)

    return {
        "name": parquet_path.stem,
        "parquet": str(parquet_path),
        "video": str(video_path),
        "frame_count": count,
        "decoded_video_frames": decoded_frames,
        "actions": actions,
        "states": states,
        "validity": validity,
    }


def build_episode_manifest(
    episode: dict,
    exclude_gui: bool,
    group: str,
    chunk: str,
) -> dict:
    actions = episode["actions"]
    states = episode["states"]
    validity = episode["validity"]
    count = episode["frame_count"]
    name = episode["name"]
    episode_id = f"{group}__{chunk}__{name}"

    transition_count = count - 1
    endpoint_valid = (
        validity[:-1, :2].all(axis=1)
        & validity[1:, :2].all(axis=1)
    )

    gui_closed = validity[:, 5] & (states[:, 5] == 0)
    if exclude_gui:
        gui_allowed = gui_closed[:-1] & gui_closed[1:]
    else:
        gui_allowed = np.ones(transition_count, dtype=bool)

    valid_transitions = endpoint_valid & gui_allowed
    idle = np.all(actions == 0, axis=1)
    action_counts = [
        int(np.count_nonzero(actions[:-1, dim]))
        for dim in range(actions.shape[1])
    ]

    return {
        "id": episode_id,
        "group": group,
        "chunk": chunk,
        "episode": name,
        "parquet": episode["parquet"],
        "video": episode["video"],
        "frame_count": count,
        "decoded_video_frames": episode["decoded_video_frames"],
        "transition_count": transition_count,
        "valid_transition_count": int(valid_transitions.sum()),
        "excluded_transition_count": int((~valid_transitions).sum()),
        "gui": {
            "open_frames": int(
                (validity[:, 5] & (states[:, 5] == 1)).sum()
            ),
            "unknown_frames": int((~validity[:, 5]).sum()),
        },
        "idle": {
            "frames": int(idle.sum()),
            "preserved": True,
        },
        "action_dimensions": [
            {
                "index": dim,
                "nonzero_transitions": action_counts[dim],
                "always_zero": action_counts[dim] == 0,
            }
            for dim in range(actions.shape[1])
        ],
        "transition_policy": {
            "convention": "(frame[i], action[i], frame[i+1])",
            "exclude_gui": exclude_gui,
            "require_valid_pitch_yaw_at_both_endpoints": True,
            "idle_transitions_preserved": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--exclude-gui",
        action="store_true",
        help="Exclude transitions touching GUI-open or GUI-unknown frames.",
    )
    args = parser.parse_args()

    discovered = discover_episodes(args.root)
    episodes = []

    for group, chunk, parquet_path, video_path in discovered:
        loaded = load_episode(parquet_path, video_path)
        episodes.append(
            build_episode_manifest(
                loaded,
                args.exclude_gui,
                group=group,
                chunk=chunk,
            )
        )

    ids = [item["id"] for item in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("Manifest contains duplicate composite episode IDs")

    report = {
        "dataset": "VPT Minecraft Contractor",
        "source_root": str(args.root),
        "episode_count": len(episodes),
        "split": {
            "strategy": "episode-level",
            "status": "not_requested",
            "assignments": {},
        },
        "configuration": {
            "exclude_gui": args.exclude_gui,
            "exclude_invalid_pitch_yaw_transitions": True,
            "preserve_idle": True,
            "validate_complete_video_decode": True,
            "raw_data_modified": False,
        },
        "episodes": episodes,
        "limitations": [
            "Action dimensions are not semantically verified by Parquet metadata.",
            "Visual action-to-motion alignment remains unvalidated.",
            "Dataset mentor approval is still pending.",
            "Pickup and obstacle avoidance are not represented as verified labels.",
        ],
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Manifest saved: {args.output}")
    print(f"Episodes: {len(episodes)}")
    for item in episodes:
        print(
            f"{item['id']}: {item['decoded_video_frames']} video frames; "
            f"{item['valid_transition_count']}/"
            f"{item['transition_count']} valid transitions"
        )


if __name__ == "__main__":
    main()

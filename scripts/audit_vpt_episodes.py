#!/usr/bin/env python3
"""Non-destructive quality audit for local VPT LeRobot episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


DEFAULT_ROOT = Path("data/raw/vpt/hf_mirror/vpt_contractor/10xx")
DEFAULT_OUTPUT = Path("data/processed/vpt/episode-audit.json")


def count_stretches(mask: np.ndarray) -> list[int]:
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return (ends - starts).tolist()


def inspect_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"readable": False, "error": "Could not open video"}

    metadata = {
        "readable": True,
        "reported_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }

    decoded = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        decoded += 1

    cap.release()
    metadata["decoded_frames"] = decoded
    metadata["decode_complete"] = decoded == metadata["reported_frames"]
    return metadata


def inspect_episode(parquet_path: Path, video_path: Path) -> dict:
    table = pq.read_table(parquet_path)
    data = table.to_pydict()

    actions = np.asarray(data["action"], dtype=np.float32)
    states = np.asarray(data["observation.state"], dtype=np.float32)
    valid = np.asarray(
        data["observation.state_field_valid"], dtype=bool
    )
    timestamps = np.asarray(data["timestamp"], dtype=np.float64).reshape(-1)
    frame_indices = np.asarray(data["frame_index"], dtype=np.int64).reshape(-1)

    if actions.ndim != 2 or actions.shape[1] != 22:
        raise ValueError(f"Unexpected action shape: {actions.shape}")
    if states.shape != (len(actions), 6):
        raise ValueError(f"Unexpected state shape: {states.shape}")
    if valid.shape != states.shape:
        raise ValueError(f"Unexpected validity shape: {valid.shape}")

    idle = np.all(actions == 0, axis=1)
    gui_valid = valid[:, 5]
    gui_open = gui_valid & (states[:, 5] == 1)

    idle_stretches = count_stretches(idle)
    gui_stretches = count_stretches(gui_open)
    intervals = np.diff(timestamps)

    video = inspect_video(video_path)

    return {
        "parquet": str(parquet_path),
        "video": str(video_path),
        "rows": len(actions),
        "action_shape": list(actions.shape),
        "frame_index": {
            "unique": int(len(np.unique(frame_indices))),
            "minimum": int(frame_indices.min()),
            "maximum": int(frame_indices.max()),
            "strictly_sequential": bool(
                np.array_equal(
                    frame_indices,
                    np.arange(frame_indices[0], frame_indices[0] + len(frame_indices)),
                )
            ),
        },
        "timestamps": {
            "strictly_increasing": bool(np.all(intervals > 0)),
            "median_interval_seconds": float(np.median(intervals)),
            "minimum_interval_seconds": float(intervals.min()),
            "maximum_interval_seconds": float(intervals.max()),
        },
        "state_validity": {
            "pitch_invalid": int((~valid[:, 0]).sum()),
            "yaw_invalid": int((~valid[:, 1]).sum()),
            "gui_invalid": int((~valid[:, 5]).sum()),
        },
        "gui": {
            "open_frames": int(gui_open.sum()),
            "closed_frames": int((gui_valid & ~gui_open).sum()),
            "unknown_frames": int((~gui_valid).sum()),
            "stretch_count": len(gui_stretches),
            "longest_stretch_frames": max(gui_stretches, default=0),
        },
        "idle": {
            "frames": int(idle.sum()),
            "stretch_count": len(idle_stretches),
            "longest_stretch_frames": max(idle_stretches, default=0),
            "stretches_at_least_1_second": int(
                sum(length >= 20 for length in idle_stretches)
            ),
        },
        "action_dimensions": [
            {
                "index": index,
                "nonzero": int(np.count_nonzero(actions[:, index])),
                "minimum": float(actions[:, index].min()),
                "maximum": float(actions[:, index].max()),
                "always_zero": bool(np.all(actions[:, index] == 0)),
            }
            for index in range(actions.shape[1])
        ],
        "video_integrity": video,
        "checks": {
            "row_count_matches_video": (
                video.get("decoded_frames") == len(actions)
            ),
            "timestamps_increase": bool(np.all(intervals > 0)),
            "frame_indices_unique": (
                len(np.unique(frame_indices)) == len(frame_indices)
            ),
            "pitch_and_yaw_valid": bool(valid[:, :2].all()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    parquet_files = sorted(args.root.glob("data/chunk-*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No episode Parquet files under {args.root}")

    reports = []
    for parquet_path in parquet_files:
        episode_name = parquet_path.stem
        video_path = (
            args.root
            / "videos"
            / "chunk-000"
            / "observation.images"
            / f"{episode_name}.mp4"
        )

        if not video_path.is_file():
            raise FileNotFoundError(f"Missing matching video: {video_path}")

        print(f"Auditing {episode_name}...")
        reports.append(inspect_episode(parquet_path, video_path))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "VPT Minecraft Contractor",
        "source_root": str(args.root),
        "episode_count": len(reports),
        "episodes": reports,
        "policy": {
            "raw_data_modified": False,
            "idle_frames_removed": False,
            "gui_frames_removed": False,
            "transition_convention": "(frame[i], action[i], frame[i+1])",
        },
    }

    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nAudit saved to {args.output}")
    for episode in reports:
        print(
            f"{Path(episode['parquet']).name}: "
            f"{episode['rows']} rows, "
            f"{episode['video_integrity']['decoded_frames']} decoded frames, "
            f"GUI={episode['gui']['open_frames']}, "
            f"idle={episode['idle']['frames']}"
        )


if __name__ == "__main__":
    main()

"""Validate sequential alignment between VPT videos and JSONL actions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2


def load_action_records(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records with line-numbered errors."""
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected JSON object at line {line_number}"
                )

            records.append(record)

    if not records:
        raise ValueError(f"No action records found: {path}")

    return records


def count_video_frames(path: Path) -> int:
    """Count frames by decoding the complete video."""
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    decoded_frames = 0

    try:
        while True:
            success, _ = cap.read()
            if not success:
                break
            decoded_frames += 1
    finally:
        cap.release()

    if decoded_frames == 0:
        raise RuntimeError(f"No decodable frames found: {path}")

    return decoded_frames


def validate_alignment(
    records: list[dict[str, Any]],
    video_frames: int,
) -> dict[str, Any]:
    """Report sequential pairing and all unmatched records/frames."""
    if video_frames < 0:
        raise ValueError("video_frames cannot be negative")

    ticks: list[int] = []

    for index, record in enumerate(records):
        tick = record.get("tick")

        if tick is not None:
            if isinstance(tick, bool) or not isinstance(tick, int):
                raise ValueError(
                    f"Invalid tick at action index {index}: {tick!r}"
                )
            ticks.append(tick)

    # Only compare ticks from adjacent action records.
    # A missing tick breaks the comparison rather than being skipped.
    non_consecutive_ticks = 0

    for previous_record, current_record in zip(records, records[1:]):
        previous_tick = previous_record.get("tick")
        current_tick = current_record.get("tick")

        if previous_tick is None or current_tick is None:
            continue

        if current_tick - previous_tick != 1:
            non_consecutive_ticks += 1

    action_count = len(records)
    paired_count = min(action_count, video_frames)

    return {
        "video_frames": video_frames,
        "action_records": action_count,
        "paired_records": paired_count,
        "unmatched_video_frames": max(0, video_frames - action_count),
        "unmatched_action_records": max(0, action_count - video_frames),
        "frame_count_difference": video_frames - action_count,
        "pairing_convention": "video_frame[i] <-> action_record[i]",
        "first_tick": ticks[0] if ticks else None,
        "last_tick": ticks[-1] if ticks else None,
        "non_consecutive_ticks": non_consecutive_ticks,
        "count_alignment": video_frames == action_count,
        "tick_sequence_valid": non_consecutive_ticks == 0,
    }


def validate_files(video_path: Path, jsonl_path: Path) -> dict[str, Any]:
    """Validate a video/JSONL pair from disk."""
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    if not jsonl_path.is_file():
        raise FileNotFoundError(jsonl_path)

    records = load_action_records(jsonl_path)
    frame_count = count_video_frames(video_path)

    return validate_alignment(records, frame_count)

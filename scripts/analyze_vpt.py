import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def load_records(path: Path) -> list[dict]:
    records = []

    with path.open() as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

    if not records:
        raise ValueError("No annotation records found.")

    return records


def inspect_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    return {
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration_seconds": frames / fps if fps else None,
    }


def analyze(records: list[dict], video: dict) -> dict:
    timestamps = [r["milli"] for r in records]
    ticks = [r["tick"] for r in records]

    intervals = np.diff(timestamps)

    movement = Counter()
    combinations = Counter()
    interactions = Counter()

    dx = []
    dy = []

    for record in records:
        keys = record["keyboard"]["keys"]
        mouse = record["mouse"]

        for key, name in {
            "key.keyboard.w": "forward",
            "key.keyboard.s": "backward",
            "key.keyboard.a": "left",
            "key.keyboard.d": "right",
            "key.keyboard.space": "jump",
            "key.keyboard.left.shift": "sneak",
            "key.keyboard.left.control": "sprint",
        }.items():
            if key in keys:
                movement[name] += 1

        buttons = mouse["buttons"]

        for button, name in {
            0: "attack",
            1: "use",
            2: "pick_item",
        }.items():
            if button in buttons:
                interactions[name] += 1

        if mouse["dx"] != 0 or mouse["dy"] != 0:
            dx.append(mouse["dx"])
            dy.append(mouse["dy"])

        combination = tuple(sorted(keys))

        if mouse["dx"] != 0 or mouse["dy"] != 0:
            combination += ("camera_move",)

        for button in buttons:
            combination += (f"mouse_button_{button}",)

        combinations[combination] += 1

    return {
        "annotations": {
            "records": len(records),
            "first_tick": ticks[0],
            "last_tick": ticks[-1],
            "non_consecutive_ticks": sum(
                b - a != 1 for a, b in zip(ticks, ticks[1:])
            ),
            "non_increasing_timestamps": sum(
                b <= a for a, b in zip(timestamps, timestamps[1:])
            ),
            "timestamp_duration_seconds": (
                timestamps[-1] - timestamps[0]
            ) / 1000,
            "median_interval_ms": statistics.median(intervals),
            "intervals_above_75ms": sum(x > 75 for x in intervals),
        },
        "video": video,
        "alignment": {
            "frame_count_difference": video["frames"] - len(records),
            "sequential_pairing_reference": (
                "Official VPT loader reads one frame per JSONL record."
            ),
        },
        "movement_frame_counts": dict(movement),
        "interaction_frame_counts": dict(interactions),
        "camera": {
            "frames_with_horizontal_movement": sum(x != 0 for x in dx),
            "frames_with_vertical_movement": sum(x != 0 for x in dy),
            "mean_absolute_dx": (
                float(np.mean(np.abs(dx))) if dx else 0
            ),
            "mean_absolute_dy": (
                float(np.mean(np.abs(dy))) if dy else 0
            ),
        },
        "action_combinations": [
            {
                "actions": list(actions) if actions else ["idle"],
                "frames": count,
            }
            for actions, count in combinations.most_common()
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Profile an OpenAI VPT video and JSONL annotation pair."
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=Path("data/raw/vpt/sample.jsonl"),
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw/vpt/sample.mp4"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/vpt/profile.json"),
    )

    args = parser.parse_args()

    if not args.jsonl.is_file():
        raise FileNotFoundError(args.jsonl)

    if not args.video.is_file():
        raise FileNotFoundError(args.video)

    records = load_records(args.jsonl)
    video = inspect_video(args.video)
    report = analyze(records, video)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            report,
            indent=2,
            default=lambda value: value.item()
            if hasattr(value, "item") else str(value),
        ),
        encoding="utf-8",
    )

    print("VPT profiling completed.")
    print("Annotation records:", report["annotations"]["records"])
    print("Video frames:", video["frames"])
    print("Video FPS:", video["fps"])
    print(
        "Frame count difference:",
        report["alignment"]["frame_count_difference"],
    )
    print("Unique action combinations:", len(report["action_combinations"]))
    print("Report saved:", args.output)


if __name__ == "__main__":
    main()

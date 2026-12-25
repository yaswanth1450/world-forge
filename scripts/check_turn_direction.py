#!/usr/bin/env python3
"""Run a fixed CPU visual/action alignment check on six VPT episodes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from worldforge.flow_check import compute_image_shifts, compare_lags, peak_lag

RAW = ROOT / "data/raw/vpt/hf_mirror/vpt_contractor"
SPLITS = ROOT / "data/processed/vpt/splits.json"

# Fixed selection: both validation episodes, then one training episode
# from each of four distinct groups.
TRAIN_GROUPS = ("10xx", "6xx", "7xx", "9xx")
MAX_LAG = 6
YAW_DIMENSION = 1
GUI_STATE_INDEX = 5

SETTINGS = {
    "downscale": 0.5,
    "pyr_scale": 0.5,
    "levels": 3,
    "winsize": 15,
    "iterations": 3,
    "poly_n": 5,
    "poly_sigma": 1.2,
    "flags": 0,
}


def select_episodes() -> list[dict]:
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))["splits"]
    selected = list(splits["validation"])

    for group in TRAIN_GROUPS:
        candidates = [
            item for item in splits["train"] if item["group"] == group
        ]
        if not candidates:
            raise RuntimeError(f"No training episode for group {group}")
        selected.append(candidates[0])

    if len(selected) != 6:
        raise RuntimeError(f"Expected 6 episodes, got {len(selected)}")

    ids = [item["id"] for item in selected]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate composite episode IDs selected")

    train_groups = [
        item["group"] for item in selected
        if item in splits["train"]
    ]
    if len(set(train_groups)) != 4:
        raise RuntimeError("Training episodes are not from four distinct groups")

    return selected


def load_episode(item: dict) -> tuple[Path, np.ndarray, np.ndarray]:
    base = RAW / item["group"]
    parquet_path = (
        base / "data" / item["chunk"] / f"{item['episode']}.parquet"
    )
    video_path = (
        base / "videos" / item["chunk"] / "observation.images"
        / f"{item['episode']}.mp4"
    )

    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    table = pq.read_table(
        parquet_path,
        columns=["action", "observation.state"],
    )
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    states = np.asarray(
        table["observation.state"].to_pylist(), dtype=np.float64
    )

    if actions.ndim != 2 or actions.shape[1] <= YAW_DIMENSION:
        raise ValueError(f"Invalid action shape for {item['id']}: {actions.shape}")
    if states.ndim != 2 or states.shape[1] <= GUI_STATE_INDEX:
        raise ValueError(f"Invalid state shape for {item['id']}: {states.shape}")
    if actions.shape[0] != states.shape[0]:
        raise ValueError(f"Action/state row mismatch for {item['id']}")

    yaw = actions[:, YAW_DIMENSION]
    gui_open = states[:, GUI_STATE_INDEX] > 0.5
    return video_path, yaw, gui_open


def fmt(value: float) -> str:
    return f"{value:.4f}" if np.isfinite(value) else "N/A"


def main() -> int:
    # Keep this diagnostic CPU-only and avoid OpenCV thread oversubscription.
    cv2.setNumThreads(1)

    print("CPU-only visual/action alignment diagnostic")
    print("Transition: (frame[i], action[i], frame[i+1])")
    print("Action: Parquet action dimension 1 (yaw)")
    print("GUI filter: observation.state[5] > 0.5")
    print("Lag: action[i] versus image transition[i + L], L=-6..+6")
    print("Pearson: all GUI-closed pairs; sign % excludes exact-zero pairs")
    print("Positive image shift: scene content moves right in image coordinates")
    print("ROI: x=10%-90%, y=10%-82%; bottom HUD excluded")
    print("No action threshold, lag tuning, or threshold-based pass/fail.\n")

    summaries: dict[str, dict[str, int | None]] = {}

    for item in select_episodes():
        composite_id = item["id"]
        video, yaw, gui_open = load_episode(item)

        print(f"\n===== {composite_id} ({item['group']}, {item.get('split', 'selected')}) =====")
        print(f"Action rows: {len(yaw)}; GUI-open rows: {int(gui_open.sum())}")

        farneback, phase = compute_image_shifts(video, SETTINGS)
        print(f"Decoded transitions: Farneback={len(farneback)}, phase={len(phase)}")

        if len(farneback) != len(phase):
            raise RuntimeError("Image estimators returned different lengths")

        rows = compare_lags(yaw, gui_open, farneback, phase, MAX_LAG)

        print(" L | Farneback r | same-sign % (n) | Phase r | same-sign % (n) | GUI-closed")
        for row in rows:
            print(
                f"{row['lag']:>2} | "
                f"{fmt(row['farneback_pearson_r']):>11} | "
                f"{fmt(row['farneback_same_sign_percent']):>9} "
                f"({row['farneback_sign_pairs']:>5}) | "
                f"{fmt(row['phase_pearson_r']):>7} | "
                f"{fmt(row['phase_same_sign_percent']):>9} "
                f"({row['phase_sign_pairs']:>5}) | "
                f"{row['gui_closed_steps']:>6}"
            )

        f_peak = peak_lag(rows, "farneback")
        p_peak = peak_lag(rows, "phase")
        summaries[composite_id] = {
            "farneback": f_peak,
            "phase": p_peak,
        }
        print(f"Peak absolute r: Farneback={f_peak}, phase={p_peak}")

    print("\n===== SUMMARY =====")
    for episode_id, peaks in summaries.items():
        print(
            f"{episode_id}: Farneback={peaks['farneback']}, "
            f"phase={peaks['phase']}"
        )

    f_values = [value["farneback"] for value in summaries.values()]
    p_values = [value["phase"] for value in summaries.values()]
    all_peaks = [
        value
        for peaks in summaries.values()
        for value in peaks.values()
    ]
    print(f"Farneback peaks agree across episodes: {len(set(f_values)) == 1}")
    print(f"Phase peaks agree across episodes: {len(set(p_values)) == 1}")
    print(f"Both methods agree within every episode: "
          f"{all(s['farneback'] == s['phase'] for s in summaries.values())}")

    print("\nSign interpretation:")
    print("Positive yaw with negative image shift means the scene moves left.")
    print("Positive yaw with positive image shift means the scene moves right.")
    print("Use measured correlations and sign percentages; do not infer a")
    print("consistent direction if the six episode results disagree.")
    print("\nThis is an empirical diagnostic, not causal proof.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

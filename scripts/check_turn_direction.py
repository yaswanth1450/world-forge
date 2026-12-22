#!/usr/bin/env python3
"""Run the fixed ±5-lag visual/action alignment check on three VPT clips."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from worldforge.alignment import load_action_records
from worldforge.flow_check import compute_image_shifts, compare_lags, peak_lag

RAW = ROOT / "data/raw/vpt"
HF = RAW / "hf_mirror/vpt_contractor/10xx"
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
THRESHOLD = 51.1 * 0.15
MAX_LAG = 5


def load_clip(name: str) -> tuple[Path, np.ndarray, np.ndarray]:
    if name == "original_sample":
        records = load_action_records(RAW / "sample.jsonl")
        actions = np.asarray([
            float(record.get("mouse", {}).get("dx", 0.0)) * 0.15
            for record in records
        ])
        gui = np.asarray([
            bool(record.get("isGuiOpen", False)
                 or record.get("isGuiInventory", False))
            for record in records
        ])
        return RAW / "sample.mp4", actions, gui

    parquet_path = HF / f"data/chunk-000/episode_{name}.parquet"
    video_path = (
        HF / "videos/chunk-000/observation.images"
        / f"episode_{name}.mp4"
    )
    table = pq.read_table(parquet_path)
    actions_matrix = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    states = np.asarray(
        table["observation.state"].to_pylist(), dtype=np.float64
    )
    actions = actions_matrix[:, 1]
    gui = states[:, 5] > 0.5
    return video_path, actions, gui


def fmt(value: float) -> str:
    return f"{value:.4f}" if np.isfinite(value) else "N/A"


def main() -> int:
    print(f"Fixed strong-turn threshold: |yaw action| > {THRESHOLD:.4f}")
    print("Original sample: mouse.dx * 0.15; Parquet: action dimension 1")
    print("Transition convention: (frame[i], action[i], frame[i+1])")
    print("GUI filter: action[i] GUI state must be closed")
    print("Lag definition: compare action[i] with image transition[i + L]")
    print("Image sign: positive means visible scene content shifted right")
    print("Farneback: median horizontal flow in central ROI")
    print("Phase: cv2.phaseCorrelate translation in the same ROI")
    print("ROI: x=10%-90%, y=15%-82%; HUD bands excluded")
    print("Sign metric: exact-zero pairs excluded from percentage and count")

    summaries: dict[str, dict[str, int | None]] = {}
    for name in ("original_sample", "000000", "000001"):
        video, actions, gui = load_clip(name)
        if not video.is_file():
            raise FileNotFoundError(video)
        print(f"\n===== {name} =====")
        print(f"Action records: {len(actions)}; GUI-open: {int(gui.sum())}")
        farneback, phase = compute_image_shifts(video, SETTINGS)
        print(f"Decoded image transitions: {len(farneback)}")
        if len(farneback) != len(phase):
            raise RuntimeError("Image methods returned different lengths")

        rows = compare_lags(
            actions, gui, farneback, phase, THRESHOLD, MAX_LAG
        )
        print(
            " L | Farneback r | same-sign % (n) "
            "| Phase r | same-sign % (n) | selected steps"
        )
        for row in rows:
            print(
                f"{row['lag']:>2} | "
                f"{fmt(row['farneback_pearson_r']):>11} | "
                f"{fmt(row['farneback_same_sign_percent']):>9} "
                f"({row['farneback_sign_pairs']:>4}) | "
                f"{fmt(row['phase_pearson_r']):>7} | "
                f"{fmt(row['phase_same_sign_percent']):>9} "
                f"({row['phase_sign_pairs']:>4}) | "
                f"{row['strong_gui_closed_steps']:>5}"
            )

        f_peak = peak_lag(rows, "farneback")
        p_peak = peak_lag(rows, "phase")
        summaries[name] = {
            "farneback_peak_lag": f_peak,
            "phase_peak_lag": p_peak,
        }
        print(f"Peak |r| lag — Farneback: {f_peak}; phase: {p_peak}")

    print("\n===== PEAK-LAG SUMMARY =====")
    for name, summary in summaries.items():
        print(name, summary)
    for method in ("farneback_peak_lag", "phase_peak_lag"):
        values = [s[method] for s in summaries.values()]
        print(f"{method} same across all clips: {len(set(values)) == 1}")

    print("\nNo pass threshold is imposed and no parameters are tuned.")
    print("Unverified: action dimension 1's semantic name in source metadata;")
    print("the result is an empirical visual/action alignment diagnostic,")
    print("not proof that every camera-motion factor has been isolated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Two-method visual/action alignment analysis for VPT clips."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _analysis_roi(gray: np.ndarray) -> np.ndarray:
    """Central scene region; exclude top and bottom HUD bands."""
    height, width = gray.shape
    y0, y1 = int(height * 0.15), int(height * 0.82)
    x0, x1 = int(width * 0.10), int(width * 0.90)
    if y1 <= y0 or x1 <= x0:
        raise ValueError("Frame is too small for the analysis ROI")
    return gray[y0:y1, x0:x1]


def compute_image_shifts(
    video_path: Path,
    settings: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return Farneback median x-flow and phase-correlation x-shift.

    Each output index i describes the image transition
    frame[i] -> frame[i+1]. Positive means visible scene content
    moved right in image coordinates.
    """
    downscale = float(settings.get("downscale", 0.5))
    if not 0 < downscale <= 1:
        raise ValueError("downscale must be in (0, 1]")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    farneback_values: list[float] = []
    phase_values: list[float] = []
    try:
        ok, first = cap.read()
        if not ok:
            raise RuntimeError(f"No decodable frames: {video_path}")
        previous = _gray(first)
        if downscale != 1:
            previous = cv2.resize(
                previous, None, fx=downscale, fy=downscale,
                interpolation=cv2.INTER_AREA,
            )
        previous = _analysis_roi(previous)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current = _gray(frame)
            if downscale != 1:
                current = cv2.resize(
                    current, None, fx=downscale, fy=downscale,
                    interpolation=cv2.INTER_AREA,
                )
            current = _analysis_roi(current)
            if current.shape != previous.shape:
                raise ValueError("Video dimensions changed during decoding")

            flow = cv2.calcOpticalFlowFarneback(
                previous, current, None,
                float(settings.get("pyr_scale", 0.5)),
                int(settings.get("levels", 3)),
                int(settings.get("winsize", 15)),
                int(settings.get("iterations", 3)),
                int(settings.get("poly_n", 5)),
                float(settings.get("poly_sigma", 1.2)),
                int(settings.get("flags", 0)),
            )
            farneback_values.append(float(np.median(flow[..., 0])))

            # phaseCorrelate returns the translation of src1 to src2.
            a = np.float32(previous)
            b = np.float32(current)
            window = cv2.createHanningWindow(
                (a.shape[1], a.shape[0]), cv2.CV_32F
            )
            shift, _response = cv2.phaseCorrelate(a, b, window)
            phase_values.append(float(shift[0]))
            previous = current
    finally:
        cap.release()

    return (
        np.asarray(farneback_values, dtype=np.float64),
        np.asarray(phase_values, dtype=np.float64),
    )


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size != x.size:
        return float("nan")
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compare_lags(
    actions: np.ndarray,
    gui_open: np.ndarray,
    farneback: np.ndarray,
    phase: np.ndarray,
    threshold: float,
    max_lag: int = 5,
) -> list[dict[str, Any]]:
    """Compare action[i] with image transition[i+lag].

    Strong-turn and GUI filtering are applied to action index i.
    Sign percentages exclude pairs where either value is exactly zero.
    """
    actions = np.asarray(actions, dtype=np.float64)
    gui_open = np.asarray(gui_open, dtype=bool)
    farneback = np.asarray(farneback, dtype=np.float64)
    phase = np.asarray(phase, dtype=np.float64)

    if actions.ndim != 1 or gui_open.shape != actions.shape:
        raise ValueError("actions and gui_open must be matching 1-D arrays")
    if threshold <= 0 or max_lag < 0:
        raise ValueError("threshold must be positive and max_lag nonnegative")
    if not all(np.all(np.isfinite(a)) for a in (actions, farneback, phase)):
        raise ValueError("Input arrays must contain only finite values")

    action_indices = np.arange(actions.size)
    strong = (np.abs(actions) > threshold) & ~gui_open
    rows: list[dict[str, Any]] = []

    for lag in range(-max_lag, max_lag + 1):
        image_indices = action_indices + lag
        valid = (
            strong
            & (image_indices >= 0)
            & (image_indices < farneback.size)
            & (image_indices < phase.size)
        )
        ai = action_indices[valid]
        ii = image_indices[valid]
        selected_action = actions[ai]

        row: dict[str, Any] = {
            "lag": lag,
            "strong_gui_closed_steps": int(ai.size),
        }
        for name, shifts in (
            ("farneback", farneback),
            ("phase", phase),
        ):
            image_shift = shifts[ii]
            row[f"{name}_pearson_r"] = _pearson(
                selected_action, image_shift
            )
            nonzero = (selected_action != 0) & (image_shift != 0)
            row[f"{name}_sign_pairs"] = int(nonzero.sum())
            row[f"{name}_same_sign_percent"] = (
                float(np.mean(
                    np.sign(selected_action[nonzero])
                    == np.sign(image_shift[nonzero])
                ) * 100.0)
                if np.any(nonzero) else float("nan")
            )
        rows.append(row)
    return rows


def peak_lag(rows: list[dict[str, Any]], method: str) -> int | None:
    """Lag with maximum absolute Pearson r; first lag wins exact ties."""
    key = f"{method}_pearson_r"
    valid = [row for row in rows if np.isfinite(row[key])]
    if not valid:
        return None
    return int(max(valid, key=lambda row: abs(row[key]))["lag"])

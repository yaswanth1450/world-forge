"""CPU visual/action alignment diagnostics using optical flow and phase correlation."""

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
    """Use the central scene band and exclude the bottom HUD region."""
    height, width = gray.shape
    y0, y1 = int(height * 0.10), int(height * 0.82)
    x0, x1 = int(width * 0.10), int(width * 0.90)
    if y1 <= y0 or x1 <= x0:
        raise ValueError("Frame is too small for the analysis ROI")
    return gray[y0:y1, x0:x1]


def compute_image_shifts(
    video_path: Path,
    settings: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return Farneback median horizontal flow and phase correlation shift.

    Index i represents frame[i] -> frame[i+1].
    Positive values mean visible scene content moved right.
    """
    settings = settings or {}
    downscale = float(settings.get("downscale", 0.5))
    if not 0 < downscale <= 1:
        raise ValueError("downscale must be in (0, 1]")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    farneback_values: list[float] = []
    phase_values: list[float] = []

    def prepare(frame: np.ndarray) -> np.ndarray:
        gray = _gray(frame)
        if downscale != 1:
            gray = cv2.resize(
                gray, None, fx=downscale, fy=downscale,
                interpolation=cv2.INTER_AREA,
            )
        return _analysis_roi(gray)

    try:
        ok, first = cap.read()
        if not ok:
            raise RuntimeError(f"No decodable frames: {video_path}")
        previous = prepare(first)

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            current = prepare(frame)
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
    max_lag: int = 6,
) -> list[dict[str, Any]]:
    """Compare yaw[i] with image shift[i + lag], excluding GUI-open actions.

    Pearson r uses all eligible pairs. Sign agreement excludes exact-zero
    action or image-shift pairs.
    """
    actions = np.asarray(actions, dtype=np.float64)
    gui_open = np.asarray(gui_open, dtype=bool)
    farneback = np.asarray(farneback, dtype=np.float64)
    phase = np.asarray(phase, dtype=np.float64)

    if actions.ndim != 1 or gui_open.shape != actions.shape:
        raise ValueError("actions and gui_open must be matching 1-D arrays")
    if max_lag < 0:
        raise ValueError("max_lag must be nonnegative")
    if not all(np.all(np.isfinite(a)) for a in (actions, farneback, phase)):
        raise ValueError("Input arrays must contain only finite values")

    action_indices = np.arange(actions.size)
    eligible = ~gui_open
    rows: list[dict[str, Any]] = []

    for lag in range(-max_lag, max_lag + 1):
        image_indices = action_indices + lag
        valid = (
            eligible
            & (action_indices < farneback.size)
            & (action_indices < phase.size)
            & (image_indices >= 0)
            & (image_indices < farneback.size)
            & (image_indices < phase.size)
        )
        ai = action_indices[valid]
        ii = image_indices[valid]
        selected_action = actions[ai]

        row: dict[str, Any] = {
            "lag": lag,
            "gui_closed_steps": int(ai.size),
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
    """Return lag with maximum absolute Pearson r; first lag wins ties."""
    key = f"{method}_pearson_r"
    valid = [row for row in rows if np.isfinite(row[key])]
    if not valid:
        return None
    return int(max(valid, key=lambda row: abs(row[key]))["lag"])

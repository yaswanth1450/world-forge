import cv2
import numpy as np

from worldforge.flow_check import (
    compute_image_shifts,
    compare_lags,
    peak_lag,
)


def test_synthetic_shift_has_positive_sign_in_both_methods(tmp_path):
    height, width = 160, 200
    rng = np.random.default_rng(42)
    first = rng.integers(0, 256, (height, width), dtype=np.uint8)
    second = np.roll(first, 5, axis=1)

    path = tmp_path / "translated.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"FFV1"),
        20.0, (width, height), isColor=False,
    )
    assert writer.isOpened()
    try:
        writer.write(first)
        writer.write(second)
    finally:
        writer.release()

    farneback, phase = compute_image_shifts(
        path,
        {
            "downscale": 1.0, "pyr_scale": 0.5, "levels": 3,
            "winsize": 15, "iterations": 3, "poly_n": 5,
            "poly_sigma": 1.2, "flags": 0,
        },
    )
    assert farneback.shape == (1,)
    assert phase.shape == (1,)
    assert farneback[0] > 0, farneback
    assert phase[0] > 0, phase


def test_sign_metric_excludes_exact_zero_pairs():
    actions = np.array([2.0, -2.0, 2.0, -2.0])
    gui = np.zeros(4, dtype=bool)
    farneback = np.array([1.0, 0.0, -1.0, 1.0])
    phase = farneback.copy()

    rows = compare_lags(actions, gui, farneback, phase, 1.0, max_lag=0)
    row = rows[0]
    assert row["farneback_sign_pairs"] == 3
    assert row["farneback_same_sign_percent"] == 100.0 * (1 / 3)
    assert row["phase_sign_pairs"] == 3


def test_gui_open_steps_are_excluded():
    actions = np.array([2.0, 2.0, -2.0])
    gui = np.array([False, True, False])
    shifts = np.array([1.0, 1.0, -1.0])
    rows = compare_lags(actions, gui, shifts, shifts, 1.0, max_lag=0)
    assert rows[0]["strong_gui_closed_steps"] == 2


def test_peak_lag_uses_absolute_correlation():
    rows = [
        {"lag": -1, "farneback_pearson_r": 0.2},
        {"lag": 0, "farneback_pearson_r": -0.8},
        {"lag": 1, "farneback_pearson_r": 0.4},
    ]
    assert peak_lag(rows, "farneback") == 0

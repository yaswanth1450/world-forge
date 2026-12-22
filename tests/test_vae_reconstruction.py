import numpy as np
import pytest

from scripts.check_vae_reconstruction import compute_psnr, compute_ssim


def test_identical_images_have_perfect_metrics():
    image = np.full((32, 32, 3), 127, dtype=np.uint8)

    assert compute_psnr(image, image) == float("inf")
    assert compute_ssim(image, image) == pytest.approx(1.0)


def test_metrics_detect_reconstruction_error():
    original = np.zeros((32, 32, 3), dtype=np.uint8)
    reconstructed = np.full((32, 32, 3), 32, dtype=np.uint8)

    assert compute_psnr(original, reconstructed) < float("inf")
    assert compute_ssim(original, reconstructed) < 1.0


def test_metric_rejects_mismatched_shapes():
    original = np.zeros((32, 32, 3), dtype=np.uint8)
    reconstructed = np.zeros((16, 16, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        compute_psnr(original, reconstructed)

    with pytest.raises(ValueError):
        compute_ssim(original, reconstructed)

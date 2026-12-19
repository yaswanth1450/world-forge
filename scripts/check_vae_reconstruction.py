"""Evaluate Wan VAE reconstructions on five fixed VPT video windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLWan


MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
DATA_ROOT = Path("data")
OUTPUT_ROOT = Path("outputs/recon")

CLIPS = (
    {"name": "episode0_start", "episode": "000000", "start": 0, "end": 39},
    {"name": "episode0_middle", "episode": "000000", "start": 2880, "end": 2919},
    {"name": "episode0_end", "episode": "000000", "start": 5720, "end": 5759},
    {"name": "episode1_camera_turn", "episode": "000001", "start": 2230, "end": 2269},
    {"name": "episode1_inventory", "episode": "000001", "start": 2640, "end": 2679},
)


def compute_psnr(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute PSNR for two uint8 RGB images."""
    if original.shape != reconstructed.shape:
        raise ValueError("Image shapes must match")
    original_f = original.astype(np.float64)
    reconstructed_f = reconstructed.astype(np.float64)
    mse = float(np.mean((original_f - reconstructed_f) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0**2) / mse))


def compute_ssim(original: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute channel-averaged SSIM using an 11x11 Gaussian window."""
    if original.shape != reconstructed.shape:
        raise ValueError("Image shapes must match")
    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("Expected RGB images with three channels")

    x = original.astype(np.float64) / 255.0
    y = reconstructed.astype(np.float64) / 255.0

    c1 = 0.01**2
    c2 = 0.03**2
    scores = []

    for channel in range(3):
        a = x[:, :, channel]
        b = y[:, :, channel]

        mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
        mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)

        mu_a_sq = mu_a * mu_a
        mu_b_sq = mu_b * mu_b
        mu_ab = mu_a * mu_b

        sigma_a_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a_sq
        sigma_b_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b_sq
        sigma_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab

        numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
        denominator = (mu_a_sq + mu_b_sq + c1) * (
            sigma_a_sq + sigma_b_sq + c2
        )
        scores.append(float(np.mean(numerator / denominator)))

    return float(np.mean(scores))


def source_paths(episode: str) -> tuple[Path, Path]:
    base = DATA_ROOT / "raw/vpt/hf_mirror/vpt_contractor/10xx"
    video = base / "videos/chunk-000/observation.images" / f"episode_{episode}.mp4"
    latents = DATA_ROOT / "processed/vpt/latents" / f"episode_{episode}"
    return video, latents


def read_selected_source_frames(
    video_path: Path, clips: list[dict]
) -> dict[int, np.ndarray]:
    """Read only selected source frames, retaining RGB uint8 arrays."""
    wanted = {
        frame
        for clip in clips
        for frame in range(clip["start"], clip["end"] + 1)
    }
    result: dict[int, np.ndarray] = {}
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open source video: {video_path}")

    frame_index = 0
    try:
        maximum = max(wanted)
        while frame_index <= maximum:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index in wanted:
                result[frame_index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_index += 1
    finally:
        capture.release()

    missing = sorted(wanted - result.keys())
    if missing:
        raise RuntimeError(
            f"Source video ended before selected frames; missing: {missing[:8]}"
        )
    return result


@torch.inference_mode()
def decode_selected_frames(
    vae: AutoencoderKLWan,
    latent_dir: Path,
    clips: list[dict],
    device: torch.device,
    dtype: torch.dtype,
) -> dict[int, np.ndarray]:
    """Decode causally from latent zero and retain only selected source frames.

    Wan maps latent 0 to source frame 0. Every subsequent latent produces
    four source frames. The decoder feature cache is preserved between
    latent frames, matching AutoencoderKLWan._decode().
    """
    wanted = {
        frame
        for clip in clips
        for frame in range(clip["start"], clip["end"] + 1)
    }
    maximum = max(wanted)
    maximum_latent = (maximum + 3) // 4
    vae.clear_cache()
    result: dict[int, np.ndarray] = {}

    try:
        for latent_index in range(maximum_latent + 1):
            path = latent_dir / f"latent_{latent_index:06d}.npy"
            if not path.is_file():
                raise FileNotFoundError(path)

            array = np.load(path, allow_pickle=False)
            if array.shape != (vae.config.z_dim, 1, 45, 80):
                raise ValueError(f"Unexpected latent shape in {path}: {array.shape}")

            z = torch.from_numpy(array).unsqueeze(0).to(device=device, dtype=dtype)
            # The project encoder saves the raw Gaussian mean directly.
            # Wan's pipeline inverse transform is only for latents that were
            # normalized during encoding; applying it here would be incorrect.
            x = vae.post_quant_conv(z)

            conv_index = [0]
            decoded = vae.decoder(
                x,
                feat_cache=vae._feat_map,
                feat_idx=conv_index,
                first_chunk=(latent_index == 0),
            )

            first_source_frame = 0 if latent_index == 0 else 1 + 4 * (
                latent_index - 1
            )
            decoded = torch.clamp(decoded, -1.0, 1.0)
            decoded = (
                (decoded[0].float().cpu().permute(1, 2, 3, 0).numpy() + 1.0)
                * 127.5
            ).round().clip(0, 255).astype(np.uint8)

            for offset, frame in enumerate(decoded):
                source_index = first_source_frame + offset
                if source_index in wanted:
                    result[source_index] = frame

            del z, x, decoded

    finally:
        vae.clear_cache()

    missing = sorted(wanted - result.keys())
    if missing:
        raise RuntimeError(
            f"Decoder did not produce selected frames; missing: {missing[:8]}"
        )
    return result


def make_contact_sheet(
    clip: dict,
    originals: list[np.ndarray],
    reconstructions: list[np.ndarray],
    output_path: Path,
    samples: int = 8,
) -> None:
    """Save sampled original/reconstruction pairs in a compact contact sheet."""
    indices = np.linspace(0, len(originals) - 1, min(samples, len(originals)))
    indices = np.unique(indices.round().astype(int))
    rows = []

    for index in indices:
        original = cv2.cvtColor(originals[index], cv2.COLOR_RGB2BGR)
        reconstructed = cv2.cvtColor(reconstructions[index], cv2.COLOR_RGB2BGR)
        row = np.concatenate((original, reconstructed), axis=1)
        cv2.putText(
            row,
            f"Original | Reconstruction | frame {clip['start'] + index}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        rows.append(row)

    sheet = np.concatenate(rows, axis=0)
    if not cv2.imwrite(str(output_path), sheet):
        raise RuntimeError(f"Could not write contact sheet: {output_path}")


def evaluate_clip(
    clip: dict,
    originals_by_frame: dict[int, np.ndarray],
    reconstructions_by_frame: dict[int, np.ndarray],
    output_dir: Path,
) -> dict:
    originals = [
        originals_by_frame[index]
        for index in range(clip["start"], clip["end"] + 1)
    ]
    reconstructions = [
        reconstructions_by_frame[index]
        for index in range(clip["start"], clip["end"] + 1)
    ]

    psnr_values = [
        compute_psnr(original, reconstructed)
        for original, reconstructed in zip(originals, reconstructions)
    ]
    ssim_values = [
        compute_ssim(original, reconstructed)
        for original, reconstructed in zip(originals, reconstructions)
    ]

    worst_index = int(np.argmin(ssim_values))
    image_name = f"{clip['name']}.png"
    make_contact_sheet(
        clip, originals, reconstructions, output_dir / image_name
    )

    return {
        **clip,
        "frame_count": len(originals),
        "average_psnr_db": float(np.mean(psnr_values)),
        "average_ssim": float(np.mean(ssim_values)),
        "worst_frame": clip["start"] + worst_index,
        "worst_frame_psnr_db": psnr_values[worst_index],
        "worst_frame_ssim": ssim_values[worst_index],
        "image": image_name,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    args.output.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=dtype
    ).to(device).eval()

    results = []
    try:
        for episode in ("000000", "000001"):
            episode_clips = [
                clip for clip in CLIPS if clip["episode"] == episode
            ]
            video_path, latent_dir = source_paths(episode)
            metadata_path = latent_dir / "metadata.json"

            if not video_path.is_file() or not metadata_path.is_file():
                raise FileNotFoundError(
                    f"Missing video or latent metadata for episode {episode}"
                )

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata["model_id"] != MODEL_ID:
                raise ValueError("Latent checkpoint does not match requested VAE")
            if metadata["latent_representation"] != "gaussian_mean":
                raise ValueError("Expected raw Gaussian-mean latents")

            originals = read_selected_source_frames(video_path, episode_clips)
            reconstructions = decode_selected_frames(
                vae, latent_dir, episode_clips, device, dtype
            )

            for clip in episode_clips:
                results.append(
                    evaluate_clip(clip, originals, reconstructions, args.output)
                )

            del originals, reconstructions
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        del vae
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "checkpoint": MODEL_ID,
        "diffusers_version": "0.35.2",
        "device": str(device),
        "dtype": str(dtype),
        "temporal_alignment": (
            "latent 0 -> source frame 0; each later latent -> next 4 frames; "
            "causal decoder cache preserved from latent 0"
        ),
        "clips": results,
    }
    report_path = args.output / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n===== VAE RECONSTRUCTION RESULTS =====")
    for result in results:
        print(
            f"{result['name']}: "
            f"PSNR={result['average_psnr_db']:.3f} dB, "
            f"SSIM={result['average_ssim']:.5f}, "
            f"worst frame={result['worst_frame']} "
            f"(SSIM={result['worst_frame_ssim']:.5f})"
        )
        print(f"  Image: {args.output / result['image']}")
    print(f"\nMetrics: {report_path}")


if __name__ == "__main__":
    main()

"""Streaming Wan VAE encoding for VPT video episodes.

Frames are processed as one initial frame followed by groups of four.
Incomplete final groups are padded by repeating the final real frame.
The Wan causal feature cache is preserved across groups.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

import cv2
import diffusers
import numpy as np
import torch
from diffusers import AutoencoderKLWan


MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
TEMPORAL_GROUP_SIZE = 4


class WanVAEEncoder:
    """Encode videos incrementally using the Wan 3D VAE."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str = "cuda",
        precision: Literal["float16", "float32"] = "float16",
    ) -> None:
        if precision not in ("float16", "float32"):
            raise ValueError("precision must be float16 or float32")

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")

        self.device = torch.device(device)
        self.dtype = torch.float16 if precision == "float16" else torch.float32
        self.model_id = model_id

        self.vae = AutoencoderKLWan.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=self.dtype,
        ).to(self.device).eval()

        self.latent_channels = int(self.vae.config.z_dim)

    @torch.inference_mode()
    def encode_video(
        self,
        video_path: str | Path,
        output_dir: str | Path,
        overwrite: bool = False,
    ) -> dict:
        """Encode a video and save one latent file per temporal group."""

        video_path = Path(video_path)
        output_dir = Path(output_dir)

        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        if output_dir.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output_dir}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open video: {video_path}")

        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if reported_frames < 1:
            capture.release()
            raise ValueError("Video reports an invalid frame count")

        if width < 1 or height < 1 or width % 8 or height % 8:
            capture.release()
            raise ValueError(f"Invalid video dimensions: {width}x{height}")

        output_dir.parent.mkdir(parents=True, exist_ok=True)
        temporary_dir = output_dir.with_name(output_dir.name + ".tmp")

        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)
        temporary_dir.mkdir(parents=True)

        frame_count = 0
        processed_frame_count = 0
        latent_count = 0
        chunk_index = 0
        padding_frames = 0

        try:
            self.vae.clear_cache()

            while True:
                # Wan's temporal encoder requires one initial frame,
                # followed by complete groups of four.
                group_size = 1 if processed_frame_count == 0 else 4
                group = []

                for _ in range(group_size):
                    ok, frame = capture.read()
                    if not ok:
                        break

                    if frame.shape[:2] != (height, width):
                        raise ValueError("Video frame dimensions changed")

                    group.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    frame_count += 1

                if not group:
                    break

                # Pad only an incomplete final group. Never discard
                # real frames; record every repeated frame in metadata.
                if len(group) < group_size:
                    if frame_count != reported_frames:
                        raise RuntimeError(
                            f"Unexpected early end: decoded {frame_count} "
                            f"of {reported_frames} reported frames"
                        )

                    missing = group_size - len(group)
                    group.extend([group[-1]] * missing)
                    padding_frames += missing

                processed_frame_count += len(group)

                array = np.stack(group)
                del group

                tensor = torch.from_numpy(array)
                tensor = tensor.permute(3, 0, 1, 2).unsqueeze(0)
                tensor = tensor.to(device=self.device, dtype=self.dtype)
                tensor = tensor / 127.5 - 1.0
                del array

                encoded = self.vae.encoder(
                    tensor,
                    feat_cache=self.vae._enc_feat_map,
                    feat_idx=[0],
                )

                parameters = self.vae.quant_conv(encoded)
                mean, _logvar = torch.chunk(parameters, 2, dim=1)
                latent = mean.squeeze(0).detach().cpu().numpy()

                np.save(
                    temporary_dir / f"latent_{chunk_index:06d}.npy",
                    latent,
                    allow_pickle=False,
                )

                latent_count += latent.shape[1]
                chunk_index += 1

                del tensor, encoded, parameters, mean, latent

            self.vae.clear_cache()

            if frame_count != reported_frames:
                raise RuntimeError(
                    f"Decoded {frame_count} frames, "
                    f"but metadata reports {reported_frames}"
                )

            expected_processed = (
                1
                + ((frame_count - 1 + 3) // 4) * 4
            )
            expected_padding = expected_processed - frame_count
            expected_latents = 1 + (frame_count - 1 + 3) // 4

            if processed_frame_count != expected_processed:
                raise RuntimeError("Unexpected processed frame count")

            if padding_frames != expected_padding:
                raise RuntimeError("Unexpected padding count")

            if latent_count != expected_latents:
                raise RuntimeError(
                    f"Expected {expected_latents} latent frames, "
                    f"got {latent_count}"
                )

            metadata = {
                "model_id": self.model_id,
                "diffusers_version": diffusers.__version__,
                "torch_version": torch.__version__,
                "precision": str(self.dtype),
                "source_video": str(video_path),
                "source_frames": frame_count,
                "processed_frames": processed_frame_count,
                "padding_frames": padding_frames,
                "padding_strategy": "repeat_last_frame",
                "source_fps": fps,
                "source_width": width,
                "source_height": height,
                "latent_channels": self.latent_channels,
                "latent_frames": latent_count,
                "latent_height": height // 8,
                "latent_width": width // 8,
                "temporal_group_size": TEMPORAL_GROUP_SIZE,
                "normalization": "pixel / 127.5 - 1.0",
                "latent_representation": "gaussian_mean",
                "chunk_count": chunk_index,
            }

            (temporary_dir / "metadata.json").write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )

            # Replace existing output only after successful encoding.
            if output_dir.exists():
                shutil.rmtree(output_dir)
            temporary_dir.rename(output_dir)

            return metadata

        except Exception:
            self.vae.clear_cache()
            shutil.rmtree(temporary_dir, ignore_errors=True)
            raise

        finally:
            capture.release()

    def close(self) -> None:
        """Release model resources."""
        del self.vae
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

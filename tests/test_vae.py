import json

import numpy as np
import pytest
import torch

import worldforge.vae as vae_module


class FakeCapture:
    def __init__(self, frames, reported_frames):
        self.frames = frames
        self.reported_frames = reported_frames
        self.index = 0

    def isOpened(self):
        return True

    def get(self, prop):
        values = {
            vae_module.cv2.CAP_PROP_FRAME_COUNT: self.reported_frames,
            vae_module.cv2.CAP_PROP_FPS: 20.0,
            vae_module.cv2.CAP_PROP_FRAME_WIDTH: 640,
            vae_module.cv2.CAP_PROP_FRAME_HEIGHT: 360,
        }
        return values[prop]

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        pass


class FakeVAE:
    def __init__(self):
        self.config = type("Config", (), {"z_dim": 16})()
        self.encoder = self
        self.quant_conv = lambda x: x

    def to(self, device):
        return self

    def eval(self):
        return self

    def clear_cache(self):
        self._enc_feat_map = []

    def __call__(self, tensor, feat_cache, feat_idx):
        batch, _, _, height, width = tensor.shape
        return torch.zeros(
            (batch, 32, 1, height // 8, width // 8),
            device=tensor.device,
            dtype=tensor.dtype,
        )


@pytest.fixture
def fake_environment(tmp_path, monkeypatch):
    frames = [
        np.full((360, 640, 3), i, dtype=np.uint8)
        for i in range(7)
    ]

    capture_state = {"frames": frames, "reported": len(frames)}

    def make_capture(_path):
        return FakeCapture(
            capture_state["frames"],
            capture_state["reported"],
        )

    class FakeLoader:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return FakeVAE()

    monkeypatch.setattr(vae_module, "AutoencoderKLWan", FakeLoader)
    monkeypatch.setattr(vae_module.cv2, "VideoCapture", make_capture)

    video = tmp_path / "episode.mp4"
    video.touch()

    encoder = vae_module.WanVAEEncoder(device="cpu", precision="float32")

    yield encoder, video, tmp_path, capture_state

    encoder.close()


def test_encode_aligned_video(fake_environment):
    encoder, video, tmp_path, state = fake_environment
    state["frames"] = state["frames"][:5]
    state["reported"] = 5

    output = tmp_path / "aligned"
    metadata = encoder.encode_video(video, output)

    assert metadata["source_frames"] == 5
    assert metadata["processed_frames"] == 5
    assert metadata["padding_frames"] == 0
    assert metadata["latent_frames"] == 2
    assert metadata["chunk_count"] == 2

    files = sorted(output.glob("latent_*.npy"))
    assert len(files) == 2
    assert np.load(files[0]).shape == (16, 1, 45, 80)


def test_encode_pads_incomplete_final_group(fake_environment):
    encoder, video, tmp_path, state = fake_environment
    output = tmp_path / "padded"

    metadata = encoder.encode_video(video, output)

    assert metadata["source_frames"] == 7
    assert metadata["processed_frames"] == 9
    assert metadata["padding_frames"] == 2
    assert metadata["padding_strategy"] == "repeat_last_frame"
    assert metadata["latent_frames"] == 3
    assert metadata["chunk_count"] == 3

    saved = json.loads((output / "metadata.json").read_text())
    assert saved["padding_frames"] == 2


def test_existing_output_requires_overwrite(fake_environment):
    encoder, video, tmp_path, _ = fake_environment
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "keep.txt"
    marker.write_text("preserve")

    with pytest.raises(FileExistsError):
        encoder.encode_video(video, output)

    assert marker.read_text() == "preserve"

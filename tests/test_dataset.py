import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

import worldforge.dataset as dataset_module
from worldforge.dataset import VPTSequenceDataset


class FakeCapture:
    def __init__(self, path, reported_frames=None):
        self.path = path
        self.reported_frames = reported_frames
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == dataset_module.cv2.CAP_PROP_FRAME_COUNT:
            if self.reported_frames is not None:
                return self.reported_frames
            return int(self.path.rsplit("-", 1)[1].split(".")[0])
        return 0

    def release(self):
        self.released = True


def write_episode(root, name, count=6, gui_frames=()):
    episode_dir = root / name
    episode_dir.mkdir(parents=True)

    actions = np.zeros((count, 22), dtype=np.float32)
    for i in range(count):
        actions[i, :] = i

    states = np.zeros((count, 6), dtype=np.float32)
    validity = np.ones((count, 6), dtype=bool)

    for i in gui_frames:
        states[i, 5] = 1

    parquet_path = episode_dir / "data.parquet"
    pq.write_table(
        pa.table({
            "action": pa.array(actions.tolist()),
            "observation.state": pa.array(states.tolist()),
            "observation.state_field_valid": pa.array(validity.tolist()),
            "frame_index": pa.array(np.arange(count)),
        }),
        parquet_path,
    )

    video_path = episode_dir / f"video-{count}.mp4"
    video_path.touch()

    return {
        "episode": name,
        "parquet": str(parquet_path),
        "video": str(video_path),
        "frame_count": count,
    }


def write_manifest(root, episodes):
    path = root / "manifest.json"
    path.write_text(json.dumps({"episodes": episodes}))
    return path


def patch_capture(monkeypatch, reported_frames=None):
    monkeypatch.setattr(
        dataset_module.cv2,
        "VideoCapture",
        lambda path: FakeCapture(path, reported_frames),
    )


def make_dataset(tmp_path, monkeypatch, episodes, **kwargs):
    patch_capture(monkeypatch)
    manifest = write_manifest(tmp_path, episodes)
    dataset = VPTSequenceDataset(manifest, **kwargs)

    def fake_read_frame(episode_index, frame_index):
        value = episode_index * 20 + frame_index
        return torch.full((3, 2, 2), value, dtype=torch.uint8)

    monkeypatch.setattr(dataset, "_read_frame", fake_read_frame)
    return dataset


def test_temporal_indices_and_tensor_shapes(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    dataset = make_dataset(
        tmp_path, monkeypatch, [episode],
        history_length=3, exclude_gui=False,
    )

    sample = dataset[0]

    assert sample["history_frames"].shape == (3, 3, 2, 2)
    assert sample["history_actions"].shape == (2, 22)
    assert sample["target_action"].shape == (22,)
    assert sample["target_frame"].shape == (3, 2, 2)

    assert sample["history_frames"][:, 0, 0, 0].tolist() == [0, 1, 2]
    assert sample["history_actions"][:, 0].tolist() == [0.0, 1.0]
    assert sample["target_action"][0].item() == 2.0
    assert sample["target_frame"][0, 0, 0].item() == 3


def test_history_length_one_has_empty_history_actions(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    dataset = make_dataset(
        tmp_path, monkeypatch, [episode],
        history_length=1, exclude_gui=False,
    )

    sample = dataset[0]

    assert sample["history_frames"].shape == (1, 3, 2, 2)
    assert sample["history_actions"].shape == (0, 22)
    assert sample["target_action"][0].item() == 0.0
    assert sample["target_frame"][0, 0, 0].item() == 1


def test_gui_filter_excludes_transitions_touching_gui_frames(
    tmp_path, monkeypatch
):
    episode = write_episode(tmp_path, "episode_0", gui_frames=(3,))

    all_samples = make_dataset(
        tmp_path, monkeypatch, [episode],
        history_length=2, exclude_gui=False,
    )
    filtered = make_dataset(
        tmp_path, monkeypatch, [episode],
        history_length=2, exclude_gui=True,
    )

    assert all_samples.samples == [(0, 1), (0, 2), (0, 3), (0, 4)]
    assert filtered.samples == [(0, 1)]


def test_invalid_yaw_validity_excludes_touching_transitions(
    tmp_path, monkeypatch
):
    episode = write_episode(tmp_path, "episode_0")

    table = pq.read_table(episode["parquet"]).to_pydict()
    validity = np.asarray(
        table["observation.state_field_valid"], dtype=bool
    )
    validity[2, 1] = False

    table["observation.state_field_valid"] = validity.tolist()
    pq.write_table(pa.table(table), episode["parquet"])

    dataset = make_dataset(
        tmp_path, monkeypatch, [episode],
        history_length=2, exclude_gui=False,
    )

    assert dataset.samples == [(0, 4)]


def test_episode_selection_keeps_episode_indices_isolated(
    tmp_path, monkeypatch
):
    first = write_episode(tmp_path, "episode_0")
    second = write_episode(tmp_path, "episode_1")

    dataset = make_dataset(
        tmp_path, monkeypatch, [first, second],
        history_length=2, exclude_gui=False,
    )

    assert len(dataset) == 8
    assert dataset.samples == (
        [(0, t) for t in range(1, 5)]
        + [(1, t) for t in range(1, 5)]
    )

    second_sample = dataset[4]
    assert second_sample["history_frames"][0, 0, 0, 0].item() == 20
    assert second_sample["target_frame"][0, 0, 0].item() == 22


def test_unknown_episode_name_is_rejected(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    patch_capture(monkeypatch)
    manifest = write_manifest(tmp_path, [episode])

    with pytest.raises(ValueError, match="Unknown episode names"):
        VPTSequenceDataset(manifest, episode_names=["missing"])


def test_empty_episode_selection_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="must not be empty"):
        VPTSequenceDataset(tmp_path / "missing.json", episode_names=[])


def test_invalid_history_length_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="history_length"):
        VPTSequenceDataset(tmp_path / "missing.json", history_length=0)


def test_no_valid_samples_is_rejected(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0", gui_frames=range(6))
    manifest = write_manifest(tmp_path, [episode])
    patch_capture(monkeypatch)

    with pytest.raises(ValueError, match="No valid sequence samples"):
        VPTSequenceDataset(manifest, history_length=2, exclude_gui=True)


def test_manifest_frame_count_mismatch_is_rejected(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    episode["frame_count"] = 99
    patch_capture(monkeypatch)
    manifest = write_manifest(tmp_path, [episode])

    with pytest.raises(ValueError, match="Manifest/Parquet frame count"):
        VPTSequenceDataset(manifest, exclude_gui=False)


def test_video_frame_count_mismatch_is_rejected(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    patch_capture(monkeypatch, reported_frames=99)
    manifest = write_manifest(tmp_path, [episode])

    with pytest.raises(ValueError, match="Video/Parquet frame count"):
        VPTSequenceDataset(manifest, exclude_gui=False)


def test_non_contiguous_frame_indices_are_rejected(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    table = pq.read_table(episode["parquet"]).to_pydict()
    table["frame_index"][2] = 20
    pq.write_table(pa.table(table), episode["parquet"])
    patch_capture(monkeypatch)
    manifest = write_manifest(tmp_path, [episode])

    with pytest.raises(ValueError, match="contiguous and zero-based"):
        VPTSequenceDataset(manifest, exclude_gui=False)


def test_frame_bounds_are_checked(tmp_path, monkeypatch):
    episode = write_episode(tmp_path, "episode_0")
    dataset = make_dataset(
        tmp_path, monkeypatch, [episode], exclude_gui=False
    )

    with pytest.raises(IndexError, match="out of range"):
        VPTSequenceDataset._read_frame(dataset, 0, 6)


def test_failed_initialization_cleanup_is_safe(tmp_path):
    with pytest.raises(ValueError, match="history_length"):
        VPTSequenceDataset(tmp_path / "missing.json", history_length=0)

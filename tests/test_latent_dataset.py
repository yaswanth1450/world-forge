import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from worldforge.latent_dataset import LatentSequenceDataset


def create_episode(root, name, gui_frames=()):
    episode_dir = root / name
    episode_dir.mkdir(parents=True)

    frame_count = 9
    actions = np.zeros((frame_count, 22), dtype=np.float32)
    actions[:, 0] = 1.0
    actions[:, 2] = 1.0

    states = np.zeros((frame_count, 6), dtype=np.float32)
    validity = np.ones((frame_count, 6), dtype=bool)

    for index in gui_frames:
        states[index, 5] = 1.0

    parquet_path = episode_dir / "actions.parquet"
    pq.write_table(
        pa.table({
            "action": actions.tolist(),
            "observation.state": states.tolist(),
            "observation.state_field_valid": validity.tolist(),
        }),
        parquet_path,
    )

    latent_dir = root / "latents" / name
    latent_dir.mkdir(parents=True)

    for index in range(3):
        latent = np.full((16, 1, 2, 2), index, dtype=np.float16)
        np.save(latent_dir / f"latent_{index:06d}.npy", latent)

    metadata = {
        "source_frames": frame_count,
        "latent_frames": 3,
        "padding_frames": 0,
        "temporal_group_size": 4,
        "latent_channels": 16,
        "latent_height": 2,
        "latent_width": 2,
        "source_fps": 20.0,
    }
    (latent_dir / "metadata.json").write_text(json.dumps(metadata))

    return {
        "episode": name,
        "parquet": str(parquet_path),
        "frame_count": frame_count,
    }


def create_dataset(root, episodes, **kwargs):
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"episodes": episodes}))

    return LatentSequenceDataset(
        manifest,
        latent_root=root / "latents",
        **kwargs,
    )


def test_latent_shapes_and_temporal_alignment(tmp_path):
    episode = create_episode(tmp_path, "episode_0")
    dataset = create_dataset(
        tmp_path, [episode], history_length=2, exclude_gui=False
    )

    sample = dataset[0]

    assert sample["history_latents"].shape == (2, 16, 2, 2)
    assert sample["history_actions"].shape == (1, 22)
    assert sample["target_latent"].shape == (16, 2, 2)
    assert sample["target_action"].shape == (22,)

    assert sample["history_latents"][:, 0, 0, 0].tolist() == [0, 1]
    assert sample["target_latent"][0, 0, 0].item() == 2
    assert sample["target_action"][0].item() == 4.0
    assert sample["target_action"][2].item() == 1.0


def test_history_length_one_has_no_history_actions(tmp_path):
    episode = create_episode(tmp_path, "episode_0")
    dataset = create_dataset(
        tmp_path, [episode], history_length=1, exclude_gui=False
    )

    sample = dataset[0]

    assert sample["history_latents"].shape == (1, 16, 2, 2)
    assert sample["history_actions"].shape == (0, 22)
    assert sample["target_latent"][0, 0, 0].item() == 1


def test_gui_filter_excludes_sequences_touching_gui_frames(tmp_path):
    episode = create_episode(tmp_path, "episode_0", gui_frames=(2,))

    unfiltered = create_dataset(
        tmp_path, [episode], history_length=2, exclude_gui=False
    )
    assert len(unfiltered) == 1

    with pytest.raises(ValueError, match="No valid latent sequence"):
        create_dataset(
            tmp_path, [episode], history_length=2, exclude_gui=True
        )


def test_episode_selection_and_isolation(tmp_path):
    first = create_episode(tmp_path, "episode_0")
    second = create_episode(tmp_path, "episode_1")

    dataset = create_dataset(
        tmp_path,
        [first, second],
        history_length=1,
        exclude_gui=False,
        episode_names=["episode_1"],
    )

    assert len(dataset.episodes) == 1
    assert dataset.episodes[0]["metadata"].name == "episode_1"


def test_rejects_missing_latent_file(tmp_path):
    episode = create_episode(tmp_path, "episode_0")
    latent = tmp_path / "latents" / "episode_0" / "latent_000001.npy"
    latent.unlink()

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"episodes": [episode]}))

    with pytest.raises(FileNotFoundError):
        LatentSequenceDataset(
            manifest,
            latent_root=tmp_path / "latents",
            history_length=1,
            exclude_gui=False,
        )

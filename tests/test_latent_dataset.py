from pathlib import Path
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


def test_composite_episode_ids_prevent_group_collisions(tmp_path):
    first = create_episode(tmp_path, "episode_000000")
    second = create_episode(tmp_path, "episode_000000_second")

    first["episode"] = "episode_000000"
    first["group"] = "6xx"
    first["chunk"] = "chunk-000"

    second["episode"] = "episode_000000"
    second["group"] = "10xx"
    second["chunk"] = "chunk-000"

    # Give the second episode its own source and latent directory.
    second_parquet = Path(second["parquet"])
    second_parquet.parent.mkdir(parents=True, exist_ok=True)
    second["parquet"] = str(second_parquet)

    # Both manifest entries now have the same episode filename.
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"episodes": [first, second]}))

    from worldforge.latent_index import load_latent_index

    with pytest.raises(FileNotFoundError):
        load_latent_index(manifest, tmp_path / "latents")


def test_ambiguous_bare_episode_selection_is_rejected(tmp_path):
    first = create_episode(tmp_path, "episode_000000")
    first["group"] = "6xx"
    first["chunk"] = "chunk-000"

    second = create_episode(tmp_path, "episode_000001")
    second["episode"] = "episode_000000"
    second["group"] = "10xx"
    second["chunk"] = "chunk-000"

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"episodes": [first, second]}))

    from worldforge.latent_index import load_latent_index

    # Both composite latent directories must exist for the index to load.
    for item, source_name in (
        (first, "episode_000000"),
        (second, "episode_000001"),
    ):
        source = tmp_path / "latents" / source_name
        destination = (
            tmp_path / "latents" /
            f"{item['group']}__{item['chunk']}__{item['episode']}"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)

    with pytest.raises(ValueError, match="Ambiguous episode name"):
        LatentSequenceDataset(
            manifest,
            latent_root=tmp_path / "latents",
            history_length=1,
            exclude_gui=False,
            episode_names=["episode_000000"],
        )


def test_same_episode_name_loads_from_distinct_composite_directories(tmp_path):
    from worldforge.latent_index import load_latent_index

    first = create_episode(tmp_path, "source_a")
    second = create_episode(tmp_path, "source_b")

    first.update({
        "episode": "episode_000000",
        "group": "6xx",
        "chunk": "chunk-000",
    })
    second.update({
        "episode": "episode_000000",
        "group": "10xx",
        "chunk": "chunk-000",
    })

    latent_root = tmp_path / "latents"
    (latent_root / "source_a").rename(
        latent_root / "6xx__chunk-000__episode_000000"
    )
    (latent_root / "source_b").rename(
        latent_root / "10xx__chunk-000__episode_000000"
    )

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"episodes": [first, second]}))

    indexed = load_latent_index(manifest, latent_root)

    assert len(indexed) == 2
    assert {episode.episode_id for episode in indexed} == {
        "6xx__chunk-000__episode_000000",
        "10xx__chunk-000__episode_000000",
    }

    dataset = LatentSequenceDataset(
        manifest,
        latent_root=latent_root,
        history_length=1,
        exclude_gui=False,
    )

    assert len(dataset.episodes) == 2
    assert len(dataset) == 4


def test_selected_episode_ignores_unencoded_unselected_episode(tmp_path):
    encoded = create_episode(tmp_path, "episode_encoded")
    unencoded = dict(encoded)
    unencoded["episode"] = "episode_unencoded"

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"episodes": [encoded, unencoded]}))

    dataset = LatentSequenceDataset(
        manifest,
        latent_root=tmp_path / "latents",
        history_length=1,
        exclude_gui=False,
        episode_names=["episode_encoded"],
    )

    assert len(dataset.episodes) == 1
    assert dataset.episodes[0]["metadata"].name == "episode_encoded"
    assert len(dataset) > 0

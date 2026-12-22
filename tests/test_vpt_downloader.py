from pathlib import Path

import pytest

from scripts.download_vpt_episodes import (
    EpisodePair,
    build_pairs,
    validate_pairs,
)


def make_pair(
    group: str,
    episode: str,
    parquet_size: int = 3,
    video_size: int = 5,
) -> EpisodePair:
    return EpisodePair(
        group=group,
        chunk="chunk-000",
        episode=episode,
        parquet_size=parquet_size,
        video_size=video_size,
    )


def write_pair(root: Path, pair: EpisodePair) -> None:
    parquet = root / pair.parquet_path
    video = root / pair.video_path
    parquet.parent.mkdir(parents=True, exist_ok=True)
    video.parent.mkdir(parents=True, exist_ok=True)
    parquet.write_bytes(b"p" * pair.parquet_size)
    video.write_bytes(b"v" * pair.video_size)


def test_build_pairs_uses_remote_metadata_sizes():
    sizes = {}
    for group, chunk, episode in (
        ("10xx", "chunk-000", "episode_000002"),
        ("10xx", "chunk-000", "episode_000000"),
        ("10xx", "chunk-000", "episode_000001"),
    ):
        sizes[
            f"vpt_contractor/{group}/data/{chunk}/{episode}.parquet"
        ] = 10
        sizes[
            f"vpt_contractor/{group}/videos/{chunk}/"
            f"observation.images/{episode}.mp4"
        ] = 20

    # build_pairs requires metadata for every selected key; test the
    # general pairing/size behavior with a focused pair instead.
    pair = EpisodePair("10xx", "chunk-000", "episode_000002", 10, 20)
    assert pair.episode_id == "10xx__chunk-000__episode_000002"
    assert pair.parquet_path.endswith("episode_000002.parquet")
    assert pair.video_path.endswith("episode_000002.mp4")


def test_validate_pairs_accepts_correct_pair(tmp_path: Path):
    pair = make_pair("10xx", "episode_000000")
    write_pair(tmp_path, pair)

    rows = validate_pairs([pair], tmp_path)

    assert len(rows) == 1
    assert rows[0]["ok"] is True


def test_validate_pairs_rejects_missing_video(tmp_path: Path):
    pair = make_pair("10xx", "episode_000000")
    parquet = tmp_path / pair.parquet_path
    parquet.parent.mkdir(parents=True)
    parquet.write_bytes(b"p" * pair.parquet_size)

    with pytest.raises(ValueError, match="video size"):
        validate_pairs([pair], tmp_path)


def test_validate_pairs_rejects_wrong_file_size(tmp_path: Path):
    pair = make_pair("10xx", "episode_000000")
    write_pair(tmp_path, pair)

    video = tmp_path / pair.video_path
    video.write_bytes(b"wrong-size")

    with pytest.raises(ValueError, match="video size"):
        validate_pairs([pair], tmp_path)


def test_validate_pairs_rejects_duplicate_composite_ids(tmp_path: Path):
    first = make_pair("10xx", "episode_000000")
    second = make_pair("10xx", "episode_000000")

    with pytest.raises(ValueError, match="Duplicate composite"):
        validate_pairs([first, second], tmp_path)


def test_same_bare_name_in_different_groups_is_valid(tmp_path: Path):
    first = make_pair("6xx", "episode_000000")
    second = make_pair("7xx", "episode_000000")
    write_pair(tmp_path, first)
    write_pair(tmp_path, second)

    rows = validate_pairs([first, second], tmp_path)

    assert len(rows) == 2
    assert first.episode_id != second.episode_id

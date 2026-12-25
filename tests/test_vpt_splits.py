import pytest

from scripts.create_vpt_splits import (
    FIXED_ASSIGNMENTS,
    create_splits,
)


def make_episodes():
    episodes = []
    for index in range(22):
        group = "10xx" if index < 4 else f"group{index}"
        chunk = "chunk-000"
        episode = f"episode_{index:06d}"
        episodes.append({
            "id": f"{group}__{chunk}__{episode}",
            "group": group,
            "chunk": chunk,
            "episode": episode,
        })

    for index, identifier in enumerate(FIXED_ASSIGNMENTS):
        episodes[index]["id"] = identifier
        episodes[index]["group"] = identifier.split("__")[0]
        episodes[index]["episode"] = identifier.split("__")[2]

    return episodes


def test_split_counts_and_complete_coverage():
    episodes = make_episodes()
    result = create_splits(episodes)

    assert result["counts"] == {
        "train": 18,
        "validation": 2,
        "test": 2,
    }

    assigned = [
        item["id"]
        for rows in result["splits"].values()
        for item in rows
    ]

    assert len(assigned) == 22
    assert set(assigned) == {item["id"] for item in episodes}


def test_splits_are_disjoint():
    result = create_splits(make_episodes())

    groups = [
        {item["id"] for item in result["splits"][name]}
        for name in ("train", "validation", "test")
    ]

    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])


def test_split_is_reproducible():
    episodes = make_episodes()

    assert create_splits(episodes, seed=18) == create_splits(
        episodes, seed=18
    )


def test_different_seed_changes_assignments():
    episodes = make_episodes()

    first = create_splits(episodes, seed=18)
    second = create_splits(episodes, seed=7)

    assert first["splits"] != second["splits"]


def test_fixed_encoded_episodes_remain_in_assigned_splits():
    result = create_splits(make_episodes())

    assignments = {
        item["id"]: split
        for split, rows in result["splits"].items()
        for item in rows
    }

    for identifier, expected_split in FIXED_ASSIGNMENTS.items():
        assert assignments[identifier] == expected_split


def test_duplicate_episode_ids_are_rejected():
    episodes = make_episodes()
    episodes[1]["id"] = episodes[0]["id"]

    with pytest.raises(ValueError, match="duplicate"):
        create_splits(episodes)


def test_empty_manifest_is_rejected():
    with pytest.raises(ValueError, match="no episodes"):
        create_splits([])


def test_wrong_episode_count_is_rejected():
    with pytest.raises(ValueError, match="Expected 22"):
        create_splits(make_episodes()[:10])


def test_invalid_fixed_assignments_are_rejected():
    with pytest.raises(ValueError, match="missing"):
        create_splits(
            make_episodes(),
            fixed_assignments={"unknown_episode": "train"},
        )

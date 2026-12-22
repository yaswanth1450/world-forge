import pytest

from scripts.create_vpt_splits import create_splits


def make_episodes(count=22):
    return [
        {
            "id": f"group__chunk-000__episode_{index:06d}",
            "group": "group",
            "chunk": "chunk-000",
            "episode": f"episode_{index:06d}",
        }
        for index in range(count)
    ]


def test_split_counts_and_complete_coverage():
    episodes = make_episodes()
    result = create_splits(episodes, seed=42)

    assert result["counts"] == {
        "train": 18,
        "validation": 2,
        "test": 2,
    }

    assigned = [
        item["id"]
        for split in result["splits"].values()
        for item in split
    ]

    assert len(assigned) == 22
    assert set(assigned) == {item["id"] for item in episodes}


def test_splits_are_disjoint():
    result = create_splits(make_episodes())

    train = {item["id"] for item in result["splits"]["train"]}
    validation = {item["id"] for item in result["splits"]["validation"]}
    test = {item["id"] for item in result["splits"]["test"]}

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_split_is_reproducible():
    episodes = make_episodes()

    first = create_splits(episodes, seed=42)
    second = create_splits(episodes, seed=42)

    assert first == second


def test_different_seed_changes_assignments():
    episodes = make_episodes()

    first = create_splits(episodes, seed=42)
    second = create_splits(episodes, seed=7)

    assert first["splits"] != second["splits"]


def test_duplicate_episode_ids_are_rejected():
    episodes = make_episodes(3)
    episodes[1]["id"] = episodes[0]["id"]

    with pytest.raises(ValueError, match="duplicate"):
        create_splits(episodes)


def test_empty_manifest_is_rejected():
    with pytest.raises(ValueError, match="no episodes"):
        create_splits([])


def test_invalid_ratios_are_rejected():
    with pytest.raises(ValueError, match="sum"):
        create_splits(
            make_episodes(),
            train_ratio=0.8,
            validation_ratio=0.2,
        )

from __future__ import annotations
import json
import pytest
import torch
from worldforge.dit import ActionConditionedDiT
from worldforge.training import diffusion_loss, load_split_episode_ids
from scripts.create_vpt_splits import create_splits, validate_disjoint_splits

def _episodes():
    groups = ["10xx"] * 6 + ["6xx"] * 2 + ["7xx"] * 2 + ["8xx"] * 4 + ["9xx"] * 4 + ["6xx", "7xx", "8xx", "9xx"]
    rows = []
    for index, group in enumerate(groups):
        name = f"episode_{index:06d}"
        rows.append({"id": f"{group}__chunk-000__{name}", "group": group,
                     "chunk": "chunk-000", "episode": name, "frame_count": 100 + index})
    rows[0]["id"] = "10xx__chunk-000__episode_000001"
    rows[0]["episode"] = "episode_000001"
    rows[1]["id"] = "10xx__chunk-000__episode_000000"
    rows[1]["episode"] = "episode_000000"
    return rows

def test_create_vpt_splits_are_deterministic_and_respect_fixed_assignments():
    rows = _episodes()
    first = create_splits(rows, seed=18)
    assert first == create_splits(rows, seed=18)
    assert first["counts"] == {"train": 18, "validation": 2, "test": 2}
    assert "10xx__chunk-000__episode_000001" in {x["id"] for x in first["splits"]["train"]}
    assert "10xx__chunk-000__episode_000000" in {x["id"] for x in first["splits"]["validation"]}

def test_split_validator_rejects_cross_split_overlap():
    row = {"id": "10xx__chunk-000__episode_000001", "group": "10xx",
           "chunk": "chunk-000", "episode": "episode_000001"}
    with pytest.raises(ValueError, match="Episode leakage"):
        validate_disjoint_splits({"train": [row], "validation": [row], "test": []})

def test_load_split_episode_ids(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {"train": [{"id": "train-a"}],
        "validation": [{"id": "val-a"}], "test": [{"id": "test-a"}]}}))
    assert load_split_episode_ids(path, "train") == ["train-a"]
    assert load_split_episode_ids(path, "validation") == ["val-a"]

def test_load_split_rejects_unknown_split(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {}}))
    with pytest.raises(ValueError, match="split_name"):
        load_split_episode_ids(path, "dev")

def test_load_split_rejects_duplicates(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": {"train": [{"id": "a"}, {"id": "a"}]}}))
    with pytest.raises(ValueError, match="duplicate"):
        load_split_episode_ids(path, "train")

def test_diffusion_loss_backpropagates():
    torch.manual_seed(3)
    model = ActionConditionedDiT(latent_channels=2, action_dim=3, history_length=2,
        patch_size=2, dimension=16, depth=1, heads=4)
    batch = {"history_latents": torch.randn(2, 2, 2, 4, 4),
        "history_actions": torch.randn(2, 1, 3), "target_latent": torch.randn(2, 2, 4, 4),
        "target_action": torch.randn(2, 3)}
    loss = diffusion_loss(model, batch, noise_steps=8)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_action_normalizer_standardizes_mouse_and_preserves_keyboard():
    from worldforge.training import ActionNormalizer

    actions = torch.tensor([
        [1.0, 10.0, 1.0, 0.0],
        [3.0, 20.0, 0.0, 1.0],
        [5.0, 30.0, 1.0, 1.0],
    ])
    normalizer = ActionNormalizer(
        mouse_mean=actions[:, :2].mean(dim=0),
        mouse_std=actions[:, :2].std(dim=0, unbiased=False),
    )

    result = normalizer.normalize(actions)

    assert torch.allclose(result[:, :2].mean(dim=0), torch.zeros(2))
    assert torch.allclose(
        result[:, :2].std(dim=0, unbiased=False), torch.ones(2)
    )
    assert torch.equal(result[:, 2:], actions[:, 2:])


def test_action_normalizer_handles_zero_variance():
    from worldforge.training import ActionNormalizer

    normalizer = ActionNormalizer([5.0, 10.0], [1.0, 2.0])
    actions = torch.tensor([
        [5.0, 10.0, 1.0],
        [5.0, 10.0, 0.0],
    ])

    result = normalizer.normalize(actions)

    assert torch.equal(result[:, :2], torch.zeros(2, 2))
    assert torch.equal(result[:, 2:], actions[:, 2:])


def test_action_normalizer_state_round_trip():
    from worldforge.training import ActionNormalizer

    original = ActionNormalizer([2.0, -3.0], [4.0, 5.0])
    restored = ActionNormalizer.from_state_dict(original.state_dict())
    actions = torch.tensor([[6.0, 2.0, 1.0]])

    assert torch.equal(
        original.normalize(actions),
        restored.normalize(actions),
    )


def test_action_normalizer_fit_uses_only_valid_transitions():
    from worldforge.training import ActionNormalizer

    class FakeDataset:
        episodes = [
            {
                "actions": torch.tensor([
                    [1.0, 10.0, 1.0],
                    [3.0, 20.0, 0.0],
                    [1000.0, 1000.0, 1.0],
                ]),
                "valid": [True, True, False],
            },
            {
                "actions": torch.tensor([
                    [5.0, 30.0, 1.0],
                    [7.0, 40.0, 0.0],
                ]),
                "valid": [True, True],
            },
        ]

    normalizer = ActionNormalizer.fit(FakeDataset())

    expected = torch.tensor([4.0, 25.0])
    assert torch.allclose(normalizer.mouse_mean, expected)


def test_run_epoch_normalizes_history_and_target_actions(monkeypatch):
    from worldforge.training import ActionNormalizer, _run_epoch

    captured = {}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def fake_diffusion_loss(model, batch, noise_steps):
        captured["history_actions"] = batch["history_actions"].clone()
        captured["target_action"] = batch["target_action"].clone()
        return model.weight.square()

    monkeypatch.setattr(
        "worldforge.training.diffusion_loss",
        fake_diffusion_loss,
    )

    batch = {
        "history_latents": torch.zeros(1, 2, 1, 2, 2),
        "history_actions": torch.tensor([[[2.0, 10.0, 1.0],
                                          [4.0, 20.0, 0.0]]]),
        "target_latent": torch.zeros(1, 1, 2, 2),
        "target_action": torch.tensor([[6.0, 30.0, 1.0]]),
    }

    normalizer = ActionNormalizer([2.0, 10.0], [2.0, 10.0])
    model = FakeModel()

    loss = _run_epoch(
        model=model,
        loader=[batch],
        optimizer=None,
        device=torch.device("cpu"),
        noise_steps=8,
        grad_clip=1.0,
        action_normalizer=normalizer,
    )

    assert loss == pytest.approx(1.0)
    assert torch.allclose(
        captured["history_actions"],
        torch.tensor([[[0.0, 0.0, 1.0],
                       [1.0, 1.0, 0.0]]]),
    )
    assert torch.allclose(
        captured["target_action"],
        torch.tensor([[2.0, 2.0, 1.0]]),
    )


def test_latent_normalizer_normalize_and_denormalize():
    from worldforge.latent_normalization import LatentNormalizer

    normalizer = LatentNormalizer([2.0, -1.0], [2.0, 4.0])
    latents = torch.tensor([
        [[[4.0, 6.0], [8.0, 10.0]], [[3.0, 7.0], [11.0, 15.0]]]
    ])

    normalized = normalizer.normalize(latents)

    expected = torch.tensor([
        [[[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0]]]
    ])
    assert torch.allclose(normalized, expected)
    assert torch.allclose(normalizer.denormalize(normalized), latents)


def test_latent_normalizer_supports_history_batch_shape():
    from worldforge.latent_normalization import LatentNormalizer

    normalizer = LatentNormalizer([1.0, 2.0], [2.0, 4.0])
    latents = torch.ones(3, 4, 2, 5, 6)
    normalized = normalizer.normalize(latents)

    assert normalized.shape == latents.shape
    assert torch.allclose(normalized[:, :, 0], torch.zeros_like(normalized[:, :, 0]))
    assert torch.allclose(
        normalized[:, :, 1],
        torch.full_like(normalized[:, :, 1], -0.25),
    )


def test_latent_normalizer_rejects_invalid_statistics():
    from worldforge.latent_normalization import LatentNormalizer

    with pytest.raises(ValueError, match="positive"):
        LatentNormalizer([0.0, 1.0], [1.0, 0.0])

    with pytest.raises(ValueError, match="finite"):
        LatentNormalizer([float("nan")], [1.0])


def test_latent_normalizer_state_round_trip():
    from worldforge.latent_normalization import LatentNormalizer

    original = LatentNormalizer([1.0, -2.0], [3.0, 4.0])
    restored = LatentNormalizer.from_state_dict(original.state_dict())
    values = torch.randn(2, 2, 4, 4)

    assert torch.equal(original.normalize(values), restored.normalize(values))


def test_compute_latent_stats_uses_training_episodes_only(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from worldforge.latent_normalization import compute_latent_stats

    episode_a = tmp_path / "a.npy"
    episode_b = tmp_path / "b.npy"
    np.save(episode_a, np.array([[[[1.0, 3.0]]], [[[10.0, 14.0]]]], dtype=np.float16))
    np.save(episode_b, np.array([[[[5.0, 7.0]]], [[[18.0, 22.0]]]], dtype=np.float16))

    episodes = [
        SimpleNamespace(
            episode_id="train-a",
            latent_channels=2,
            latent_height=1,
            latent_width=2,
            latent_files=(episode_a,),
        ),
        SimpleNamespace(
            episode_id="train-b",
            latent_channels=2,
            latent_height=1,
            latent_width=2,
            latent_files=(episode_b,),
        ),
    ]

    stats = compute_latent_stats(episodes)

    assert stats["split"] == "train"
    assert stats["episode_ids"] == ["train-a", "train-b"]
    assert stats["count_per_channel"] == 4
    assert stats["mean"] == pytest.approx([4.0, 16.0])
    assert stats["std"] == pytest.approx([2.2360679, 4.472136])


def test_compute_latent_stats_rejects_empty_episodes():
    from worldforge.latent_normalization import compute_latent_stats

    with pytest.raises(ValueError, match="At least one"):
        compute_latent_stats([])


def test_run_epoch_normalizes_history_and_target_latents(monkeypatch):
    from worldforge.latent_normalization import LatentNormalizer
    from worldforge.training import _run_epoch

    captured = {}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def fake_diffusion_loss(model, batch, noise_steps):
        captured["history_latents"] = batch["history_latents"].clone()
        captured["target_latent"] = batch["target_latent"].clone()
        return model.weight.square()

    monkeypatch.setattr(
        "worldforge.training.diffusion_loss",
        fake_diffusion_loss,
    )

    batch = {
        "history_latents": torch.tensor(
            [[[[[3.0, 5.0], [7.0, 9.0]],
               [[2.0, 6.0], [10.0, 14.0]]]]]
        ),
        "history_actions": torch.zeros(1, 1, 3),
        "target_latent": torch.tensor(
            [[[[3.0, 5.0], [7.0, 9.0]],
              [[2.0, 6.0], [10.0, 14.0]]]]
        ),
        "target_action": torch.zeros(1, 3),
    }

    normalizer = LatentNormalizer([1.0, 2.0], [2.0, 4.0])

    loss = _run_epoch(
        model=FakeModel(),
        loader=[batch],
        optimizer=None,
        device=torch.device("cpu"),
        noise_steps=8,
        grad_clip=1.0,
        latent_normalizer=normalizer,
    )

    expected = torch.tensor(
        [[[[[1.0, 2.0], [3.0, 4.0]],
           [[0.0, 1.0], [2.0, 3.0]]]]]
    )

    assert loss == pytest.approx(1.0)
    assert torch.allclose(captured["history_latents"], expected)
    assert torch.allclose(captured["target_latent"], expected.squeeze(1))


def test_history_noise_applies_only_during_training(monkeypatch):
    from worldforge.training import _run_epoch

    captured = {}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def fake_randn_like(tensor):
        return torch.ones_like(tensor)

    def fake_diffusion_loss(model, batch, noise_steps):
        captured["history"] = batch["history_latents"].clone()
        captured["target"] = batch["target_latent"].clone()
        return model.weight.square()

    monkeypatch.setattr(torch, "randn_like", fake_randn_like)
    monkeypatch.setattr("worldforge.training.diffusion_loss", fake_diffusion_loss)

    batch = {
        "history_latents": torch.zeros(1, 2, 1, 2, 2),
        "history_actions": torch.zeros(1, 1, 3),
        "target_latent": torch.zeros(1, 1, 2, 2),
        "target_action": torch.zeros(1, 3),
    }

    model = FakeModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    _run_epoch(
        model, [batch], optimizer, torch.device("cpu"),
        8, 1.0, history_noise_std=0.05,
    )

    assert torch.allclose(captured["history"], torch.full_like(captured["history"], 0.05))
    assert torch.count_nonzero(captured["target"]) == 0


def test_validation_history_is_not_augmented(monkeypatch):
    from worldforge.training import _run_epoch

    captured = {}

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def fake_diffusion_loss(model, batch, noise_steps):
        captured["history"] = batch["history_latents"].clone()
        return model.weight.square()

    monkeypatch.setattr(
        "worldforge.training.diffusion_loss", fake_diffusion_loss
    )

    batch = {
        "history_latents": torch.zeros(1, 2, 1, 2, 2),
        "history_actions": torch.zeros(1, 1, 3),
        "target_latent": torch.zeros(1, 1, 2, 2),
        "target_action": torch.zeros(1, 3),
    }

    _run_epoch(
        FakeModel(), [batch], None, torch.device("cpu"),
        8, 1.0, history_noise_std=0.05,
    )

    assert torch.count_nonzero(captured["history"]) == 0


@pytest.mark.parametrize("noise_std", [-0.01, float("nan"), float("inf")])
def test_run_epoch_rejects_invalid_history_noise_std(noise_std):
    from worldforge.training import _run_epoch

    with pytest.raises(ValueError, match="history_noise_std"):
        _run_epoch(
            torch.nn.Linear(1, 1), [], None, torch.device("cpu"),
            8, 1.0, history_noise_std=noise_std,
        )

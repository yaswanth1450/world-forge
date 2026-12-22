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

import pytest
import torch

from worldforge.dit import ActionConditionedDiT


@pytest.fixture
def model():
    return ActionConditionedDiT(
        latent_channels=16,
        action_dim=22,
        history_length=4,
        patch_size=5,
        dimension=64,
        depth=2,
        heads=4,
    )


def test_output_shape(model):
    batch = 2
    history = torch.randn(batch, 4, 16, 10, 15)
    history_actions = torch.randn(batch, 3, 22)
    target_action = torch.randn(batch, 22)
    noisy_target = torch.randn(batch, 16, 10, 15)
    timestep = torch.tensor([10, 20])

    output = model(
        noisy_target,
        timestep,
        history,
        history_actions,
        target_action,
    )

    assert output.shape == noisy_target.shape
    assert torch.isfinite(output).all()


def test_model_supports_single_history_frame():
    model = ActionConditionedDiT(
        latent_channels=16,
        action_dim=22,
        history_length=1,
        patch_size=5,
        dimension=64,
        depth=1,
        heads=4,
    )

    output = model(
        torch.randn(1, 16, 10, 10),
        torch.tensor([5]),
        torch.randn(1, 1, 16, 10, 10),
        torch.empty(1, 0, 22),
        torch.randn(1, 22),
    )

    assert output.shape == (1, 16, 10, 10)


def test_invalid_history_shape_raises(model):
    with pytest.raises(ValueError, match="history_latents"):
        model(
            torch.randn(1, 16, 10, 10),
            torch.tensor([5]),
            torch.randn(1, 3, 16, 10, 10),
            torch.randn(1, 3, 22),
            torch.randn(1, 22),
        )


def test_invalid_action_shape_raises(model):
    with pytest.raises(ValueError, match="target_action"):
        model(
            torch.randn(1, 16, 10, 10),
            torch.tensor([5]),
            torch.randn(1, 4, 16, 10, 10),
            torch.randn(1, 3, 22),
            torch.randn(1, 21),
        )


def test_gradients_reach_model_parameters(model):
    output = model(
        torch.randn(1, 16, 10, 10),
        torch.tensor([10]),
        torch.randn(1, 4, 16, 10, 10),
        torch.randn(1, 3, 22),
        torch.randn(1, 22),
    )

    output.square().mean().backward()

    assert any(
        parameter.grad is not None
        for parameter in model.parameters()
    )


def test_different_target_actions_can_change_output(model):
    model.eval()

    noisy = torch.randn(1, 16, 10, 10)
    history = torch.randn(1, 4, 16, 10, 10)
    history_actions = torch.zeros(1, 3, 22)
    timestep = torch.tensor([10])

    left = torch.zeros(1, 22)
    left[:, 1] = -1.0

    right = torch.zeros(1, 22)
    right[:, 1] = 1.0

    with torch.no_grad():
        left_output = model(
            noisy, timestep, history, history_actions, left
        )
        right_output = model(
            noisy, timestep, history, history_actions, right
        )

    assert not torch.allclose(left_output, right_output)


def test_rejects_non_divisible_latent_dimensions(model):
    with pytest.raises(ValueError, match="divisible"):
        model(
            torch.randn(1, 16, 11, 10),
            torch.tensor([10]),
            torch.randn(1, 4, 16, 11, 10),
            torch.randn(1, 3, 22),
            torch.randn(1, 22),
        )

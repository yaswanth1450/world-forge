"""Aggregate frame-rate VPT actions into Wan-VAE latent transitions."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


ACTION_DIM = 22
CAMERA_DIM = 2


def aggregate_actions(
    actions: NDArray[np.floating],
    source_frames: int,
    temporal_group_size: int = 4,
) -> NDArray[np.float32]:
    """Aggregate VPT frame transitions into latent-transition actions.

    VAE temporal layout:
      latent[0]: initial source frame
      latent[1]: next temporal group
      latent[2]: following temporal group
      ...

    VPT convention:
      action[i] produces frame[i + 1].

    Camera deltas are summed to preserve net movement.
    Binary controls are averaged to preserve activation fraction.

    The final Parquet action row is excluded because it does not
    correspond to a frame-to-next-frame transition.
    """
    if isinstance(source_frames, bool) or source_frames < 2:
        raise ValueError("source_frames must be an integer >= 2")

    if isinstance(temporal_group_size, bool) or temporal_group_size < 1:
        raise ValueError("temporal_group_size must be an integer >= 1")

    values = np.asarray(actions, dtype=np.float32)

    if values.ndim != 2 or values.shape[1] != ACTION_DIM:
        raise ValueError(f"actions must have shape (N, {ACTION_DIM})")

    if values.shape[0] < source_frames:
        raise ValueError(
            f"Expected at least {source_frames} action rows, "
            f"got {values.shape[0]}"
        )

    if not np.isfinite(values).all():
        raise ValueError("actions contain non-finite values")

    transitions = values[: source_frames - 1]

    binary = transitions[:, CAMERA_DIM:]
    if not np.isin(binary, (0.0, 1.0)).all():
        raise ValueError("Binary action dimensions must contain only 0 or 1")

    groups: list[np.ndarray] = []

    for start in range(0, len(transitions), temporal_group_size):
        window = transitions[start : start + temporal_group_size]

        aggregated = np.empty(ACTION_DIM, dtype=np.float32)
        aggregated[:CAMERA_DIM] = window[:, :CAMERA_DIM].sum(axis=0)
        aggregated[CAMERA_DIM:] = window[:, CAMERA_DIM:].mean(axis=0)

        groups.append(aggregated)

    return np.stack(groups, axis=0)

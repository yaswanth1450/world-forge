"""Action-conditioned dataset over precomputed VPT latent sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from worldforge.action_alignment import aggregate_actions
from worldforge.latent_index import (
    LatentEpisode,
    load_latent_index,
    manifest_episode_id,
)


class LatentSequenceDataset(Dataset):
    """Return latent history, intervening actions, and next latent target."""

    def __init__(
        self,
        manifest_path: str | Path,
        latent_root: str | Path | None = None,
        history_length: int = 4,
        exclude_gui: bool = True,
        episode_names: list[str] | None = None,
    ) -> None:
        if isinstance(history_length, bool) or not isinstance(
            history_length, int
        ) or history_length < 1:
            raise ValueError("history_length must be >= 1")

        self.history_length = history_length
        self.episodes: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int]] = []

        selected = set(episode_names) if episode_names is not None else None
        indexed = load_latent_index(
            manifest_path, latent_root, episode_ids=selected
        )
        if selected is not None and not selected:
            raise ValueError("episode_names must not be empty")

        manifest_file = Path(manifest_path)
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

        manifest_items = {
            manifest_episode_id(item): item
            for item in manifest["episodes"]
        }

        available_ids = {episode.episode_id for episode in indexed}
        available_names = {episode.name for episode in indexed}

        if selected is not None:
            # Accept both globally unique composite IDs and legacy names.
            unknown = selected - available_ids - available_names
            if unknown:
                raise ValueError(f"Unknown episode names/IDs: {sorted(unknown)}")

            # A bare name is only safe when it identifies exactly one episode.
            for name in selected & available_names:
                matches = [ep for ep in indexed if ep.name == name]
                if len(matches) > 1 and name not in available_ids:
                    raise ValueError(
                        f"Ambiguous episode name {name!r}; use a composite ID"
                    )

        for episode in indexed:
            if selected is not None and not (
                episode.episode_id in selected or episode.name in selected
            ):
                continue

            item = manifest_items[episode.episode_id]
            parquet_path = Path(item["parquet"])
            if not parquet_path.is_file():
                raise FileNotFoundError(parquet_path)

            table = pq.read_table(parquet_path)
            data = table.to_pydict()

            for column in (
                "action",
                "observation.state",
                "observation.state_field_valid",
            ):
                if column not in data:
                    raise ValueError(
                        f"Missing {column} in {episode.episode_id}"
                    )

            actions = np.asarray(data["action"], dtype=np.float32)
            states = np.asarray(
                data["observation.state"], dtype=np.float32
            )
            validity = np.asarray(
                data["observation.state_field_valid"], dtype=bool
            )

            count = episode.source_frames
            if actions.shape != (count, 22):
                raise ValueError(
                    f"Invalid action shape in {episode.episode_id}"
                )
            if states.shape != (count, 6) or validity.shape != (count, 6):
                raise ValueError(
                    f"Invalid state shape in {episode.episode_id}"
                )

            if not np.isfinite(actions).all() or not np.isfinite(states).all():
                raise ValueError(
                    f"Non-finite actions/states in {episode.episode_id}"
                )

            latent_actions = aggregate_actions(
                actions,
                source_frames=count,
                temporal_group_size=episode.temporal_group_size,
            )

            gui_closed = validity[:, 5] & (states[:, 5] == 0)
            transition_valid = (
                validity[:-1, :2].all(axis=1)
                & validity[1:, :2].all(axis=1)
            )
            if exclude_gui:
                transition_valid &= gui_closed[:-1] & gui_closed[1:]

            group_valid: list[bool] = []
            group_size = episode.temporal_group_size
            for start in range(0, count - 1, group_size):
                end = min(start + group_size, count - 1)
                group_valid.append(bool(transition_valid[start:end].all()))

            if len(group_valid) != episode.latent_frames - 1:
                raise ValueError(
                    f"Latent/action transition count mismatch "
                    f"in {episode.episode_id}"
                )

            episode_index = len(self.episodes)
            self.episodes.append({
                "metadata": episode,
                "actions": torch.from_numpy(latent_actions),
                "valid": group_valid,
            })

            for target_index in range(
                history_length, episode.latent_frames
            ):
                start_index = target_index - history_length
                if all(group_valid[start_index:target_index]):
                    self.samples.append((episode_index, target_index))

        if not self.episodes:
            raise ValueError("No episodes selected")
        if not self.samples:
            raise ValueError("No valid latent sequence samples found")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_latent(
        self,
        episode: LatentEpisode,
        index: int,
    ) -> torch.Tensor:
        path = episode.latent_files[index]
        array = np.load(path, allow_pickle=False)

        expected = (
            episode.latent_channels,
            1,
            episode.latent_height,
            episode.latent_width,
        )
        if array.shape != expected:
            raise ValueError(
                f"Invalid latent shape in {path}: "
                f"{array.shape}, expected {expected}"
            )
        if array.dtype not in (np.float16, np.float32):
            raise ValueError(
                f"Unsupported latent dtype in {path}: {array.dtype}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite latent values in {path}")

        return torch.from_numpy(array[:, 0].copy())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_index, target_index = self.samples[index]
        episode_data = self.episodes[episode_index]
        metadata: LatentEpisode = episode_data["metadata"]

        start_index = target_index - self.history_length

        history = torch.stack([
            self._load_latent(metadata, latent_index)
            for latent_index in range(start_index, target_index)
        ])

        target = self._load_latent(metadata, target_index)

        actions: torch.Tensor = episode_data["actions"]
        history_actions = actions[start_index : target_index - 1]
        target_action = actions[target_index - 1]

        return {
            "history_latents": history,
            "history_actions": history_actions,
            "target_latent": target,
            "target_action": target_action,
        }

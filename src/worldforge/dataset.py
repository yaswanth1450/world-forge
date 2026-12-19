"""PyTorch dataset for action-conditioned VPT video transitions."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset


class VPTSequenceDataset(Dataset):
    """Return historical frames/actions and the next target frame/action."""

    def __init__(
        self,
        manifest_path: str | Path,
        history_length: int = 4,
        exclude_gui: bool = True,
        episode_names: list[str] | None = None,
    ) -> None:
        if history_length < 1:
            raise ValueError("history_length must be >= 1")

        selected = set(episode_names) if episode_names is not None else None
        if selected is not None and not selected:
            raise ValueError("episode_names must not be empty")

        self.history_length = history_length
        self.episodes: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int]] = []
        self._captures: dict[int, cv2.VideoCapture] = {}
        self._capture_pid = os.getpid()

        manifest_file = Path(manifest_path)
        if not manifest_file.is_file():
            raise FileNotFoundError(manifest_file)

        try:
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid manifest JSON: {manifest_file}") from exc

        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be a JSON object")
        if not isinstance(manifest.get("episodes"), list):
            raise ValueError("Manifest must contain an episodes list")

        seen_names: set[str] = set()

        for item in manifest["episodes"]:
            if not isinstance(item, dict):
                raise ValueError("Each manifest episode must be an object")

            required = ("episode", "parquet", "video")
            if any(
                not isinstance(item.get(key), str) or not item[key]
                for key in required
            ):
                raise ValueError(
                    "Each episode requires non-empty episode, parquet, and video paths"
                )

            name = item["episode"]
            if name in seen_names:
                raise ValueError(f"Duplicate episode name: {name}")
            seen_names.add(name)

            if selected is not None and name not in selected:
                continue

            parquet_path = Path(item["parquet"])
            video_path = Path(item["video"])

            if not parquet_path.is_file():
                raise FileNotFoundError(parquet_path)
            if not video_path.is_file():
                raise FileNotFoundError(video_path)

            table = pq.read_table(parquet_path)
            data = table.to_pydict()

            for column in (
                "action",
                "observation.state",
                "observation.state_field_valid",
            ):
                if column not in data:
                    raise ValueError(f"Missing {column} in {name}")

            actions = np.asarray(data["action"], dtype=np.float32)
            states = np.asarray(data["observation.state"], dtype=np.float32)
            validity = np.asarray(
                data["observation.state_field_valid"], dtype=bool
            )

            count = len(actions)
            if actions.shape != (count, 22):
                raise ValueError(f"Invalid action shape: {name}")
            if states.shape != (count, 6) or validity.shape != states.shape:
                raise ValueError(f"Invalid state shape: {name}")
            if count < 2:
                raise ValueError(f"Episode too short: {name}")
            if not np.isfinite(actions).all() or not np.isfinite(states).all():
                raise ValueError(f"Non-finite action/state values: {name}")

            if "frame_index" in data:
                frame_indices = np.asarray(
                    data["frame_index"], dtype=np.int64
                )
                if frame_indices.shape != (count,):
                    raise ValueError(f"Invalid frame_index shape: {name}")
                if not np.array_equal(frame_indices, np.arange(count)):
                    raise ValueError(
                        f"Frame indices must be contiguous and zero-based: {name}"
                    )

            manifest_count = item.get("frame_count")
            if manifest_count is not None:
                if (
                    isinstance(manifest_count, bool)
                    or not isinstance(manifest_count, int)
                    or manifest_count != count
                ):
                    raise ValueError(
                        f"Manifest/Parquet frame count mismatch for {name}: "
                        f"{manifest_count} != {count}"
                    )

            self._validate_video(video_path, count, name)

            gui_closed = validity[:, 5] & (states[:, 5] == 0)

            episode_index = len(self.episodes)
            self.episodes.append({
                "name": name,
                "video": str(video_path),
                "actions": actions,
                "states": states,
                "validity": validity,
                "count": count,
            })

            # t is the action that produces frame[t+1].
            for t in range(history_length - 1, count - 1):
                start = t - history_length + 1
                window = slice(start, t + 1)

                if not validity[window, :2].all():
                    continue
                if not validity[t + 1, :2].all():
                    continue

                if exclude_gui:
                    if not gui_closed[window].all() or not gui_closed[t + 1]:
                        continue

                self.samples.append((episode_index, t))

        if selected is not None:
            missing = selected - seen_names
            if missing:
                raise ValueError(f"Unknown episode names: {sorted(missing)}")

        if not self.episodes:
            raise ValueError("No episodes selected")
        if not self.samples:
            raise ValueError("No valid sequence samples found")

    @staticmethod
    def _validate_video(
        video_path: Path, expected_frames: int, episode_name: str
    ) -> None:
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Cannot open video for {episode_name}: {video_path}"
            )

        try:
            reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if reported != expected_frames:
                raise ValueError(
                    f"Video/Parquet frame count mismatch for {episode_name}: "
                    f"video={reported}, parquet={expected_frames}"
                )
        finally:
            capture.release()

    def __len__(self) -> int:
        return len(self.samples)

    def _get_capture(self, episode_index: int) -> cv2.VideoCapture:
        current_pid = os.getpid()

        # Do not reuse VideoCapture objects inherited through fork.
        if current_pid != self._capture_pid:
            self.close()
            self._capture_pid = current_pid

        if episode_index not in self._captures:
            path = self.episodes[episode_index]["video"]
            capture = cv2.VideoCapture(path)
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(f"Cannot open video: {path}")
            self._captures[episode_index] = capture

        return self._captures[episode_index]

    def _read_frame(
        self, episode_index: int, frame_index: int
    ) -> torch.Tensor:
        episode = self.episodes[episode_index]
        if not 0 <= frame_index < episode["count"]:
            raise IndexError(
                f"Frame index {frame_index} out of range for {episode['name']}"
            )

        capture = self._get_capture(episode_index)
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = capture.read()

        if not ok or frame is None:
            raise RuntimeError(
                f"Failed to decode frame {frame_index} from {episode['name']}"
            )

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        array = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        return torch.from_numpy(array)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_index, target_action_index = self.samples[index]
        episode = self.episodes[episode_index]

        start = target_action_index - self.history_length + 1

        history_frames = torch.stack([
            self._read_frame(episode_index, i)
            for i in range(start, target_action_index + 1)
        ])

        target_frame = self._read_frame(
            episode_index, target_action_index + 1
        )

        history_actions = torch.from_numpy(
            episode["actions"][start:target_action_index].copy()
        )
        target_action = torch.from_numpy(
            episode["actions"][target_action_index].copy()
        )

        return {
            "history_frames": history_frames,
            "history_actions": history_actions,
            "target_frame": target_frame,
            "target_action": target_action,
        }

    def close(self) -> None:
        captures = getattr(self, "_captures", {})
        for capture in captures.values():
            capture.release()
        captures.clear()

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_captures"] = {}
        state["_capture_pid"] = None
        return state

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

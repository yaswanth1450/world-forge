"""Convert sequential VPT Minecraft records into 22-D action vectors."""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_DIM = 22
CAMERA_SCALER = 360.0 / 2400.0

BINARY_KEYS = (
    "forward", "back", "left", "right", "jump", "sneak", "sprint",
    "attack", "use", "drop", "inventory",
    "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4", "hotbar.5",
    "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
)

KEYBOARD_MAPPING = {
    "key.keyboard.w": "forward",
    "key.keyboard.s": "back",
    "key.keyboard.a": "left",
    "key.keyboard.d": "right",
    "key.keyboard.space": "jump",
    "key.keyboard.left.shift": "sneak",
    "key.keyboard.left.control": "sprint",
    "key.keyboard.q": "drop",
    "key.keyboard.e": "inventory",
    **{
        f"key.keyboard.{slot}": f"hotbar.{slot}"
        for slot in range(1, 10)
    },
}


def _finite_number(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be numeric") from exc
    if not np.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


class VPTActionConverter:
    """Stateful converter. Call convert() in chronological frame order."""

    def __init__(self) -> None:
        self.frame_idx = 0
        self.attack_is_stuck = False
        self.previous_hotbar: int | None = None

    def convert(self, record: dict[str, Any]) -> np.ndarray:
        if not isinstance(record, dict):
            raise ValueError("record must be a dictionary")

        keyboard = record.get("keyboard", {})
        mouse = record.get("mouse", {})
        if not isinstance(keyboard, dict):
            raise ValueError("keyboard must be a dictionary")
        if not isinstance(mouse, dict):
            raise ValueError("mouse must be a dictionary")

        keys = keyboard.get("keys", [])
        buttons = mouse.get("buttons", [])
        new_buttons = mouse.get("newButtons", [])

        if not isinstance(keys, list) or not all(
            isinstance(key, str) for key in keys
        ):
            raise ValueError("keyboard.keys must be a list of strings")
        if not isinstance(buttons, list) or not all(
            isinstance(button, int) and not isinstance(button, bool)
            for button in buttons
        ):
            raise ValueError("mouse.buttons must be a list of integers")
        if not isinstance(new_buttons, list) or not all(
            isinstance(button, int) and not isinstance(button, bool)
            for button in new_buttons
        ):
            raise ValueError("mouse.newButtons must be a list of integers")

        # Match the OpenAI VPT recorder attack_is_stuck correction.
        if self.frame_idx == 0:
            if new_buttons == [0]:
                self.attack_is_stuck = True
        elif self.attack_is_stuck and 0 in new_buttons:
            self.attack_is_stuck = False

        effective_buttons = list(buttons)
        if self.attack_is_stuck:
            effective_buttons = [
                button for button in effective_buttons if button != 0
            ]

        vector = np.zeros(ACTION_DIM, dtype=np.float32)

        dx = _finite_number(mouse.get("dx", 0.0), "mouse.dx")
        dy = _finite_number(mouse.get("dy", 0.0), "mouse.dy")
        vector[0] = dy * CAMERA_SCALER
        vector[1] = dx * CAMERA_SCALER

        for key in keys:
            action = KEYBOARD_MAPPING.get(key)
            if action is not None:
                vector[2 + BINARY_KEYS.index(action)] = 1.0

        if 0 in effective_buttons:
            vector[2 + BINARY_KEYS.index("attack")] = 1.0
        if 1 in effective_buttons:
            vector[2 + BINARY_KEYS.index("use")] = 1.0

        current_hotbar = record.get("hotbar")
        if current_hotbar is not None:
            if (
                isinstance(current_hotbar, bool)
                or not isinstance(current_hotbar, int)
                or not 0 <= current_hotbar <= 8
            ):
                raise ValueError("hotbar must be an integer from 0 to 8")

            if (
                self.previous_hotbar is not None
                and current_hotbar != self.previous_hotbar
            ):
                key = f"hotbar.{current_hotbar + 1}"
                vector[2 + BINARY_KEYS.index(key)] = 1.0

            self.previous_hotbar = current_hotbar

        self.frame_idx += 1
        return vector

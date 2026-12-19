import numpy as np
import pytest

from worldforge.action_converter import (
    ACTION_DIM,
    BINARY_KEYS,
    VPTActionConverter,
)


def index(key):
    return 2 + BINARY_KEYS.index(key)


def test_output_shape_and_dtype():
    result = VPTActionConverter().convert({})
    assert result.shape == (ACTION_DIM,)
    assert result.dtype == np.float32


def test_forward_and_strafe_mapping():
    result = VPTActionConverter().convert({
        "keyboard": {"keys": ["key.keyboard.w", "key.keyboard.a"]}
    })
    assert result[index("forward")] == 1
    assert result[index("left")] == 1


def test_camera_pitch_and_yaw_mapping():
    result = VPTActionConverter().convert({
        "mouse": {"dx": 10, "dy": -20}
    })
    assert result[0] == pytest.approx(-3.0)
    assert result[1] == pytest.approx(1.5)


def test_mouse_buttons():
    result = VPTActionConverter().convert({
        "mouse": {"buttons": [0, 1]}
    })
    assert result[index("attack")] == 1
    assert result[index("use")] == 1


def test_hotbar_transition():
    converter = VPTActionConverter()
    converter.convert({"hotbar": 2})
    result = converter.convert({"hotbar": 4})
    assert result[index("hotbar.5")] == 1
    assert result[index("hotbar.3")] == 0


def test_unchanged_hotbar_does_not_activate():
    converter = VPTActionConverter()
    converter.convert({"hotbar": 3})
    result = converter.convert({"hotbar": 3})
    assert not np.any(result[2:])


def test_attack_stuck_suppressed_until_fresh_press():
    converter = VPTActionConverter()

    first = converter.convert({
        "mouse": {"buttons": [0], "newButtons": [0]}
    })
    second = converter.convert({
        "mouse": {"buttons": [0], "newButtons": []}
    })
    assert first[index("attack")] == 0
    assert second[index("attack")] == 0
    assert converter.attack_is_stuck is True

    fresh_press = converter.convert({
        "mouse": {"buttons": [0], "newButtons": [0]}
    })
    assert fresh_press[index("attack")] == 1
    assert converter.attack_is_stuck is False


def test_attack_not_suppressed_without_initial_stuck_marker():
    converter = VPTActionConverter()
    result = converter.convert({
        "mouse": {"buttons": [0], "newButtons": []}
    })
    assert result[index("attack")] == 1


def test_invalid_camera_value_is_rejected():
    with pytest.raises(ValueError):
        VPTActionConverter().convert({
            "mouse": {"dx": float("nan")}
        })


def test_invalid_hotbar_is_rejected():
    with pytest.raises(ValueError):
        VPTActionConverter().convert({"hotbar": 9})


def test_invalid_record_is_rejected():
    with pytest.raises(ValueError):
        VPTActionConverter().convert(None)


def test_invalid_mouse_buttons_are_rejected():
    with pytest.raises(ValueError):
        VPTActionConverter().convert({
            "mouse": {"buttons": ["attack"]}
        })

import pytest

from worldforge.alignment import validate_alignment


def make_records(count: int) -> list[dict]:
    return [{"tick": index} for index in range(count)]


def test_exact_alignment():
    report = validate_alignment(make_records(3), 3)

    assert report["paired_records"] == 3
    assert report["unmatched_video_frames"] == 0
    assert report["unmatched_action_records"] == 0
    assert report["count_alignment"] is True


def test_extra_video_frame():
    report = validate_alignment(make_records(3), 4)

    assert report["paired_records"] == 3
    assert report["unmatched_video_frames"] == 1
    assert report["unmatched_action_records"] == 0
    assert report["frame_count_difference"] == 1


def test_extra_action_record():
    report = validate_alignment(make_records(4), 3)

    assert report["paired_records"] == 3
    assert report["unmatched_video_frames"] == 0
    assert report["unmatched_action_records"] == 1


def test_non_consecutive_ticks():
    records = [{"tick": 0}, {"tick": 1}, {"tick": 3}]

    report = validate_alignment(records, 3)

    assert report["non_consecutive_ticks"] == 1
    assert report["tick_sequence_valid"] is False


def test_missing_ticks_are_allowed():
    records = [{"tick": 0}, {}, {"tick": 2}]

    report = validate_alignment(records, 3)

    assert report["first_tick"] == 0
    assert report["last_tick"] == 2
    assert report["non_consecutive_ticks"] == 0


def test_invalid_tick_is_rejected():
    records = [{"tick": 0}, {"tick": "1"}]

    with pytest.raises(ValueError, match="Invalid tick"):
        validate_alignment(records, 2)


def test_negative_frame_count_is_rejected():
    with pytest.raises(ValueError, match="cannot be negative"):
        validate_alignment(make_records(1), -1)

"""Tests for the calibrated-range joint guard."""

from lerobot.robots.calibration_limits import ensure_within_calibrated_range

_LIMITS = {
    "elbow_flex": (-97.7, 97.7),
    "shoulder_lift": (-102.5, 102.5),
    "gripper": (0.0, 100.0),
}


def test_inside_limits_is_untouched() -> None:
    goal = {"elbow_flex": 40.0, "shoulder_lift": -50.0, "gripper": 12.0}

    assert ensure_within_calibrated_range(goal, _LIMITS, 0.0) == goal


def test_outside_limits_is_clamped() -> None:
    goal = {"elbow_flex": 120.0, "shoulder_lift": -140.0, "gripper": -3.0}

    clamped = ensure_within_calibrated_range(goal, _LIMITS, 0.0)

    assert clamped == {"elbow_flex": 97.7, "shoulder_lift": -102.5, "gripper": 0.0}


def test_positive_margin_shrinks_and_negative_margin_expands() -> None:
    goal = {"shoulder_lift": -104.0}

    assert ensure_within_calibrated_range(goal, _LIMITS, 3.0) == {"shoulder_lift": -99.5}
    # Negative margin covers a calibration measured slightly narrower than the
    # real motion range (red-bowl demos overshoot by up to 3.2 units).
    assert ensure_within_calibrated_range(goal, _LIMITS, -4.0) == {"shoulder_lift": -104.0}


def test_motor_map_margin_is_per_joint() -> None:
    goal = {"shoulder_lift": -104.0, "gripper": 1.0}

    clamped = ensure_within_calibrated_range(
        goal, _LIMITS, {"shoulder_lift": -4.0, "gripper": 0.0}
    )

    assert clamped == {"shoulder_lift": -104.0, "gripper": 1.0}


def test_margin_wider_than_range_pins_the_midpoint() -> None:
    limits = {"elbow_flex": (0.0, 4.0)}

    assert ensure_within_calibrated_range({"elbow_flex": 10.0}, limits, 5.0) == {
        "elbow_flex": 2.0
    }

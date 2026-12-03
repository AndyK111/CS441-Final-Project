"""Test fixed motor votes and learning through reward-modulated synapses."""
import pytest

from cl1_sim.electrodes import ACTIVE_CHANNELS
from cl1_sim.experiment.specification import CursorTrackingTest, read_tracking_test
from cl1_sim.experiment.tracking import MOTOR, SENSORY, move_cursor, nearest_heading, target_position


def test_readout_uses_only_motor_spikes() -> None:
    """Each motor spike votes for its fixed heading, and silence holds still."""
    assert len(set(SENSORY + MOTOR)) == 32
    assert set(SENSORY + MOTOR) <= set(ACTIVE_CHANNELS)
    for heading in range(16):
        counts = tuple(int(i == heading) for i in range(16))
        position, decoded = move_cursor((0, 0), counts)
        assert decoded == nearest_heading(*position) == heading
    assert move_cursor((0, 0), (0,) * 16) == ((0, 0), None)


def test_target_paths_and_invalid_settings() -> None:
    """A stationary target holds its bearing, and an orbit visits all sixteen headings."""
    stationary = CursorTrackingTest(20, 3, 0)
    assert target_position(stationary, 0) == target_position(stationary, 19)
    orbit = CursorTrackingTest(16, 15, 16)
    assert [nearest_heading(*target_position(orbit, i)) for i in range(16)] == [15, *range(15)]
    for invalid in (dict(ticks=0), dict(start_heading=16), dict(target_period_ticks=1)):
        with pytest.raises(ValueError):
            read_tracking_test(dict(ticks=2, start_heading=0, target_period_ticks=0) | invalid)


def test_live_motor_readout_follows_a_moving_target() -> None:
    """Run the actual SDK loop and check tracking error against the stationary center."""
    from cl1_sim.experiment.tracking import run_cursor_tracking
    from cl1_sim.sdk import CultureSettings

    result: dict = {}
    run_cursor_tracking(CultureSettings(100, 2, 1000, 40), CursorTrackingTest(96, 0, 96), "plastic", result)

    # A cursor at the center stays 0.65 units away throughout this orbit.
    assert result["tracking"]["mean_distance"] < 0.15
    assert len(result["trajectory"]) == 96
    assert result["practice"][-1]["correct"] >= result["practice"][0]["correct"] + 8

    frozen: dict = {}
    run_cursor_tracking(CultureSettings(100, 2, 1000, 40), CursorTrackingTest(96, 0, 96), "frozen", frozen)
    assert frozen["tracking"]["mean_distance"] > result["tracking"]["mean_distance"] + 0.3

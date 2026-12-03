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

    settings = CultureSettings(100, 2, 1000, 40)
    task = CursorTrackingTest(384, 0, 96)
    result: dict = {}
    run_cursor_tracking(settings, task, "plastic", result)
    rows = result["trajectory"]

    # The first tick starts at frame zero. Each action receives credit against the same target.
    assert rows[0]["end_frame"] == 1000
    for row in rows:
        progress = (row["error_before"] - row["error_after"]) / 0.08
        assert row["feedback"] == round(max(-1.0, min(1.0, progress)), 1)

    # Compare the fourth complete orbit with an identical culture whose synapses are frozen.
    frozen: dict = {}
    run_cursor_tracking(settings, task, "frozen", frozen)
    last_lap = sum(row["error_after"] for row in rows[-96:]) / 96
    frozen_lap = sum(row["error_after"] for row in frozen["trajectory"][-96:]) / 96
    assert last_lap < frozen_lap - 0.2

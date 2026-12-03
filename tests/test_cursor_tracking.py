"""Test fixed motor votes and learning through reward-modulated synapses."""
import pytest

from cl1_sim.electrodes import ACTIVE_CHANNELS, MOTOR_GROUPS, REINFORCEMENT_CHANNEL, SENSORY
from cl1_sim.experiment.specification import CursorTrackingTest, read_tracking_test
from cl1_sim.experiment.tracking import move_cursor, nearest_heading, target_position


def test_readout_uses_only_motor_spikes() -> None:
    """Each motor spike votes for its fixed heading, and silence holds still."""
    assigned = [*SENSORY, REINFORCEMENT_CHANNEL, *(pin for group in MOTOR_GROUPS for pin in group)]
    assert sorted(assigned) == sorted(ACTIVE_CHANNELS)
    assert len(MOTOR_GROUPS) == 16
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


def test_sparse_culture_can_be_silent_during_tracking() -> None:
    """Check that a sparsely seeded culture can receive stimuli without moving the cursor."""
    from cl1_sim.experiment.tracking import run_cursor_tracking
    from cl1_sim.sdk import CultureSettings

    settings = CultureSettings(100, 2)
    task = CursorTrackingTest(8, 0, 96)
    result: dict = {}
    run_cursor_tracking(settings, task, "plastic", result)
    rows = result["trajectory"]

    # The first tick starts at frame zero. Each action receives credit against the same target.
    assert rows[0]["end_frame"] == 1000
    for row in rows:
        progress = (row["error_before"] - row["error_after"]) / 0.08
        assert row["feedback"] == round(max(-1.0, min(1.0, progress)), 1)

    assert all(tuple(row["cursor"]) == (0.0, 0.0) for row in rows)

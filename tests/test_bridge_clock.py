"""Exercise the boundary between the CL SDK frame clock and complete neural steps."""

import pytest
from cl.sim import DataSourceSpike, DataSourceStim, SimulatorDataSourceMetadata

from cl1_sim.bridge.clock import SDK_FRAME_US, SequentialFrameClock, schedule_committed_phases


def test_sdk_rate_and_causal_spike_rounding() -> None:
    """Check the pinned rate and both aligned and fractional completion frames."""
    assert SimulatorDataSourceMetadata().frames_per_second * SDK_FRAME_US == 1_000_000
    clock = SequentialFrameClock(neural_step_us=100)
    assert [clock.spike_delivery_frame(t) for t in (0, 100, 200, 300)] == [3, 5, 8, 10]
    # Integer arithmetic also covers long runs without accumulating frame drift.
    assert clock.spike_delivery_frame(1_000_000_000) == 25_000_003


def test_single_frame_reads_preserve_ties_and_pending_spikes() -> None:
    """Split at every SDK frame and return each detection once, including tied channels."""
    clock = SequentialFrameClock(neural_step_us=100)
    deliveries: list[list[DataSourceSpike]] = []
    for frame in range(7):
        complete_us = clock.completed_time_for_read(frame, 1)
        assert complete_us == (frame + 1) * 40 // 100 * 100
        events: list[DataSourceSpike] = []
        if frame == 2:  # Step [0, 100) completed, SDK frame 3 is still outside this batch.
            events = [DataSourceSpike(3, 45), DataSourceSpike(3, 18)]
        if frame == 4:
            events = [DataSourceSpike(5, 18)]
        deliveries.append(clock.finish_read(frame + 1, events))
    assert deliveries == [[], [], [], [DataSourceSpike(3, 18), DataSourceSpike(3, 45)], [],
                          [DataSourceSpike(5, 18)], []]


def test_sequential_read_validation_preserves_pending_events() -> None:
    """Reject invalid reads without consuming the event at the next frame."""
    clock = SequentialFrameClock(neural_step_us=100)
    assert clock.completed_time_for_read(0, 5) == 200
    clock.finish_read(5, [DataSourceSpike(5, 18)])
    for start, count in ((0, 1), (6, 1), (5, 0)):
        with pytest.raises(ValueError, match="Expected a positive read"):
            clock.completed_time_for_read(start, count)
    with pytest.raises(ValueError, match="previously delivered"):
        clock.finish_read(6, [DataSourceSpike(4, 5)])
    assert clock.finish_read(6, []) == [DataSourceSpike(5, 18)]


def test_phase_times_follow_delivered_timestamp_across_steps() -> None:
    """Use the delivered frame, preserve a 20 µs phase and shift a late pulse as a unit."""
    stim = DataSourceStim(
        timestamp=3,
        channel=18,
        intended_timestamp=1,
        phase_durations_us=(20, 160, 40),
        phase_currents_uA=(-1, 0, 1),
    )
    assert schedule_committed_phases(stim, 100) == [(120, 20, -1), (140, 160, 0), (300, 40, 1)]
    assert schedule_committed_phases(stim, 200) == [(200, 20, -1), (220, 160, 0), (380, 40, 1)]

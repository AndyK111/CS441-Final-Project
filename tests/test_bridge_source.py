"""Check producer lifecycle and real electrode events across uneven SDK read boundaries."""

import logging

import pytest
from cl.sim import DataSourceSpike, DataSourceStim

from cl1_sim.bridge.source import CultureDataSource


def test_source_reopens_and_delivers_a_boundary_spike_once() -> None:
    """A pulse in an unfinished step produces the same single detection in two sessions."""
    source = CultureDataSource(neuron_count=2, placement_seed=364, background_enabled=False)
    source.close()  # The SDK closes the metadata-only instance in the parent.
    assert source.metadata.frames_per_second == 25_000
    assert source.metadata.channel_count == 64 and not source.metadata.seekable
    stim = DataSourceStim(2, 5, phase_durations_us=(200, 200), phase_currents_uA=(1.0, -1.0))
    with pytest.raises(RuntimeError, match="Open the culture"):
        source.on_stim(stim)
    for _ in range(2):
        source.open()
        try:
            with pytest.raises(RuntimeError, match="already open"):
                source.open()
            assert not source.read(0, 2).spikes  # 80 µs, inside the first neural step.
            source.on_stim(stim)
            first_batch = source.read(2, 3)
            assert first_batch.frames is None and not first_batch.spikes
            assert source.read(5, 1).spikes == [DataSourceSpike(5, 5)]
            with pytest.raises(ValueError, match="beginning at SDK frame 6"):
                source.read(5, 1)
            assert not source.read(6, 94).spikes
        finally:
            source.close()
        with pytest.raises(RuntimeError, match="Open the culture"):
            source.read(0, 1)


def test_late_pulse_is_logged_and_reserved_electrodes_stay_silent(caplog: pytest.LogCaptureFixture) -> None:
    """Surface a delayed callback and deliver its full pulse at the next available step.

    @param caplog: Captured producer-side timing and reserved-channel messages.
    @type caplog: pytest.LogCaptureFixture
    """
    source = CultureDataSource(neuron_count=2, placement_seed=364, background_enabled=False)
    source.open()
    try:
        source.on_stim(DataSourceStim(0, 4, phase_durations_us=(200,), phase_currents_uA=(1.0,)))
        assert not source.read(0, 25).spikes
        with caplog.at_level(logging.WARNING):
            source.on_stim(DataSourceStim(2, 5, phase_durations_us=(200,), phase_currents_uA=(1.0,)))
        assert "shifted by 920 us" in caplog.text
        assert source.read(25, 25).spikes == [DataSourceSpike(30, 5)]
    finally:
        source.close()

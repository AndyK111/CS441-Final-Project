"""Exercise an unmodified public CL client against the imported culture data source."""

from time import perf_counter

import cl
import pytest
from cl.sim import clear_simulator_data_source, set_simulator_data_source


def test_public_client_stimulates_and_reads_the_culture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check a silent baseline, distant and local pulses, adjacent reads and SDK shutdown.

    @param monkeypatch: Isolate the SDK producer clock and visualization settings for this test.
    @type monkeypatch: pytest.MonkeyPatch
    """
    monkeypatch.setenv("CL_SDK_ACCELERATED_TIME", "1")
    monkeypatch.setenv("CL_SDK_VISUALISATION", "0")
    configuration: dict[str, int | bool] = \
    {
        "neuron_count": 2,
        "placement_seed": 364,
        "background_enabled": False,
    }
    set_simulator_data_source("cl1_sim.bridge.source:CultureDataSource", config=configuration)
    try:
        with cl.open() as device:
            start: int = device.timestamp()
            baseline = device.read(100, start, analysis=True)
            assert not baseline.spikes and not baseline.stims
            pulse = cl.StimDesign(200, 1.0, 200, -1.0)
            device.stim(45, pulse)
            distant = device.read(100, baseline.stop_timestamp, analysis=True)
            assert [stim.channel for stim in distant.stims] == [45] and not distant.spikes

            device.stim(5, pulse)
            committed: list[int] = []
            detected: list[tuple[int, int]] = []
            first_frame: int = distant.stop_timestamp
            for frame in range(first_frame, first_frame + 16):
                window = device.read(1, frame, analysis=True)
                committed.extend(stim.timestamp for stim in window.stims if stim.channel == 5)
                detected.extend((spike.timestamp, spike.channel) for spike in window.spikes)
                assert all(spike.timestamp == frame for spike in window.spikes)
            assert len(committed) == len(detected) == 1
            spike_frame, channel = detected[0]
            assert channel == 5 and 0 < spike_frame - committed[0] <= 8

            # Historical reads use the SDK ring buffer and leave the source moving forward.
            before = device.read(spike_frame - first_frame, first_frame, analysis=True)
            at_spike = device.read(1, spike_frame, analysis=True)
            assert not before.spikes
            assert [(s.timestamp, s.channel) for s in at_spike.spikes] == detected
            start_wall: float = perf_counter()
            quiet = device.read(2500, first_frame + 16, analysis=True)
            elapsed: float = perf_counter() - start_wall
            assert not quiet.spikes
            print(f"Near pulse frame {committed[0]}, spike frame {spike_frame}, channel {channel}.")
            print(f"Warm 2-neuron read: 2,500 frames (100 ms simulated) in {elapsed:.3f} s wall.")
    finally:
        clear_simulator_data_source()

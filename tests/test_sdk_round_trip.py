"""Check absolute pulse timing across SDK observation windows."""

from cl1_sim.sdk import CultureSettings


def test_queued_pulses_keep_absolute_timestamps() -> None:
    """Queue two same-contact pulses and a simultaneous second contact, then read across a boundary."""
    from cl1_sim.electrode_io import ElectrodeEvent, Phase, Pulse
    from cl1_sim.sdk import open_electrodes

    waveform = (Phase(100, 1.5), Phase(100, -1.5))  # Each phase crosses a 40 µs frame.
    settings = CultureSettings(100, 2, 1000, 40)
    with open_electrodes(settings) as client:
        client.send_pulse(Pulse(2, 18, waveform))
        client.send_pulse(Pulse(127, 18, waveform))
        client.send_pulse(Pulse(127, 19, waveform))
        first = client.read_frames(127)
        second = client.read_frames(30)
    assert first.delivered == (ElectrodeEvent(2, 18),)
    assert sorted(second.delivered) == [ElectrodeEvent(127, 18), ElectrodeEvent(127, 19)]
    assert all(event.frame < 127 for event in first.spikes)
    assert all(127 <= event.frame < 157 for event in second.spikes)

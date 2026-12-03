"""Check the current interface, refractory response and delayed signed transmission."""

import brian2 as b2
import numpy as np

from cl1_sim.culture.dynamics import build_spiking_culture
from cl1_sim.culture.geometry import generate_culture_geometry


def test_external_current_drives_a_silent_cell() -> None:
    """A resting cell fires under current and recovers after the drive ends."""
    culture = build_spiking_culture(generate_culture_geometry(1, 3), 4, 5, False)
    culture.network.run(20 * b2.ms)
    assert culture.spikes.num_spikes == 0
    culture.neurons.external_current = 400 * b2.pA
    culture.network.run(50 * b2.ms)
    times_ms = culture.spikes.t[:] / b2.ms
    assert len(times_ms) >= 2 and times_ms[0] >= 20
    assert np.min(np.diff(times_ms)) > 2
    culture.neurons.external_current = 0 * b2.pA
    culture.network.run(25 * b2.ms)
    assert culture.spikes.num_spikes == len(times_ms)


def test_delayed_excitation_triggers_target_and_inhibition_prevents_firing() -> None:
    """Compare the same near-threshold target after either sign of input."""
    for excitatory, expected_spikes in [(True, 1), (False, 0)]:
        geometry = generate_culture_geometry(20, 3, (10, 10, 10), float(excitatory))
        culture = build_spiking_culture(geometry, 4, 5, False)
        source, target = int(culture.synapses.i[0]), int(culture.synapses.j[0])
        culture.neurons.v[source] = -49 * b2.mV
        culture.neurons.v[target] = -50.1 * b2.mV
        # Balance leak at the target's initial voltage to isolate the synaptic input.
        culture.neurons.external_current[target] = 149 * b2.pA
        culture.network.run(1 * b2.ms)
        assert culture.neurons.synaptic_current[target] == 0 * b2.pA
        culture.network.run(0.1 * b2.ms)
        signed_current = culture.neurons.synaptic_current[target] / b2.pA
        np.testing.assert_allclose(signed_current, 20 if excitatory else -20)
        culture.network.run(7 * b2.ms)
        assert culture.spikes.count[target] == expected_spikes


def test_inhibition_delays_an_otherwise_spiking_target() -> None:
    """Compare first-spike latency under identical drive with and without inhibition."""
    latencies_ms: list[float] = []
    for stimulate_inhibitor in (False, True):
        geometry = generate_culture_geometry(20, 3, (10, 10, 10), 0.0)
        culture = build_spiking_culture(geometry, 4, 5, False)
        source, target = int(culture.synapses.i[0]), int(culture.synapses.j[0])
        culture.neurons.v[target] = -50.2 * b2.mV
        culture.neurons.external_current[target] = 160 * b2.pA
        if stimulate_inhibitor:
            culture.neurons.v[source] = -49 * b2.mV
        culture.network.run(20 * b2.ms)
        target_times = culture.spikes.spike_trains()[target]
        assert len(target_times) > 0
        latencies_ms.append(float(target_times[0] / b2.ms))
    assert latencies_ms[1] > latencies_ms[0] + 1

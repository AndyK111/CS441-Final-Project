"""Drive known spike pairs to check weight direction, bounds and frozen evaluation."""

import brian2 as b2
import numpy as np
import pytest

from cl1_sim.culture.dynamics import SpikingCulture, build_spiking_culture
from cl1_sim.culture.geometry import generate_culture_geometry
from cl1_sim.culture.plasticity import set_plasticity_enabled


def drive_spike_pair(culture: SpikingCulture, causal: bool) -> None:
    """Force one pre/post pair on the first edge with a 6 ms separation.

    @param culture: Initially quiet culture with at least one connection.
    @type culture: SpikingCulture
    @param causal: Fire the presynaptic neuron first when true.
    @type causal: bool
    """
    source, target = int(culture.synapses.i[0]), int(culture.synapses.j[0])
    first, second = (source, target) if causal else (target, source)
    culture.neurons.v[first] = -49 * b2.mV
    culture.network.run(6 * b2.ms)
    culture.neurons.v[second] = -49 * b2.mV
    culture.network.run(2 * b2.ms)


@pytest.mark.parametrize("causal", [True, False])
def test_spike_pairs_change_weight_in_expected_direction(causal: bool) -> None:
    """Check the analytical trace value including the 1 ms conduction delay.

    @param causal: Presynaptic spike occurs first when true.
    @type causal: bool
    """
    geometry = generate_culture_geometry(12, 3, (10, 10, 10), 1)
    culture = build_spiking_culture(geometry, 4, 5, False)
    drive_spike_pair(culture, causal)
    change_mv = 0.010 * np.exp(-5 / 20) if causal else -0.0105 * np.exp(-7 / 20)
    np.testing.assert_allclose(culture.synapses.weight[0] / b2.mV, 0.5 + change_mv)


@pytest.mark.parametrize("causal", [True, False])
def test_weight_clips_at_both_bounds(causal: bool) -> None:
    """Push a near-bound weight beyond the allowed excitatory range.

    @param causal: Exercise the upper bound for causal pairs and lower bound otherwise.
    @type causal: bool
    """
    geometry = generate_culture_geometry(12, 3, (10, 10, 10), 1)
    culture = build_spiking_culture(geometry, 4, 5, False)
    culture.synapses.weight[0] = (0.999 if causal else 0.001) * b2.mV
    drive_spike_pair(culture, causal)
    assert culture.synapses.weight[0] == (1 if causal else 0) * b2.mV


def test_frozen_phase_and_inhibitory_weights() -> None:
    """Verify frozen weights, resumption, fixed edges and inhibitory sign retention."""
    for fraction in (0.0, 1.0):
        geometry = generate_culture_geometry(12, 3, (10, 10, 10), fraction)
        culture = build_spiking_culture(geometry, 4, 5, False)
        edges_before = np.stack((culture.synapses.i[:], culture.synapses.j[:]))
        weights_before = culture.synapses.weight[:].copy()
        set_plasticity_enabled(culture.synapses, False)
        drive_spike_pair(culture, True)
        np.testing.assert_array_equal(culture.synapses.weight[:], weights_before)
        culture.network.run(10 * b2.ms)
        set_plasticity_enabled(culture.synapses, True)
        drive_spike_pair(culture, True)
        if fraction == 0:
            np.testing.assert_array_equal(culture.synapses.weight[:], weights_before)
        else:
            assert culture.synapses.weight[0] > weights_before[0]
        np.testing.assert_array_equal(edges_before, [culture.synapses.i[:], culture.synapses.j[:]])

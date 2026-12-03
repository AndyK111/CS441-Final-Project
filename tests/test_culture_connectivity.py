"""Verify seeded graph construction, spatial falloff and synapse initialization."""

import brian2 as b2
import numpy as np
import pytest

from cl1_sim.culture.connectivity import connect_culture_neurons
from cl1_sim.culture.geometry import generate_culture_geometry, initialize_neuron_group


def build_test_population(count: int) -> b2.NeuronGroup:
    """Provide a positioned population with a spike event for structural tests.

    @param count: Number of cells.
    @type count: int
    @return: Seeded neuron group with a disabled firing threshold.
    @rtype: brian2.NeuronGroup
    """
    neurons = b2.NeuronGroup(
        count,
        "v : volt\nis_excitatory : boolean (constant)",
        threshold="False",
        reset="",
    )
    initialize_neuron_group(neurons, generate_culture_geometry(count, 42))
    return neurons


def test_seeded_edges_weights_delays_and_spatial_bias() -> None:
    """Check repeatability, exclusion of self-edges and near/far connection rates."""
    neurons = build_test_population(120)
    first = connect_culture_neurons(neurons, 12)
    repeated = connect_culture_neurons(neurons, 12)
    other = connect_culture_neurons(neurons, 13)
    b2.Network(neurons, first, repeated, other).run(0 * b2.ms)
    source, target = first.i[:], first.j[:]
    np.testing.assert_array_equal(source, repeated.i[:])
    np.testing.assert_array_equal(target, repeated.j[:])
    assert set(zip(source, target)) != set(zip(other.i[:], other.j[:]))
    assert np.all(source != target)
    np.testing.assert_allclose(first.weight[:] / b2.mV, np.where(neurons.is_excitatory[:][source], 0.5, -0.5))
    np.testing.assert_allclose(first.delay[:] / b2.ms, 1.0)

    coords = np.column_stack([axis[:] / b2.um for axis in (neurons.x, neurons.y, neurons.z)])
    distances = np.linalg.norm(coords[:, None] - coords[None, :], axis=2)
    connected = np.zeros_like(distances, dtype=bool)
    connected[source, target] = True
    near = (distances > 0) & (distances < 150)
    far = distances > 450
    assert connected[near].mean() > connected[far].mean()


def test_zero_probability_single_neuron_and_invalid_spatial_parameters() -> None:
    """Cover empty graphs and invalid probability and length inputs."""
    single = build_test_population(1)
    single_graph = connect_culture_neurons(single, 0, peak_probability=1)
    b2.Network(single, single_graph).run(0 * b2.ms)
    assert len(single_graph) == 0
    neurons = build_test_population(12)
    empty_graph = connect_culture_neurons(neurons, 0, peak_probability=0)
    b2.Network(neurons, empty_graph).run(0 * b2.ms)
    assert len(empty_graph) == 0
    with pytest.raises(ValueError):
        connect_culture_neurons(neurons, 0, distance_scale_um=0)
    with pytest.raises(ValueError):
        connect_culture_neurons(neurons, 0, peak_probability=2)

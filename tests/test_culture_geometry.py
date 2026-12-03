"""Verify spatial bounds, cell-type assignment and the Cleo/Brian2 handoff."""

import brian2 as b2
import numpy as np
import pytest

from cl1_sim.culture.geometry import generate_culture_geometry, initialize_neuron_group


def test_seed_reproduces_stationary_positions_and_cell_types() -> None:
    """Check a non-cubic volume and reproduce both random assignments."""
    bounds = (400.0, 800.0, 60.0)
    geometry = generate_culture_geometry(100, 7, bounds)
    repeated = generate_culture_geometry(100, 7, bounds)
    other = generate_culture_geometry(100, 8, bounds)
    np.testing.assert_array_equal(geometry.positions_um, repeated.positions_um)
    np.testing.assert_array_equal(geometry.is_excitatory, repeated.is_excitatory)
    assert not np.array_equal(geometry.positions_um, other.positions_um)
    assert not np.array_equal(geometry.is_excitatory, other.is_excitatory)
    assert geometry.is_excitatory.sum() == 80
    assert np.all((0 <= geometry.positions_um) & (geometry.positions_um < bounds))
    assert not geometry.positions_um.flags.writeable
    assert not geometry.is_excitatory.flags.writeable


def test_group_receives_positions_in_micrometres_and_initial_state() -> None:
    """Read back the actual Brian2 state used by later components."""
    geometry = generate_culture_geometry(10, 0)
    neurons = b2.NeuronGroup(10, "v : volt\nis_excitatory : boolean (constant)")
    initialize_neuron_group(neurons, geometry)
    b2.Network(neurons).run(0 * b2.ms)
    coordinates = np.column_stack([axis[:] / b2.um for axis in (neurons.x, neurons.y, neurons.z)])
    np.testing.assert_allclose(coordinates, geometry.positions_um)
    np.testing.assert_array_equal(neurons.is_excitatory[:], geometry.is_excitatory)
    np.testing.assert_allclose(neurons.v[:] / b2.mV, -65)


def test_invalid_geometry_is_rejected() -> None:
    """Reject an empty population, invalid dimensions and an impossible fraction."""
    with pytest.raises(ValueError):
        generate_culture_geometry(0, 7)
    with pytest.raises(ValueError):
        generate_culture_geometry(10, 7, (0, 1, 1))
    with pytest.raises(ValueError):
        generate_culture_geometry(10, 7, excitatory_fraction=1.2)

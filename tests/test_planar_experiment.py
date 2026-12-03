"""Verify the fixed CL1 array and count-independent culture chamber."""

import numpy as np

from cl1_sim.electrodes import ACTIVE_CHANNELS, place_electrodes
from cl1_sim.neurons import place_neurons


def test_cells_share_one_uniform_disk_across_population_sizes() -> None:
    """Increasing the count adds cells in the same disk and preserves the seeded sample."""
    small = place_neurons(100, 2)
    large = place_neurons(10_000, 2)
    assert set(map(tuple, small)) <= set(map(tuple, large))
    np.testing.assert_array_equal(small, place_neurons(100, 2))
    radii = np.linalg.norm(large - 9500, axis=1)
    assert np.all(radii <= 9500)
    # The inner half-radius occupies one quarter of the dish area.
    assert 0.23 < np.mean(radii < 4750) < 0.27


def test_array_matches_documented_spacing_and_center() -> None:
    """Check the hardware dimensions and the SDK channel indexing."""
    contacts = place_electrodes()
    assert contacts.shape == (64, 2)
    np.testing.assert_allclose(contacts.mean(axis=0), [9500, 9500])
    np.testing.assert_allclose(contacts[8] - contacts[0], [200, 0])
    np.testing.assert_allclose(contacts[1] - contacts[0], [0, 200])
    assert len(ACTIVE_CHANNELS) == 59

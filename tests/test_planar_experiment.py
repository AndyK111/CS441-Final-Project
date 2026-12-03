"""Verify the physical layout of the tracking culture."""

import numpy as np
import pytest

from cl1_sim.electrodes import ACTIVE_CHANNELS, place_electrodes
from cl1_sim.neurons import place_neurons


def test_density_and_contact_pitch_have_independent_units() -> None:
    """Doubling cell count doubles planar area while contact pitch remains fixed."""
    small = place_neurons(100, 1000, 2)
    large = place_neurons(200, 1000, 2)
    assert large.width_um**2 == pytest.approx(2 * small.width_um**2)
    assert small.xy_um.shape == (100, 2)
    assert np.all((small.xy_um >= 0) & (small.xy_um < small.width_um))
    np.testing.assert_array_equal(small.xy_um, place_neurons(100, 1000, 2).xy_um)
    assert not np.array_equal(small.xy_um, place_neurons(100, 1000, 3).xy_um)
    for chip in (small, large):
        contacts = place_electrodes(chip.width_um, 40)
        assert contacts.shape == (64, 2)
        np.testing.assert_allclose(contacts.mean(axis=0), [chip.width_um / 2] * 2)
        np.testing.assert_allclose(contacts[8] - contacts[0], [40, 0])
        np.testing.assert_allclose(contacts[1] - contacts[0], [0, 40])
    assert len(ACTIVE_CHANNELS) == 59
    with pytest.raises(ValueError, match="fit"):
        place_electrodes(279, 40)

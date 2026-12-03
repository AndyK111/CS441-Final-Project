"""Check SDK contact placement and Cleo event reads against known Brian2 spikes."""

import brian2 as b2
import numpy as np
import pytest
from cl.analysis._metrics._mea_layout import (
    _COMMON_GROUND_CHANNELS,
    _COMMON_MEA_LAYOUT,
    _COMMON_REFERENCE_CHANNELS,
)
from cleo.utilities import set_seed

from cl1_sim.culture.dynamics import build_spiking_culture
from cl1_sim.culture.geometry import CultureGeometry
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS, CONTACT_PITCH_UM, channel_positions_um
from cl1_sim.electrodes.recording import ElectrodeRecorder


def test_layout_matches_every_channel_in_the_pinned_sdk() -> None:
    """Compare every model site and reserved address with the SDK's common MEA layout."""
    positions = channel_positions_um()
    for row, sdk_channels in enumerate(_COMMON_MEA_LAYOUT):
        for column, sdk_channel in enumerate(sdk_channels):
            expected_position = np.array([column + 0.5, row + 0.5, 0]) * CONTACT_PITCH_UM
            np.testing.assert_array_equal(positions[sdk_channel], expected_position)
    reserved = set(_COMMON_GROUND_CHANNELS + _COMMON_REFERENCE_CHANNELS)
    assert set(ACTIVE_CHANNELS) == set(range(64)) - reserved


def test_read_maps_nearby_spikes_to_sdk_channels_once() -> None:
    """Force two known spikes and verify times, distant silence and per-read counts."""
    set_seed(2)
    sdk_channels = [18, 45]
    positions = channel_positions_um()[sdk_channels] + [0, 0, 5]
    geometry = CultureGeometry(positions, np.array([True, True]))
    culture = build_spiking_culture(geometry, 4, 5, background_enabled=False)
    recorder = ElectrodeRecorder(culture)

    culture.network.run(1 * b2.ms)
    assert recorder.read_new_spikes().counts_by_channel.sum() == 0
    for neuron, sdk_channel in enumerate(sdk_channels):
        culture.neurons.v[neuron] = -49 * b2.mV
        culture.network.run(1 * b2.ms)
        recorded = recorder.read_new_spikes()
        np.testing.assert_array_equal(recorded.channels, [sdk_channel])
        np.testing.assert_array_equal(recorded.times_ms, culture.spikes.t[-1:] / b2.ms)
        np.testing.assert_array_equal(recorded.counts_by_channel, np.bincount([sdk_channel], minlength=64))
        assert recorder.read_new_spikes().channels.size == 0

    culture.network.run(40 * b2.us)
    with pytest.raises(ValueError, match="complete neural step"):
        recorder.read_new_spikes()

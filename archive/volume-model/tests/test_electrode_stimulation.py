"""Verify spatial coupling, pulse charge and localized firing on the neural clock."""

import brian2 as b2
import numpy as np
import pytest
from cleo.utilities import set_seed

from cl1_sim.culture.dynamics import SpikingCulture, build_spiking_culture
from cl1_sim.culture.geometry import CultureGeometry
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS, channel_positions_um
from cl1_sim.electrodes.recording import ElectrodeRecorder
from cl1_sim.electrodes.stimulation import ElectrodeStimulator, calculate_current_coupling


def build_two_contact_culture() -> SpikingCulture:
    """Place one quiet neuron 5 µm above each of two distant electrodes.

    @return: A connected simulator with background drive and plasticity disabled.
    @rtype: SpikingCulture
    """
    positions = channel_positions_um()[[18, 45]] + [0, 0, 5]
    geometry = CultureGeometry(positions, np.array([True, True]))
    return build_spiking_culture(geometry, 4, 5, background_enabled=False, plasticity_enabled=False)


def test_coupling_decays_in_lateral_distance_and_depth() -> None:
    """At one decay length, lateral and vertical current fall by the same factor."""
    offsets = np.array([[0, 0, 0], [75, 0, 0], [0, 0, 75], [0, 0, 150]])
    positions = channel_positions_um()[18] + offsets
    coupling = calculate_current_coupling(positions, 0.03, 75)
    assert coupling.shape == (4, 59)
    expected_fraction = 0.03 * np.exp([0, -1, -1, -2])
    np.testing.assert_allclose(coupling[:, ACTIVE_CHANNELS.index(18)], expected_fraction)


def test_steps_conserve_signed_charge_and_sum_simultaneous_contacts() -> None:
    """Compare actual currents with hand-calculated fractions across two network runs."""
    culture = build_two_contact_culture()
    stimulator = ElectrodeStimulator(culture)
    monitor = b2.StateMonitor(culture.neurons, "external_current", record=True, when="end")
    culture.network.add(monitor)
    stimulator.schedule_phase(18, 40, 120, 1)
    stimulator.schedule_phase(18, 160, 120, -1)
    stimulator.schedule_phase(45, 100, 100, 2)
    culture.network.run(200 * b2.us)
    # Two opposite 20 µs phases in a single step contribute zero net charge.
    stimulator.schedule_phase(45, 320, 20, 2)
    stimulator.schedule_phase(45, 340, 20, -2)
    culture.network.run(300 * b2.us)

    near_fraction = 0.03 * np.exp(-5 / 75)
    far_distance_um = np.linalg.norm([375, 375, 5])
    far_fraction = 0.03 * np.exp(-far_distance_um / 75)
    coupling = np.array([[near_fraction, far_fraction], [far_fraction, near_fraction]])
    # Rows are channels 18 and 45. Columns are consecutive 100 µs steps.
    mean_electrode_ua = np.array([[0.6, 0.2, -0.8, 0, 0], [0, 2, 0, 0, 0]])
    np.testing.assert_allclose(monitor.external_current / b2.uamp, coupling @ mean_electrode_ua)
    np.testing.assert_allclose(culture.neurons.external_current[:] / b2.uamp, 0)


def test_biphasic_pulse_elicits_a_local_recording() -> None:
    """Switch stimulated contacts and verify spikes follow the contact in both directions."""
    set_seed(2)
    culture = build_two_contact_culture()
    stimulator = ElectrodeStimulator(culture)
    recorder = ElectrodeRecorder(culture)
    culture.network.run(2 * b2.ms)
    assert recorder.read_new_spikes().counts_by_channel.sum() == 0

    for neuron, channel in enumerate([18, 45]):
        start_us = round(float(culture.network.t / b2.us))
        stimulator.schedule_phase(channel, start_us, 200, 1)
        stimulator.schedule_phase(channel, start_us + 200, 200, -1)
        culture.network.run(3 * b2.ms)
        recorded = recorder.read_new_spikes()
        np.testing.assert_array_equal(recorded.channels, [channel])
        np.testing.assert_array_equal(recorded.times_ms, culture.spikes.t[-1:] / b2.ms)
        assert culture.spikes.i[-1] == neuron
        assert start_us <= recorded.times_ms[0] * 1000 < start_us + 200


def test_reject_invalid_phase_before_changing_the_queue() -> None:
    """Reject reserved IDs, invalid widths and phases starting in an integrated step."""
    culture = build_two_contact_culture()
    stimulator = ElectrodeStimulator(culture)
    for channel in (0, 4, 7, 56, 63, 64, -1):
        with pytest.raises(ValueError, match="active SDK channel"):
            stimulator.schedule_phase(channel, 0, 100, 1)
    for start_us, duration_us, current_ua in [(-1, 1, 1), (0, 0, 1), (0, 1, np.nan)]:
        with pytest.raises(ValueError):
            stimulator.schedule_phase(18, start_us, duration_us, current_ua)
    with pytest.raises(ValueError, match="whole microseconds"):
        stimulator.schedule_phase(18, 0, 1.5, 1)
    culture.network.run(40 * b2.us)
    with pytest.raises(ValueError, match="unprocessed step"):
        stimulator.schedule_phase(18, 40, 60, 1)
    stimulator.schedule_phase(18, 100, 100, 1)

"""Project signed electrode phases onto the culture's Brian2 current inputs."""

from dataclasses import dataclass
from numbers import Integral

import brian2 as b2
import numpy as np
from numpy.typing import NDArray

from cl1_sim.culture.dynamics import SpikingCulture
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS, channel_positions_um


def calculate_current_coupling(
    neuron_positions_um: NDArray[np.float64],
    peak_fraction: float,
    decay_length_um: float,
    contact_positions_um: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Calculate the fraction of electrode current received by each neuron.

    @param neuron_positions_um: One (x, y, z) row per neuron in micrometres.
    @type neuron_positions_um: NDArray[np.float64]
    @param peak_fraction: Dimensionless fraction at zero distance.
    @type peak_fraction: float
    @param decay_length_um: Distance that reduces effective current by a factor of e.
    @type decay_length_um: float
    @param contact_positions_um: SDK-indexed electrode coordinates, shared with the recorder.
    @type contact_positions_um: NDArray[np.float64] | None
    @return: Coupling matrix indexed by neuron and position in ACTIVE_CHANNELS.
    @rtype: NDArray[np.float64]
    @raise ValueError: If coordinates, coupling fraction or decay length are invalid.
    """
    positions = np.asarray(neuron_positions_um, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("Use one finite (x, y, z) position per neuron.")
    if not 0 <= peak_fraction <= 1 or not np.isfinite(decay_length_um) or decay_length_um <= 0:
        raise ValueError("Use a coupling fraction in [0, 1] and a finite positive decay length.")
    layout = channel_positions_um() if contact_positions_um is None else contact_positions_um
    contacts = layout[list(ACTIVE_CHANNELS)]
    distances_um = np.linalg.norm(positions[:, None, :] - contacts, axis=2)
    return peak_fraction * np.exp(-distances_um / decay_length_um)


@dataclass(frozen=True)
class _ScheduledPhase:
    """Store a signed current on one active contact over a half-open interval in µs."""

    contact_index: int
    start_us: int
    end_us: int
    current_ua: float


class ElectrodeStimulator:
    """Own the external-current input and apply queued phases on the neural clock."""

    def __init__(
        self,
        culture: SpikingCulture,
        peak_fraction: float = 0.03,
        decay_length_um: float = 75.0,
        contact_positions_um: NDArray[np.float64] | None = None,
    ) -> None:
        """Precompute spatial coupling and attach the current update to the culture.

        @param culture: Spatially initialized culture to stimulate.
        @type culture: SpikingCulture
        @param peak_fraction: Coupled current fraction directly at a contact.
        @type peak_fraction: float
        @param decay_length_um: Exponential current decay length in micrometres.
        @type decay_length_um: float
        @param contact_positions_um: SDK-indexed electrode coordinates.
        @type contact_positions_um: NDArray[np.float64] | None
        @raise ValueError: If spatial coupling parameters are invalid.
        """
        self._neurons = culture.neurons
        positions_um = np.column_stack((
            self._neurons.x[:] / b2.um,
            self._neurons.y[:] / b2.um,
            self._neurons.z[:] / b2.um,
        ))
        self._coupling = calculate_current_coupling(positions_um, peak_fraction, decay_length_um, contact_positions_um)
        self._step_us: int = round(float(self._neurons.clock.dt / b2.us))
        self._phases: list[_ScheduledPhase] = []
        self._neurons.external_current = 0 * b2.uamp
        operation = b2.NetworkOperation(
            self._apply_current_for_step,
            clock=self._neurons.clock,
            when="start",
            order=-1,
        )
        culture.network.add(operation)

    def schedule_phase(
        self,
        channel: int,
        start_us: int,
        duration_us: int,
        current_ua: float,
    ) -> None:
        """Queue one rectangular phase at an absolute simulation time.

        @param channel: Active SDK channel number.
        @type channel: int
        @param start_us: Absolute start in whole microseconds.
        @type start_us: int
        @param duration_us: Positive phase width in whole microseconds.
        @type duration_us: int
        @param current_ua: Signed electrode current in microamps. Positive is depolarizing.
        @type current_ua: float
        @raise ValueError: For a reserved channel, invalid current or unschedulable time.
        """
        if not isinstance(channel, Integral) or isinstance(channel, bool) or channel not in ACTIVE_CHANNELS:
            raise ValueError("Choose an active SDK channel.")
        if not all(isinstance(t, Integral) and not isinstance(t, bool) for t in (start_us, duration_us)):
            raise ValueError("Phase times must be whole microseconds.")
        next_step_us = round(float(self._neurons.clock.t / b2.us))
        if start_us < next_step_us or duration_us <= 0 or not np.isfinite(current_ua):
            raise ValueError("Use a finite current, positive duration and a start in an unprocessed step.")
        phase = _ScheduledPhase(
            contact_index=ACTIVE_CHANNELS.index(channel),
            start_us=int(start_us),
            end_us=int(start_us) + int(duration_us),
            current_ua=current_ua,
        )
        self._phases.append(phase)

    def _apply_current_for_step(self, time: b2.Quantity) -> None:
        """Average overlapping phase charge across this step and apply spatial coupling.

        @param time: Start of the neural integration step.
        @type time: brian2.Quantity
        """
        if not self._phases:
            return
        start_us = round(float(time / b2.us))
        end_us = start_us + self._step_us
        self._phases = [phase for phase in self._phases if phase.end_us > start_us]
        electrode_currents_ua = np.zeros(len(ACTIVE_CHANNELS))
        for phase in self._phases:
            overlap_us = min(end_us, phase.end_us) - max(start_us, phase.start_us)
            if overlap_us > 0:
                electrode_currents_ua[phase.contact_index] += phase.current_ua * overlap_us / self._step_us

        # The first step after a pulse clears the preceding drive, including after a split run.
        if np.any(electrode_currents_ua):
            self._neurons.external_current = (self._coupling @ electrode_currents_ua) * b2.uamp
        else:
            self._neurons.external_current = 0 * b2.uamp

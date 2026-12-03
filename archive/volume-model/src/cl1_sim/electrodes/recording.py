"""Read Cleo multi-unit detections in the CL SDK's channel numbering."""

from dataclasses import dataclass

import brian2 as b2
import numpy as np
from cleo import CLSimulator
from cleo.ephys import MultiUnitActivity, Probe
from numpy.typing import NDArray

from cl1_sim.culture.dynamics import SpikingCulture
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS, CHANNEL_COUNT, channel_positions_um


@dataclass(frozen=True, eq=False)
class RecordedSpikes:
    """Pair each SDK channel ID with an absolute time and count events per SDK channel."""

    channels: NDArray[np.int64]
    times_ms: NDArray[np.float64]
    counts_by_channel: NDArray[np.int64]


class ElectrodeRecorder:
    """Detect new spikes on the active contacts of one culture."""

    def __init__(self, culture: SpikingCulture, contact_positions_um: NDArray[np.float64] | None = None) -> None:
        """Attach the Cleo probe before advancing the culture.

        @param culture: Initialized Brian2 culture with spatial coordinates.
        @type culture: SpikingCulture
        @param contact_positions_um: SDK-indexed coordinates shared with stimulation.
        @type contact_positions_um: NDArray[np.float64] | None
        @raise ValueError: If the culture has advanced or its clock differs from Cleo's.
        """
        if culture.network.t != 0 * b2.ms or culture.neurons.clock.dt != b2.defaultclock.dt:
            raise ValueError("Attach the probe at time zero with matching culture and Cleo steps.")
        self._active_channels = np.asarray(ACTIVE_CHANNELS, dtype=np.int64)
        self._simulator = CLSimulator(culture.network)
        signal = MultiUnitActivity(
            name="spikes",
            r_noise_floor=80 * b2.um,
            threshold_sigma=4,
            spike_amplitude_cv=0.05,
            r0=5 * b2.um,
            recording_recall_cutoff=0.001,
            simulate_false_positives=False,
        )
        layout = channel_positions_um() if contact_positions_um is None else contact_positions_um
        self._probe = Probe(
            coords=layout[self._active_channels] * b2.um,
            signals=[signal],
            save_history=False,
        )
        self._simulator.inject(self._probe, culture.neurons)

    def read_new_spikes(self) -> RecordedSpikes:
        """Consume detections since the previous read at a completed neural step.

        @return: SDK channel and absolute time in ms per event, plus all 64 counts.
        @rtype: RecordedSpikes
        @raise ValueError: If the network has stopped between neural step boundaries.
        """
        elapsed_steps = float(self._simulator.network.t / b2.defaultclock.dt)
        if not np.isclose(elapsed_steps, round(elapsed_steps), atol=1e-8, rtol=0):
            raise ValueError("Read detections on a complete neural step.")
        contact_indices, times, counts = self._probe.get_state()["spikes"]
        counts_by_channel = np.zeros(CHANNEL_COUNT, dtype=np.int64)
        counts_by_channel[self._active_channels] = counts
        return RecordedSpikes(
            channels=self._active_channels[np.asarray(contact_indices, dtype=np.intp)],
            times_ms=np.asarray(times / b2.ms),
            counts_by_channel=counts_by_channel,
        )

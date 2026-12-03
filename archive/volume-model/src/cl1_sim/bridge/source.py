"""Expose a seeded Brian2 culture and Cleo electrodes through the CL SDK data-source API."""

from __future__ import annotations

import gc
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from cl.sim import DataSourceBatch, DataSourceSpike, DataSourceStim
from cl.sim import SimulatorDataSource, SimulatorDataSourceMetadata

from cl1_sim.bridge.clock import SDK_FRAME_US, SequentialFrameClock, schedule_committed_phases
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS, CHANNEL_COUNT
from cl1_sim.electrodes.layout import COMPACT_PITCH_UM, CONTACT_PITCH_UM, DENSITY_PROTOCOL
from cl1_sim.electrodes.layout import channel_positions_um, culture_dimensions_um

if TYPE_CHECKING:
    from cl1_sim.culture.dynamics import SpikingCulture
    from cl1_sim.electrodes.recording import ElectrodeRecorder
    from cl1_sim.electrodes.stimulation import ElectrodeStimulator

logger = logging.getLogger(__name__)


@dataclass
class _CultureSession:
    """Keep one producer's network, electrodes and SDK read position together."""

    culture: SpikingCulture
    stimulator: ElectrodeStimulator
    recorder: ElectrodeRecorder
    clock: SequentialFrameClock


@dataclass
class CultureDataSource(SimulatorDataSource):
    """Importable SDK factory. Its constructor stores only JSON-compatible run settings."""

    neuron_count: int = 100
    placement_seed: int = 0
    connectivity_seed: int = 100
    background_seed: int = 200
    recording_seed: int = 2
    background_enabled: bool = True
    plasticity_enabled: bool = True
    protocol: str = "binary-v1"

    metadata: ClassVar[SimulatorDataSourceMetadata] = SimulatorDataSourceMetadata(
        channel_count=CHANNEL_COUNT,
        frames_per_second=1_000_000 // SDK_FRAME_US,
        seekable=False,
    )
    _session: _CultureSession | None = field(default=None, init=False, repr=False)

    def open(self) -> None:
        """Build a fresh culture and attach both electrode paths in the SDK producer.

        @raise RuntimeError: If this source already owns an open culture.
        @raise ValueError: If the supplied culture configuration is invalid.
        """
        if self._session is not None:
            raise RuntimeError("The culture data source is already open.")
        import brian2 as b2
        from cleo.utilities import set_seed

        from cl1_sim.culture.dynamics import build_spiking_culture
        from cl1_sim.culture.geometry import generate_culture_geometry
        from cl1_sim.electrodes.recording import ElectrodeRecorder
        from cl1_sim.electrodes.stimulation import ElectrodeStimulator

        b2.prefs.codegen.target = "numpy"
        set_seed(self.recording_seed)
        dimensions = culture_dimensions_um(self.neuron_count, self.protocol)
        pitch_um = COMPACT_PITCH_UM if self.protocol == DENSITY_PROTOCOL else CONTACT_PITCH_UM
        contacts = channel_positions_um(dimensions[0], pitch_um)
        geometry = generate_culture_geometry(self.neuron_count, self.placement_seed, dimensions)
        culture: SpikingCulture = build_spiking_culture(
            geometry,
            connectivity_seed=self.connectivity_seed,
            background_seed=self.background_seed,
            background_enabled=self.background_enabled,
            plasticity_enabled=self.plasticity_enabled,
        )
        step_us: int = round(float(culture.neurons.clock.dt / b2.us))
        self._session = _CultureSession(
            culture=culture,
            stimulator=ElectrodeStimulator(culture, contact_positions_um=contacts),
            recorder=ElectrodeRecorder(culture, contact_positions_um=contacts),
            clock=SequentialFrameClock(step_us),
        )

    def on_stim(self, stim: DataSourceStim) -> None:
        """Queue the committed waveform on its SDK electrode.

        @param stim: Delivered pulse with signed phases and an absolute SDK frame.
        @type stim: DataSourceStim
        @raise RuntimeError: If the producer has not opened the source.
        @raise ValueError: For invalid phase data.
        """
        session = self._require_session()
        if stim.channel not in ACTIVE_CHANNELS:
            logger.warning("Ignoring stimulation on inactive SDK channel %d.", stim.channel)
            return
        import brian2 as b2

        integrated_us: int = round(float(session.culture.network.t / b2.us))
        phases = schedule_committed_phases(stim, integrated_us)
        if phases and stim.timestamp * SDK_FRAME_US < integrated_us:
            logger.warning(
                "Late SDK stimulation on channel %d at frame %d shifted by %d us.",
                stim.channel,
                stim.timestamp,
                integrated_us - stim.timestamp * SDK_FRAME_US,
            )
        for start_us, duration_us, current_ua in phases:
            session.stimulator.schedule_phase(stim.channel, start_us, duration_us, current_ua)

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        """Run complete neural steps and publish only the detections due in this batch.

        @param from_timestamp: First SDK frame included in the read.
        @type from_timestamp: int
        @param frame_count: Positive number of sequential frames requested.
        @type frame_count: int
        @return: Spike-only SDK batch in chronological order.
        @rtype: DataSourceBatch
        @raise RuntimeError: If the source is closed.
        @raise ValueError: If the requested range skips or repeats frames.
        """
        session = self._require_session()
        target_us: int = session.clock.completed_time_for_read(from_timestamp, frame_count)
        import brian2 as b2

        current_us: int = round(float(session.culture.network.t / b2.us))
        detections: list[DataSourceSpike] = []
        if target_us > current_us:
            session.culture.network.run((target_us - current_us) * b2.us)
            recorded = session.recorder.read_new_spikes()
            for channel, time_ms in zip(recorded.channels, recorded.times_ms, strict=True):
                frame: int = session.clock.spike_delivery_frame(round(float(time_ms) * 1000))
                detections.append(DataSourceSpike(timestamp=frame, channel=int(channel)))
        return DataSourceBatch(spikes=session.clock.finish_read(from_timestamp + frame_count, detections))

    def close(self) -> None:
        """Release producer state and collect cycles between the Brian2 and Cleo objects."""
        if self._session is not None:
            self._session = None
            gc.collect()  # The SDK disables automatic garbage collection in the producer.

    def _require_session(self) -> _CultureSession:
        """Retrieve the active producer session.

        @return: Session created by the most recent successful open.
        @rtype: _CultureSession
        @raise RuntimeError: If the source is closed.
        """
        if self._session is None:
            raise RuntimeError("Open the culture data source before using it.")
        return self._session

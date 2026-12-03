"""Translate between the public CL1 SDK and the simulator's electrode records."""

from __future__ import annotations

import gc
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import patch

import cl
from cl.sim import DataSourceBatch, DataSourceSpike, DataSourceStim
from cl.sim import SimulatorDataSource, SimulatorDataSourceMetadata
from cl.sim import clear_simulator_data_source, set_simulator_data_source

from cl1_sim.electrode_io import FRAME_US, LEAD_FRAMES, ElectrodeEvent, ElectrodeRead, Phase, Pulse
from cl1_sim.electrodes import ACTIVE_CHANNELS, place_electrodes
from cl1_sim.neurons import place_neurons

if TYPE_CHECKING:
    from cl1_sim.simulation import ElectrodeSimulation


@dataclass(frozen=True)
class CultureSettings:
    """Identify the physical layout and random seed used to rebuild one culture."""

    neuron_count: int
    seed: int
    density_per_mm2: float
    pitch_um: float


@dataclass
class PlanarDataSource(SimulatorDataSource):
    """Own one Brian2/Cleo model in the SDK producer process."""

    neuron_count: int = 100
    seed: int = 0
    density_per_mm2: float = 1000
    pitch_um: float = 40
    freeze_frame: int | None = None
    metadata: ClassVar[SimulatorDataSourceMetadata] = SimulatorDataSourceMetadata(seekable=False)
    model: ElectrodeSimulation = field(init=False, repr=False)

    def open(self) -> None:
        """Place neurons, place electrodes, then construct the model in the producer."""
        from cl1_sim.simulation import ElectrodeSimulation

        neurons = place_neurons(self.neuron_count, self.density_per_mm2, self.seed, self.pitch_um)
        electrodes = place_electrodes(neurons.width_um, self.pitch_um)
        self.model = ElectrodeSimulation(neurons.xy_um, electrodes, self.seed, self.freeze_frame)

    def on_stim(self, stim: DataSourceStim) -> None:
        """Translate a delivered SDK waveform into the model's input record.

        @param stim: Timestamped stimulus committed by the SDK.
        @type stim: DataSourceStim
        """
        phases = tuple(
            Phase(duration_us, current_ua)
            for duration_us, current_ua in zip(stim.phase_durations_us, stim.phase_currents_uA, strict=True)
        )
        self.model.receive_pulse(Pulse(stim.timestamp, stim.channel, phases))

    def read(self, from_timestamp: int, frame_count: int) -> DataSourceBatch:
        """Advance the model and publish its spike records in SDK format.

        @param from_timestamp: First SDK frame requested.
        @type from_timestamp: int
        @param frame_count: Number of consecutive frames.
        @type frame_count: int
        @return: Spike detections visible to the CL1 client.
        @rtype: DataSourceBatch
        """
        spikes = self.model.read_spikes(from_timestamp, frame_count)
        return DataSourceBatch(spikes=[DataSourceSpike(event.frame, event.channel) for event in spikes])

    def close(self) -> None:
        """Release the model and collect Brian2/Cleo cycles before the producer exits."""
        if hasattr(self, "model"):
            del self.model
            gc.collect()


def sdk_waveform(phases: tuple[Phase, ...]) -> cl.StimDesign:
    """Validate phases using the same SDK waveform constructor used for delivery.

    @param phases: One to three signed rectangular phases.
    @type phases: tuple[Phase, ...]
    @return: SDK stimulation design.
    @rtype: cl.StimDesign
    @raise ValueError: For unsupported widths, currents, charge or polarity.
    """
    arguments = [value for phase in phases for value in (phase.duration_us, phase.current_ua)]
    return cl.StimDesign(*arguments)


def next_channel_delivery_us(pulse: Pulse) -> int:
    """Find the earliest next delivery on the same contact allowed by the pinned SDK.

    @param pulse: Previously queued waveform.
    @type pulse: Pulse
    @return: Absolute microseconds after the 200 Hz spacing or waveform plus notice.
    @rtype: int
    """
    width_us: int = sum(phase.duration_us for phase in pulse.phases)
    spacing_us: int = max(5000, width_us + LEAD_FRAMES * FRAME_US)
    return pulse.frame * FRAME_US + spacing_us


@dataclass
class SdkElectrodes:
    """Send electrode pulses and read consecutive observation windows through cl.Neurons."""

    device: cl.Neurons
    frame: int = 0
    next_delivery_us: dict[int, int] = field(default_factory=dict, init=False)

    def send_pulse(self, pulse: Pulse) -> None:
        """Schedule a waveform using the SDK clock and its minimum command lead.

        @param pulse: Requested channel, delivery frame and signed phases.
        @type pulse: Pulse
        @raise ValueError: For late commands, reserved channels or invalid SDK waveforms.
        """
        # The SDK counts lead time from the later of now and the channel's queued availability.
        notice_us: int = LEAD_FRAMES * FRAME_US
        available_us: int = self.next_delivery_us.get(pulse.channel, 0) - notice_us
        lead_us: int = pulse.frame * FRAME_US - max(self.frame * FRAME_US, available_us)
        if lead_us < notice_us or pulse.channel not in ACTIVE_CHANNELS:
            raise ValueError("Choose an active contact and allow the required SDK queue and notice time.")
        waveform = sdk_waveform(pulse.phases)
        self.device.stim(pulse.channel, waveform, lead_time_us=lead_us)
        self.next_delivery_us[pulse.channel] = next_channel_delivery_us(pulse)

    def read_frames(self, frame_count: int) -> ElectrodeRead:
        """Read public spike detections and actual delivered pulse addresses.

        @param frame_count: Number of consecutive frames to observe.
        @type frame_count: int
        @return: Separate spike and pulse-acknowledgment records.
        @rtype: ElectrodeRead
        @raise ValueError: For an empty window.
        """
        if frame_count < 1:
            raise ValueError("Read at least one frame.")
        result = self.device.read(frame_count, self.frame, analysis=True)
        self.frame = result.stop_timestamp
        return ElectrodeRead(
            tuple(ElectrodeEvent(spike.timestamp, spike.channel) for spike in result.spikes),
            tuple(ElectrodeEvent(stim.timestamp, stim.channel) for stim in result.stims),
        )


@contextmanager
def open_electrodes(settings: CultureSettings, freeze_frame: int | None = None) -> Iterator[SdkElectrodes]:
    """Start a fresh accelerated SDK session and release its producer on exit.

    @param settings: Geometry and seed for this culture.
    @type settings: CultureSettings
    @param freeze_frame: First frame where synaptic weights are fixed.
    @type freeze_frame: int | None
    @return: Electrode-only client for the lifetime of the context.
    @rtype: Iterator[SdkElectrodes]
    """
    config = asdict(settings)
    config["freeze_frame"] = freeze_frame
    with patch.dict(os.environ, CL_SDK_ACCELERATED_TIME="1", CL_SDK_VISUALISATION="0"):
        set_simulator_data_source(PlanarDataSource, config=config)
        try:
            with cl.open() as device:
                yield SdkElectrodes(device, device.timestamp())
        finally:
            clear_simulator_data_source()

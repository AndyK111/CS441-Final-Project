"""Run a planar spiking culture in Brian2 and observe it with a Cleo electrode probe."""

from collections import defaultdict

import brian2 as b2
import numpy as np
from cleo import CLSimulator
from cleo.coords import assign_coords
from cleo.ephys import MultiUnitActivity, Probe
from cleo.utilities import set_seed
from numpy.typing import NDArray

from cl1_sim.electrode_io import FRAME_US, ElectrodeEvent, Pulse
from cl1_sim.electrodes import ACTIVE_CHANNELS, REINFORCEMENT_CHANNEL


def cleo_coordinates(xy_um: NDArray[np.float64]) -> b2.Quantity:
    """Add the zero-height column required by Cleo at the instrument boundary.

    @param xy_um: Planar positions in micrometers.
    @type xy_um: NDArray[np.float64]
    @return: Coordinates with Brian2 length units.
    @rtype: brian2.Quantity
    """
    return np.column_stack((xy_um, np.zeros(len(xy_um)))) * b2.um


def build_neurons(xy_um: NDArray[np.float64], generator: np.random.Generator) -> b2.NeuronGroup:
    """Create leaky integrate-and-fire cells for the sensory and motor populations.

    @param xy_um: Planar cell locations in micrometers.
    @type xy_um: NDArray[np.float64]
    @param generator: Reproducible generator for cell properties.
    @type generator: numpy.random.Generator
    @return: Spatially indexed neurons with normalized resting voltage 0 and threshold 1.
    @rtype: brian2.NeuronGroup
    """
    neurons = b2.NeuronGroup(
        len(xy_um),
        """
        dv/dt = (bias + electrode_drive - v) / (10*ms) : 1 (unless refractory)
        bias : 1 (constant)
        electrode_drive : 1
        """,
        threshold="v >= 1",
        reset="v = 0",
        refractory=2 * b2.ms,
        method="exact",
    )
    assign_coords(neurons, cleo_coordinates(xy_um))
    neurons.bias = generator.uniform(0, 0.02, len(xy_um))
    return neurons


def connect_neurons(neurons: b2.NeuronGroup) -> b2.Synapses:
    """Tag synapses when a motor spike follows a sensory spike within eight milliseconds.

    @param neurons: Cells with planar coordinates and assigned types.
    @type neurons: brian2.NeuronGroup
    @return: Directed synapses with a 0.5 ms transmission delay.
    @rtype: brian2.Synapses
    """
    # A weak, random projection connects each sensory cell to every motor cell.
    synapses = b2.Synapses(
        neurons,
        neurons,
        model="""
        weight : 1
        last_input : second
        eligible : 1
        tag_time : second
        """,
        on_pre="v_post += weight\nlast_input = t",
        on_post="""
        eligible = int(t - last_input < 8*ms)
        tag_time = t
        """,
        delay=0.5 * b2.ms,
    )
    synapses.connect(condition="i < 16 and j >= 16")
    synapses.weight = "0.2 + 0.2 * rand()"
    synapses.last_input = -1 * b2.second
    return synapses


class ElectrodeSimulation:
    """Accept committed pulses, advance the culture and return Cleo spike detections."""

    def __init__(
        self,
        neurons_xy_um: NDArray[np.float64],
        contacts_xy_um: NDArray[np.float64],
        seed: int,
        freeze_frame: int | None = None,
    ) -> None:
        """Construct one seeded network and attach its stimulating and recording electrodes.

        @param neurons_xy_um: Planar coordinates indexed by neuron.
        @type neurons_xy_um: NDArray[np.float64]
        @param contacts_xy_um: Planar coordinates indexed by SDK channel.
        @type contacts_xy_um: NDArray[np.float64]
        @param seed: Culture and instrument seed.
        @type seed: int
        @param freeze_frame: First frame with fixed synaptic weights.
        @type freeze_frame: int | None
        """
        b2.prefs.codegen.target = "numpy"
        b2.defaultclock.dt = FRAME_US * b2.us
        b2.seed(seed)
        set_seed(seed)
        self.neurons = build_neurons(neurons_xy_um, np.random.default_rng(seed))
        self.synapses = connect_neurons(self.neurons)
        self.freeze_frame = freeze_frame
        self.feedback_by_frame: dict[int, float] = {}
        distance_um = np.linalg.norm(neurons_xy_um[:, None, :] - contacts_xy_um, axis=2)
        pitch_um = float(np.linalg.norm(contacts_xy_um[1] - contacts_xy_um[0]))
        self.coupling = 80 * np.exp(-(distance_um / (0.18 * pitch_um)) ** 2)  # Normalized voltage drive per µA.
        self.pending_currents: dict[int, dict[int, float]] = defaultdict(dict)
        self.frame: int = 0
        self.drive_active: bool = False
        update_drive = b2.NetworkOperation(self.apply_electrode_drive, when="start")
        self.network = b2.Network(self.neurons, self.synapses, update_drive)
        self.instrument = CLSimulator(self.network)
        self.probe = Probe(
            coords=cleo_coordinates(contacts_xy_um[list(ACTIVE_CHANNELS)]),
            signals=[MultiUnitActivity(name="spikes", simulate_false_positives=False, r_noise_floor=0.45 * pitch_um * b2.um)],
            save_history=False,
        )
        self.instrument.inject(self.probe, self.neurons)
        self.boundary_spikes: list[ElectrodeEvent] = []

    def receive_pulse(self, pulse: Pulse) -> None:
        """Distribute each signed phase across the frames it overlaps, preserving its charge.

        @param pulse: Committed electrode input in SDK time.
        @type pulse: Pulse
        @raise ValueError: For a reserved channel or a pulse in an integrated frame.
        """
        if pulse.channel not in ACTIVE_CHANNELS or pulse.frame < self.frame:
            raise ValueError("A pulse requires an active channel and an unprocessed frame.")
        if pulse.channel == REINFORCEMENT_CHANNEL:
            self.feedback_by_frame[pulse.frame] = pulse.phases[0].current_ua
            return

        start_us: int = pulse.frame * FRAME_US
        for phase in pulse.phases:
            end_us: int = start_us + phase.duration_us
            for frame in range(start_us // FRAME_US, (end_us + FRAME_US - 1) // FRAME_US):
                overlap_us: int = min(end_us, (frame + 1) * FRAME_US) - max(start_us, frame * FRAME_US)
                currents = self.pending_currents[frame]
                currents[pulse.channel] = currents.get(pulse.channel, 0.0) + phase.current_ua * overlap_us / FRAME_US
            start_us = end_us

    def apply_electrode_drive(self) -> None:
        """Apply the currents scheduled for this Brian2 step and clear drive after the pulse."""
        # A single signed outcome modulates only recently coactive synapses.
        if self.frame in self.feedback_by_frame:
            outcome = self.feedback_by_frame.pop(self.frame)
            if self.freeze_frame is None or self.frame < self.freeze_frame:
                recent = self.network.t - self.synapses.tag_time[:] < 40 * b2.ms
                change = 1.1 * outcome * self.synapses.eligible[:] * recent
                self.synapses.weight = np.clip(self.synapses.weight[:] + change, 0.0, 1.8)
            self.synapses.eligible = 0

        currents = self.pending_currents.pop(self.frame, {})
        if currents:
            self.neurons.electrode_drive = sum(self.coupling[:, ch] * current for ch, current in currents.items())
        elif self.drive_active:
            self.neurons.electrode_drive = 0
        self.drive_active = bool(currents)
        self.frame += 1

    def read_spikes(self, start_frame: int, frame_count: int) -> tuple[ElectrodeEvent, ...]:
        """Advance consecutive frames and return detections available before the exclusive end.

        @param start_frame: Inclusive beginning of this read.
        @type start_frame: int
        @param frame_count: Number of 40 µs steps to integrate.
        @type frame_count: int
        @return: Chronological spike events. A step delivers its spike at its completion frame.
        @rtype: tuple[ElectrodeEvent, ...]
        @raise ValueError: For an empty or non-sequential read.
        """
        if start_frame != self.frame or frame_count <= 0:
            raise ValueError(f"Expected a positive read starting at frame {self.frame}.")
        self.network.run(frame_count * FRAME_US * b2.us, namespace={})
        channels, times, _ = self.probe.get_state()["spikes"]
        events = self.boundary_spikes
        for index, time_us in zip(channels, times / b2.us, strict=True):
            frame: int = round(float(time_us) / FRAME_US) + 1
            events.append(ElectrodeEvent(frame, ACTIVE_CHANNELS[int(index)]))
        self.boundary_spikes = [event for event in events if event.frame == self.frame]
        return tuple(sorted(event for event in events if event.frame < self.frame))

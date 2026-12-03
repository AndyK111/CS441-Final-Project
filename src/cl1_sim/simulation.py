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
from cl1_sim.electrodes import ACTIVE_CHANNELS


def cleo_coordinates(xy_um: NDArray[np.float64]) -> b2.Quantity:
    """Add the zero-height column required by Cleo at the instrument boundary.

    @param xy_um: Planar positions in micrometers.
    @type xy_um: NDArray[np.float64]
    @return: Coordinates with Brian2 length units.
    @rtype: brian2.Quantity
    """
    return np.column_stack((xy_um, np.zeros(len(xy_um)))) * b2.um


def build_neurons(xy_um: NDArray[np.float64], generator: np.random.Generator) -> b2.NeuronGroup:
    """Create leaky integrate-and-fire cells with a fixed mix of excitatory and inhibitory cells.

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
        excitatory : boolean (constant)
        electrode_drive : 1
        """,
        threshold="v >= 1",
        reset="v = 0",
        refractory=2 * b2.ms,
        method="exact",
    )
    assign_coords(neurons, cleo_coordinates(xy_um))
    neurons.excitatory = generator.permutation(len(xy_um)) < round(0.8 * len(xy_um))
    neurons.bias = generator.uniform(0.75, 1.05, len(xy_um))
    neurons.v = generator.uniform(0, 0.8, len(xy_um))
    return neurons


def connect_neurons(neurons: b2.NeuronGroup, freeze_frame: int | None) -> b2.Synapses:
    """Connect nearby cells preferentially and apply bounded excitatory spike-timing plasticity.

    @param neurons: Cells with planar coordinates and assigned types.
    @type neurons: brian2.NeuronGroup
    @param freeze_frame: Absolute frame at which weight updates stop, or None for ongoing learning.
    @type freeze_frame: int | None
    @return: Directed synapses with 1 ms transmission delay.
    @rtype: brian2.Synapses
    """
    synapses = b2.Synapses(
        neurons,
        neurons,
        model="""
        weight : 1
        freeze_time : second (shared)
        dpre_trace/dt = -pre_trace / (20*ms) : 1 (event-driven)
        dpost_trace/dt = -post_trace / (20*ms) : 1 (event-driven)
        """,
        on_pre="""
        v_post += (2 * int(excitatory_pre) - 1) * weight
        pre_trace += 0.005
        weight = clip(weight + int(excitatory_pre) * int(t < freeze_time) * post_trace, 0, 0.25)
        """,
        on_post="""
        post_trace -= 0.00525
        weight = clip(weight + int(excitatory_pre) * int(t < freeze_time) * pre_trace, 0, 0.25)
        """,
        delay=1 * b2.ms,
    )
    synapses.connect(
        condition="i != j",
        p="0.2 * exp(-sqrt((x_pre - x_post)**2 + (y_pre - y_post)**2) / (100*um))",
    )
    synapses.weight = 0.08
    stop_us: float = np.inf if freeze_frame is None else freeze_frame * FRAME_US
    synapses.freeze_time = stop_us * b2.us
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
        self.synapses = connect_neurons(self.neurons, freeze_frame)
        distance_um = np.linalg.norm(neurons_xy_um[:, None, :] - contacts_xy_um, axis=2)
        self.coupling = 80 * np.exp(-distance_um / 75)  # Normalized voltage drive per µA.
        self.pending_currents: dict[int, dict[int, float]] = defaultdict(dict)
        self.frame: int = 0
        self.drive_active: bool = False
        update_drive = b2.NetworkOperation(self.apply_electrode_drive, when="start")
        self.network = b2.Network(self.neurons, self.synapses, update_drive)
        self.instrument = CLSimulator(self.network)
        self.probe = Probe(
            coords=cleo_coordinates(contacts_xy_um[list(ACTIVE_CHANNELS)]),
            signals=[MultiUnitActivity(name="spikes", simulate_false_positives=False, r_noise_floor=80 * b2.um)],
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

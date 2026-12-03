"""Reproduce the electrode gate's pulse traces, recorded events and channel map."""

from dataclasses import dataclass
from pathlib import Path

import brian2 as b2
import matplotlib
import numpy as np
from cleo.utilities import set_seed
from numpy.typing import NDArray

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from cl1_sim.culture.dynamics import build_spiking_culture
from cl1_sim.culture.geometry import CultureGeometry
from cl1_sim.electrodes.layout import GROUND_CHANNELS, REFERENCE_CHANNEL, channel_positions_um
from cl1_sim.electrodes.recording import ElectrodeRecorder
from cl1_sim.electrodes.stimulation import ElectrodeStimulator

OUTPUT_DIRECTORY: Path = Path(__file__).resolve().parents[1] / "docs/reviews/electrodes"
PULSE_STARTS_US: dict[int, int] = {18: 2040, 45: 5040}
PHASE_WIDTH_US: int = 200
CHANNEL_COLORS: dict[int, str] = {18: "#007d72", 45: "#af490e"}


@dataclass
class ElectrodeMeasurement:
    """Hold sampled membrane inputs and independently observed neuron and electrode spikes."""

    step_times_ms: NDArray[np.float64]
    currents_na: NDArray[np.float64]
    neuron_ids: NDArray[np.int64]
    neuron_times_ms: NDArray[np.float64]
    recorded_channels: NDArray[np.int64]
    recorded_times_ms: NDArray[np.float64]


def measure_local_responses() -> ElectrodeMeasurement:
    """Apply one balanced pulse per site with spontaneous drive and learning disabled.

    @return: Currents from Brian2's state monitor and events from both recording paths.
    @rtype: ElectrodeMeasurement
    """
    b2.prefs.codegen.target = "numpy"
    set_seed(2)
    positions = channel_positions_um()[list(PULSE_STARTS_US)] + [0, 0, 5]
    geometry = CultureGeometry(positions, np.array([True, True]))
    culture = build_spiking_culture(geometry, 4, 5, background_enabled=False, plasticity_enabled=False)
    stimulator = ElectrodeStimulator(culture)
    recorder = ElectrodeRecorder(culture)
    monitor = b2.StateMonitor(culture.neurons, "external_current", record=True, when="end")
    culture.network.add(monitor)
    for channel, start_us in PULSE_STARTS_US.items():
        stimulator.schedule_phase(channel, start_us, PHASE_WIDTH_US, 1)
        stimulator.schedule_phase(channel, start_us + PHASE_WIDTH_US, PHASE_WIDTH_US, -1)

    recorded_channels: list[int] = []
    recorded_times_ms: list[float] = []
    for window_ms in (2, 3, 3):  # Baseline, channel 18 pulse, channel 45 pulse.
        culture.network.run(window_ms * b2.ms)
        events = recorder.read_new_spikes()
        recorded_channels.extend(events.channels.tolist())
        recorded_times_ms.extend(events.times_ms.tolist())
    return ElectrodeMeasurement(
        step_times_ms=np.asarray(monitor.t[:] / b2.ms),
        currents_na=np.asarray(monitor.external_current / b2.nA),
        neuron_ids=np.asarray(culture.spikes.i[:], dtype=np.int64),
        neuron_times_ms=np.asarray(culture.spikes.t[:] / b2.ms),
        recorded_channels=np.asarray(recorded_channels, dtype=np.int64),
        recorded_times_ms=np.asarray(recorded_times_ms),
    )


def draw_channel_map(axis: Axes) -> None:
    """Draw every SDK address at its modeled coordinate and label reserved sites.

    @param axis: Plot on which to draw the array.
    @type axis: matplotlib.axes.Axes
    """
    for channel, (x_um, y_um, _) in enumerate(channel_positions_um()):
        fill = "#e5ecee"
        if channel in GROUND_CHANNELS or channel == REFERENCE_CHANNEL:
            fill = "#455667"
        if channel in CHANNEL_COLORS:
            fill = CHANNEL_COLORS[channel]
        axis.scatter(x_um, y_um, s=425, color=fill, edgecolors="none")
        axis.text(
            x_um,
            y_um,
            str(channel),
            ha="center",
            va="center",
            color="#24333b" if fill == "#e5ecee" else "white",
            fontsize=9,
        )
    axis.set(xlim=(0, 1000), ylim=(1000, 0), xlabel="x (µm)", ylabel="y (µm)", aspect="equal")
    axis.set_title("SDK channel map", loc="left", fontweight="bold")
    axis.text(0, -0.22, "Ground   0, 7, 56, 63      Reference   4", transform=axis.transAxes)


def save_diagnostic_figure(measurement: ElectrodeMeasurement) -> None:
    """Place requested commands, delivered currents and observed spikes on one timeline.

    @param measurement: Output of the two-contact pulse experiment.
    @type measurement: ElectrodeMeasurement
    """
    figure = plt.figure(figsize=(11, 5.8), layout="constrained")
    panels = figure.add_gridspec(3, 2, width_ratios=[1.05, 1.5])
    draw_channel_map(figure.add_subplot(panels[:, 0]))
    command_axis = figure.add_subplot(panels[0, 1])
    current_axis = figure.add_subplot(panels[1, 1], sharex=command_axis)
    event_axis = figure.add_subplot(panels[2, 1], sharex=command_axis)
    command_axis.axhline(0, lw=1, color="#9aa7ac")
    for neuron, (channel, start_us) in enumerate(PULSE_STARTS_US.items()):
        color = CHANNEL_COLORS[channel]
        edges_ms = (start_us + np.arange(3) * PHASE_WIDTH_US) / 1000
        command_axis.stairs([1, -1], edges_ms, color=color, lw=2, label=f"Channel {channel}")
        current_axis.stairs(
            measurement.currents_na[neuron],
            np.append(measurement.step_times_ms, 8.0),
            color=color,
            lw=1.8,
        )
    command_axis.legend(loc="upper right", frameon=False, fontsize=9)
    command_axis.set(ylabel="Current (µA)", ylim=(-1.5, 1.5), xlim=(0, 8))
    command_axis.set_title("Requested electrode pulses", loc="left", fontweight="bold")
    current_axis.set(ylabel="Current (nA)", ylim=(-34, 34))
    current_axis.set_title("Applied current at each neuron", loc="left", fontweight="bold")
    # An open circle and a tick at the same time indicate agreement between instruments.
    sites = np.array(list(PULSE_STARTS_US))
    event_axis.scatter(
        measurement.neuron_times_ms,
        sites[measurement.neuron_ids],
        s=100,
        facecolors="none",
        edgecolors="#425362",
        label="Brian2 spike",
    )
    event_axis.scatter(
        measurement.recorded_times_ms,
        measurement.recorded_channels,
        marker="|",
        s=75,
        color="#19272f",
        label="Cleo detection",
    )
    event_axis.set(xlabel="Simulation time (ms)", ylabel="SDK channel", ylim=(0, 63), yticks=[0, 18, 45, 63])
    event_axis.set_title("Recorded spikes", loc="left", fontweight="bold")
    event_axis.legend(loc="upper right", frameon=False, fontsize=9)
    for axis in (command_axis, current_axis, event_axis):
        axis.grid(axis="x", alpha=0.16)
        axis.spines[["right", "top"]].set_visible(False)
    command_axis.tick_params(labelbottom=False)
    current_axis.tick_params(labelbottom=False)
    figure.savefig(OUTPUT_DIRECTORY / "electrode-response.png", dpi=150)
    plt.close(figure)


def save_measurements(measurement: ElectrodeMeasurement) -> None:
    """Write numeric evidence for currents and both independent spike observations.

    @param measurement: Output of the two-contact pulse experiment.
    @type measurement: ElectrodeMeasurement
    """
    np.savetxt(
        OUTPUT_DIRECTORY / "applied-current.csv",
        np.column_stack((measurement.step_times_ms, measurement.currents_na.T)),
        header="step_start_ms,neuron_above_18_nA,neuron_above_45_nA",
        fmt="%.6f",
        delimiter=",",
        comments="",
    )
    with (OUTPUT_DIRECTORY / "spikes.csv").open("w", encoding="utf-8") as output:
        output.write("source,time_ms,id\n")
        for time_ms, neuron in zip(measurement.neuron_times_ms, measurement.neuron_ids, strict=True):
            output.write(f"Brian2_neuron,{time_ms:.3f},{neuron}\n")
        for time_ms, channel in zip(measurement.recorded_times_ms, measurement.recorded_channels, strict=True):
            output.write(f"Cleo_channel,{time_ms:.3f},{channel}\n")


if __name__ == "__main__":
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    measurements = measure_local_responses()
    save_measurements(measurements)
    save_diagnostic_figure(measurements)

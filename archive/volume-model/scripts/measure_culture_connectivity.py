"""Reproduce gate #6 measurements and the representative culture and degree plots."""

import csv
from pathlib import Path

import brian2 as b2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from numpy.typing import NDArray

from cl1_sim.culture.connectivity import connect_culture_neurons
from cl1_sim.culture.geometry import CultureGeometry, generate_culture_geometry, initialize_neuron_group


def plot_reference_culture(
    axis: Axes,
    geometry: CultureGeometry,
    source: NDArray[np.integer],
    target: NDArray[np.integer],
) -> None:
    """Draw every realized edge and both cell populations for one reference culture.

    @param axis: Three-dimensional plot axes.
    @type axis: Axes
    @param geometry: The fixed positions and cell-type assignments.
    @type geometry: CultureGeometry
    @param source: Presynaptic indices for all edges.
    @type source: ndarray
    @param target: Postsynaptic indices for all edges.
    @type target: ndarray
    """
    positions = geometry.positions_um
    segments = np.stack((positions[source], positions[target]), axis=1)
    axis.add_collection3d(Line3DCollection(segments, colors="#778899", linewidths=0.5, alpha=0.4))
    for mask, color, label in [
        (geometry.is_excitatory, "#006b79", "Excitatory"),
        (~geometry.is_excitatory, "#b44923", "Inhibitory"),
    ]:
        axis.scatter(*positions[mask].T, s=13, color=color, label=label, depthshade=False)
    axis.set(xlabel="x (µm)", ylabel="y (µm)", zlabel="z (µm)", title="100 neurons · placement seed 0")
    axis.set_box_aspect((1, 1, 0.25))  # Expand depth for visibility; axes retain physical units.
    axis.legend(loc="upper left", frameon=False)


def measure_density_series() -> None:
    """Write per-seed structural measurements and a representative figure."""
    output = Path(__file__).resolve().parents[1] / "docs/reviews/geometry"
    output.mkdir(parents=True, exist_ok=True)
    figure = plt.figure(figsize=(11, 4.5), layout="constrained")
    culture_axis = figure.add_subplot(121, projection="3d")
    degree_axis = figure.add_subplot(122)
    with (output / "density.csv").open("w", newline="") as data_file:
        writer = csv.writer(data_file, lineterminator="\n")
        writer.writerow(("neurons", "placement_seed", "edge_seed", "possible_edges", "synapses",
                         "mean_degree_out", "min_degree_out", "median_degree_out", "max_degree_out"))
        for count in (100, 500, 1000):
            for placement_seed in range(5):
                geometry = generate_culture_geometry(count, placement_seed)
                neurons = b2.NeuronGroup(
                    count, "v : volt\nis_excitatory : boolean (constant)", threshold="False", reset="",
                    codeobj_class=b2.NumpyCodeObject,
                )
                initialize_neuron_group(neurons, geometry)
                edge_seed: int = 100 + placement_seed
                synapses = connect_culture_neurons(neurons, edge_seed)
                b2.Network(neurons, synapses).run(0 * b2.ms)
                source, target = synapses.i[:], synapses.j[:]
                degree = np.bincount(source, minlength=count)
                writer.writerow((count, placement_seed, edge_seed, count * (count - 1), len(source),
                                 degree.mean(), degree.min(), np.median(degree), degree.max()))
                if placement_seed == 0:
                    frequency = np.bincount(degree) / count
                    degree_axis.step(np.arange(len(frequency)), frequency, where="mid", label=f"{count:,}")
                    if count == 100:
                        plot_reference_culture(culture_axis, geometry, source, target)
    degree_axis.set(xlabel="Outgoing connections per neuron", ylabel="Fraction of neurons",
                    title="Outgoing degree · placement seed 0", ylim=(0, None))
    degree_axis.legend(title="Neuron count", frameon=False)
    figure.savefig(output / "culture-and-degree.png", dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    measure_density_series()

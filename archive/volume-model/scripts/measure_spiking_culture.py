"""Measure spontaneous firing and excitatory weight drift over five simulated seconds."""

import csv
from pathlib import Path

import brian2 as b2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from cl1_sim.culture.dynamics import SpikingCulture, build_spiking_culture
from cl1_sim.culture.geometry import generate_culture_geometry


def measure_pilot_run(culture: SpikingCulture, seed: int) -> dict[str, int | float]:
    """Summarize cell activity, one-second population rates and final excitatory weights.

    @param culture: Completed five-second pilot.
    @type culture: SpikingCulture
    @param seed: Placement seed identifying the run.
    @type seed: int
    @return: Numeric measurements for one CSV row.
    @rtype: dict[str, int | float]
    """
    neuron_count: int = len(culture.neurons)
    counts, _ = np.histogram(culture.spikes.t[:] / b2.second, bins=np.arange(6))
    rates = counts / neuron_count  # Spikes per neuron per one-second bin.
    source_is_excitatory = culture.neurons.is_excitatory[:][culture.synapses.i[:]]
    weights = culture.synapses.weight[:] / b2.mV
    excitatory = weights[source_is_excitatory]
    assert np.all((excitatory >= 0) & (excitatory <= 1))
    assert np.all(weights[~source_is_excitatory] == -0.5)
    return {
        "neurons": neuron_count,
        "seed": seed,
        "spikes": int(counts.sum()),
        "mean_hz": float(rates.mean()),
        "silent_fraction": float(np.mean(culture.spikes.count[:] == 0)),
        "max_cell_hz": float(np.max(culture.spikes.count[:]) / 5),
        **{f"second_{i}_hz": float(rate) for i, rate in enumerate(rates, start=1)},
        "excitatory_min_mv": float(excitatory.min()),
        "excitatory_median_mv": float(np.median(excitatory)),
        "excitatory_max_mv": float(excitatory.max()),
        "changed_fraction_exc": float(np.mean(excitatory != 0.5)),
        "at_zero_fraction_exc": float(np.mean(excitatory == 0)),
        "at_ceiling_fraction_exc": float(np.mean(excitatory == 1)),
    }


def plot_reference_run(figure: Figure, culture: SpikingCulture) -> None:
    """Plot the spike raster, per-cell rates and final excitatory weight distribution.

    @param figure: Figure to receive the three diagnostics.
    @type figure: Figure
    @param culture: Completed 500-neuron pilot at seed zero.
    @type culture: SpikingCulture
    """
    raster, rates, weights = figure.subplots(1, 3)
    times = culture.spikes.t[:] / b2.ms
    visible = times < 500
    raster.scatter(times[visible], culture.spikes.i[:][visible], s=2, color="#146b77")
    raster.set(title="First 500 ms", xlabel="Simulated time (ms)", ylabel="Neuron ID")
    rates.hist(culture.spikes.count[:] / 5, bins=18, color="#146b77")
    rates.set(title="Firing across cells", xlabel="Five-second mean rate (Hz)", ylabel="Neurons")
    excitatory = culture.neurons.is_excitatory[:][culture.synapses.i[:]]
    weights.hist(culture.synapses.weight[:][excitatory] / b2.mV, bins=30, color="#96512a", log=True)
    weights.axvline(0.5, ls="--", color="black", label="initial weight")
    weights.legend(frameon=False)
    weights.set(title="Excitatory connections", xlabel="Final weight (mV)", ylabel="Synapses (log scale)")


def run_stability_pilots() -> None:
    """Run nine baseline cultures and save measured results alongside the gate report."""
    output = Path(__file__).resolve().parents[1] / "docs/reviews/dynamics"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for neuron_count in (100, 500, 1000):
        for seed in range(3):
            geometry = generate_culture_geometry(neuron_count, seed)
            culture = build_spiking_culture(geometry, 100 + seed, 200 + seed)
            culture.network.run(5 * b2.second)
            rows.append(measure_pilot_run(culture, seed))
            if neuron_count == 500 and seed == 0:
                figure = plt.figure(figsize=(12, 3.6), layout="constrained")
                plot_reference_run(figure, culture)
                figure.savefig(output / "activity-and-weights.png", dpi=160)
                plt.close(figure)

    with (output / "pilot.csv").open("w", newline="") as data_file:
        writer = csv.DictWriter(data_file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run_stability_pilots()

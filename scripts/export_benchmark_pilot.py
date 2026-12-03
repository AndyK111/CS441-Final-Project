"""Export reviewable pilot records and plot the observed geometry, spikes and evaluation results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cl1_sim.benchmark.controls import CONDITIONS
from cl1_sim.benchmark.task import TRIAL_FRAMES
from cl1_sim.records.sweep import RunLedger

COLORS = {"primary": "#007d72", "none": "#396891", "replay": "#a84b0b", "frozen": "#724596"}


def summarize_checkpoint(rows: list[dict]) -> dict:
    """Calculate accuracy, silence, ties and group bias over one frozen evaluation block.

    @param rows: All balanced evaluation trials at one repetition count.
    @type rows: list[dict]
    @return: One CSV row containing integer counts and mean fractional error.
    @rtype: dict
    """
    scores = [row["observation"]["score"] for row in rows]
    first = rows[0]
    return dict(seed=first["seed"], neurons=first["neurons"], condition=first["condition"],
                repetition=first["repetition"], trials=len(rows), correct=sum(s["correct"] for s in scores),
                silent=sum(s["silent"] for s in scores), ties=sum(s["tied"] for s in scores),
                predicted_a=sum(s["prediction"] == "A" for s in scores),
                predicted_b=sum(s["prediction"] == "B" for s in scores),
                mean_error=round(mean(s["error"] for s in scores), 5))


def plot_pilot(output: Path, summaries: list[dict], positions: list[list[float]], training: list[dict]) -> None:
    """Show one culture's layout and spike raster alongside both seeds' checkpoint scores.

    @param output: Review directory.
    @type output: Path
    @param summaries: Evaluation counts.
    @type summaries: list[dict]
    @param positions: Seed-zero culture positions in micrometres.
    @type positions: list[list[float]]
    @param training: Primary training rows from the same culture.
    @type training: list[dict]
    """
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout="constrained")
    geometry, raster = axes[0]
    xyz = np.asarray(positions)
    geometry.scatter(xyz[:, 0], xyz[:, 1], s=5, color="#687e86", alpha=.65)
    from cl1_sim.benchmark.trial import INPUT_GROUPS, OUTPUT_GROUPS
    from cl1_sim.electrodes.layout import channel_positions_um
    contacts = channel_positions_um()
    for name, groups, marker in [("Input", INPUT_GROUPS, "s"), ("Output", OUTPUT_GROUPS, "D")]:
        for group, channels in groups.items():
            x, y, _ = contacts[list(channels)].T
            geometry.scatter(x, y, marker=marker, s=32, label=f"{name} {group}",
                             color="#007d72" if group == "A" else "#ad4e10")
    geometry.set(xlabel="x (µm)", ylabel="y (µm)", xlim=(0, 1000), ylim=(1000, 0), title="Culture and contacts · seed 0")
    geometry.set_aspect("equal")
    geometry.legend(ncol=2, fontsize=7, loc="upper right")
    events = [(frame / 25, channel) for row in training for frame, channel in row["observation"]["spikes"]]
    if events:
        times, channels = zip(*events)
        raster.scatter(times, channels, s=3, color="#007d72")
    raster.set(xlabel="Training time (ms)", ylabel="SDK channel", ylim=(0, 63), title="Recorded spikes · primary, seed 0")
    for seed, axis in enumerate(axes[1]):
        for condition in CONDITIONS:
            points = [s for s in summaries if s["seed"] == seed and s["condition"] == condition]
            x = np.array([s["repetition"] for s in points], dtype=float)
            # Offset markers horizontally so identical observations remain visible.
            shift = (CONDITIONS.index(condition) - 1.5) * 0.12
            axis.plot(x + shift, [100 * s["correct"] / s["trials"] for s in points],
                      color=COLORS[condition], marker="o", ms=4, linewidth=1.2, label=condition)
        axis.axhline(50, color="#879196", linestyle=":", lw=1)
        axis.set(xlabel="Completed training repetitions", ylabel="Frozen accuracy (%)",
                 xticks=sorted({s["repetition"] for s in summaries}), ylim=(-4, 104), title=f"Evaluation · seed {seed}")
    axes[1, 1].legend(ncol=2, fontsize=8)
    for axis in axes.flat:
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output / "pilot.png", dpi=145)
    plt.close(figure)


def export_pilot(root: Path, output: Path) -> None:
    """Export completed runs and check paired inputs, matched exposure and frozen weights.

    @param root: Pilot sweep directory.
    @type root: Path
    @param output: Markdown review asset directory.
    @type output: Path
    @raise ValueError: If a compared run is incomplete or pilot invariants fail.
    """
    output.mkdir(parents=True, exist_ok=True)
    summaries: list[dict] = []
    trials: dict[tuple[int, str], list[dict]] = {}
    metadata: list[dict] = []
    geometry_by_seed: dict[int, tuple[list, list]] = {}
    with (output / "trials.jsonl").open("w", encoding="utf-8") as raw:
        for path in sorted(root.glob("*/run.sqlite")):
            ledger = RunLedger(path.parent)
            try:
                status = ledger.status()
                if status["state"] != "complete":
                    raise ValueError(f"Incomplete record in {path.parent}")
                states = ledger.read_records("state/")
                frozen = ledger.read_records("frozen/")
                for before, after in zip(states, frozen, strict=True):
                    if before["weight_digest"] != after["weight_digest"] or after["plasticity"]:
                        raise ValueError("An evaluation changed weights.")
                if status["settings"]["condition"] == "frozen" and len({s["weight_digest"] for s in states}) != 1:
                    raise ValueError("Frozen training changed weights.")
                train = ledger.read_records("train/")
                evaluation = ledger.read_records("eval/")
                seed, condition = train[0]["seed"], train[0]["condition"]
                trials[seed, condition] = train
                geometry = states[0].pop("positions_um"), states[0].pop("out_degree")
                if geometry_by_seed.setdefault(seed, geometry) != geometry:
                    raise ValueError("Culture geometry or connectivity differs between paired conditions.")
                states[0]["geometry_file"] = "geometry.csv"
                for row in train + evaluation:
                    raw.write(json.dumps(row, separators=(",", ":")) + "\n")
                for rep in sorted({r["repetition"] for r in evaluation}):
                    summaries.append(summarize_checkpoint([r for r in evaluation if r["repetition"] == rep]))
                training_seconds = len(train) * TRIAL_FRAMES / 25000
                metadata.append(dict(
                    status=status,
                    protocol=ledger.read_records("protocol")[0],
                    states=states,
                    frozen=frozen,
                    training_seconds=training_seconds,
                    evaluation_seconds=len(evaluation) * TRIAL_FRAMES / 25000,
                    training_firing_rate_hz=states[-1]["neuron_spikes"] / (training_seconds * train[0]["neurons"]),
                    delivered_feedback_count=sum(len(r["observation"]["feedback_pulses"]) for r in train),
                ))
            finally:
                ledger.connection.close()
    for seed in {key[0] for key in trials}:
        primary = trials[seed, "primary"]
        for condition in CONDITIONS:
            if [r["observation"]["pattern"] for r in trials[seed, condition]] != [r["observation"]["pattern"] for r in primary]:
                raise ValueError("Paired training inputs differ.")
        for original, replayed in zip(primary[-1:] + primary[:-1], trials[seed, "replay"], strict=True):
            source = original["observation"]
            replay = replayed["observation"]
            expected_pulses = sorted((t - source["start_frame"], ch) for t, ch in source["feedback_pulses"])
            actual_pulses = sorted((t - replay["start_frame"], ch) for t, ch in replay["feedback_pulses"])
            if expected_pulses != actual_pulses:
                raise ValueError("Paired control changed exposure.")
    (output / "runs.json").write_text(json.dumps(metadata, indent=1) + "\n", encoding="utf-8")
    with (output / "checkpoints.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    with (output / "geometry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "neuron", "x_um", "y_um", "z_um", "out_degree"])
        for seed, (positions, degrees) in sorted(geometry_by_seed.items()):
            for neuron, (position, degree) in enumerate(zip(positions, degrees, strict=True)):
                writer.writerow([seed, neuron, *position, degree])
    plot_pilot(output, summaries, geometry_by_seed[0][0], trials[0, "primary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export_pilot(args.root, args.output)

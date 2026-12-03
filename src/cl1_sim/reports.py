"""Export tables and plots from saved planar experiments using only recorded measurements."""

import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def find_plateau(checkpoints: list[dict]) -> tuple[int | None, float | None]:
    """Find the first four consecutive checkpoints within five percentage points.

    @param checkpoints: Ordered evaluation counts with an equal number of trials.
    @type checkpoints: list[dict]
    @return: Repetition of confirmation and mean accuracy as a fraction, or two missing values.
    @rtype: tuple[int | None, float | None]
    """
    for stop in range(4, len(checkpoints) + 1):
        window = checkpoints[stop - 4:stop]
        counts = [row["correct"] for row in window]
        trials: int = window[0]["trials"]
        if 20 * (max(counts) - min(counts)) <= trials:
            return window[-1]["repetition"], mean(counts) / trials
    return None, None


def write_table(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    """Write a CSV with a stable header, including when there are no observations.

    @param path: Output filename.
    @type path: Path
    @param fields: Columns in display order.
    @type fields: tuple[str, ...]
    @param rows: Exported records.
    @type rows: list[dict]
    """
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_reports(results: Path, output: Path) -> None:
    """Export per-run and per-checkpoint data, or per-channel responses, with a corresponding plot.

    @param results: Directory produced by the run command.
    @type results: Path
    @param output: Destination directory for CSV and PNG exports.
    @type output: Path
    @raise ValueError: If the directory has no saved run files or incompatible results.
    """
    paths = sorted(results.glob("n*-seed*-*.json"))
    if not paths:
        raise ValueError(f"No saved run files in {results}.")
    runs = [json.loads(path.read_bytes()) for path in paths]
    identity = {(run["model"], run["spec_sha256"]) for run in runs}
    if len(identity) != 1:
        raise ValueError("Select runs from the same model and specification.")
    output.mkdir(parents=True, exist_ok=True)
    if "channel_counts" in runs[0]:
        export_channel_responses(runs, output)
    elif "tracking" in runs[0]:
        export_tracking_results(runs, output)
    else:
        export_learning_results(runs, output)


def export_tracking_results(runs: list[dict], output: Path) -> None:
    """Plot the target, cursor and tracking distance, and export one row per control tick.

    @param runs: Tracking sessions from the same test specification.
    @type runs: list[dict]
    @param output: Destination directory for the figure and tables.
    @type output: Path
    """
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    arena, errors = figure.subplots(1, 2)
    samples: list[dict] = []
    summary: list[dict] = []
    target_xy = [row["target"] for row in runs[0]["trajectory"]]
    target_x, target_y = zip(*target_xy)
    arena.plot(target_x, target_y, "--", color="black", label="Target")
    arena.scatter(target_x[0], target_y[0], color="black", marker="x")
    for run in runs:
        identity = dict(neurons=run["settings"]["neuron_count"], seed=run["settings"]["seed"],
                        condition=run["condition"])
        label: str = f"{identity['neurons']} cells, seed {identity['seed']}, {identity['condition']}"
        trajectory: list[dict] = run["trajectory"]
        tick_ms: float = run["tracking"]["tick_ms"]
        cursor_x, cursor_y = zip((0, 0), *(row["cursor"] for row in trajectory))
        arena.plot(cursor_x, cursor_y, label=label)
        times = [(row["tick"] + 1) * tick_ms / 1000 for row in trajectory]
        errors.plot(times, [row["error_after"] for row in trajectory], label=label)
        summary.append(dict(**identity, ticks=len(trajectory), **run["tracking"]))
        for time, row in zip(times, trajectory, strict=True):
            votes = {f"motor_ch_{entry['motor']}": n for entry, n in
                     zip(run["heading_map"], row["motor_counts"], strict=True)}
            samples.append(dict(
                **identity, tick=row["tick"], end_seconds=time,
                target_x=row["target"][0], target_y=row["target"][1],
                cursor_x=row["cursor"][0], cursor_y=row["cursor"][1],
                sensory_heading=row["sensory_heading"], motor_heading=row["motor_heading"],
                distance_before=row["error_before"], distance_after=row["error_after"], **votes,
            ))
    arena.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xlabel="Arena x", ylabel="Arena y")
    arena.legend(fontsize="small")
    errors.set(xlabel="Simulated time (s)", ylabel="Distance to target (arena units)", ylim=(0, None))
    FigureCanvasAgg(figure).print_png(output / "tracking.png")
    write_table(output / "tracking.csv", tuple(samples[0]), samples)
    write_table(output / "tracking-summary.csv", tuple(summary[0]), summary)


def export_channel_responses(runs: list[dict], output: Path) -> None:
    """Plot and tabulate the total detections at each active electrode in every pulse test.

    @param runs: Saved pulse-response documents.
    @type runs: list[dict]
    @param output: Export directory.
    @type output: Path
    """
    figure = Figure(figsize=(8, 4), layout="constrained")
    axis = figure.subplots()
    rows: list[dict] = []
    for run in runs:
        settings = run["settings"]
        counts = run["channel_counts"]
        count: int = settings["neuron_count"]
        seed: int = settings["seed"]
        rows.extend(dict(neurons=count, seed=seed, **row) for row in counts)
        axis.scatter([row["channel"] for row in counts], [row["spikes"] for row in counts],
                     s=14, label=f"{count} neurons, seed {seed}")
    axis.set(xlabel="Electrode channel", ylabel="Detected spikes", ylim=(0, None))
    axis.legend()
    FigureCanvasAgg(figure).print_png(output / "channel-response.png")
    write_table(output / "channel-response.csv", ("neurons", "seed", "channel", "spikes"), rows)


def export_learning_results(runs: list[dict], output: Path) -> None:
    """Show checkpoint accuracy and report final accuracy and training repetitions to plateau.

    @param runs: Binary runs including cultures that failed calibration.
    @type runs: list[dict]
    @param output: Export directory.
    @type output: Path
    """
    summary: list[dict[str, Any]] = []
    measurements: list[dict] = []
    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    for run in runs:
        settings = run["settings"]
        identity = dict(neurons=settings["neuron_count"], seed=settings["seed"], condition=run["condition"])
        checkpoints = run["checkpoints"]
        plateau_rep, plateau_accuracy = find_plateau(checkpoints)
        accuracy = [row["correct"] / row["trials"] for row in checkpoints]
        if checkpoints:
            label = f"{identity['neurons']} neurons, seed {identity['seed']}, {identity['condition']}"
            axis.plot([row["repetition"] for row in checkpoints], accuracy, marker="o", label=label)
        for row, value in zip(checkpoints, accuracy, strict=True):
            measurements.append(dict(**identity, **row, accuracy=value))
        successes = run["calibration"]["successes"]
        summary.append(dict(**identity, status=run["status"], probes_correct_a=successes["A"],
                            probes_correct_b=successes["B"], final_accuracy=accuracy[-1] if accuracy else None,
                            plateau_repetition=plateau_rep, plateau_accuracy=plateau_accuracy))
    axis.set(xlabel="Training repetitions", ylabel="Frozen evaluation accuracy", ylim=(-0.03, 1.03))
    if measurements:
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No cultures passed readout calibration", ha="center", transform=axis.transAxes)
    FigureCanvasAgg(figure).print_png(output / "accuracy-by-repetition.png")
    write_table(output / "runs.csv", tuple(summary[0]), summary)
    fields = ("neurons", "seed", "condition", "repetition", "correct", "trials", "accuracy")
    write_table(output / "checkpoints.csv", fields, measurements)
    plot_plateau_by_neuron_count(summary, output)


def plot_plateau_by_neuron_count(summary: list[dict], output: Path) -> None:
    """Plot the measured plateau outcomes of each seed and condition against culture size.

    @param summary: Run-level accuracy and repetition values, including missing plateaus.
    @type summary: list[dict]
    @param output: Destination for the two-panel PNG.
    @type output: Path
    """
    figure = Figure(figsize=(9, 4), layout="constrained")
    accuracy, duration = figure.subplots(1, 2)
    measured = [row for row in summary if row["plateau_repetition"] is not None]
    for condition in sorted({row["condition"] for row in measured}):
        rows = [row for row in measured if row["condition"] == condition]
        sizes = [row["neurons"] for row in rows]
        accuracy.scatter(sizes, [row["plateau_accuracy"] for row in rows], label=condition, alpha=0.65)
        duration.scatter(sizes, [row["plateau_repetition"] for row in rows], label=condition, alpha=0.65)
    accuracy.set(xlabel="Neuron count", ylabel="Accuracy at plateau", ylim=(-0.03, 1.03))
    duration.set(xlabel="Neuron count", ylabel="Training repetitions to plateau", ylim=(0, None))
    if measured:
        accuracy.legend()
    else:
        for axis in (accuracy, duration):
            axis.text(0.5, 0.5, "No confirmed plateaus", transform=axis.transAxes, ha="center")
    FigureCanvasAgg(figure).print_png(output / "plateau-by-neuron-count.png")

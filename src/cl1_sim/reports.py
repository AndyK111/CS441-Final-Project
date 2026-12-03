"""Export tables and plots from saved planar experiments using only recorded measurements."""

import csv
import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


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
    """Export tracking measurements and the cursor trajectory plot.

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
    if "tracking" not in runs[0]:
        raise ValueError("Select a cursor tracking run.")
    export_tracking_results(runs, output)


def export_tracking_results(runs: list[dict], output: Path) -> None:
    """Plot the target, cursor and tracking distance, and export one row per control tick.

    @param runs: Tracking sessions from the same test specification.
    @type runs: list[dict]
    @param output: Destination directory for the figure and tables.
    @type output: Path
    """
    figure = Figure(figsize=(10, 4.5), layout="constrained")
    arena, errors = figure.subplots(1, 2)
    learning = Figure(figsize=(7, 4), layout="constrained")
    bearings = learning.subplots()
    samples: list[dict] = []
    summary: list[dict] = []
    practice: list[dict] = []
    target_xy = [row["target"] for row in runs[0]["trajectory"]]
    target_x, target_y = zip(*target_xy)
    arena.plot(target_x, target_y, "--", color="black", label="Target")
    arena.scatter(target_x[0], target_y[0], color="black", marker="x")
    for run in runs:
        identity = dict(neurons=run["settings"]["neuron_count"], seed=run["settings"]["seed"],
                        condition=run["condition"])
        label: str = f"{identity['neurons']} cells, seed {identity['seed']}, {identity['condition']}"
        for score in run.get("practice", []):
            practice.append(dict(**identity, **score, tested=16))
        scores = run.get("practice", [])
        if scores:
            bearings.plot([s["trials"] for s in scores], [s["correct"] for s in scores], ".-", label=label)
        trajectory: list[dict] = run["trajectory"]
        tick_ms: float = run["tracking"]["tick_ms"]
        cursor_x, cursor_y = zip((0, 0), *(row["cursor"] for row in trajectory))
        arena.plot(cursor_x, cursor_y, label=label)
        times = [(row["tick"] + 1) * tick_ms / 1000 for row in trajectory]
        errors.plot(times, [row["error_after"] for row in trajectory], label=label)
        summary.append(dict(**identity, ticks=len(trajectory), **run["tracking"]))
        for time, row in zip(times, trajectory, strict=True):
            votes: dict[str, int] = {}
            for heading, (entry, count) in enumerate(zip(run["heading_map"], row["motor_counts"], strict=True)):
                # Older runs stored an individual contact count for each bearing.
                column: str = f"motor_heading_{heading}" if "motor_channels" in entry else f"motor_ch_{entry['motor']}"
                votes[column] = count
            samples.append(dict(
                **identity, tick=row["tick"], end_seconds=time,
                target_x=row["target"][0], target_y=row["target"][1],
                cursor_x=row["cursor"][0], cursor_y=row["cursor"][1],
                sensory_heading=row["sensory_heading"], motor_heading=row["motor_heading"],
                distance_before=row["error_before"], distance_after=row["error_after"],
                feedback=row.get("feedback"), exploration_heading=row.get("exploration_heading"), **votes,
            ))
    arena.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xlabel="Arena x", ylabel="Arena y")
    arena.legend(fontsize="small")
    errors.set(xlabel="Simulated time (s)", ylabel="Distance to target (arena units)", ylim=(0, None))
    FigureCanvasAgg(figure).print_png(output / "tracking.png")
    write_table(output / "tracking.csv", tuple(samples[0]), samples)
    write_table(output / "tracking-summary.csv", tuple(summary[0]), summary)
    if practice:
        bearings.set(xlabel="Practice trials", ylabel="Unassisted bearings correct (of 16)", ylim=(-0.5, 16.5))
        bearings.legend(fontsize="small")
        FigureCanvasAgg(learning).print_png(output / "learning.png")
        write_table(output / "practice.csv", tuple(practice[0]), practice)

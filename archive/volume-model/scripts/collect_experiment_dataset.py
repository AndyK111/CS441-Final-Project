"""Verify the approved matrix, archive its raw ledgers and export review tables and diagnostics."""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cl1_sim.benchmark.controls import CONDITIONS
from cl1_sim.electrodes.layout import channel_positions_um
from cl1_sim.records.checkpoints import summarize_checkpoint
from cl1_sim.records.dataset import CHECKPOINTS, RecordedRun, read_completed_run, verify_paired_conditions, verify_run
from cl1_sim.records.sweep import RunSettings


def archive_file(archive: ZipFile, path: Path, name: str) -> str:
    """Copy the exact file bytes with a fixed ZIP timestamp for reproducible packaging.

    @param archive: Open output archive.
    @type archive: ZipFile
    @param path: Source file.
    @type path: Path
    @param name: Relative archive member path.
    @type name: str
    @return: SHA-256 of the original file.
    @rtype: str
    """
    content: bytes = path.read_bytes()
    entry = ZipInfo(name)
    entry.create_system = 3  # Portable Unix member attributes, independent of the packaging host.
    entry.external_attr = 0o100644 << 16
    archive.writestr(entry, content, compress_type=ZIP_DEFLATED, compresslevel=6)
    return sha256(content).hexdigest()


def write_table(path: Path, rows: list[dict]) -> None:
    """Write a UTF-8 CSV with one header and a stable column order.

    @param path: Output table.
    @type path: Path
    @param rows: Nonempty list of consistently shaped records.
    @type rows: list[dict]
    """
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize_run(run: RecordedRun, ledger_sha256: str) -> dict:
    """Index a verified run with its raw file, budget, timings and recording diagnostics.

    @param run: Audited matrix cell.
    @type run: RecordedRun
    @param ledger_sha256: Digest of the exact database bytes in the ZIP.
    @type ledger_sha256: str
    @return: One row of the run manifest.
    @rtype: dict
    """
    settings = run.settings
    last = run.records["state/0000048"]
    training = run.training()
    training_s = last["neural_us"] / 1_000_000
    evaluation_s = sum(
        run.records[f"frozen/{count:07}"]["neural_us"] - run.records[f"state/{count:07}"]["neural_us"]
        for count in CHECKPOINTS
    ) / 1_000_000
    return dict(
        run_id=settings.run_id,
        neurons=settings.neurons,
        seed=settings.seed,
        condition=settings.condition,
        status=run.status["state"],
        training_presentations=len(training),
        evaluation_presentations=sum(len(run.evaluation(n)) for n in CHECKPOINTS),
        checkpoints=len(CHECKPOINTS),
        training_simulated_s=training_s,
        evaluation_simulated_s=evaluation_s,
        worker_wall_s=round(run.status["wall_seconds"], 6),
        synapses=last["synapses"],
        mean_out_degree=last["mean_out_degree"],
        training_firing_rate_hz_per_neuron=last["neuron_spikes"] / (settings.neurons * training_s),
        training_feedback_pulses=sum(len(r["observation"]["feedback_pulses"]) for r in training),
        archive=f"neurons-{settings.neurons}.zip",
        member=f"{settings.run_id}/run.sqlite",
        sqlite_sha256=ledger_sha256,
        records_sha256=run.records_sha256,
    )


def draw_diagnostics(path: Path, primary_runs: list[RecordedRun]) -> None:
    """Plot seed-two geometry and all detected spikes in the first four training trials.

    @param path: Output PNG.
    @type path: Path
    @param primary_runs: One primary run per neuron count in ascending size order.
    @type primary_runs: list[RecordedRun]
    """
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.8), layout="constrained", sharey="row")
    for column, run in enumerate(primary_runs):
        geometry, raster = axes[:, column]
        positions = np.asarray(run.records["state/0000000"]["positions_um"])
        geometry.scatter(positions[:, 0], positions[:, 1], s=4, color="#455e68", alpha=.55)
        contacts = channel_positions_um()
        for groups, marker in [("input_groups", "s"), ("output_groups", "D")]:
            for label, channels in run.records["protocol"][groups].items():
                coordinates = contacts[channels]
                geometry.scatter(coordinates[:, 0], coordinates[:, 1], marker=marker, s=30,
                                 color="#007d72" if label == "A" else "#b74d19")
        geometry.set(title=f"{run.settings.neurons:,} neurons", xlim=(0, 1000), ylim=(1000, 0), xlabel="x (µm)")
        geometry.set_aspect("equal")
        frames = [event for row in run.training()[:4] for event in row["observation"]["spikes"]]
        if frames:
            events = np.asarray(frames)
            raster.scatter(events[:, 0] / 25, events[:, 1], s=3, color="#007d72", alpha=.65)
        for edge in (40, 80, 120):
            raster.axvline(edge, linewidth=.7, color="#adbbbd")
        raster.set(xlim=(0, 160), ylim=(-1, 64), xlabel="Training time (ms)")
    axes[0, 0].set_ylabel("y (µm)")
    axes[1, 0].set_ylabel("SDK channel")
    figure.savefig(path, dpi=155)
    plt.close(figure)


def collect_dataset(root: Path, repeat_root: Path, output: Path) -> None:
    """Certify every expected run and publish exact ledgers, verified tables and checksums.

    @param root: Completed 60-cell sweep and worker logs.
    @type root: Path
    @param repeat_root: Separate ledger directory of the independent 500-neuron reproduction.
    @type repeat_root: Path
    @param output: Destination for the reviewed dataset.
    @type output: Path
    @raise ValueError: If coverage, paired controls, logs or independent reproduction fail.
    """
    manifest: list[dict] = []
    checkpoints: list[dict] = []
    representatives: list[RecordedRun] = []
    starts: list[datetime] = []
    ends: list[datetime] = []
    expected_ids = {
        RunSettings(n, s, c, 48, 8, 20).run_id
        for n in (100, 500, 1000) for s in range(2, 7) for c in CONDITIONS
    }
    if {p.parent.name for p in root.glob("*/run.sqlite")} != expected_ids:
        raise ValueError("Ledger directories do not match the approved 60 matrix cells.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        staged = Path(temporary)
        for neurons in (100, 500, 1000):
            with ZipFile(staged / f"neurons-{neurons}.zip", "w") as archive:
                for seed in range(2, 7):
                    paired: dict[str, RecordedRun] = {}
                    for condition in CONDITIONS:
                        settings = RunSettings(neurons, seed, condition, 48, 8, 20)
                        member = f"{settings.run_id}/run.sqlite"
                        run = read_completed_run(root / member, settings)
                        verify_run(run)
                        paired[condition] = run
                        digest = archive_file(archive, root / member, member)
                        manifest.append(summarize_run(run, digest))
                        for count in CHECKPOINTS:
                            row = summarize_checkpoint(run.evaluation(count))
                            checkpoints.append(dict(run_id=settings.run_id, **row))
                    verify_paired_conditions(paired)
                    if seed == 2:
                        representatives.append(paired["primary"])
                    log = root / "logs" / f"n{neurons}-s{seed}.log"
                    lines = log.read_text().splitlines()
                    if not lines[0].startswith("START ") or not lines[-1].startswith("EXIT ") or not lines[-1].endswith(" 0"):
                        raise ValueError(f"Missing successful worker completion in {log}")
                    starts.append(datetime.fromisoformat(lines[0].split()[1]))
                    ends.append(datetime.fromisoformat(lines[-1].split()[1]))
                    archive_file(archive, log, f"logs/{log.name}")
                    if neurons == 500 and seed == 2:
                        primary = paired["primary"]
                        member = f"{primary.settings.run_id}/run.sqlite"
                        repeated = read_completed_run(repeat_root / member, primary.settings)
                        verify_run(repeated)
                        if repeated.records_sha256 != primary.records_sha256:
                            raise ValueError("Independent reproduction differs from the matrix.")
                        archive_file(archive, repeat_root / member, f"reproduction/{member}")
                        reproduction = dict(run_id=primary.settings.run_id, records=len(repeated.records),
                                            records_sha256=primary.records_sha256, wall_s=repeated.status["wall_seconds"])
        capture = dict(
            runs=len(manifest), checkpoints=len(checkpoints),
            training_trials=sum(row["training_presentations"] for row in manifest),
            evaluation_trials=sum(row["evaluation_presentations"] for row in manifest),
            utc_start=min(starts).isoformat(), utc_end=max(ends).isoformat(),
            elapsed_wall_s=(max(ends) - min(starts)).total_seconds(),
            summed_worker_wall_s=sum(row["worker_wall_s"] for row in manifest),
            independent_reproduction=reproduction,
        )
        (staged / "coverage.json").write_text(json.dumps(capture, indent=2) + "\n")
        write_table(staged / "runs.csv", manifest)
        write_table(staged / "checkpoints.csv", checkpoints)
        draw_diagnostics(staged / "geometry-and-spikes.png", representatives)
        sums = [f"{sha256(file.read_bytes()).hexdigest()}  {file.name}\n" for file in sorted(staged.iterdir())]
        (staged / "SHA256SUMS").write_text("".join(sums))
        for file in staged.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("repeat_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect_dataset(args.root, args.repeat_root, args.output)

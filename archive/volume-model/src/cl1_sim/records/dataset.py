"""Audit the approved neuron-count dataset against its run, trial and checkpoint contracts."""

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
import hashlib
import json
from math import ceil
from pathlib import Path
import sqlite3

from cl1_sim.benchmark.task import expected_output, score_output_counts
from cl1_sim.benchmark.trial import FEEDBACK_CHANNELS, INPUT_GROUPS, OUTPUT_GROUPS
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS
from cl1_sim.records.sweep import RunSettings

CHECKPOINTS: tuple[int, ...] = tuple(range(0, 49, 8))


@dataclass
class RecordedRun:
    """Hold the immutable records and execution metadata read from one SQLite ledger."""

    settings: RunSettings
    status: dict
    records: dict[str, dict]
    records_sha256: str

    def training(self) -> list[dict]:
        """Read training presentations in their recorded repetition order.

        @return: Training trial rows.
        @rtype: list[dict]
        """
        return [self.records[f"train/{n:07}/{(n - 1) % 8 + 1:05}"] for n in range(1, 49)]

    def evaluation(self, repetition: int) -> list[dict]:
        """Read all trials for one frozen checkpoint.

        @param repetition: Number of training presentations completed.
        @type repetition: int
        @return: Evaluation rows in presentation order.
        @rtype: list[dict]
        """
        return [self.records[f"eval/{repetition:07}/{i:05}"] for i in range(1, 21)]


def read_completed_run(path: Path, settings: RunSettings) -> RecordedRun:
    """Read a completed ledger without modifying it and hash all immutable values in key order.

    @param path: Original or extracted SQLite database.
    @type path: Path
    @param settings: Expected matrix cell.
    @type settings: RunSettings
    @return: Parsed rows and a timing-independent fingerprint for reproducibility checks.
    @rtype: RecordedRun
    @raise ValueError: For a corrupt, incomplete or differently configured ledger.
    """
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError(f"SQLite integrity check failed in {path}")
        status = json.loads(db.execute("SELECT data FROM status WHERE id=1").fetchone()[0])
        if (status["settings"], status["run_id"], status["state"]) != (asdict(settings), settings.run_id, "complete"):
            raise ValueError(f"Unexpected settings or status in {path}")
        records: dict[str, dict] = {}
        digest = hashlib.sha256()
        for key, value in db.execute("SELECT key, data FROM records ORDER BY key"):
            digest.update(key.encode() + b"\x00" + value.encode() + b"\n")
            records[key] = json.loads(value)
    return RecordedRun(settings, status, records, digest.hexdigest())


def verify_presentation(row: dict, settings: RunSettings, phase: str, count: int, index: int) -> None:
    """Recount the two outputs from raw spikes and verify committed pulse addresses and timing.

    @param row: Raw trial row.
    @type row: dict
    @param settings: Expected run identity.
    @type settings: RunSettings
    @param phase: Training or frozen evaluation phase.
    @type phase: str
    @param count: Expected cumulative training repetitions.
    @type count: int
    @param index: Expected one-based presentation index in the current block.
    @type index: int
    @raise ValueError: If trial identity, timestamps, pulses or score differ from the protocol.
    """
    identity = (row["run_id"], row["neurons"], row["seed"], row["condition"], row["phase"], row["repetition"], row["trial"])
    if identity != (settings.run_id, settings.neurons, settings.seed, settings.condition, phase, count, index):
        raise ValueError(f"Wrong trial identity: {identity}")
    observed = row["observation"]
    start = (count - 1 if phase == "train" else count + index - 1) * 1000
    if observed["start_frame"] != start or row["end_frame"] != start + 1000:
        raise ValueError(f"Trial clock mismatch: {identity}")
    pattern = observed["pattern"]
    if observed["input_pulses"] != [[start + 2, ch] for ch in INPUT_GROUPS[pattern]]:
        raise ValueError(f"Input dose or timing mismatch: {identity}")
    output_counts: Counter[int] = Counter()
    previous = (-1, -1)
    for frame, channel in observed["spikes"]:
        if not start <= frame < start + 1000 or channel not in ACTIVE_CHANNELS or (frame, channel) <= previous:
            raise ValueError(f"Invalid spike event: {identity}, {(frame, channel)}")
        previous = (frame, channel)
        if start + 50 <= frame < start + 550:
            output_counts[channel] += 1
    count_a, count_b = (sum(output_counts[ch] for ch in group) for group in OUTPUT_GROUPS.values())
    score = score_output_counts(expected_output(pattern, settings.seed), count_a, count_b)
    if observed["score"] != asdict(score):
        raise ValueError(f"Raw spikes disagree with saved score: {identity}")
    feedback = observed["feedback_pulses"]
    channels = {ch for _, ch in feedback}
    if (len(channels) != len(feedback) or not channels.issubset(FEEDBACK_CHANNELS)
            or len(feedback) > 4 or any(t != start + 552 for t, _ in feedback)):
        raise ValueError(f"Feedback dose or timing mismatch: {identity}")
    if (phase == "eval" or settings.condition == "none") and feedback:
        raise ValueError(f"Unexpected feedback: {identity}")
    if phase == "train" and settings.condition in ("primary", "frozen"):
        if len(feedback) != (0 if score.correct else ceil(4 * score.error)):
            raise ValueError(f"Error-dependent feedback count mismatch: {identity}")


def verify_run(run: RecordedRun) -> None:
    """Check coverage, balance, counters, simulated clocks and all frozen weights.

    @param run: Parsed matrix cell.
    @type run: RecordedRun
    @raise ValueError: If records violate the approved protocol.
    """
    settings = run.settings
    name = settings.run_id
    if len(run.records) != 203:  # 1 protocol, 188 presentations and 14 state snapshots.
        raise ValueError(f"Wrong number of records: {name}")
    protocol = run.records["protocol"]
    required = dict(
        sdk_frame_us=40, neural_step_us=100, trial_frames=1000, culture_um=[1000, 1000, 100],
        response_frames=[50, 550], phase_us=[200, 200], phase_ua=[1.0, -1.0], pulse_lead_frames=2,
        placement_seed=settings.seed, connectivity_seed=settings.seed + 100, background_seed=settings.seed + 200,
        recording_seed=settings.seed + 2, evaluation_feedback=False, evaluation_plasticity=False,
        feedback=settings.condition, training_plasticity=settings.condition != "frozen", mapping_reversed=bool(settings.seed % 2),
        input_groups={k: list(v) for k, v in INPUT_GROUPS.items()},
        output_groups={k: list(v) for k, v in OUTPUT_GROUPS.items()}, feedback_pool=list(FEEDBACK_CHANNELS),
    )
    if protocol != required:
        raise ValueError(f"Wrong saved protocol: {name}")
    training = run.training()
    for i, row in enumerate(training):
        verify_presentation(row, settings, "train", i + 1, i % 8 + 1)
    initial = run.records["state/0000000"]
    if len(initial["positions_um"]) != settings.neurons or len(initial["out_degree"]) != settings.neurons:
        raise ValueError(f"Missing geometry or degree: {name}")
    if sum(initial["out_degree"]) != initial["synapses"] or initial["mean_out_degree"] != initial["synapses"] / settings.neurons:
        raise ValueError(f"Inconsistent degree sum: {name}")
    for count in CHECKPOINTS:
        before = run.records[f"state/{count:07}"]
        after = run.records[f"frozen/{count:07}"]
        if before["frame"] != count * 1000 or after["frame"] != (count + 20) * 1000:
            raise ValueError(f"Checkpoint clock mismatch: {name} at {count}")
        if any(s["neural_us"] != s["frame"] * 40 or sum(s["weight_histogram"]) != initial["synapses"] for s in (before, after)):
            raise ValueError(f"Invalid neural clock or weight histogram: {name} at {count}")
        if (before["weight_digest"] != after["weight_digest"] or after["plasticity"]
                or before["plasticity"] != (settings.condition != "frozen")):
            raise ValueError(f"Learning mode or frozen weights mismatch: {name} at {count}")
        if settings.condition == "frozen" and before["weight_digest"] != initial["weight_digest"]:
            raise ValueError(f"Fixed-weight control changed: {name} at {count}")
        evaluation = run.evaluation(count)
        for i, row in enumerate(evaluation, 1):
            verify_presentation(row, settings, "eval", count, i)
        if sum(r["observation"]["pattern"] == "A" for r in evaluation) != 10:
            raise ValueError(f"Unbalanced evaluation: {name} at {count}")
        if count and sum(r["observation"]["pattern"] == "A" for r in training[count-8:count]) != 4:
            raise ValueError(f"Unbalanced training: {name} at {count}")


def verify_paired_conditions(runs: dict[str, RecordedRun]) -> None:
    """Check matching cultures, baseline events, schedules and the shifted replay exposure.

    @param runs: All four conditions at one size and seed, keyed by condition.
    @type runs: dict[str, RecordedRun]
    @raise ValueError: If a paired control differs in initialization, order or replay dose.
    """
    primary = runs["primary"]
    initial = primary.records["state/0000000"]
    reference = primary.training()
    for run in runs.values():
        comparison = dict(run.records["state/0000000"], plasticity=initial["plasticity"])
        if comparison != initial:
            raise ValueError(f"Paired initializations differ: {run.settings.run_id}")
        if [r["observation"] for r in run.evaluation(0)] != [r["observation"] for r in primary.evaluation(0)]:
            raise ValueError(f"Baseline observations differ: {run.settings.run_id}")
        for group, paired in [(reference, run.training())] + [(primary.evaluation(n), run.evaluation(n)) for n in CHECKPOINTS]:
            if [r["observation"]["pattern"] for r in group] != [r["observation"]["pattern"] for r in paired]:
                raise ValueError(f"Paired input sequences differ: {run.settings.run_id}")
    for original, replayed in zip(reference[-1:] + reference[:-1], runs["replay"].training(), strict=True):
        expected = [ch for _, ch in original["observation"]["feedback_pulses"]]
        actual = [ch for _, ch in replayed["observation"]["feedback_pulses"]]
        if expected != actual:
            raise ValueError(f"Replay dose differs: {runs['replay'].settings.run_id}")

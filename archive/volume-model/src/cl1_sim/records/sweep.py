"""Persist repetition-indexed benchmark runs and safely replay interrupted work."""

import hashlib
import json
import platform
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any, Literal


@dataclass(frozen=True)
class RunSettings:
    """Identify one seeded culture, condition and training/evaluation budget."""

    neurons: int
    seed: int
    condition: str
    repetitions: int
    interval: int
    evaluation_trials: int
    protocol: str = "binary-v1"

    @property
    def run_id(self) -> str:
        """Name this exact configuration, including evaluation size.

        @return: Stable readable directory name.
        @rtype: str
        """
        signature = hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]
        return f"n{self.neurons}-s{self.seed}-{self.condition}-{signature}"


class RunLedger:
    """Commit each trial or checkpoint independently so an interrupted run can resume."""

    def __init__(self, directory: Path) -> None:
        """Create the local database for one configuration.

        @param directory: Run-specific output directory.
        @type directory: Path
        """
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self.connection = sqlite3.connect(directory / "run.sqlite")
        self.connection.execute("CREATE TABLE IF NOT EXISTS records (key TEXT PRIMARY KEY, data TEXT NOT NULL)")
        self.connection.execute("CREATE TABLE IF NOT EXISTS status (id INTEGER PRIMARY KEY, data TEXT NOT NULL)")

    def save_record(self, key: str, data: dict[str, Any]) -> None:
        """Append an immutable JSON record or verify equality during deterministic replay.

        @param key: Unique trial or checkpoint identifier within the run.
        @type key: str
        @param data: JSON-serializable observation.
        @type data: dict[str, Any]
        @raise RuntimeError: If a replay differs from a previously committed observation.
        """
        encoded = json.dumps(data, sort_keys=True, allow_nan=False)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO records VALUES (?, ?)", (key, encoded))
            saved = self.connection.execute("SELECT data FROM records WHERE key=?", (key,)).fetchone()[0]
            if saved != encoded:
                raise RuntimeError(f"Resume diverged at {key}.")

    def read_records(self, prefix: str) -> list[dict[str, Any]]:
        """Read a group of records in key order.

        @param prefix: Literal record prefix such as train/ or checkpoint/.
        @type prefix: str
        @return: Decoded observations.
        @rtype: list[dict[str, Any]]
        """
        rows = self.connection.execute("SELECT data FROM records WHERE instr(key, ?) = 1 ORDER BY key", (prefix,))
        return [json.loads(data) for (data,) in rows]

    def status(self) -> dict[str, Any]:
        """Read the latest status including total wall time across attempts.

        @return: Status object, empty before the first attempt.
        @rtype: dict[str, Any]
        """
        row = self.connection.execute("SELECT data FROM status WHERE id=1").fetchone()
        return json.loads(row[0]) if row else {}

    def update_status(self, status: dict[str, Any]) -> None:
        """Atomically replace lifecycle metadata.

        @param status: Settings, environment, elapsed time and execution state.
        @type status: dict[str, Any]
        """
        with self.connection:
            self.connection.execute("INSERT OR REPLACE INTO status VALUES (1, ?)", (json.dumps(status),))


def run_sweep(
    output: Path,
    neuron_counts: Sequence[int],
    seeds: Sequence[int],
    conditions: Sequence[str],
    repetitions: int,
    interval: int,
    evaluation_trials: int,
    execute: Callable[[RunSettings, RunLedger], Literal["calibration_failed"] | None],
    protocol: str = "binary-v1",
) -> None:
    """Run the configuration grid sequentially, skipping completed runs under a per-run lock.

    @param output: Root for the run directories.
    @type output: Path
    @param neuron_counts: Culture sizes.
    @type neuron_counts: Sequence[int]
    @param seeds: Paired culture and protocol seeds.
    @type seeds: Sequence[int]
    @param conditions: Ordered condition names.
    @type conditions: Sequence[str]
    @param repetitions: Common training budget.
    @type repetitions: int
    @param interval: Repetitions between evaluations, including the final checkpoint.
    @type interval: int
    @param evaluation_trials: Balanced evaluation block size.
    @type evaluation_trials: int
    @param execute: Deterministic worker that verifies or appends records.
    @type execute: Callable[[RunSettings, RunLedger], Literal["calibration_failed"] | None]
    @param protocol: Versioned design included in each run identity.
    @type protocol: str
    @raise ValueError: If block sizes cannot be balanced or the budget is incomplete.
    """
    if interval < 2 or interval % 2 or repetitions < interval or repetitions % interval:
        raise ValueError("Use a positive budget divisible by an even interval.")
    if evaluation_trials < 2 or evaluation_trials % 2:
        raise ValueError("Evaluation requires an even number of trials.")
    for count, seed, condition in product(neuron_counts, seeds, conditions):
        settings = RunSettings(count, seed, condition, repetitions, interval, evaluation_trials, protocol)
        ledger = RunLedger(output / settings.run_id)
        try:
            with closing(sqlite3.connect(ledger.directory / "lock.sqlite")) as lock:
                lock.execute("BEGIN IMMEDIATE")  # OS releases the writer lease on process exit.
                previous = ledger.status()
                if previous.get("state") in ("complete", "calibration_failed"):
                    continue
                status = dict(settings=asdict(settings), run_id=settings.run_id, state="running",
                              host=platform.platform(), python=platform.python_version(),
                              versions={name: version(name) for name in ("brian2", "cleosim", "cl-sdk")},
                              wall_seconds=previous.get("wall_seconds", 0))
                ledger.update_status(status)
                start = perf_counter()
                try:
                    outcome = execute(settings, ledger)
                    status["state"] = outcome or "complete"
                    if outcome == "calibration_failed":
                        print(f"{settings.run_id}: readout calibration failed; see {ledger.directory / 'run.sqlite'}")
                except BaseException as exc:
                    status.update(state="failed", error=repr(exc))
                    raise
                finally:
                    status["wall_seconds"] += perf_counter() - start
                    ledger.update_status(status)
        finally:
            ledger.connection.close()

"""Verify multi-size sweeps preserve partial observations and skip completed configurations."""

from pathlib import Path

import pytest

from cl1_sim.records.sweep import RunLedger, RunSettings, run_sweep


def test_failed_grid_resumes_without_overwriting(tmp_path: Path) -> None:
    """Interrupt the second run, resume all four, then skip the completed grid.

    @param tmp_path: Temporary sweep output.
    @type tmp_path: Path
    """
    attempts: list[str] = []

    def record_trials(settings: RunSettings, ledger: RunLedger) -> None:
        """Write deterministic fixtures with one interruption.

        @param settings: Current configuration.
        @type settings: RunSettings
        @param ledger: Writable run ledger.
        @type ledger: RunLedger
        """
        attempts.append(settings.run_id)
        ledger.save_record("train/01", {"repetitions": 1, "seed": settings.seed})
        if len(attempts) == 2:
            raise RuntimeError("interrupted")
        ledger.save_record("train/02", {"repetitions": 2})

    args = (tmp_path, [100, 500], [0, 1], ["primary"], 2, 2, 2, record_trials)
    with pytest.raises(RuntimeError, match="interrupted"):
        run_sweep(*args)
    run_sweep(*args)
    run_sweep(*args)
    assert len(attempts) == 5 and len(set(attempts)) == 4
    for directory in tmp_path.iterdir():
        ledger = RunLedger(directory)
        try:
            assert ledger.status()["state"] == "complete"
            assert [row["repetitions"] for row in ledger.read_records("train/")] == [1, 2]
            with pytest.raises(RuntimeError, match="diverged"):
                ledger.save_record("train/02", {"repetitions": 3})
        finally:
            ledger.connection.close()

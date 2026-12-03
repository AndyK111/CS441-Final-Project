"""Verify training resumes from an exact pre-evaluation checkpoint on the real SDK."""

from pathlib import Path

from cl1_sim.benchmark.training import protocol_random, train_with_checkpoints
from cl1_sim.benchmark.trial import error_feedback_channels
from cl1_sim.records.sweep import RunLedger, RunSettings


def test_evaluation_freezes_weights_and_preserves_training_count(tmp_path: Path) -> None:
    """Exercise baseline, training, frozen evaluation, restored training and final evaluation.

    @param tmp_path: Isolated run directory.
    @type tmp_path: Path
    """
    settings = RunSettings(100, 0, "primary", 4, 2, 2)
    ledger = RunLedger(tmp_path)
    try:
        train_with_checkpoints(
            settings,
            ledger,
            True,
            lambda index, score: error_feedback_channels(score, protocol_random(0, "feedback", index)),
        )
        train = ledger.read_records("train/")
        evaluation = ledger.read_records("eval/")
        assert [row["repetition"] for row in train] == [1, 2, 3, 4]
        assert [row["repetition"] for row in evaluation] == [0, 0, 2, 2, 4, 4]
        assert all(not row["observation"]["feedback_pulses"] for row in evaluation)
        for state, frozen in zip(ledger.read_records("state/"), ledger.read_records("frozen/"), strict=True):
            assert state["weight_digest"] == frozen["weight_digest"] and not frozen["plasticity"]
            assert frozen["frame"] == state["frame"] + 2000
    finally:
        ledger.connection.close()

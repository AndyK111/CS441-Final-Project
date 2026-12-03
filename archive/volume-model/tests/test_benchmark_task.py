"""Verify balanced input schedules and the fixed two-output decoder."""

from random import Random

from cl1_sim.benchmark.task import balanced_patterns, expected_output, score_output_counts


def test_decoder_distinguishes_ties_silence_and_fractional_errors() -> None:
    """Known counts yield one correct decision in four trials."""
    scores = [score_output_counts("A", a, b) for a, b in [(3, 1), (1, 3), (2, 2), (0, 0)]]
    assert [score.error for score in scores] == [0.25, 0.75, 0.5, 1]
    assert [score.prediction for score in scores] == ["A", "B", None, None]
    assert sum(score.correct for score in scores) == 1
    assert scores[2].tied and not scores[2].silent
    assert scores[3].silent and not scores[3].tied
    assert score_output_counts("B", 1, 3).correct


def test_balanced_orders_and_counterbalanced_targets() -> None:
    """Keep input counts equal and reverse both target assignments on odd seeds."""
    schedule = balanced_patterns(20, Random(17))
    assert schedule.count("A") == schedule.count("B") == 10
    assert balanced_patterns(20, Random(17)) == schedule
    assert [expected_output(label, 0) for label in ("A", "B")] == ["A", "B"]
    assert [expected_output(label, 1) for label in ("A", "B")] == ["B", "A"]

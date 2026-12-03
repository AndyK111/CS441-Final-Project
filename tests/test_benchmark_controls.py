"""Check that paired replay conserves exposure while ignoring the current decision."""

from cl1_sim.benchmark.controls import replay_feedback_rule
from cl1_sim.benchmark.task import score_output_counts


def test_replay_matches_dose_without_using_current_error() -> None:
    """A correct response can receive disturbance and an incorrect response can receive none."""
    rows = [{"observation": {"feedback_pulses": pulses}} for pulses in [[], [(1552, 10), (1552, 41)]]]
    rule = replay_feedback_rule(rows)
    good = score_output_counts("A", 3, 0)
    bad = score_output_counts("A", 0, 0)
    assert rule(1, good) == rule(1, bad) == (10, 41)
    assert rule(2, good) == rule(2, bad) == ()

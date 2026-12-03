"""Check that the dataset auditor detects event corruption and forbidden disturbances."""

from dataclasses import asdict

import pytest

from cl1_sim.benchmark.task import score_output_counts
from cl1_sim.records.dataset import verify_presentation
from cl1_sim.records.sweep import RunSettings


def make_frozen_evaluation_trial(settings: RunSettings) -> dict:
    """Make a tied evaluation response spanning both edges of the scoring window.

    @param settings: Run identity used to label the record.
    @type settings: RunSettings
    @return: SDK events with two response-window spikes and two excluded spikes.
    @rtype: dict
    """
    return dict(
        run_id=settings.run_id,
        neurons=settings.neurons,
        seed=settings.seed,
        condition=settings.condition,
        repetition=0,
        trial=1,
        phase="eval",
        end_frame=1000,
        observation=dict(
            start_frame=0,
            pattern="A",
            spikes=[[49, 26], [50, 26], [549, 34], [550, 34]],
            score=asdict(score_output_counts("A", 1, 1)),
            input_pulses=[[2, 18], [2, 21]],
            feedback_pulses=[],
        ),
    )


def test_audit_recounts_raw_spikes_and_enforces_both_response_edges() -> None:
    """Accept a tie and flag a saved decision that incorrectly includes the edge spike."""
    settings = RunSettings(500, 2, "primary", 48, 8, 20)
    row = make_frozen_evaluation_trial(settings)
    verify_presentation(row, settings, "eval", 0, 1)
    row["observation"]["score"] = asdict(score_output_counts("A", 1, 2))
    with pytest.raises(ValueError, match="Raw spikes disagree"):
        verify_presentation(row, settings, "eval", 0, 1)


def test_audit_rejects_duplicate_events_and_feedback_during_evaluation() -> None:
    """Exercise integrity checks independent of the stored classification score."""
    settings = RunSettings(500, 2, "primary", 48, 8, 20)
    row = make_frozen_evaluation_trial(settings)
    row["observation"]["spikes"].append([550, 34])
    with pytest.raises(ValueError, match="Invalid spike event"):
        verify_presentation(row, settings, "eval", 0, 1)
    row["observation"]["spikes"].pop()
    row["observation"]["feedback_pulses"] = [[552, 10]]
    with pytest.raises(ValueError, match="Unexpected feedback"):
        verify_presentation(row, settings, "eval", 0, 1)

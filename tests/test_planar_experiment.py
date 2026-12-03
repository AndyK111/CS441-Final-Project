"""Check the two placement rules, input validation and electrode-level trial scoring."""

from pathlib import Path

import numpy as np
import pytest

from cl1_sim.electrodes import ACTIVE_CHANNELS, place_electrodes
from cl1_sim.experiment.binary import feedback_channels, score_response
from cl1_sim.experiment.specification import read_binary_test, read_pulse_test, read_specification
from cl1_sim.neurons import place_neurons
from cl1_sim.reports import find_plateau

SPECS = Path(__file__).resolve().parents[1] / "specs"


def test_density_and_contact_pitch_have_independent_units() -> None:
    """Doubling cell count doubles planar area while contact pitch remains fixed."""
    small = place_neurons(100, 1000, 2)
    large = place_neurons(200, 1000, 2)
    assert large.width_um**2 == pytest.approx(2 * small.width_um**2)
    assert small.xy_um.shape == (100, 2)
    assert np.all((small.xy_um >= 0) & (small.xy_um < small.width_um))
    np.testing.assert_array_equal(small.xy_um, place_neurons(100, 1000, 2).xy_um)
    assert not np.array_equal(small.xy_um, place_neurons(100, 1000, 3).xy_um)
    for chip in (small, large):
        contacts = place_electrodes(chip.width_um, 40)
        assert contacts.shape == (64, 2)
        np.testing.assert_allclose(contacts.mean(axis=0), [chip.width_um / 2] * 2)
        np.testing.assert_allclose(contacts[8] - contacts[0], [40, 0])
        np.testing.assert_allclose(contacts[1] - contacts[0], [0, 40])
    assert len(ACTIVE_CHANNELS) == 59
    with pytest.raises(ValueError, match="fit"):
        place_electrodes(279, 40)


def test_specifications_validate_before_opening_the_sdk() -> None:
    """Accept the two shipped specs and reject overlaps, bad units and unpaired controls."""
    assert read_specification((SPECS / "pulse-response.toml").read_bytes()).neuron_counts == (100,)
    assert read_specification((SPECS / "neuron-count.toml").read_bytes()).neuron_counts == (100, 200)
    pulse = dict(channel=18, frame=2, phases=[[160, 2.0]])
    for invalid in (dict(channel=4), dict(frame=0), dict(phases=[[11, 1]]), dict(phases=[[160, float("nan")]])):
        with pytest.raises(ValueError):
            read_pulse_test(dict(duration_frames=10, pulses=[pulse | invalid]))
    with pytest.raises(ValueError, match="overlap"):
        read_pulse_test(dict(duration_frames=12, pulses=[pulse, pulse | dict(frame=5)]))
    with pytest.raises(ValueError, match="primary"):
        read_binary_test(dict(repetitions=2, checkpoint_interval=2, evaluation_trials=2, conditions=["replay"]))


def test_binary_scores_and_feedback_are_causal() -> None:
    """Use excess counts, keep silence and ties incorrect, and preserve paired replay dose."""
    silent = score_response((0, 0), (1, 2), "A")
    tied = score_response((2, 3), (1, 2), "A")
    correct = score_response((4, 3), (1, 2), "A")
    assert not silent.correct and silent.error == 1
    assert not tied.correct and tied.error == 0.5
    assert correct.correct and correct.error == 0.25
    assert feedback_channels("primary", correct, 2, 1, []) == ()
    assert len(feedback_channels("primary", silent, 2, 1, [])) == 6
    assert feedback_channels("none", silent, 2, 1, []) == ()
    assert feedback_channels("replay", correct, 2, 1, [[26], [35]]) == (35,)


def test_plateau_reports_the_confirmation_repetition() -> None:
    """A five-point range is inclusive and a stable zero remains a measured plateau."""
    rows = [dict(repetition=i * 8, correct=n, trials=20) for i, n in enumerate([4, 7, 8, 8, 7])]
    assert find_plateau(rows) == (32, 0.375)
    assert find_plateau(rows[:3]) == (None, None)
    assert find_plateau([dict(row, correct=0) for row in rows]) == (24, 0.0)


def test_learning_report_keeps_unreadable_cultures_and_missing_plateaus(tmp_path: Path) -> None:
    """Report a measured zero, an unreached plateau and a failed calibration distinctly.

    @param tmp_path: Isolated table and graph directory.
    @type tmp_path: Path
    """
    import csv

    from cl1_sim.reports import export_learning_results

    checkpoints = [dict(repetition=count, correct=0, trials=4) for count in (0, 2, 4, 6)]
    first = dict(condition="primary", status="complete", settings=dict(neuron_count=100, seed=2),
                 checkpoints=checkpoints, calibration=dict(successes=dict(A=9, B=9)))
    second = dict(first, settings=dict(neuron_count=200, seed=2), checkpoints=checkpoints[:2])
    third = dict(first, settings=dict(neuron_count=300, seed=2), status="calibration_failed", checkpoints=[])
    export_learning_results([first, second, third], tmp_path)
    with (tmp_path / "runs.csv").open() as table:
        complete, unreached, failed = csv.DictReader(table)
    assert (complete["plateau_repetition"], complete["plateau_accuracy"]) == ("6", "0.0")
    assert (unreached["plateau_repetition"], unreached["final_accuracy"]) == ("", "0.0")
    assert (failed["plateau_repetition"], failed["final_accuracy"]) == ("", "")
    assert (tmp_path / "plateau-by-neuron-count.png").read_bytes().startswith(b"\x89PNG")

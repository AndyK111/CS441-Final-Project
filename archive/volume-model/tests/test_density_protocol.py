"""Check geometry, frozen baseline scoring and independent calibration for the density comparison."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cl1_sim.benchmark.calibration import DENSITY_READOUT, calibrate_readout
from cl1_sim.benchmark.controls import run_control_condition
from cl1_sim.benchmark.task import score_output_counts
from cl1_sim.benchmark.trial import count_output_spikes
from cl1_sim.electrodes.layout import COMPACT_PITCH_UM, DENSITY_PROTOCOL, channel_positions_um, culture_dimensions_um
from cl1_sim.records.sweep import RunLedger, RunSettings, run_sweep


def test_density_and_electrode_spacing_across_sizes() -> None:
    """Each footprint has the same density and centered, in-bounds electrode geometry."""
    for count in (100, 500, 1000):
        width, length, depth = culture_dimensions_um(count, DENSITY_PROTOCOL)
        assert count / (width * length * depth) == pytest.approx(1e-5)
        coordinates = channel_positions_um(width, COMPACT_PITCH_UM)
        assert np.all((coordinates[:, :2] >= 0) & (coordinates[:, :2] <= width))
        np.testing.assert_allclose(coordinates[:, :2].mean(axis=0), [width / 2, width / 2])
        assert coordinates[8, 0] - coordinates[0, 0] == pytest.approx(COMPACT_PITCH_UM)
    with pytest.raises(ValueError, match="grid"):
        culture_dimensions_um(78, DENSITY_PROTOCOL)


def test_frozen_readout_preserves_raw_counts_silence_and_ties() -> None:
    """Subtract side-specific rest activity before deciding and retain the original counts."""
    baseline = replace(DENSITY_READOUT, windows=2, spikes_a=1, spikes_b=9)
    score = score_output_counts("A", 2, 5, baseline)
    assert (score.spikes_a, score.spikes_b) == (2, 5)
    assert score.correct and score.error == 0.25
    assert score_output_counts("A", 1, 5, baseline).tied
    assert score_output_counts("A", 0, 4, baseline).prediction is None
    assert score_output_counts("A", 0, 0, baseline).silent


def test_failed_readout_is_retained_without_training_or_retry(tmp_path: Path) -> None:
    """A one-sided probe persists the failure and a resume preserves the original record.

    @param tmp_path: Isolated calibration ledger directory.
    @type tmp_path: Path
    """
    settings = RunSettings(100, 2, "primary", 4, 2, 4, DENSITY_PROTOCOL)
    with (
        patch("cl1_sim.benchmark.calibration.open_culture_session"),
        patch("cl1_sim.benchmark.calibration.measure_resting_counts", return_value=DENSITY_READOUT),
        patch(
            "cl1_sim.benchmark.calibration.probe_output_pair",
            side_effect=lambda device, side, readout: {"target": side, "prediction": "A"},
        ) as probe,
        patch("cl1_sim.benchmark.controls.train_with_checkpoints") as training,
    ):
        for _ in range(2):
            run_sweep(tmp_path, [100], [2], ["primary"], 4, 2, 4, run_control_condition, DENSITY_PROTOCOL)
        assert probe.call_count == 20
        training.assert_not_called()
    ledger = RunLedger(tmp_path / settings.run_id)
    try:
        assert ledger.status()["state"] == "calibration_failed"
        assert ledger.read_records("calibration")[0]["successes"] == {"A": 10, "B": 0}
        assert calibrate_readout(settings, ledger) == (DENSITY_READOUT, False)
        assert ledger.read_records("train/") == []
    finally:
        ledger.connection.close()


def test_accepted_readout_applies_to_sdk_training_and_replay(tmp_path: Path) -> None:
    """Exercise a fixed calibration fixture through real training, replay and frozen scoring.

    @param tmp_path: Isolated run directory.
    @type tmp_path: Path
    """
    settings = RunSettings(100, 2, "primary", 4, 2, 2, DENSITY_PROTOCOL)
    baseline = replace(DENSITY_READOUT, windows=20, spikes_a=10, spikes_b=9)
    ledger = RunLedger(tmp_path / settings.run_id)
    try:
        with patch("cl1_sim.benchmark.controls.calibrate_readout", return_value=(baseline, True)):
            assert run_control_condition(settings, ledger) is None
        training = ledger.read_records("train/")
        evaluation = ledger.read_records("eval/")
        assert len(training) == 4 and len(evaluation) == 6
        for row in training + evaluation:
            trial = row["observation"]
            start = trial["start_frame"]
            counts = count_output_spikes(trial["spikes"], start + 50, start + 550, baseline)
            score = score_output_counts(trial["score"]["expected"], *counts, baseline)
            assert (score.spikes_a, score.spikes_b) == (trial["score"]["spikes_a"], trial["score"]["spikes_b"])
            assert score.prediction == trial["score"]["prediction"] and score.error == trial["score"]["error"]
        assert all(not row["observation"]["feedback_pulses"] for row in evaluation)
    finally:
        ledger.connection.close()

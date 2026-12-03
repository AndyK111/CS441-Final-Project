"""Exercise the public SDK producer, real Cleo recording, training and standalone exports."""

import csv
import json
from pathlib import Path

import pytest

from cl1_sim.experiment.run import run_experiment
from cl1_sim.experiment import binary
from cl1_sim.experiment.specification import BinaryTest
from cl1_sim.reports import export_reports
from cl1_sim.sdk import CultureSettings

SPECS = Path(__file__).resolve().parents[1] / "specs"


def test_pulse_specification_runs_and_exports(tmp_path: Path) -> None:
    """Read delivered pulses and spikes through cl.open, resume, and graph the same counts.

    @param tmp_path: Temporary run directory.
    @type tmp_path: Path
    """
    result_dir = tmp_path / "run"
    run_experiment(SPECS / "pulse-response.toml", result_dir)
    path = next(result_dir.glob("*.json"))
    before = path.stat().st_mtime_ns
    result = json.loads(path.read_bytes())
    assert result["pulses"] == [dict(frame=2, channel=18, phases=[
        dict(duration_us=160, current_ua=2.0), dict(duration_us=160, current_ua=-2.0)])]
    assert len(result["layout"]["neurons_xy_um"]) == 100
    assert result["spikes"] and all(0 <= event["frame"] < 500 for event in result["spikes"])
    assert sum(row["spikes"] for row in result["channel_counts"]) == len(result["spikes"])
    run_experiment(SPECS / "pulse-response.toml", result_dir)
    assert path.stat().st_mtime_ns == before
    with pytest.raises(ValueError, match="different"):
        run_experiment(SPECS / "neuron-count.toml", result_dir)
    report_dir = tmp_path / "reports"
    export_reports(result_dir, report_dir)
    with (report_dir / "channel-response.csv").open() as table:
        rows = list(csv.DictReader(table))
    assert len(rows) == 59
    assert sum(int(row["spikes"]) for row in rows) == len(result["spikes"])
    assert (report_dir / "channel-response.png").read_bytes().startswith(b"\x89PNG")


def test_training_replays_through_the_real_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a passing calibration fixture to reach real training, feedback, frozen replay and scoring.

    @param monkeypatch: Replace only the independent calibration measurement.
    @type monkeypatch: pytest.MonkeyPatch
    """
    calibration = dict(passed=True, rest=(0.0, 0.0), successes=dict(A=10, B=10))
    monkeypatch.setattr(binary, "calibrate_outputs", lambda settings, result: calibration)
    task = BinaryTest(2, 2, 2, ("primary",))
    result: dict = dict(trials=[], pulses=[], spikes=[])
    binary.run_binary_test(CultureSettings(100, 2, 1000, 40), task, "primary", result, [])
    assert [row["repetition"] for row in result["checkpoints"]] == [0, 2]
    training = [trial for trial in result["trials"] if trial["phase"] == "train"]
    evaluation = [trial for trial in result["trials"] if trial["phase"] == "eval"]
    assert [trial["repetition"] for trial in training] == [1, 2]
    assert len(evaluation) == 4 and all(not trial["feedback"] for trial in evaluation)
    assert result["pulses"] and result["spikes"]


def test_queued_pulses_keep_absolute_timestamps() -> None:
    """Queue two same-contact pulses and a simultaneous second contact, then read across a boundary."""
    from cl1_sim.electrode_io import ElectrodeEvent, Phase, Pulse
    from cl1_sim.sdk import open_electrodes

    waveform = (Phase(100, 1.5), Phase(100, -1.5))  # Each phase crosses a 40 µs frame.
    settings = CultureSettings(100, 2, 1000, 40)
    with open_electrodes(settings) as client:
        client.send_pulse(Pulse(2, 18, waveform))
        client.send_pulse(Pulse(127, 18, waveform))
        client.send_pulse(Pulse(127, 19, waveform))
        first = client.read_frames(127)
        second = client.read_frames(30)
    assert first.delivered == (ElectrodeEvent(2, 18),)
    assert sorted(second.delivered) == [ElectrodeEvent(127, 18), ElectrodeEvent(127, 19)]
    assert all(event.frame < 127 for event in first.spikes)
    assert all(127 <= event.frame < 157 for event in second.spikes)

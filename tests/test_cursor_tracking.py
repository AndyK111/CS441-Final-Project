"""Verify all sixteen headings, sensory timing and the SDK cursor feedback loop."""

from collections import Counter
import csv
import json
from math import atan2, cos, dist, pi, sin, tau
from pathlib import Path
from random import Random

import pytest

from cl1_sim.electrodes import ACTIVE_CHANNELS
from cl1_sim.experiment.run import run_experiment
from cl1_sim.experiment.specification import CursorTrackingTest, read_tracking_test
from cl1_sim.experiment.tracking import (
    MOTOR, SENSORY, TICK_FRAMES, encode_target_offset, move_cursor, nearest_heading, target_position,
)
from cl1_sim.reports import export_reports


def test_all_sixteen_sensory_and_motor_headings() -> None:
    """Each active, disjoint channel addresses one heading spaced by 22.5 degrees."""
    assert len(set(SENSORY)) == len(set(MOTOR)) == 16
    assert set(SENSORY).isdisjoint(MOTOR)
    assert set(SENSORY + MOTOR).issubset(ACTIVE_CHANNELS)
    regular = encode_target_offset((0.0, 0.0), 0, Random(11))
    for index in range(16):
        angle: float = index * tau / 16
        direction = (cos(angle), sin(angle))
        assert nearest_heading(*direction) == index
        pulses = encode_target_offset(direction, 0, Random(11))
        nearer = encode_target_offset((0.25 * direction[0], 0.25 * direction[1]), 0, Random(11))
        assert Counter(pulse.channel for pulse in pulses) == {ch: 2 for ch in SENSORY}
        for ch in SENSORY:
            nominal = [p.frame for p in regular if p.channel == ch]
            near_times = [p.frame for p in nearer if p.channel == ch]
            far_times = [p.frame for p in pulses if p.channel == ch]
            if ch == SENSORY[index]:
                assert all(abs(f - t) > abs(n - t) for t, n, f in zip(nominal, near_times, far_times, strict=True))
            else:
                assert far_times == near_times == nominal
        counts = tuple(int(i == index) for i in range(16))
        position, chosen = move_cursor((0.0, 0.0), counts)
        assert chosen == index and dist(position, (0, 0)) > 0
        assert (atan2(position[1], position[0]) - angle + pi) % tau - pi == pytest.approx(0)
    assert nearest_heading(cos(-0.01), sin(-0.01)) == 0
    assert nearest_heading(0, 0) is None


def test_opposite_votes_hold_and_wall_preserves_the_heading() -> None:
    """Silence and equal opposite votes hold position. At a wall the movement ends early."""
    cursor = (0.25, -0.5)
    assert move_cursor(cursor, (0,) * 16) == (cursor, None)
    assert move_cursor(cursor, (2,) * 16) == (cursor, None)
    east_and_west = tuple(int(i in (0, 8)) for i in range(16))
    assert move_cursor(cursor, east_and_west) == (cursor, None)
    northeast = tuple(10 if i == 2 else 0 for i in range(16))
    position, heading = move_cursor((0.99, 0.0), northeast)
    assert heading == 2
    assert position == pytest.approx((1.0, 0.01))


def test_target_paths_and_invalid_settings() -> None:
    """A stationary target holds its bearing, and an orbit visits all sixteen headings."""
    stationary = CursorTrackingTest(20, 3, 0)
    assert target_position(stationary, 0) == target_position(stationary, 19)
    orbit = CursorTrackingTest(16, 15, 16)
    assert [nearest_heading(*target_position(orbit, i)) for i in range(16)] == [15, *range(15)]
    for invalid in (dict(ticks=0), dict(start_heading=16), dict(target_period_ticks=1)):
        with pytest.raises(ValueError):
            read_tracking_test(dict(ticks=2, start_heading=0, target_period_ticks=0) | invalid)


def test_sdk_tracking_uses_motor_spikes_to_drive_the_next_tick(tmp_path: Path) -> None:
    """Reconstruct cursor moves and next-window sensory pulses from the real SDK session.

    @param tmp_path: Isolated test specification and output directory.
    @type tmp_path: Path
    """
    spec: Path = tmp_path / "tracking.toml"
    spec.write_text(
        'neuron_counts=[100]\nseeds=[2]\ndensity_per_mm2=1000\npitch_um=40\nrecord=["pulses","spikes"]\n'
        '[cursor_tracking]\nticks=4\nstart_heading=2\ntarget_period_ticks=4\n'
    )
    output: Path = tmp_path / "results"
    run_experiment(spec, output)
    for condition in ("plastic", "frozen"):
        run = json.loads((output / f"n100-seed2-{condition}.json").read_bytes())
        assert len(run["trajectory"]) == 4 and len(run["pulses"]) == 128
        cursor = (0.0, 0.0)
        for row in run["trajectory"]:
            start: int = row["tick"] * TICK_FRAMES
            offset = (row["target"][0] - cursor[0], row["target"][1] - cursor[1])
            assert nearest_heading(*offset) == row["sensory_heading"]
            expected = encode_target_offset(offset, start, Random(f"tracking/2/{row['tick']}"))
            pulses = [p for p in run["pulses"] if start <= p["frame"] < row["end_frame"]]
            assert [(p["frame"], p["channel"]) for p in pulses] == [(p.frame, p.channel) for p in expected]
            counts = Counter(s["channel"] for s in run["spikes"] if start <= s["frame"] < row["end_frame"])
            motor_counts = tuple(counts[ch] for ch in MOTOR)
            cursor, chosen = move_cursor(cursor, motor_counts)
            assert list(motor_counts) == row["motor_counts"] and chosen == row["motor_heading"]
            assert row["cursor"] == pytest.approx(cursor)
            assert row["error_after"] == pytest.approx(dist(cursor, row["target"]))
        assert any(row["motor_heading"] is not None for row in run["trajectory"])
    export_reports(output, tmp_path)
    with (tmp_path / "tracking.csv").open() as table:
        rows = list(csv.DictReader(table))
    assert len(rows) == 8 and "motor_ch_55" in rows[0]
    assert (tmp_path / "tracking-summary.csv").is_file()
    assert (tmp_path / "tracking.png").read_bytes().startswith(b"\x89PNG")

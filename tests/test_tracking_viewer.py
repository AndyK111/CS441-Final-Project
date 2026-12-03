"""Check that the live display shows the same SDK observations as a saved run."""

from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cl1_sim.experiment.specification import CursorTrackingTest
from cl1_sim.experiment.tracking import PracticeMove, run_cursor_tracking
from cl1_sim.sdk import CultureSettings
from cl1_sim.viewer import TrackingWindow


def watch_practice(window: TrackingWindow) -> None:
    """Check every rendered practice trial before entering the tracking phase.

    @param window: Viewer running the real simulator.
    @type window: TrackingWindow
    """
    for trial in range(1, 257):
        move = window.pending.result(timeout=60)
        assert isinstance(move, PracticeMove) and move.trial == trial
        window.show_completed_tick()
        assert window.trail.get_data() == ([0, move.cursor[0]], [0, move.cursor[1]])
        assert tuple(bar.get_height() for bar in window.bars) == move.motor_counts
        assert f"Practice {trial}/256" in window.status.get_text()


def test_live_view_matches_batch_and_releases_a_restarted_session() -> None:
    """Compare each rendered tick with its batch result and close during a second run."""
    settings = CultureSettings(100, 2, 1000, 40)
    task = CursorTrackingTest(4, 2, 4)
    batch: dict = {}
    run_cursor_tracking(settings, task, "plastic", batch)
    figure = Figure()
    FigureCanvasAgg(figure)
    window = TrackingWindow(figure, settings, task, "plastic")
    click = MouseEvent("button_release_event", figure.canvas, 0, 0)
    try:
        window.toggle_session(click)
        watch_practice(window)
        for expected in batch["trajectory"]:
            window.pending.result(timeout=60)
            window.show_completed_tick()
            assert window.cursor.get_data() == ([expected["cursor"][0]], [expected["cursor"][1]])
            assert window.target.get_data() == ([expected["target"][0]], [expected["target"][1]])
            assert tuple(bar.get_height() for bar in window.bars) == expected["motor_counts"]
            assert f"Tick {expected['tick'] + 1}/4" in window.status.get_text()
            assert list(window.score_line.get_ydata()) == [s["correct"] for s in batch["practice"]]
        window.pending.result(timeout=60)
        window.show_completed_tick()
        assert window.button.active and window.button.label.get_text() == "Run again"
        window.toggle_session(click)
        assert list(window.path) == [(0.0, 0.0)]
        assert window.pending.result(timeout=60).trial == 1
    finally:
        window.close()


def test_continuous_view_preserves_the_culture_across_laps_until_stopped() -> None:
    """Change speed and duration mid-run and compare both laps with one longer experiment."""
    settings = CultureSettings(100, 2, 1000, 40)
    expected: dict = {}
    run_cursor_tracking(settings, CursorTrackingTest(4, 0, 2), "plastic", expected)
    figure = Figure()
    FigureCanvasAgg(figure)
    window = TrackingWindow(figure, settings, CursorTrackingTest(2, 0, 2), "plastic", speed=0.25)
    click = MouseEvent("button_release_event", figure.canvas, 0, 0)
    try:
        assert window.timer.interval == 160
        window.toggle_session(click)
        watch_practice(window)
        for index, row in enumerate(expected["trajectory"]):
            if index == 1:  # Enable continuous tracking just before the finite run would end.
                window.continuous.set_active(0)
                window.speed.set_val(4)
                assert window.timer.interval == 10
            if index == 3:
                window.toggle_session(click)
            step, _, _ = window.pending.result(timeout=60)
            window.show_completed_tick()
            assert (step.tick, step.end_frame) == (index, row["end_frame"])
            assert step.cursor == row["cursor"] and step.motor_counts == row["motor_counts"]
        assert window.pending.result(timeout=60) is None
        window.show_completed_tick()
        assert window.session is None and window.button.label.get_text() == "Run again"
    finally:
        window.close()

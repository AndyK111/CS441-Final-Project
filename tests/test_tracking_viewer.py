"""Check that the live display shows the same SDK observations as a saved run."""

from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cl1_sim.experiment.specification import CursorTrackingTest
from cl1_sim.experiment.tracking import run_cursor_tracking
from cl1_sim.sdk import CultureSettings
from cl1_sim.viewer import TrackingWindow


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
        window.start_session(click)
        for expected in batch["trajectory"]:
            window.pending.result(timeout=60)
            window.show_completed_tick()
            assert window.cursor.get_data() == ([expected["cursor"][0]], [expected["cursor"][1]])
            assert window.target.get_data() == ([expected["target"][0]], [expected["target"][1]])
            assert tuple(bar.get_height() for bar in window.bars) == expected["motor_counts"]
            assert f"Tick {expected['tick'] + 1}/4" in window.status.get_text()
        window.pending.result(timeout=60)
        window.show_completed_tick()
        assert window.button.active and window.button.label.get_text() == "Run again"
        window.start_session(click)
        assert window.path == [(0.0, 0.0)]
        assert window.pending.result(timeout=60)[0].cursor == batch["trajectory"][0]["cursor"]
    finally:
        window.close()

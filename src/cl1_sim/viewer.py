"""Display a cursor tracking session as each SDK observation arrives."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.widgets import Button, CheckButtons, Slider

from cl1_sim.electrode_io import FRAME_US
from cl1_sim.experiment.specification import CursorTrackingTest, read_specification
from cl1_sim.experiment.tracking import (
    HEADINGS,
    MOTOR,
    TICK_FRAMES,
    Point,
    PracticeMove,
    TrackingObservation,
    TrackingSession,
    TrackingTick,
    iterate_tracking_ticks,
    target_position,
)
from cl1_sim.sdk import CultureSettings


class TrackingWindow:
    """Draw observed positions and motor spikes while a worker advances the SDK."""

    def __init__(
        self,
        figure: Figure,
        settings: CultureSettings,
        task: CursorTrackingTest,
        condition: str,
        continuous: bool = False,
        speed: float = 1.0,
    ) -> None:
        """Lay out the arena and motor contacts and wait for the Start button.

        @param figure: Native figure owned by the GUI thread.
        @type figure: Figure
        @param settings: Culture geometry and random seed.
        @type settings: CultureSettings
        @param task: Target motion and session length.
        @type task: CursorTrackingTest
        @param condition: Normal reward, frozen weights or reversed reward.
        @type condition: str
        @param continuous: Initial setting for running past the specification's tick limit.
        @type continuous: bool
        @param speed: Requested simulated seconds per wall-clock second.
        @type speed: float
        @raise ValueError: For a speed outside the slider's range.
        """
        if not 0.1 <= speed <= 4:
            raise ValueError("Choose a speed between 0.1 and 4.")
        self.figure = figure
        self.task = task
        self.settings = settings
        self.condition = condition
        self.path: deque[Point] = deque(maxlen=500)  # Recent positions shown in the live trail.
        self.checkpoints: list[dict[str, int]] = []
        self.cancel_practice = Event()
        self.stop_requested: bool = False
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.session: TrackingSession | None = None
        self.pending: Future[PracticeMove | TrackingObservation | None] | None = None

        # Keep the arena visible while both motor activity and independent test scores update.
        grid = figure.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1, 0.75], hspace=0.95)
        arena = figure.add_subplot(grid[:, 0])
        self.motor = figure.add_subplot(grid[0, 1])
        scores = figure.add_subplot(grid[1, 1])
        scores.set(title="Unassisted bearings correct", xlabel="Practice trials", xlim=(-5, 261), ylim=(-1, 17))
        scores.set_xticks([0, 64, 128, 192, 256])
        scores.set_yticks([0, 8, 16])
        self.score_line, = scores.plot([], [], "o-", color="#007f83")

        figure.subplots_adjust(left=0.08, right=0.97, bottom=0.30, top=0.86, wspace=0.24)
        figure.suptitle(f"Cursor tracking   ·   {settings.neuron_count} neurons   ·   {condition}   ·   seed {settings.seed}")
        arena.set(xlim=(-1.06, 1.06), ylim=(-1.06, 1.06), aspect="equal", title="Tracking arena")
        arena.set_xticks([-1, 0, 1])
        arena.set_yticks([-1, 0, 1])
        arena.grid(alpha=0.2)
        self.trail, = arena.plot([], [], color="#007f83", alpha=0.5)
        self.cursor, = arena.plot([], [], "o", color="#007f83", label="Cursor")
        self.target, = arena.plot([], [], "X", color="#bf520c", markersize=10, label="Target")
        arena.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)

        self.bars = self.motor.bar(range(HEADINGS), [0] * HEADINGS, color="#315d99")
        self.motor.set(title="Motor spikes this tick", xlabel="Motor channel", ylabel="Detected spikes", ylim=(0, 4))
        self.motor.set_xticks(range(0, HEADINGS, 2), labels=MOTOR[::2])
        self.motor.yaxis.set_major_locator(MaxNLocator(integer=True))
        self.motor.spines[["right", "top"]].set_visible(False)
        self.status = figure.text(0.08, 0.15, "Ready")
        self.speed = Slider(
            figure.add_axes((0.14, 0.06, 0.28, 0.045)),
            "Speed",
            0.1,
            4,
            valinit=speed,
            valfmt="%.2f×",
        )
        self.speed.on_changed(self.set_playback_speed)
        self.continuous = CheckButtons(
            figure.add_axes((0.54, 0.045, 0.20, 0.08), frameon=False),
            ["Continuous"],
            [continuous],
        )
        self.button = Button(figure.add_axes((0.78, 0.054, 0.18, 0.065)), "Start")
        self.button.on_clicked(self.toggle_session)
        self.timer = figure.canvas.new_timer()
        self.timer.add_callback(self.show_completed_tick)
        self.set_playback_speed(speed)
        self.reset_plot()

    def set_playback_speed(self, speed: float) -> None:
        """Set the wall-clock interval between viewer ticks.

        @param speed: Requested multiple of real time. A slow SDK read delays the next tick.
        @type speed: float
        """
        # The macOS backend applies a new interval when the native timer starts.
        self.timer.stop()
        self.timer.interval = round(TICK_FRAMES * FRAME_US / (1000 * speed))
        if self.session is not None:
            self.timer.start()

    def reset_plot(self) -> None:
        """Place both markers at their starting positions and clear the last run."""
        self.cursor.axes.set_title("Tracking arena")
        self.score_line.set_data([], [])
        self.path.clear()
        self.path.append((0.0, 0.0))
        self.cursor.set_data([0], [0])
        self.trail.set_data([], [])
        target_x, target_y = target_position(self.task, 0)
        self.target.set_data([target_x], [target_y])
        for bar in self.bars:
            bar.set_height(0)
        self.motor.set_ylim(0, 4)

    def toggle_session(self, event: MouseEvent) -> None:
        """Start a fresh seeded culture or stop after the observation in flight.

        @param event: Start or Stop button click.
        @type event: MouseEvent
        """
        if self.session is not None:
            self.cancel_practice.set()
            self.stop_requested = True
            self.button.label.set_text("Stopping…")
            self.button.set_active(False)
            self.figure.canvas.draw_idle()
            return
        self.stop_requested = False
        self.reset_plot()
        # The viewer owns the stopping decision so Continuous can change during a run.
        self.checkpoints.clear()
        self.cancel_practice.clear()
        self.session = iterate_tracking_ticks(
            self.settings,
            self.task,
            self.condition,
            continuous=True,
            show_practice=True,
            checkpoints=self.checkpoints,
            stop=self.cancel_practice,
        )
        self.pending = self.worker.submit(next, self.session, None)
        self.status.set_text("Training synapses on 256 practice moves…")
        self.button.label.set_text("Stop")
        self.figure.canvas.draw_idle()
        self.timer.start()

    def draw_tick(self, step: TrackingTick) -> None:
        """Show the cursor movement and electrode counts from the same observation.

        @param step: Feedback window just completed by the simulator.
        @type step: TrackingTick
        """
        self.path.append(step.cursor)
        self.cursor.axes.set_title("Unassisted tracking")
        self.trail.set_data(*zip(*self.path))
        self.draw_observation(step.cursor, step.target, step.motor_counts)
        seconds: float = (step.tick + 1) * TICK_FRAMES * FRAME_US / 1_000_000
        tick_label: str = str(step.tick + 1)
        if not self.continuous.get_status()[0] and step.tick < self.task.ticks:
            tick_label += f"/{self.task.ticks}"
        score = self.checkpoints[-1]["correct"]
        self.status.set_text(
            f"Tick {tick_label}     {seconds:.2f} s simulated     Distance {step.error_after:.3f}     "
            f"Final practice score {score}/16"
        )

    def draw_observation(self, cursor: Point, target: Point, counts: tuple[int, ...]) -> None:
        """Draw the positions and counts from one completed electrode observation.

        @param cursor: Measured cursor endpoint.
        @type cursor: Point
        @param target: Target for this window.
        @type target: Point
        @param counts: Recorded motor spikes.
        @type counts: tuple[int, ...]
        """
        self.cursor.set_data([cursor[0]], [cursor[1]])
        self.target.set_data([target[0]], [target[1]])
        for bar, count in zip(self.bars, counts, strict=True):
            bar.set_height(count)
        if max(counts) >= self.motor.get_ylim()[1]:
            self.motor.set_ylim(0, max(counts) + 1)

    def draw_practice(self, move: PracticeMove) -> None:
        """Show a single center-out training move and the latest unaided test score.

        @param move: Observed exploratory movement and its feedback.
        @type move: PracticeMove
        """
        self.cursor.axes.set_title("Practice · each move starts at center")
        self.trail.set_data([0, move.cursor[0]], [0, move.cursor[1]])
        self.draw_observation(move.cursor, move.target, move.motor_counts)
        score = self.checkpoints[-1]
        self.status.set_text(
            f"Practice {move.trial}/256     Feedback {move.feedback:+.1f}     "
            f"Last unassisted score {score['correct']}/16"
        )

    def show_completed_tick(self) -> None:
        """Draw the next observation when ready and request the following window."""
        # The worker posts one score after each completed set of sixteen unassisted probes.
        if len(self.checkpoints) > len(self.score_line.get_xdata()):
            scores = self.checkpoints.copy()
            self.score_line.set_data([s["trials"] for s in scores], [s["correct"] for s in scores])
            self.figure.canvas.draw_idle()
        if self.pending is None or not self.pending.done() or self.session is None:
            return
        try:
            observation = self.pending.result()
        except Exception as error:
            self.status.set_text(f"Session failed · {error}")
            observation = None
        if observation is None:
            self.timer.stop()
            self.pending = None
            self.session = None
            self.button.label.set_text("Run again")
            self.button.set_active(True)
        elif isinstance(observation, PracticeMove):
            self.draw_practice(observation)
            self.pending = self.worker.submit(next, self.session, None)
        else:
            step = observation[0]
            self.draw_tick(step)
            reached_limit: bool = step.tick + 1 >= self.task.ticks and not self.continuous.get_status()[0]
            if self.stop_requested or reached_limit:
                self.pending = self.worker.submit(self.session.close)
            else:
                self.pending = self.worker.submit(next, self.session, None)
        self.figure.canvas.draw_idle()

    def close(self) -> None:
        """Finish any pending read and release the SDK producer on its owning thread."""
        self.timer.stop()
        if self.session is not None:
            self.worker.submit(self.session.close)
        self.cancel_practice.set()
        self.worker.shutdown(wait=True)


def watch_cursor_tracking(specification: Path, condition: str, continuous: bool = False, speed: float = 1.0) -> None:
    """Open a live window for the first neuron count and seed in a tracking specification.

    @param specification: Path to the tracking TOML file.
    @type specification: Path
    @param condition: Normal reward, frozen weights or reversed reward.
    @type condition: str
    @param continuous: Start with the tick limit disabled.
    @type continuous: bool
    @param speed: Initial playback speed from 0.1 to 4 times real time.
    @type speed: float
    @raise ValueError: For an incompatible task, speed or display backend.
    """
    spec = read_specification(specification.read_bytes())
    if not isinstance(spec.task, CursorTrackingTest):
        raise ValueError("Choose a specification with a [cursor_tracking] task.")
    figure: Figure = plt.figure(figsize=(10, 7))
    if figure.canvas.required_interactive_framework is None:
        plt.close(figure)
        raise ValueError("The live viewer needs a desktop Matplotlib backend, such as TkAgg or MacOSX.")
    figure.canvas.manager.set_window_title("CL1 cursor tracking")
    settings = CultureSettings(spec.neuron_counts[0], spec.seeds[0], spec.density_per_mm2, spec.pitch_um)
    window = TrackingWindow(figure, settings, spec.task, condition, continuous, speed)
    try:
        plt.show(block=True)
    finally:
        window.close()

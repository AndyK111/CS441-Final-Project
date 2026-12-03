"""Steer a cursor using the full active electrode array in a continuous SDK session."""

from collections import Counter
from collections.abc import Generator, Iterable
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import count
from math import atan2, cos, dist, floor, fsum, hypot, sin, tau
from random import Random
from statistics import mean

from cl1_sim.electrode_io import FRAME_US, ElectrodeEvent, ElectrodeRead, Phase, Pulse
from cl1_sim.electrodes import MOTOR_GROUPS, REINFORCEMENT_CHANNEL, SENSORY
from cl1_sim.experiment.specification import CursorTrackingTest
from cl1_sim.sdk import CultureSettings, SdkElectrodes, open_electrodes

Point = tuple[float, float]
HEADINGS: int = 16
ANGLE_STEP: float = tau / HEADINGS
UNIT_VECTORS: tuple[Point, ...] = tuple((cos(i * ANGLE_STEP), sin(i * ANGLE_STEP)) for i in range(HEADINGS))
TICK_FRAMES = 1000
WAVEFORM = (Phase(160, 2.0), Phase(160, -2.0))
TARGET_RADIUS: float = 0.65  # Arena coordinates run from -1 to +1 on both axes.
MAX_STEP: float = 0.08


def nearest_heading(x: float, y: float) -> int | None:
    """Quantize a displacement to the nearest heading, holding still for a zero vector.

    @param x: Rightward component.
    @type x: float
    @param y: Upward component.
    @type y: float
    @return: Index 0 (east) through 15, counterclockwise, or None at rest.
    @rtype: int | None
    """
    if hypot(x, y) < 1e-9:  # Opposite spike votes can cancel to floating-point precision.
        return None
    return floor(atan2(y, x) / ANGLE_STEP + 0.5) % HEADINGS


def target_position(task: CursorTrackingTest, tick: int) -> Point:
    """Place the target at its starting bearing or advance it along the specified orbit.

    @param task: Starting heading and full orbit period.
    @type task: CursorTrackingTest
    @param tick: Zero-based clock tick.
    @type tick: int
    @return: Target position held during this observation window.
    @rtype: Point
    """
    angle: float = task.start_heading * ANGLE_STEP
    if task.target_period_ticks:
        angle += tau * (tick % task.target_period_ticks) / task.target_period_ticks
    return TARGET_RADIUS * cos(angle), TARGET_RADIUS * sin(angle)


def observe_heading(
    client: SdkElectrodes,
    heading: int | None,
    explore: int | None = None,
    feedback: float = 0.0,
) -> tuple[tuple[int, ...], list[Pulse], ElectrodeRead]:
    """Apply pending reinforcement, present a sensory cue and observe motor spikes.

    @param client: Running SDK culture.
    @type client: SdkElectrodes
    @param heading: Sensory cue or silence.
    @type heading: int | None
    @param explore: Optional motor heading probed for exploration this tick.
    @type explore: int | None
    @param feedback: Signed reinforcement earned on the preceding tick.
    @type feedback: float
    @return: Counts in motor order, issued pulses and recorded events.
    @rtype: tuple[tuple[int, ...], list[Pulse], ElectrodeRead]
    @raise RuntimeError: If a stimulation command is lost or delayed.
    """
    pulses: list[Pulse] = []
    if feedback:
        waveform = (Phase(160, feedback), Phase(160, -feedback))
        pulses.append(Pulse(client.frame + 5, REINFORCEMENT_CHANNEL, waveform))
    if heading is not None:
        pulses.append(Pulse(client.frame + 100, SENSORY[heading], WAVEFORM))
    if explore is not None:
        for channel in MOTOR_GROUPS[explore]:
            pulses.append(Pulse(client.frame + 200, channel, WAVEFORM))

    for pulse in pulses:
        client.send_pulse(pulse)
    observation = client.read_frames(TICK_FRAMES)
    expected = tuple(ElectrodeEvent(p.frame, p.channel) for p in pulses)
    if tuple(sorted(observation.delivered)) != expected:
        raise RuntimeError("SDK pulse delivery differed from the requested schedule.")

    counts = Counter(spike.channel for spike in observation.spikes)
    return tuple(sum(counts[channel] for channel in group) for group in MOTOR_GROUPS), pulses, observation


def move_cursor(cursor: Point, counts: tuple[int, ...]) -> tuple[Point, int | None]:
    """Sum fixed directional votes from the sixteen motor headings.

    @param cursor: Current arena coordinates.
    @type cursor: Point
    @param counts: Total detected spikes per motor heading.
    @type counts: tuple[int, ...]
    @return: Next position and heading, or None for a zero vote.
    @rtype: tuple[Point, int | None]
    """
    x_vote: float = fsum(n * x for n, (x, _) in zip(counts, UNIT_VECTORS, strict=True))
    y_vote: float = fsum(n * y for n, (_, y) in zip(counts, UNIT_VECTORS, strict=True))
    heading = nearest_heading(x_vote, y_vote)
    if heading is None:
        return cursor, None

    dx, dy = UNIT_VECTORS[heading]
    x = max(-1.0, min(1.0, cursor[0] + MAX_STEP * dx))
    y = max(-1.0, min(1.0, cursor[1] + MAX_STEP * dy))
    return (x, y), heading


@dataclass(frozen=True)
class TrackingTick:
    """Record one feedback window after the culture has moved the cursor."""

    tick: int
    end_frame: int
    target: Point
    cursor: Point
    sensory_heading: int | None
    motor_heading: int | None
    motor_counts: tuple[int, ...]
    error_before: float
    error_after: float
    feedback: float
    exploration_heading: int | None


TrackingObservation = tuple[TrackingTick, list[Pulse], ElectrodeRead]
TrackingSession = Generator[TrackingObservation, None, None]


def iterate_tracking_ticks(
    settings: CultureSettings,
    task: CursorTrackingTest,
    condition: str,
    *,
    continuous: bool = False,
) -> TrackingSession:
    """Advance one continuous culture by one feedback window per iteration.

    @param settings: Culture layout and random seed.
    @type settings: CultureSettings
    @param task: Session length and target path.
    @type task: CursorTrackingTest
    @param condition: Normal reward, frozen weights or reversed reward.
    @type condition: str
    @param continuous: Keep advancing the same culture until the caller closes the session.
    @type continuous: bool
    @return: Completed cursor steps with their scheduled pulses and SDK observations.
    @rtype: TrackingSession
    @raise RuntimeError: If the SDK moves or drops a scheduled sensory pulse.
    """
    cursor: Point = (0.0, 0.0)
    ticks: Iterable[int] = count() if continuous else range(task.ticks)
    with open_electrodes(settings, freeze_frame=0 if condition == "frozen" else None) as client:
        generator = Random(settings.seed)
        feedback: float = 0.0

        for tick in ticks:
            # Measure the direction from the cursor to the current target.
            target: Point = target_position(task, tick)
            offset: Point = (target[0] - cursor[0], target[1] - cursor[1])
            cue = nearest_heading(*offset) if hypot(*offset) > MAX_STEP / 2 else None

            # Early random motor probes allow a weak circuit to discover useful moves.
            # Their frequency decreases, while the same circuit keeps receiving feedback.
            probe_rate: float = max(0.08, 0.8 / (1.0 + tick / 128))
            probe = generator.randrange(HEADINGS) if cue is not None and generator.random() < probe_rate else None
            motor_counts, pulses, observation = observe_heading(client, cue, probe, feedback)
            cursor, heading = move_cursor(cursor, motor_counts)

            # Compare both cursor positions to this tick's target so its motion earns no reward.
            error_before: float = hypot(*offset)
            error_after: float = dist(target, cursor)
            progress: float = (error_before - error_after) / MAX_STEP
            feedback = round(max(-1.0, min(1.0, progress)), 1)
            if condition == "reversed":
                feedback = -feedback

            step = TrackingTick(
                tick=tick,
                end_frame=client.frame,
                target=target,
                cursor=cursor,
                sensory_heading=cue,
                motor_heading=heading,
                motor_counts=motor_counts,
                error_before=error_before,
                error_after=error_after,
                feedback=feedback,
                exploration_heading=probe,
            )
            yield step, pulses, observation


def run_cursor_tracking(settings: CultureSettings, task: CursorTrackingTest, condition: str, result: dict) -> None:
    """Collect completed feedback windows and summarize the culture's tracking error.

    @param settings: Culture layout and random seed.
    @type settings: CultureSettings
    @param task: Session length and target path.
    @type task: CursorTrackingTest
    @param condition: Normal reward, frozen weights or reversed reward.
    @type condition: str
    @param result: Destination for the channel map, trajectory and selected raw events.
    @type result: dict
    @raise RuntimeError: If the SDK moves or drops a scheduled sensory pulse.
    """
    trajectory: list[dict] = []
    with closing(iterate_tracking_ticks(settings, task, condition)) as session:
        for step, pulses, observation in session:
            trajectory.append(asdict(step))
            if "pulses" in result:
                result["pulses"].extend(asdict(pulse) for pulse in pulses)
            if "spikes" in result:
                result["spikes"].extend(asdict(spike) for spike in observation.spikes)
    result["heading_map"] = [
        dict(degrees=360 * i / HEADINGS, sensory=SENSORY[i], motor_channels=MOTOR_GROUPS[i]) for i in range(HEADINGS)
    ]
    result["trajectory"] = trajectory
    result["tracking"] = dict(
        tick_ms=TICK_FRAMES * FRAME_US / 1000,
        mean_distance=mean(row["error_after"] for row in trajectory),
        final_distance=trajectory[-1]["error_after"],
    )

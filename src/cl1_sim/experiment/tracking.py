"""Steer a cursor using two disjoint 16-contact arrays in a continuous SDK session."""

from collections import Counter
from collections.abc import Generator, Iterable
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import count
from math import atan2, cos, dist, floor, fsum, hypot, sin, tau
from random import Random
from statistics import mean

from cl1_sim.electrode_io import FRAME_US, ElectrodeEvent, ElectrodeRead, Phase, Pulse
from cl1_sim.experiment.specification import CursorTrackingTest
from cl1_sim.sdk import CultureSettings, open_electrodes

Point = tuple[float, float]
HEADINGS: int = 16
ANGLE_STEP: float = tau / HEADINGS
UNIT_VECTORS: tuple[Point, ...] = tuple((cos(i * ANGLE_STEP), sin(i * ANGLE_STEP)) for i in range(HEADINGS))
SENSORY: tuple[int, ...] = tuple(range(8, 24))  # Two complete SDK grid columns per array.
MOTOR: tuple[int, ...] = tuple(range(40, 56))
PULSE_PERIOD: int = 500  # 20 ms between nominal pulses on a contact.
TICK_FRAMES: int = 2 * PULSE_PERIOD
MAX_JITTER_FRAMES: int = 80
WAVEFORM: tuple[Phase, ...] = (Phase(160, 0.5), Phase(160, -0.5))
TARGET_RADIUS: float = 0.65  # Arena coordinates run from -1 to +1 on both axes.
STEP_PER_SPIKE: float = 0.012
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


def encode_target_offset(offset: Point, start_frame: int, generator: Random) -> list[Pulse]:
    """Jitter the sensory contact facing the target while keeping pulse count and amplitude fixed.

    @param offset: Target minus cursor in arena coordinates.
    @type offset: Point
    @param start_frame: Absolute SDK frame at the beginning of this tick.
    @type start_frame: int
    @param generator: Seeded timing noise for this tick.
    @type generator: Random
    @return: Two pulses per sensory contact in chronological order.
    @rtype: list[Pulse]
    """
    heading: int | None = nearest_heading(*offset)
    jitter_limit: float = MAX_JITTER_FRAMES * min(1.0, hypot(*offset))
    pulses: list[Pulse] = []
    for slot in range(2):
        shift: int = round(generator.uniform(-jitter_limit, jitter_limit))
        for index, channel in enumerate(SENSORY):
            nominal: int = start_frame + slot * PULSE_PERIOD + 100 + 16 * index
            frame: int = nominal + shift if index == heading else nominal
            pulses.append(Pulse(frame, channel, WAVEFORM))
    return sorted(pulses, key=lambda pulse: (pulse.frame, pulse.channel))


def move_cursor(cursor: Point, motor_counts: tuple[int, ...]) -> tuple[Point, int | None]:
    """Sum the motor votes and advance on one of 16 headings, stopping at the arena wall.

    @param cursor: Current position in the square arena.
    @type cursor: Point
    @param motor_counts: Spike counts in heading order from the sixteen motor contacts.
    @type motor_counts: tuple[int, ...]
    @return: New cursor position and chosen heading, or None for no net vote.
    @rtype: tuple[Point, int | None]
    """
    x_vote: float = fsum(n * x for n, (x, _) in zip(motor_counts, UNIT_VECTORS, strict=True))
    y_vote: float = fsum(n * y for n, (_, y) in zip(motor_counts, UNIT_VECTORS, strict=True))
    heading = nearest_heading(x_vote, y_vote)
    if heading is None:
        return cursor, None
    dx, dy = UNIT_VECTORS[heading]
    step: float = min(MAX_STEP, STEP_PER_SPIKE * hypot(x_vote, y_vote))
    # Shorten the whole step at a wall so contact with the wall preserves the chosen heading.
    for position, velocity in zip(cursor, (dx, dy), strict=True):
        if abs(velocity) > 1e-12:
            wall: float = 1.0 if velocity > 0 else -1.0
            step = min(step, (wall - position) / velocity)
    next_x: float = max(-1.0, min(1.0, cursor[0] + step * dx))
    next_y: float = max(-1.0, min(1.0, cursor[1] + step * dy))
    return (next_x, next_y), heading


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


TrackingSession = Generator[tuple[TrackingTick, list[Pulse], ElectrodeRead], None, None]


def iterate_tracking_ticks(
    settings: CultureSettings,
    task: CursorTrackingTest,
    condition: str,
    *,
    continuous: bool = False,
) -> TrackingSession:
    """Advance one continuous culture by one feedback window per iteration.

    @param settings: Culture layout and seed.
    @type settings: CultureSettings
    @param task: Session length and target path.
    @type task: CursorTrackingTest
    @param condition: Plastic or frozen weights.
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
        for tick in ticks:
            start_frame: int = client.frame
            target: Point = target_position(task, tick)
            offset: Point = (target[0] - cursor[0], target[1] - cursor[1])
            generator = Random(f"tracking/{settings.seed}/{tick}")
            pulses = encode_target_offset(offset, start_frame, generator)
            for pulse in pulses:
                client.send_pulse(pulse)
            observation = client.read_frames(TICK_FRAMES)
            expected = [ElectrodeEvent(pulse.frame, pulse.channel) for pulse in pulses]
            if sorted(observation.delivered) != expected:
                raise RuntimeError(f"Sensory pulse delivery differed at tick {tick}.")
            counts = Counter(spike.channel for spike in observation.spikes)
            motor_counts: tuple[int, ...] = tuple(counts[ch] for ch in MOTOR)
            cursor, heading = move_cursor(cursor, motor_counts)
            step = TrackingTick(
                tick=tick,
                end_frame=client.frame,
                target=target,
                cursor=cursor,
                sensory_heading=nearest_heading(*offset),
                motor_heading=heading,
                motor_counts=motor_counts,
                error_before=hypot(*offset),
                error_after=dist(target, cursor),
            )
            yield step, pulses, observation


def run_cursor_tracking(settings: CultureSettings, task: CursorTrackingTest, condition: str, result: dict) -> None:
    """Collect completed feedback windows and summarize the culture's tracking error.

    @param settings: Culture layout and seed.
    @type settings: CultureSettings
    @param task: Session length and target path.
    @type task: CursorTrackingTest
    @param condition: Plastic or frozen weights.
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
        dict(degrees=360 * i / HEADINGS, sensory=SENSORY[i], motor=MOTOR[i]) for i in range(HEADINGS)
    ]
    result["trajectory"] = trajectory
    result["tracking"] = dict(
        tick_ms=TICK_FRAMES * FRAME_US / 1000,
        mean_distance=mean(row["error_after"] for row in trajectory),
        final_distance=trajectory[-1]["error_after"],
    )

"""Steer a cursor using two disjoint 16-contact arrays in a continuous SDK session."""

from collections import Counter
from collections.abc import Generator, Iterable
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import count
from math import atan2, cos, dist, floor, hypot, sin, tau
from random import Random
from statistics import mean

import numpy as np

from cl1_sim.electrode_io import FRAME_US, ElectrodeEvent, ElectrodeRead, Phase, Pulse
from cl1_sim.experiment.specification import CursorTrackingTest
from cl1_sim.sdk import CultureSettings, SdkElectrodes, open_electrodes

Point = tuple[float, float]
HEADINGS: int = 16
ANGLE_STEP: float = tau / HEADINGS
UNIT_VECTORS: tuple[Point, ...] = tuple((cos(i * ANGLE_STEP), sin(i * ANGLE_STEP)) for i in range(HEADINGS))
# Both rings run counterclockwise from east. Each number is a physical SDK channel.
SENSORY = (60, 61, 54, 47, 39, 23, 14, 5, 3, 2, 9, 16, 24, 40, 49, 58)
MOTOR = (59, 53, 45, 46, 38, 30, 22, 13, 11, 10, 18, 17, 25, 41, 50, 51)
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


def observe_heading(client: SdkElectrodes, heading: int | None) -> tuple[tuple[int, ...], list[Pulse], ElectrodeRead]:
    """Pulse one sensory contact and count the motor spikes in the following window.

    @param client: Open SDK session with a running culture.
    @type client: SdkElectrodes
    @param heading: Sensory ring index, or None for silence.
    @type heading: int | None
    @return: Motor counts, issued pulses and observed events for this tick.
    @rtype: tuple[tuple[int, ...], list[Pulse], ElectrodeRead]
    @raise RuntimeError: When delivery differs from the requested schedule.
    """
    pulses: list[Pulse] = []
    if heading is not None:
        # Repeat the cue four times within the 40 ms observation window.
        for delay in (75, 325, 575, 825):
            pulse = Pulse(client.frame + delay, SENSORY[heading], WAVEFORM)
            client.send_pulse(pulse)
            pulses.append(pulse)

    observation = client.read_frames(TICK_FRAMES)
    expected = tuple(ElectrodeEvent(p.frame, p.channel) for p in pulses)
    if tuple(sorted(observation.delivered)) != expected:
        raise RuntimeError("SDK pulse delivery differed from the requested schedule.")

    counts = Counter(spike.channel for spike in observation.spikes)
    return tuple(counts[ch] for ch in MOTOR), pulses, observation


def calibrate_motor_patterns(client: SdkElectrodes, seed: int) -> np.ndarray:
    """Measure the typical motor response to each known direction and to silence.

    @param client: Live culture used for both calibration and tracking.
    @type client: SdkElectrodes
    @param seed: Seed for the order of calibration cues.
    @type seed: int
    @return: One average motor spike pattern per cue, with silence in the last row.
    @rtype: numpy.ndarray
    """
    patterns = np.zeros((HEADINGS + 1, len(MOTOR)))
    generator = Random(seed)
    cues = list(range(HEADINGS + 1))

    # Shuffle each pass to vary the preceding cue.
    for _ in range(4):
        generator.shuffle(cues)
        for cue in cues:
            heading = None if cue == HEADINGS else cue
            counts, _, _ = observe_heading(client, heading)
            patterns[cue] += counts
    return patterns / 4


def move_cursor(cursor: Point, counts: tuple[int, ...], patterns: np.ndarray) -> tuple[Point, int | None]:
    """Take a fixed step toward the calibration pattern closest to the motor spikes.

    @param cursor: Current arena coordinates.
    @type cursor: Point
    @param counts: Spikes measured on the motor ring.
    @type counts: tuple[int, ...]
    @param patterns: Average motor counts for the sixteen directions and silence.
    @type patterns: numpy.ndarray
    @return: Updated position and decoded direction, or None at rest.
    @rtype: tuple[Point, int | None]
    """
    # The decoder sees only electrode counts. Silence or an ambiguous match holds position.
    distances = np.linalg.norm(patterns - counts, axis=1)
    best = int(np.argmin(distances))
    if not any(counts) or best == HEADINGS or np.count_nonzero(distances == distances[best]) > 1:
        return cursor, None

    dx, dy = UNIT_VECTORS[best]
    x = max(-1.0, min(1.0, cursor[0] + MAX_STEP * dx))
    y = max(-1.0, min(1.0, cursor[1] + MAX_STEP * dy))
    return (x, y), best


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

    @param settings: Culture layout and random seed.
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
        patterns = calibrate_motor_patterns(client, settings.seed)

        for tick in ticks:
            # Measure the direction from the cursor to the current target.
            target: Point = target_position(task, tick)
            offset: Point = (target[0] - cursor[0], target[1] - cursor[1])
            cue = nearest_heading(*offset) if hypot(*offset) > MAX_STEP / 2 else None

            # Send the cue through the culture, then move from its measured spikes.
            motor_counts, pulses, observation = observe_heading(client, cue)
            cursor, heading = move_cursor(cursor, motor_counts, patterns)

            step = TrackingTick(
                tick=tick,
                end_frame=client.frame,
                target=target,
                cursor=cursor,
                sensory_heading=cue,
                motor_heading=heading,
                motor_counts=motor_counts,
                error_before=hypot(*offset),
                error_after=dist(target, cursor),
            )
            yield step, pulses, observation


def run_cursor_tracking(settings: CultureSettings, task: CursorTrackingTest, condition: str, result: dict) -> None:
    """Collect completed feedback windows and summarize the culture's tracking error.

    @param settings: Culture layout and random seed.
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

"""Read and validate the TOML experiment before opening an SDK session."""

from dataclasses import dataclass
from math import ceil, isfinite
import tomllib

from cl1_sim.electrode_io import FRAME_US, LEAD_FRAMES, Phase, Pulse
from cl1_sim.electrodes import ACTIVE_CHANNELS, place_electrodes
from cl1_sim.neurons import culture_width_um
from cl1_sim.sdk import next_channel_delivery_us, sdk_waveform

CONDITIONS: tuple[str, ...] = ("primary", "none", "replay", "frozen")


@dataclass(frozen=True)
class PulseTest:
    """Deliver a pulse schedule and observe all active channels for a fixed duration."""

    duration_frames: int
    pulses: tuple[Pulse, ...]


@dataclass(frozen=True)
class BinaryTest:
    """Set the training and evaluation budget for binary pattern discrimination."""

    repetitions: int
    checkpoint_interval: int
    evaluation_trials: int
    conditions: tuple[str, ...]


@dataclass(frozen=True)
class CursorTrackingTest:
    """Run a target at a fixed bearing or move it around a circle in simulated time."""

    ticks: int
    start_heading: int
    target_period_ticks: int


@dataclass(frozen=True)
class ExperimentSpec:
    """Select culture sizes, seeds, physical dimensions, task and optional measurements."""

    neuron_counts: tuple[int, ...]
    seeds: tuple[int, ...]
    density_per_mm2: float
    pitch_um: float
    record: tuple[str, ...]
    task: PulseTest | BinaryTest | CursorTrackingTest


def integer_value(value: object, minimum: int, name: str) -> int:
    """Require a TOML integer above the field's lower bound.

    @param value: Parsed field.
    @type value: object
    @param minimum: Inclusive lower bound.
    @type minimum: int
    @param name: Field name for errors.
    @type name: str
    @return: Validated value.
    @rtype: int
    @raise ValueError: For booleans, fractions or out-of-range integers.
    """
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return value


def read_pulse_test(settings: dict) -> PulseTest:
    """Validate each waveform, timing and same-channel overlap before delivery.

    @param settings: The pulse_response table from the specification.
    @type settings: dict
    @return: A chronologically ordered schedule.
    @rtype: PulseTest
    @raise ValueError: For invalid pulse fields, waveforms or timing.
    """
    if set(settings) != {"duration_frames", "pulses"} or not isinstance(settings["pulses"], list):
        raise ValueError("pulse_response requires duration_frames and a pulses array.")
    duration = integer_value(settings["duration_frames"], 1, "duration_frames")
    pulses: list[Pulse] = []
    for command in settings["pulses"]:
        if not isinstance(command, dict) or set(command) != {"frame", "channel", "phases"}:
            raise ValueError("Each pulse requires frame, channel and phases.")
        channel = integer_value(command["channel"], 0, "channel")
        frame = integer_value(command["frame"], LEAD_FRAMES, "frame")
        phases: list[Phase] = []
        if not isinstance(command["phases"], list):
            raise ValueError("phases must be an array of [duration_us, current_ua] pairs.")
        for pair in command["phases"]:
            if not isinstance(pair, list) or len(pair) != 2 or type(pair[1]) not in (int, float):
                raise ValueError("Each phase must be [duration_us, current_ua].")
            phases.append(Phase(integer_value(pair[0], 1, "duration_us"), pair[1]))
        waveform = sdk_waveform(tuple(phases))
        if channel not in ACTIVE_CHANNELS or frame + ceil(waveform.duration_us / FRAME_US) > duration:
            raise ValueError("An active channel and enough frames for the whole waveform are required.")
        pulses.append(Pulse(frame, channel, tuple(phases)))
    pulses.sort(key=lambda pulse: (pulse.frame, pulse.channel))
    next_available: dict[int, int] = {}
    for pulse in pulses:
        if pulse.frame * FRAME_US < next_available.get(pulse.channel, 0):
            raise ValueError("Two pulses overlap the SDK recovery interval on the same channel.")
        next_available[pulse.channel] = next_channel_delivery_us(pulse)
    return PulseTest(duration, tuple(pulses))


def read_binary_test(settings: dict) -> BinaryTest:
    """Validate balanced training blocks, evaluation sizes and paired feedback controls.

    @param settings: The binary_discrimination table.
    @type settings: dict
    @return: Ordered controls and validated trial counts.
    @rtype: BinaryTest
    @raise ValueError: For unsupported, duplicate or unpaired conditions or invalid counts.
    """
    fields = {"repetitions", "checkpoint_interval", "evaluation_trials", "conditions"}
    if set(settings) != fields:
        raise ValueError(f"binary_discrimination requires {sorted(fields)}.")
    repetitions = integer_value(settings["repetitions"], 2, "repetitions")
    interval = integer_value(settings["checkpoint_interval"], 2, "checkpoint_interval")
    evaluations = integer_value(settings["evaluation_trials"], 2, "evaluation_trials")
    if interval % 2 or evaluations % 2 or repetitions % interval:
        raise ValueError("Use even checkpoint and evaluation blocks and a budget divisible by the interval.")
    conditions = settings["conditions"]
    if not isinstance(conditions, list) or not conditions or any(c not in CONDITIONS for c in conditions):
        raise ValueError(f"Choose conditions from {CONDITIONS}.")
    if len(set(conditions)) != len(conditions) or ("replay" in conditions and "primary" not in conditions):
        raise ValueError("List each condition once and include primary when requesting replay.")
    return BinaryTest(repetitions, interval, evaluations, tuple(c for c in CONDITIONS if c in conditions))


def read_tracking_test(settings: dict) -> CursorTrackingTest:
    """Validate the session length, initial target direction and optional orbit period.

    @param settings: The cursor_tracking table from the test file.
    @type settings: dict
    @return: Tracking settings in ticks and heading indices.
    @rtype: CursorTrackingTest
    @raise ValueError: For missing fields, an invalid heading or a one-tick orbit.
    """
    if set(settings) != {"ticks", "start_heading", "target_period_ticks"}:
        raise ValueError("cursor_tracking requires ticks, start_heading and target_period_ticks.")
    ticks: int = integer_value(settings["ticks"], 1, "ticks")
    heading: int = integer_value(settings["start_heading"], 0, "start_heading")
    period: int = integer_value(settings["target_period_ticks"], 0, "target_period_ticks")
    if heading >= 16 or period == 1:
        raise ValueError("Use a heading from 0 to 15 and a period of zero (stationary) or at least two ticks.")
    return CursorTrackingTest(ticks, heading, period)


def read_specification(contents: bytes) -> ExperimentSpec:
    """Load exactly one task and validate every requested culture and output.

    @param contents: Exact UTF-8 TOML bytes copied into the run directory.
    @type contents: bytes
    @return: Fully validated experiment inputs.
    @rtype: ExperimentSpec
    @raise ValueError: For unknown keys, unsupported measurements or invalid geometry.
    """
    document: dict = tomllib.loads(contents.decode("utf-8"))
    fields = {"neuron_counts", "seeds", "density_per_mm2", "pitch_um", "record"}
    sections = set(document) - fields
    readers = {"pulse_response": read_pulse_test, "binary_discrimination": read_binary_test,
               "cursor_tracking": read_tracking_test}
    if not fields.issubset(document) or len(sections) != 1 or not sections.issubset(readers):
        raise ValueError(f"Specify {sorted(fields)} and exactly one task from {list(readers)}.")
    section: str = sections.pop()
    if not isinstance(document[section], dict):
        raise ValueError(f"{section} must be a TOML table.")
    task = readers[section](document[section])
    for key in ("neuron_counts", "seeds", "record"):
        if not isinstance(document[key], list):
            raise ValueError(f"{key} must be an array.")
    counts = tuple(integer_value(n, 1, "neuron_counts") for n in document["neuron_counts"])
    seeds = tuple(integer_value(s, 0, "seeds") for s in document["seeds"])
    if not counts or not seeds or max(seeds) > 2**32 - 1:
        raise ValueError("Supply at least one culture size and one unsigned 32-bit seed.")
    if len(set(counts)) != len(counts) or len(set(seeds)) != len(seeds):
        raise ValueError("Culture sizes and seeds must be unique.")
    density = document["density_per_mm2"]
    pitch = document["pitch_um"]
    for length in (density, pitch):
        if type(length) not in (int, float) or not isfinite(length) or length <= 0:
            raise ValueError("density_per_mm2 and pitch_um must be positive finite numbers.")
    place_electrodes(culture_width_um(min(counts), density), pitch)
    records = tuple(document["record"])
    allowed = ("layout", "spikes", "pulses", "trials") if isinstance(task, BinaryTest) else ("layout", "spikes", "pulses")
    if any(name not in allowed for name in records) or len(set(records)) != len(records):
        raise ValueError(f"Choose distinct measurements from {allowed}.")
    return ExperimentSpec(counts, seeds, density, pitch, records, task)

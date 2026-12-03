"""Read and validate the TOML experiment before opening an SDK session."""

from dataclasses import dataclass
from math import isfinite
import tomllib

from cl1_sim.electrodes import place_electrodes
from cl1_sim.neurons import culture_width_um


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
    task: CursorTrackingTest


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
    if set(document) != fields | {"cursor_tracking"} or not isinstance(document["cursor_tracking"], dict):
        raise ValueError("Supply the culture settings and one [cursor_tracking] table.")
    task = read_tracking_test(document["cursor_tracking"])

    for key in ("neuron_counts", "seeds", "record"):
        if not isinstance(document[key], list):
            raise ValueError(f"{key} must be an array.")
    counts = tuple(integer_value(n, 32, "neuron_counts") for n in document["neuron_counts"])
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
    allowed = ("layout", "spikes", "pulses")
    if any(name not in allowed for name in records) or len(set(records)) != len(records):
        raise ValueError(f"Choose distinct measurements from {allowed}.")
    return ExperimentSpec(counts, seeds, density, pitch, records, task)

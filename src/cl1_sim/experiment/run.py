"""Orchestrate a test from its TOML specification to one saved result per culture and condition."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from cl1_sim.electrode_io import ElectrodeEvent
from cl1_sim.electrodes import ACTIVE_CHANNELS, place_electrodes
from cl1_sim.experiment.binary import run_binary_test
from cl1_sim.experiment.specification import BinaryTest, CursorTrackingTest, ExperimentSpec, PulseTest, read_specification
from cl1_sim.experiment.tracking import run_cursor_tracking
from cl1_sim.neurons import place_neurons
from cl1_sim.sdk import CultureSettings, open_electrodes

MODEL_VERSION: str = "planar-v1"


def run_pulse_test(settings: CultureSettings, task: PulseTest, result: dict) -> None:
    """Send the specified schedule and retain counts plus any requested individual events.

    @param settings: Geometry and seed for one culture.
    @type settings: CultureSettings
    @param task: Absolute pulse schedule and observation duration.
    @type task: PulseTest
    @param result: Result document to fill.
    @type result: dict
    @raise RuntimeError: If the SDK moves or omits a pulse.
    """
    with open_electrodes(settings) as client:
        for pulse in task.pulses:
            client.send_pulse(pulse)
        observation = client.read_frames(task.duration_frames)
    expected = [ElectrodeEvent(pulse.frame, pulse.channel) for pulse in task.pulses]
    if sorted(observation.delivered) != expected:
        raise RuntimeError("The delivered pulse schedule differs from the specification.")
    counts = Counter(event.channel for event in observation.spikes)
    result["channel_counts"] = [dict(channel=ch, spikes=counts[ch]) for ch in ACTIVE_CHANNELS]
    if "pulses" in result:
        result["pulses"] = [asdict(pulse) for pulse in task.pulses]
    if "spikes" in result:
        result["spikes"] = [asdict(event) for event in observation.spikes]


def run_culture(spec: ExperimentSpec, settings: CultureSettings, condition: str, replay: list) -> dict:
    """Execute one specified task and assemble its measurements.

    @param spec: Validated user specification.
    @type spec: ExperimentSpec
    @param settings: One combination of neuron count and seed.
    @type settings: CultureSettings
    @param condition: Selected feedback rule or pulse_response.
    @type condition: str
    @param replay: Previously measured primary feedback for a paired replay control.
    @type replay: list
    @return: JSON-compatible run document.
    @rtype: dict
    """
    result: dict = dict(model=MODEL_VERSION, settings=asdict(settings), condition=condition, status="complete")
    for measurement in spec.record:
        result[measurement] = []
    if "layout" in spec.record:
        neurons = place_neurons(settings.neuron_count, settings.density_per_mm2, settings.seed)
        electrodes = place_electrodes(neurons.width_um, settings.pitch_um)
        result["layout"] = dict(
            width_um=neurons.width_um,
            neurons_xy_um=neurons.xy_um.tolist(),
            electrodes_xy_um=electrodes.tolist(),
        )
    if isinstance(spec.task, PulseTest):
        run_pulse_test(settings, spec.task, result)
    elif isinstance(spec.task, CursorTrackingTest):
        run_cursor_tracking(settings, spec.task, condition, result)
    else:
        run_binary_test(settings, spec.task, condition, result, replay)
    return result


def publish_file(path: Path, content: bytes) -> None:
    """Publish complete content atomically and reject a conflicting concurrent result.

    @param path: Final manifest or run file.
    @type path: Path
    @param content: Complete encoded bytes.
    @type content: bytes
    @raise ValueError: If the destination is already bound to different content.
    """
    temporary = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary.name)
    try:
        with temporary:
            temporary.write(content)
        os.link(temporary_path, path)  # Publish once, after the file is closed on Windows.
    except FileExistsError:
        if path.read_bytes() != content:
            raise ValueError(f"{path} already contains different data. Choose a fresh output directory.")
    finally:
        temporary_path.unlink(missing_ok=True)


def run_experiment(spec_path: Path, output: Path) -> None:
    """Read one test file, run its cultures through the SDK and publish completed measurements.

    @param spec_path: User's TOML test specification.
    @type spec_path: Path
    @param output: Directory for the specification and one JSON file per run.
    @type output: Path
    @raise ValueError: For invalid specifications or reuse of an incompatible directory.
    """
    contents: bytes = spec_path.read_bytes()
    spec = read_specification(contents)
    signature: str = sha256(contents).hexdigest()
    conditions = ("pulse_response",)
    if isinstance(spec.task, BinaryTest):
        conditions = spec.task.conditions
    elif isinstance(spec.task, CursorTrackingTest):
        conditions = ("plastic", "frozen")
    output.mkdir(parents=True, exist_ok=True)
    publish_file(output / "specification.toml", contents)
    for count, seed in product(spec.neuron_counts, spec.seeds):
        settings = CultureSettings(count, seed, spec.density_per_mm2, spec.pitch_um)
        primary_feedback: list = []
        for condition in conditions:
            path = output / f"n{count}-seed{seed}-{condition}.json"
            if path.exists():
                result = json.loads(path.read_bytes())
                identity = (result["model"], result["spec_sha256"], result["settings"], result["condition"])
                if identity != (MODEL_VERSION, signature, asdict(settings), condition):
                    raise ValueError(f"{path} belongs to a different culture or specification.")
                if result["status"] not in ("complete", "calibration_failed"):
                    raise ValueError(f"{path} has no terminal run status.")
            else:
                result = run_culture(spec, settings, condition, primary_feedback)
                result["spec_sha256"] = signature
                publish_file(path, json.dumps(result, allow_nan=False, indent=2).encode())
            if condition == "primary":
                primary_feedback = result["feedback_schedule"]
            print(f"{path.name}  {result['status']}", flush=True)

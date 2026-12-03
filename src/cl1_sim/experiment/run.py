"""Orchestrate a test from its TOML specification to one saved result per culture and condition."""

from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from cl1_sim.electrodes import place_electrodes
from cl1_sim.experiment.specification import ExperimentSpec, read_specification
from cl1_sim.experiment.tracking import run_cursor_tracking
from cl1_sim.neurons import place_neurons
from cl1_sim.sdk import CultureSettings

MODEL_VERSION: str = "reward-steering-v1"


def run_culture(spec: ExperimentSpec, settings: CultureSettings, condition: str) -> dict:
    """Execute one specified task and assemble its measurements.

    @param spec: Validated user specification.
    @type spec: ExperimentSpec
    @param settings: One combination of neuron count and seed.
    @type settings: CultureSettings
    @param condition: Normal reward, frozen weights or reversed reward.
    @type condition: str
    @return: JSON-compatible run document.
    @rtype: dict
    """
    result: dict = dict(model=MODEL_VERSION, settings=asdict(settings), condition=condition, status="complete")
    for measurement in spec.record:
        result[measurement] = []
    if "layout" in spec.record:
        neurons = place_neurons(settings.neuron_count, settings.density_per_mm2, settings.seed, settings.pitch_um)
        electrodes = place_electrodes(neurons.width_um, settings.pitch_um)
        result["layout"] = dict(
            width_um=neurons.width_um,
            neurons_xy_um=neurons.xy_um.tolist(),
            electrodes_xy_um=electrodes.tolist(),
        )
    run_cursor_tracking(settings, spec.task, condition, result)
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
    # Bind this output directory to one specification before starting the cultures.
    contents: bytes = spec_path.read_bytes()
    spec = read_specification(contents)
    signature: str = sha256(contents).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    publish_file(output / "specification.toml", contents)

    # Compare the learning rule with matched frozen and reversed-reward controls.
    for count, seed in product(spec.neuron_counts, spec.seeds):
        settings = CultureSettings(count, seed, spec.density_per_mm2, spec.pitch_um)
        for condition in ("plastic", "frozen", "reversed"):
            path = output / f"n{count}-seed{seed}-{condition}.json"
            if path.exists():
                result = json.loads(path.read_bytes())
                identity = (result["model"], result["spec_sha256"], result["settings"], result["condition"])
                if identity != (MODEL_VERSION, signature, asdict(settings), condition):
                    raise ValueError(f"{path} belongs to a different culture or specification.")
                if result["status"] != "complete":
                    raise ValueError(f"{path} has no terminal run status.")
            else:
                result = run_culture(spec, settings, condition)
                result["spec_sha256"] = signature
                publish_file(path, json.dumps(result, allow_nan=False, indent=2).encode())
            print(f"{path.name}  {result['status']}", flush=True)

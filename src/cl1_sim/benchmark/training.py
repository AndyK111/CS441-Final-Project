"""Train through the public SDK and evaluate frozen copies rebuilt from the training log."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
import json
import os
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import cl
from cl.sim import clear_simulator_data_source, set_simulator_data_source

from cl1_sim.benchmark.task import TRIAL_FRAMES, RestingReadout, TrialScore, balanced_patterns
from cl1_sim.benchmark.trial import TrialObservation, run_electrode_trial
from cl1_sim.records.sweep import RunLedger, RunSettings

TrainingFeedback = Callable[[int, TrialScore], tuple[int, ...]]


def protocol_random(seed: int, stream: str, index: int) -> Random:
    """Address an independent deterministic RNG by stream and trial or block index.

    @param seed: Paired run seed.
    @type seed: int
    @param stream: Purpose of the draw.
    @type stream: str
    @param index: Training repetition or checkpoint.
    @type index: int
    @return: Fresh generator at this exact address.
    @rtype: Random
    """
    return Random(f"binary-v1/{seed}/{stream}/{index}")


@contextmanager
def open_culture_session(
    settings: RunSettings,
    directory: Path,
    checkpoints: list[int],
    freeze_frame: int | None,
    plasticity: bool,
) -> Iterator[cl.Neurons]:
    """Open a new request-driven SDK producer with read-only diagnostic exports.

    @param settings: Paired culture configuration.
    @type settings: RunSettings
    @param directory: Temporary directory for producer evidence.
    @type directory: Path
    @param checkpoints: Absolute SDK frames at which to snapshot diagnostics.
    @type checkpoints: list[int]
    @param freeze_frame: First frame of frozen evaluation, or None during training.
    @type freeze_frame: int | None
    @param plasticity: Initial learning mode.
    @type plasticity: bool
    @return: Standard device exposed to the trial controller.
    @rtype: Iterator[cl.Neurons]
    """
    config: dict[str, Any] = \
    {
        "neuron_count": settings.neurons, "placement_seed": settings.seed,
        "connectivity_seed": 100 + settings.seed, "background_seed": 200 + settings.seed,
        "recording_seed": 2 + settings.seed, "plasticity_enabled": plasticity,
        "diagnostic_directory": str(directory.resolve()), "inspect_frames": checkpoints,
        "freeze_frame": freeze_frame,
        "protocol": settings.protocol,
    }
    with patch.dict(os.environ, CL_SDK_ACCELERATED_TIME="1", CL_SDK_VISUALISATION="0"):
        set_simulator_data_source("cl1_sim.bridge.checkpoint:CheckpointDataSource", config=config)
        try:
            with cl.open() as device:
                yield device
        finally:
            clear_simulator_data_source()


def restore_training_prefix(
    device: cl.Neurons, history: list[dict], seed: int, baseline: RestingReadout = RestingReadout(),
) -> None:
    """Rebuild a checkpoint by replaying committed training stimuli and verifying every event.

    @param device: New device initialized from the same seeds.
    @type device: cl.Neurons
    @param history: Previously committed training trial records in repetition order.
    @type history: list[dict]
    @param seed: Paired run seed.
    @type seed: int
    @param baseline: Original resting counts used when scoring this history.
    @type baseline: RestingReadout
    @raise RuntimeError: If any spike, input, score or feedback event differs on replay.
    """
    for row in history:
        original = row["observation"]
        channels = tuple(ch for _, ch in original["feedback_pulses"])
        observed = run_electrode_trial(device, original["pattern"], seed, lambda score: channels, baseline)
        if json.loads(json.dumps(asdict(observed))) != original:
            raise RuntimeError(f"Checkpoint replay diverged at repetition {row['repetition']}.")


def save_trial(
    ledger: RunLedger, settings: RunSettings, phase: str, repetition: int, index: int, trial: TrialObservation,
) -> None:
    """Write the observation with an explicit training count and phase-local SDK clock.

    @param ledger: Current run writer.
    @type ledger: RunLedger
    @param settings: Run identity.
    @type settings: RunSettings
    @param phase: train or eval.
    @type phase: str
    @param repetition: Cumulative training presentations.
    @type repetition: int
    @param index: Within-block presentation index.
    @type index: int
    @param trial: Complete SDK observation.
    @type trial: TrialObservation
    """
    row: dict[str, Any] = dict(
        run_id=settings.run_id,
        seed=settings.seed,
        neurons=settings.neurons,
        condition=settings.condition,
        phase=phase,
        repetition=repetition,
        trial=index,
        end_frame=trial.start_frame + TRIAL_FRAMES,
        observation=asdict(trial),
    )
    ledger.save_record(f"{phase}/{repetition:07}/{index:05}", row)


def run_checkpoint_block(
    settings: RunSettings, ledger: RunLedger, count: int, evaluate: bool, plasticity: bool, feedback: TrainingFeedback,
    baseline: RestingReadout = RestingReadout(),
) -> None:
    """Restore one prefix, run the next training or evaluation block and verify its state.

    @param settings: Run configuration.
    @type settings: RunSettings
    @param ledger: Persistent run writer.
    @type ledger: RunLedger
    @param count: Completed training presentations at block entry.
    @type count: int
    @param evaluate: Freeze the restored culture and suppress disturbance pulses.
    @type evaluate: bool
    @param plasticity: Initial training learning mode for this condition.
    @type plasticity: bool
    @param feedback: Training rule indexed by absolute repetition.
    @type feedback: TrainingFeedback
    @param baseline: Fixed resting counts from a separate calibration culture.
    @type baseline: RestingReadout
    @raise RuntimeError: If replay or the frozen-weight invariant fails.
    """
    phase = "eval" if evaluate else "train"
    length = settings.evaluation_trials if evaluate else settings.interval
    patterns = balanced_patterns(length, protocol_random(settings.seed, phase, count))
    start = count * TRIAL_FRAMES
    stop = (count + length) * TRIAL_FRAMES
    history = ledger.read_records("train/")[:count]
    if len(history) != count:
        raise RuntimeError("Missing training trials for checkpoint replay.")
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        with open_culture_session(settings, directory, [start, stop], start if evaluate else None, plasticity) as device:
            restore_training_prefix(device, history, settings.seed, baseline)
            before = json.loads((directory / f"{start}.json").read_text())
            ledger.save_record(f"state/{count:07}", before)  # Exact equality across fresh producers.
            for index, pattern in enumerate(patterns, 1):
                repetition = count if evaluate else count + index
                rule = (lambda score: ()) if evaluate else (lambda score: feedback(repetition, score))
                trial = run_electrode_trial(device, pattern, settings.seed, rule, baseline)
                save_trial(ledger, settings, phase, repetition, index, trial)
            after = json.loads((directory / f"{stop}.json").read_text())
        if evaluate:
            if before["weight_digest"] != after["weight_digest"] or after["plasticity"]:
                raise RuntimeError("Plasticity changed weights during evaluation.")
            ledger.save_record(f"frozen/{count:07}", after)
        else:
            ledger.save_record(f"state/{count + length:07}", after)


def train_with_checkpoints(
    settings: RunSettings, ledger: RunLedger, plasticity: bool, feedback: TrainingFeedback,
    baseline: RestingReadout = RestingReadout(),
) -> None:
    """Evaluate at zero and after each balanced training block, resuming at verified boundaries.

    @param settings: Budget and interval configuration.
    @type settings: RunSettings
    @param ledger: Persisted trials and checkpoints.
    @type ledger: RunLedger
    @param plasticity: Learning enabled during training.
    @type plasticity: bool
    @param feedback: Training-only disturbance rule.
    @type feedback: TrainingFeedback
    @param baseline: Resting counts shared across training, evaluation and replay.
    @type baseline: RestingReadout
    """
    for count in range(0, settings.repetitions + 1, settings.interval):
        if not ledger.read_records(f"frozen/{count:07}"):
            run_checkpoint_block(settings, ledger, count, True, plasticity, feedback, baseline)
        if count < settings.repetitions and not ledger.read_records(f"state/{count + settings.interval:07}"):
            run_checkpoint_block(settings, ledger, count, False, plasticity, feedback, baseline)

"""Bind paired control conditions to the same trial timing, decoder and evaluation protocol."""

from dataclasses import replace
from typing import Literal

from cl1_sim.benchmark.calibration import DENSITY_READOUT, calibrate_readout
from cl1_sim.benchmark.task import RESPONSE_START, RESPONSE_STOP, TRIAL_FRAMES, RestingReadout
from cl1_sim.benchmark.training import TrainingFeedback, protocol_random, train_with_checkpoints
from cl1_sim.benchmark.trial import (
    AMPLITUDE_UA, FEEDBACK_CHANNELS, INPUT_GROUPS, OUTPUT_GROUPS, PHASE_US, error_feedback_channels,
)
from cl1_sim.records.sweep import RunLedger, RunSettings
from cl1_sim.electrodes.layout import COMPACT_PITCH_UM, DENSITY_PROTOCOL, culture_dimensions_um

CONDITIONS = ("primary", "none", "replay", "frozen")


def replay_feedback_rule(primary_trials: list[dict]) -> TrainingFeedback:
    """Shift the completed primary exposure schedule one trial, preserving channels and dose.

    @param primary_trials: Paired primary training rows in repetition order.
    @type primary_trials: list[dict]
    @return: Rule keyed only by repetition. Trial one uses the last primary exposure.
    @rtype: TrainingFeedback
    """
    schedule = [tuple(ch for _, ch in row["observation"]["feedback_pulses"]) for row in primary_trials]
    return lambda repetition, score: schedule[(repetition - 2) % len(schedule)]


def select_feedback_rule(settings: RunSettings, ledger: RunLedger) -> TrainingFeedback:
    """Choose a rule without exposing neuron state to the controller.

    @param settings: Run configuration.
    @type settings: RunSettings
    @param ledger: Current ledger used to locate the paired primary run.
    @type ledger: RunLedger
    @return: Policy accepting a repetition index and the current score.
    @rtype: TrainingFeedback
    @raise ValueError: For an unknown condition.
    @raise RuntimeError: If the paired primary exposure schedule is unavailable.
    """
    if settings.condition == "none":
        return lambda repetition, score: ()
    if settings.condition in ("primary", "frozen"):
        return lambda repetition, score: error_feedback_channels(score, protocol_random(settings.seed, "feedback", repetition))
    if settings.condition != "replay":
        raise ValueError(f"Unknown training condition {settings.condition}.")
    directory = ledger.directory.parent / replace(settings, condition="primary").run_id
    if not (directory / "run.sqlite").is_file():
        raise RuntimeError("Run the paired primary condition before replay.")
    primary = RunLedger(directory)
    try:
        rows = primary.read_records("train/")
        if primary.status().get("state") != "complete" or len(rows) != settings.repetitions:
            raise RuntimeError("The paired primary schedule is incomplete.")
        return replay_feedback_rule(rows)
    finally:
        primary.connection.close()


def run_control_condition(settings: RunSettings, ledger: RunLedger) -> Literal["calibration_failed"] | None:
    """Run baseline, training and frozen evaluation for one paired condition.

    @param settings: Paired run identity and budget.
    @type settings: RunSettings
    @param ledger: Persistent writer.
    @type ledger: RunLedger
    @return: A terminal calibration outcome if either physical output fails its probe.
    @rtype: Literal["calibration_failed"] | None
    @raise RuntimeError: If weights change in the fixed-weight control.
    """
    plasticity = settings.condition != "frozen"
    protocol: dict = \
    {
        "culture_um": [1000, 1000, 100], "sdk_frame_us": 40, "neural_step_us": 100,
        "placement_seed": settings.seed, "connectivity_seed": settings.seed + 100,
        "background_seed": settings.seed + 200, "recording_seed": settings.seed + 2,
        "trial_frames": TRIAL_FRAMES, "response_frames": [RESPONSE_START, RESPONSE_STOP],
        "input_groups": INPUT_GROUPS, "output_groups": OUTPUT_GROUPS, "feedback_pool": FEEDBACK_CHANNELS,
        "phase_us": [PHASE_US, PHASE_US], "phase_ua": [AMPLITUDE_UA, -AMPLITUDE_UA],
        "pulse_lead_frames": 2, "training_plasticity": plasticity, "evaluation_plasticity": False,
        "feedback": settings.condition, "evaluation_feedback": False, "mapping_reversed": bool(settings.seed % 2),
    }
    baseline: RestingReadout = RestingReadout()
    if settings.protocol == DENSITY_PROTOCOL:
        protocol.update(
            culture_um=culture_dimensions_um(settings.neurons, settings.protocol),
            contact_pitch_um=COMPACT_PITCH_UM,
            output_groups={"A": DENSITY_READOUT.channels_a, "B": DENSITY_READOUT.channels_b},
            decoder="positive spike counts above each output pair's resting mean",
        )
    ledger.save_record("protocol", protocol)
    if settings.protocol == DENSITY_PROTOCOL:
        baseline, passed = calibrate_readout(settings, ledger)
        if not passed:
            return "calibration_failed"
    rule = select_feedback_rule(settings, ledger)
    train_with_checkpoints(settings, ledger, plasticity, rule, baseline)
    if not plasticity:
        states = ledger.read_records("state/")
        if len({state["weight_digest"] for state in states}) != 1:
            raise RuntimeError("The frozen training control changed synaptic weights.")
    return None

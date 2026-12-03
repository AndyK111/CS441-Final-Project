"""Train a binary electrode classifier and evaluate frozen copies of the same culture."""

from dataclasses import asdict, dataclass
from random import Random

from cl1_sim.electrode_io import LEAD_FRAMES, ElectrodeEvent, ElectrodeRead, Phase, Pulse
from cl1_sim.experiment.specification import BinaryTest
from cl1_sim.sdk import CultureSettings, SdkElectrodes, open_electrodes

INPUTS = {"A": (17, 18), "B": (45, 46)}
OUTPUTS = {"A": (11, 12), "B": (51, 52)}
FEEDBACK = (26, 27, 28, 34, 35, 36)
WAVEFORM = (Phase(160, 2.0), Phase(160, -2.0))
WINDOW_FRAMES: int = 500  # 20 ms each for response and recovery.


@dataclass(frozen=True)
class Score:
    """Store physical group counts, the decoded group and fractional output error."""

    counts: tuple[int, int]
    prediction: str | None
    correct: bool
    error: float


def balanced_cues(count: int, seed: str) -> list[str]:
    """Shuffle equal numbers of A and B presentations reproducibly.

    @param count: Even number of presentations.
    @type count: int
    @param seed: Named stream identifying the block.
    @type seed: str
    @return: Cue order for this block.
    @rtype: list[str]
    """
    cues = ["A", "B"] * (count // 2)
    Random(seed).shuffle(cues)
    return cues


def count_outputs(spikes: tuple[ElectrodeEvent, ...]) -> tuple[int, int]:
    """Count detected spikes at each of the two output electrode pairs.

    @param spikes: Spike records in the scoring window.
    @type spikes: tuple[ElectrodeEvent, ...]
    @return: Physical A and B counts.
    @rtype: tuple[int, int]
    """
    count_a: int = sum(event.channel in OUTPUTS["A"] for event in spikes)
    count_b: int = sum(event.channel in OUTPUTS["B"] for event in spikes)
    return count_a, count_b


def score_response(counts: tuple[int, int], rest: tuple[float, float], target: str) -> Score:
    """Choose the side with more spikes above rest and score silence or ties as incorrect.

    @param counts: Raw A and B counts.
    @type counts: tuple[int, int]
    @param rest: Mean resting counts per response window.
    @type rest: tuple[float, float]
    @param target: Correct physical output side.
    @type target: str
    @return: Decoded response and fractional error used to size feedback.
    @rtype: Score
    """
    a: float = max(0.0, counts[0] - rest[0])
    b: float = max(0.0, counts[1] - rest[1])
    prediction: str | None = None
    if a != b:
        prediction = "A" if a > b else "B"
    error: float = (b if target == "A" else a) / (a + b) if a + b else 1.0
    return Score(counts, prediction, prediction == target, error)


def stimulate_and_read(client: SdkElectrodes, channels: tuple[int, ...]) -> ElectrodeRead:
    """Deliver the same waveform to each chosen contact and verify its acknowledgment.

    @param client: Open electrode session.
    @type client: SdkElectrodes
    @param channels: Distinct contacts or an empty tuple for a quiet window.
    @type channels: tuple[int, ...]
    @return: Actual spike and stimulus records from the following 20 ms.
    @rtype: ElectrodeRead
    @raise RuntimeError: If the SDK delivers a different pulse schedule.
    """
    delivery_frame: int = client.frame + LEAD_FRAMES
    for channel in channels:
        client.send_pulse(Pulse(delivery_frame, channel, WAVEFORM))
    observation = client.read_frames(WINDOW_FRAMES)
    expected = [ElectrodeEvent(delivery_frame, channel) for channel in sorted(channels)]
    if sorted(observation.delivered) != expected:
        raise RuntimeError("Delivered electrodes or timestamps differ from the requested waveform.")
    return observation


def calibrate_outputs(settings: CultureSettings, result: dict) -> dict:
    """Measure rest and directly probe each output ten times on an isolated frozen culture.

    @param settings: Seeded culture shared with the later training and evaluation sessions.
    @type settings: CultureSettings
    @param result: Destination for requested raw calibration records.
    @type result: dict
    @return: Resting means, identification counts and the eight-per-side admission decision.
    @rtype: dict
    """
    successes: dict[str, int] = dict(A=0, B=0)
    with open_electrodes(settings, freeze_frame=0) as client:
        warmup = client.read_frames(5 * WINDOW_FRAMES)
        record_electrode_events(result, dict(phase="warmup", repetition=0, trial=0), warmup)
        resting = client.read_frames(20 * WINDOW_FRAMES)
        record_electrode_events(result, dict(phase="rest", repetition=0, trial=0), resting)
        resting_counts = count_outputs(resting.spikes)
        rest = (resting_counts[0] / 20, resting_counts[1] / 20)
        probes = balanced_cues(20, f"{settings.seed}/calibration")
        for index, side in enumerate(probes, 1):
            start_frame: int = client.frame
            response = stimulate_and_read(client, OUTPUTS[side])
            score = score_response(count_outputs(response.spikes), rest, side)
            successes[side] += int(score.correct)
            recovery = client.read_frames(WINDOW_FRAMES)
            trial = dict(start_frame=start_frame, target=side, **asdict(score))
            events = ElectrodeRead(response.spikes + recovery.spikes, response.delivered)
            record_trial(result, "calibration", 0, index, trial, events)
    return dict(rest=rest, successes=successes, passed=min(successes.values()) >= 8)


def feedback_channels(condition: str, score: Score, seed: int, repetition: int, replay: list) -> tuple[int, ...]:
    """Choose a bounded disturbance or reuse a paired primary exposure schedule.

    @param condition: Primary, frozen, replay, none or evaluation.
    @type condition: str
    @param score: Response recorded before feedback.
    @type score: Score
    @param seed: Culture seed for independent feedback choices.
    @type seed: int
    @param repetition: One-based training presentation.
    @type repetition: int
    @param replay: Full primary feedback schedule, shifted circularly for replay.
    @type replay: list
    @return: Contacts to stimulate during recovery.
    @rtype: tuple[int, ...]
    """
    if condition == "replay":
        return tuple(replay[(repetition - 2) % len(replay)])
    if condition in ("none", "evaluation") or score.correct:
        return ()
    dose: int = max(1, round(len(FEEDBACK) * score.error))
    return tuple(sorted(Random(f"{seed}/feedback/{repetition}").sample(FEEDBACK, dose)))


def present_trial(
    client: SdkElectrodes,
    cue: str,
    settings: CultureSettings,
    rest: tuple[float, float],
    condition: str,
    repetition: int,
    replay: list,
) -> tuple[dict, ElectrodeRead]:
    """Present a cue, score before feedback, then observe a fixed recovery window.

    @param client: Public SDK electrode interface.
    @type client: SdkElectrodes
    @param cue: Input pattern A or B.
    @type cue: str
    @param settings: Seed controlling the counterbalanced target assignment.
    @type settings: CultureSettings
    @param rest: Frozen calibration means.
    @type rest: tuple[float, float]
    @param condition: Training feedback rule or evaluation.
    @type condition: str
    @param repetition: Training count used by the feedback rule.
    @type repetition: int
    @param replay: Paired primary schedule for the replay control.
    @type replay: list
    @return: Trial score and all observed electrode events.
    @rtype: tuple[dict, ElectrodeRead]
    """
    start: int = client.frame
    response = stimulate_and_read(client, INPUTS[cue])
    target: str = cue if settings.seed % 2 == 0 else {"A": "B", "B": "A"}[cue]
    score = score_response(count_outputs(response.spikes), rest, target)
    channels = feedback_channels(condition, score, settings.seed, repetition, replay)
    recovery = stimulate_and_read(client, channels)
    trial = dict(start_frame=start, cue=cue, target=target, feedback=channels, **asdict(score))
    return trial, ElectrodeRead(response.spikes + recovery.spikes, response.delivered + recovery.delivered)


def record_trial(result: dict, phase: str, repetition: int, index: int, trial: dict, events: ElectrodeRead) -> None:
    """Save only requested trial-level measurements with their session and presentation labels.

    @param result: Run document with a list for each requested record type.
    @type result: dict
    @param phase: Training or evaluation.
    @type phase: str
    @param repetition: Cumulative training presentations.
    @type repetition: int
    @param index: One-based trial index within the phase or evaluation block.
    @type index: int
    @param trial: Cue, score and feedback.
    @type trial: dict
    @param events: SDK events covering the response and recovery windows.
    @type events: ElectrodeRead
    """
    identity = dict(phase=phase, repetition=repetition, trial=index)
    if "trials" in result:
        result["trials"].append(dict(**identity, **trial))
    record_electrode_events(result, identity, events)


def record_electrode_events(result: dict, identity: dict, events: ElectrodeRead) -> None:
    """Attach the phase, training count and trial to each requested SDK event.

    @param result: Destination run document.
    @type result: dict
    @param identity: Session phase and presentation identifiers.
    @type identity: dict
    @param events: Delivered pulses and detected spikes in this window.
    @type events: ElectrodeRead
    """
    if "spikes" in result:
        result["spikes"].extend(dict(**identity, **asdict(event)) for event in events.spikes)
    if "pulses" in result:
        for event in events.delivered:
            pulse = Pulse(event.frame, event.channel, WAVEFORM)
            result["pulses"].append(dict(**identity, **asdict(pulse)))


def run_binary_test(settings: CultureSettings, task: BinaryTest, condition: str, result: dict, replay: list) -> None:
    """Train a culture, then evaluate independent frozen copies at each requested checkpoint.

    @param settings: Layout and random seed.
    @type settings: CultureSettings
    @param task: Balanced training and evaluation budget.
    @type task: BinaryTest
    @param condition: Training rule for this run.
    @type condition: str
    @param result: Destination for calibration, checkpoints and selected observations.
    @type result: dict
    @param replay: Paired primary exposure schedule or an empty list.
    @type replay: list
    @raise RuntimeError: If a fresh culture fails to reproduce its training prefix.
    """
    calibration = calibrate_outputs(settings, result)
    result.update(calibration=calibration, checkpoints=[], feedback_schedule=[])
    if not calibration["passed"]:
        result["status"] = "calibration_failed"
        return
    if condition == "replay" and len(replay) != task.repetitions:
        raise RuntimeError("The paired primary run has no complete feedback schedule.")
    rest = calibration["rest"]
    history: list[dict] = []
    with open_electrodes(settings, freeze_frame=0 if condition == "frozen" else None) as client:
        for start in range(0, task.repetitions, task.checkpoint_interval):
            cues = balanced_cues(task.checkpoint_interval, f"{settings.seed}/train/{start}")
            for index, cue in enumerate(cues, 1):
                repetition: int = start + index
                trial, events = present_trial(client, cue, settings, rest, condition, repetition, replay)
                history.append(trial)
                result["feedback_schedule"].append(trial["feedback"])
                record_trial(result, "train", repetition, repetition, trial, events)

    # Each evaluation rebuilds the trained state, then freezes it. Probes cannot affect later training.
    for count in range(0, task.repetitions + 1, task.checkpoint_interval):
        freeze_frame: int = 0 if condition == "frozen" else 2 * WINDOW_FRAMES * count
        correct: int = 0
        with open_electrodes(settings, freeze_frame=freeze_frame) as client:
            for index, original in enumerate(history[:count], 1):
                trial, _ = present_trial(client, original["cue"], settings, rest, condition, index, replay)
                if trial != original:
                    raise RuntimeError(f"Seeded training replay diverged at repetition {index}.")
            cues = balanced_cues(task.evaluation_trials, f"{settings.seed}/eval/{count}")
            for index, cue in enumerate(cues, 1):
                trial, events = present_trial(client, cue, settings, rest, "evaluation", count, [])
                correct += int(trial["correct"])
                record_trial(result, "eval", count, index, trial, events)
        result["checkpoints"].append(dict(repetition=count, correct=correct, trials=task.evaluation_trials))

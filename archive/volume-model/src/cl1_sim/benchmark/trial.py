"""Present one electrode pattern, score its response and record committed feedback pulses."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from random import Random

import cl

from cl1_sim.benchmark.task import (
    RESPONSE_START, RESPONSE_STOP, TRIAL_FRAMES, Pattern, RestingReadout, TrialScore,
    expected_output, score_output_counts,
)

INPUT_GROUPS = {"A": (18, 21), "B": (42, 45)}
OUTPUT_GROUPS = {"A": RestingReadout().channels_a, "B": RestingReadout().channels_b}
FEEDBACK_CHANNELS = (10, 13, 17, 22, 41, 46, 50, 53)
PHASE_US: int = 200
AMPLITUDE_UA: float = 1.0
FeedbackRule = Callable[[TrialScore], tuple[int, ...]]


@dataclass(frozen=True)
class TrialObservation:
    """Retain all public spike events and delivered stimuli as (frame, SDK channel) pairs."""

    start_frame: int
    pattern: Pattern
    score: TrialScore
    spikes: list[tuple[int, int]]
    input_pulses: list[tuple[int, int]]
    feedback_pulses: list[tuple[int, int]]


def error_feedback_channels(score: TrialScore, generator: Random) -> tuple[int, ...]:
    """Select up to four distinct contacts after an incorrect response.

    @param score: Fixed decoder result for this presentation.
    @type score: TrialScore
    @param generator: Feedback-only random stream.
    @type generator: Random
    @return: Selected contacts in SDK order, empty after a correct response.
    @rtype: tuple[int, ...]
    """
    if score.correct:
        return ()
    return tuple(sorted(generator.sample(FEEDBACK_CHANNELS, ceil(4 * score.error))))


def count_output_spikes(
    spikes: list[tuple[int, int]], start: int, stop: int, readout: RestingReadout,
) -> tuple[int, int]:
    """Count SDK detections on each output pair inside a half-open frame interval.

    @param spikes: Absolute SDK frame and channel for each detection.
    @type spikes: list[tuple[int, int]]
    @param start: First frame included.
    @type start: int
    @param stop: First frame excluded.
    @type stop: int
    @param readout: Recording channel pairs used for this protocol.
    @type readout: RestingReadout
    @return: Raw counts from A and B.
    @rtype: tuple[int, int]
    """
    channels: list[int] = [channel for frame, channel in spikes if start <= frame < stop]
    return sum(ch in readout.channels_a for ch in channels), sum(ch in readout.channels_b for ch in channels)


def run_electrode_trial(
    device: cl.Neurons,
    pattern: Pattern,
    seed: int,
    feedback: FeedbackRule,
    baseline: RestingReadout = RestingReadout(),
) -> TrialObservation:
    """Read a fixed-length trial and verify the SDK delivered each requested pulse.

    @param device: Open request-driven CL SDK device.
    @type device: cl.Neurons
    @param pattern: Input group to stimulate.
    @type pattern: Pattern
    @param seed: Determines the target mapping.
    @type seed: int
    @param feedback: Rule choosing disturbance channels after the score is fixed.
    @type feedback: FeedbackRule
    @param baseline: Fixed resting counts used for all decisions in this run.
    @type baseline: RestingReadout
    @return: Public observations with absolute frames and both stimulation windows.
    @rtype: TrialObservation
    @raise RuntimeError: If committed channels or stimulus timing disagree with the protocol.
    """
    start: int = device.timestamp()
    wave = cl.StimDesign(PHASE_US, AMPLITUDE_UA, PHASE_US, -AMPLITUDE_UA)
    inputs = INPUT_GROUPS[pattern]
    device.stim(cl.ChannelSet(*inputs), wave)
    response = device.read(RESPONSE_STOP, start, analysis=True)
    input_pulses = sorted((s.timestamp, s.channel) for s in response.stims)
    if input_pulses != [(start + 2, channel) for channel in inputs]:
        raise RuntimeError("Input pulse timestamps or channels differ from the trial protocol.")
    spikes = [(s.timestamp, s.channel) for s in response.spikes]
    counts = count_output_spikes(spikes, start + RESPONSE_START, start + RESPONSE_STOP, baseline)
    score = score_output_counts(expected_output(pattern, seed), *counts, baseline)
    channels = feedback(score)
    if channels:
        device.stim(cl.ChannelSet(*channels), wave)
    recovery = device.read(TRIAL_FRAMES - RESPONSE_STOP, start + RESPONSE_STOP, analysis=True)
    delivered = sorted((s.timestamp, s.channel) for s in recovery.stims)
    if delivered != [(start + RESPONSE_STOP + 2, ch) for ch in sorted(channels)]:
        raise RuntimeError("Feedback pulse timestamps or channels differ from the trial protocol.")
    spikes.extend((s.timestamp, s.channel) for s in recovery.spikes)
    return TrialObservation(start, pattern, score, spikes, input_pulses, delivered)

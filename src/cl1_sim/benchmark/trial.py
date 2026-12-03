"""Present one electrode pattern, score its response and record committed feedback pulses."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from random import Random

import cl

from cl1_sim.benchmark.task import (
    RESPONSE_START, RESPONSE_STOP, TRIAL_FRAMES, Pattern, TrialScore, expected_output, score_output_counts,
)

INPUT_GROUPS = {"A": (18, 21), "B": (42, 45)}
OUTPUT_GROUPS = {"A": (26, 29), "B": (34, 37)}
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


def run_electrode_trial(device: cl.Neurons, pattern: Pattern, seed: int, feedback: FeedbackRule) -> TrialObservation:
    """Read a fixed-length trial and verify the SDK delivered each requested pulse.

    @param device: Open request-driven CL SDK device.
    @type device: cl.Neurons
    @param pattern: Input group to stimulate.
    @type pattern: Pattern
    @param seed: Determines the target mapping.
    @type seed: int
    @param feedback: Rule choosing disturbance channels after the score is fixed.
    @type feedback: FeedbackRule
    @return: Public observations with absolute frames and both stimulation windows.
    @rtype: TrialObservation
    @raise RuntimeError: If committed channels or stimulus timing disagree with the protocol.
    """
    start: int = device.timestamp()
    wave = cl.StimDesign(PHASE_US, AMPLITUDE_UA, PHASE_US, -AMPLITUDE_UA)
    inputs = INPUT_GROUPS[pattern]
    device.stim(cl.ChannelSet(*inputs), wave)
    response = device.read(RESPONSE_STOP, start, analysis=True)
    input_pulses = [(s.timestamp, s.channel) for s in response.stims]
    if sorted(input_pulses) != [(start + 2, channel) for channel in inputs]:
        raise RuntimeError("Input pulse timestamps or channels differ from the trial protocol.")
    spikes = [(s.timestamp, s.channel) for s in response.spikes]
    counts = [sum(t >= start + RESPONSE_START and ch in group for t, ch in spikes)
              for group in OUTPUT_GROUPS.values()]
    score = score_output_counts(expected_output(pattern, seed), *counts)
    channels = feedback(score)
    if channels:
        device.stim(cl.ChannelSet(*channels), wave)
    recovery = device.read(TRIAL_FRAMES - RESPONSE_STOP, start + RESPONSE_STOP, analysis=True)
    delivered = [(s.timestamp, s.channel) for s in recovery.stims]
    if sorted(delivered) != [(start + RESPONSE_STOP + 2, ch) for ch in sorted(channels)]:
        raise RuntimeError("Feedback pulse timestamps or channels differ from the trial protocol.")
    spikes.extend((s.timestamp, s.channel) for s in recovery.spikes)
    return TrialObservation(start, pattern, score, spikes, input_pulses, delivered)

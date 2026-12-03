"""Define balanced binary inputs, the fixed response window and the spike-count decoder."""

from dataclasses import dataclass
from random import Random
from typing import Literal

Pattern = Literal["A", "B"]
OUTPUT_LABELS: tuple[Pattern, Pattern] = ("A", "B")
RESPONSE_START: int = 50   # Frame offsets on the 25 kHz SDK clock.
RESPONSE_STOP: int = 550
TRIAL_FRAMES: int = 1000


@dataclass(frozen=True)
class TrialScore:
    """Record both output counts, the target, decision and fractional error."""

    expected: Pattern
    spikes_a: int
    spikes_b: int
    prediction: Pattern | None
    correct: bool
    error: float
    silent: bool
    tied: bool


@dataclass(frozen=True)
class RestingReadout:
    """Bind two output pairs to resting counts measured over equal response windows."""

    windows: int = 1
    spikes_a: int = 0
    spikes_b: int = 0
    channels_a: tuple[int, int] = (26, 29)
    channels_b: tuple[int, int] = (34, 37)


def balanced_patterns(count: int, generator: Random) -> list[Pattern]:
    """Shuffle equal numbers of the two matched-energy patterns.

    @param count: Positive even number of presentations.
    @type count: int
    @param generator: Independent trial-order random stream.
    @type generator: Random
    @return: Balanced randomized block.
    @rtype: list[Pattern]
    @raise ValueError: If the block cannot be balanced.
    """
    if count < 2 or count % 2:
        raise ValueError("Use an even block size of at least two.")
    patterns: list[Pattern] = list(OUTPUT_LABELS) * (count // 2)
    generator.shuffle(patterns)
    return patterns


def expected_output(pattern: Pattern, seed: int) -> Pattern:
    """Reverse the desired input-output mapping on odd-numbered seeds.

    @param pattern: Presented input group.
    @type pattern: Pattern
    @param seed: Paired culture seed.
    @type seed: int
    @return: Expected logical output group.
    @rtype: Pattern
    """
    return OUTPUT_LABELS[OUTPUT_LABELS.index(pattern) ^ (seed % 2)]


def score_output_counts(
    expected: Pattern,
    spikes_a: int,
    spikes_b: int,
    baseline: RestingReadout = RestingReadout(),
) -> TrialScore:
    """Decode positive excess activity and retain raw counts, ties and silence.

    @param expected: Desired output group after counterbalancing.
    @type expected: Pattern
    @param spikes_a: Response-window events on output group A.
    @type spikes_a: int
    @param spikes_b: Response-window events on output group B.
    @type spikes_b: int
    @param baseline: Frozen resting activity per output over equal-length windows.
    @type baseline: RestingReadout
    @return: Deterministic score with separate silence and nonsilent tie flags.
    @rtype: TrialScore
    @raise ValueError: For negative counts or a baseline with no observation windows.
    """
    if baseline.windows < 1 or min(spikes_a, spikes_b, baseline.spikes_a, baseline.spikes_b) < 0:
        raise ValueError("Use nonnegative counts and a positive resting window count.")
    total: int = spikes_a + spikes_b
    # Integer scaling keeps ties exact after subtracting each side's mean resting count.
    excess_a: int = max(0, spikes_a * baseline.windows - baseline.spikes_a)
    excess_b: int = max(0, spikes_b * baseline.windows - baseline.spikes_b)
    prediction: Pattern | None = None
    if excess_a != excess_b:
        prediction = "A" if excess_a > excess_b else "B"
    incorrect_count: int = excess_b if expected == "A" else excess_a
    error: float = 0.5 if total else 1.0
    if excess_a + excess_b:
        error = incorrect_count / (excess_a + excess_b)
    return TrialScore(
        expected=expected,
        spikes_a=spikes_a,
        spikes_b=spikes_b,
        prediction=prediction,
        correct=prediction == expected,
        error=error,
        silent=total == 0,
        tied=total > 0 and excess_a == excess_b,
    )

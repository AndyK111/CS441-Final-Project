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


def score_output_counts(expected: Pattern, spikes_a: int, spikes_b: int) -> TrialScore:
    """Decode the larger output count and compute error from the target's spike fraction.

    @param expected: Desired output group after counterbalancing.
    @type expected: Pattern
    @param spikes_a: Response-window events on output group A.
    @type spikes_a: int
    @param spikes_b: Response-window events on output group B.
    @type spikes_b: int
    @return: Deterministic score with separate silence and nonsilent tie flags.
    @rtype: TrialScore
    @raise ValueError: For negative counts.
    """
    if min(spikes_a, spikes_b) < 0:
        raise ValueError("Spike counts must be nonnegative.")
    total: int = spikes_a + spikes_b
    prediction: Pattern | None = None
    if spikes_a != spikes_b:
        prediction = "A" if spikes_a > spikes_b else "B"
    incorrect_count: int = spikes_b if expected == "A" else spikes_a
    error: float = incorrect_count / total if total else 1.0
    return TrialScore(
        expected=expected,
        spikes_a=spikes_a,
        spikes_b=spikes_b,
        prediction=prediction,
        correct=prediction == expected,
        error=error,
        silent=total == 0,
        tied=total > 0 and spikes_a == spikes_b,
    )

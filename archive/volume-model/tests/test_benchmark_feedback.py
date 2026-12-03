"""Check random feedback strength, channel binding and exclusion of artifacts from scoring."""

from random import Random
from types import SimpleNamespace
from unittest.mock import MagicMock

from cl1_sim.benchmark.task import score_output_counts
from cl1_sim.benchmark.trial import (
    FEEDBACK_CHANNELS, INPUT_GROUPS, OUTPUT_GROUPS, error_feedback_channels, run_electrode_trial,
)
from cl1_sim.electrodes.layout import ACTIVE_CHANNELS


def test_feedback_strength_and_binding() -> None:
    """Use disjoint active addresses and reproducible, bounded error-dependent exposure."""
    addresses = [*INPUT_GROUPS["A"], *INPUT_GROUPS["B"], *OUTPUT_GROUPS["A"], *OUTPUT_GROUPS["B"], *FEEDBACK_CHANNELS]
    assert len(set(addresses)) == len(addresses) and set(addresses) <= set(ACTIVE_CHANNELS)
    for counts, size in [((3, 1), 0), ((1, 1), 2), ((1, 3), 3), ((0, 0), 4)]:
        score = score_output_counts("A", *counts)
        channels = error_feedback_channels(score, Random(5))
        assert len(channels) == len(set(channels)) == size
        assert set(channels) <= set(FEEDBACK_CHANNELS)
        assert channels == error_feedback_channels(score, Random(5))


def test_only_score_spikes_in_the_response_window() -> None:
    """Exclude early and feedback-window spikes and retain the delivered feedback event."""
    device = MagicMock()
    device.timestamp.return_value = 1000
    early = SimpleNamespace(timestamp=1049, channel=26)
    valid = SimpleNamespace(timestamp=1050, channel=34)
    late = SimpleNamespace(timestamp=1550, channel=26)
    inputs = [SimpleNamespace(timestamp=1002, channel=ch) for ch in reversed(INPUT_GROUPS["A"])]
    feedback = SimpleNamespace(timestamp=1552, channel=10)
    device.read.side_effect = [SimpleNamespace(spikes=[early, valid], stims=inputs),
                               SimpleNamespace(spikes=[late], stims=[feedback])]
    observed = run_electrode_trial(device, "A", 0, lambda score: (10,))
    assert (observed.score.spikes_a, observed.score.spikes_b) == (0, 1)
    assert observed.input_pulses == [(1002, 18), (1002, 21)]
    assert observed.feedback_pulses == [(1552, 10)]
    assert device.stim.call_count == 2

"""Estimate resting output counts and verify both choices on an isolated, frozen SDK culture."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cl

from cl1_sim.benchmark.task import (
    RESPONSE_START, RESPONSE_STOP, Pattern, RestingReadout, balanced_patterns, score_output_counts,
)
from cl1_sim.benchmark.training import open_culture_session, protocol_random
from cl1_sim.benchmark.trial import AMPLITUDE_UA, PHASE_US, count_output_spikes
from cl1_sim.records.sweep import RunLedger, RunSettings

DENSITY_READOUT: RestingReadout = RestingReadout(channels_a=(11, 12), channels_b=(51, 52))  # 200 µm apart.
WINDOW_FRAMES: int = RESPONSE_STOP - RESPONSE_START
REST_WINDOWS: int = 20
PROBES_PER_SIDE: int = 10
REQUIRED_CORRECT: int = 8


def measure_resting_counts(device: cl.Neurons) -> RestingReadout:
    """Measure both output regions for 400 ms after 100 ms of unstimulated warm-up.

    @param device: Open, frozen calibration culture.
    @type device: cl.Neurons
    @return: Raw resting totals and their duration in units of one scoring window.
    @rtype: RestingReadout
    """
    warmup = device.read(5 * WINDOW_FRAMES, device.timestamp(), analysis=True)
    start: int = warmup.stop_timestamp
    end: int = start + REST_WINDOWS * WINDOW_FRAMES
    rest = device.read(end - start, start, analysis=True)
    spikes: list[tuple[int, int]] = [(event.timestamp, event.channel) for event in rest.spikes]
    counts: tuple[int, int] = count_output_spikes(spikes, start, end, DENSITY_READOUT)
    return replace(DENSITY_READOUT, windows=REST_WINDOWS, spikes_a=counts[0], spikes_b=counts[1])


def probe_output_pair(device: cl.Neurons, target: Pattern, readout: RestingReadout) -> dict[str, Any]:
    """Pulse one output pair directly and decode an independent 20 ms observation.

    @param device: Frozen culture used only for calibration.
    @type device: cl.Neurons
    @param target: Physical output pair to excite, independent of any task mapping.
    @type target: Pattern
    @param readout: Fixed resting counts and channel pairs.
    @type readout: RestingReadout
    @return: Delivered pulse addresses, raw counts and decoded side for this probe.
    @rtype: dict[str, Any]
    @raise RuntimeError: If the SDK delivers the probe on different contacts or frames.
    """
    start: int = device.timestamp()
    channels: tuple[int, int] = readout.channels_a if target == "A" else readout.channels_b
    pulse = cl.StimDesign(PHASE_US, AMPLITUDE_UA, PHASE_US, -AMPLITUDE_UA)
    device.stim(cl.ChannelSet(*channels), pulse)
    observed = device.read(2 * WINDOW_FRAMES, start, analysis=True)  # Last 20 ms allow recovery.
    delivered = sorted((event.timestamp, event.channel) for event in observed.stims)
    if delivered != [(start + 2, channel) for channel in sorted(channels)]:
        raise RuntimeError("Calibration pulse delivery differed from the requested output pair.")
    spikes = [(event.timestamp, event.channel) for event in observed.spikes]
    count_a, count_b = count_output_spikes(spikes, start, start + WINDOW_FRAMES, readout)
    score = score_output_counts(target, count_a, count_b, readout)
    return dict(target=target, delivered=delivered, spikes_a=count_a, spikes_b=count_b, prediction=score.prediction)


def calibrate_readout(settings: RunSettings, ledger: RunLedger) -> tuple[RestingReadout, bool]:
    """Persist one independent calibration and reuse it unchanged on resume.

    @param settings: Culture and seeds used by the paired training condition.
    @type settings: RunSettings
    @param ledger: Destination for resting totals and individual probe results.
    @type ledger: RunLedger
    @return: Frozen decoder and whether both sides passed the pre-training probe.
    @rtype: tuple[RestingReadout, bool]
    """
    saved = ledger.read_records("calibration")
    if saved:
        record = saved[0]
        return replace(DENSITY_READOUT, **record["rest"]), record["passed"]
    with TemporaryDirectory() as temporary:
        with open_culture_session(settings, Path(temporary), [], None, False) as device:
            readout: RestingReadout = measure_resting_counts(device)
            order = balanced_patterns(2 * PROBES_PER_SIDE, protocol_random(settings.seed, "readout-probe", 0))
            probes = [probe_output_pair(device, side, readout) for side in order]
    successes: dict[str, int] = {
        side: sum(probe["target"] == probe["prediction"] == side for probe in probes)
        for side in ("A", "B")
    }
    passed: bool = min(successes.values()) >= REQUIRED_CORRECT
    rest = dict(windows=readout.windows, spikes_a=readout.spikes_a, spikes_b=readout.spikes_b)
    evidence: dict[str, Any] = \
    {
        "rest": rest,
        "probes": probes,
        "successes": successes,
        "passed": passed,
        "required_per_side": REQUIRED_CORRECT,
    }
    ledger.save_record("calibration", evidence)
    return readout, passed

"""Convert SDK frames to completed neural steps and deliver spikes exactly once."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from math import isfinite

from cl.sim import DataSourceSpike, DataSourceStim

SDK_FRAME_US: int = 40  # CL SDK 1.0.0 accepts 25,000 frames per second.


def schedule_committed_phases(stim: DataSourceStim, first_available_us: int) -> list[tuple[int, int, float]]:
    """Translate one committed pulse into contiguous (start µs, duration µs, current µA) phases.

    @param stim: SDK pulse carrying the delivered frame and signed phase parameters.
    @type stim: DataSourceStim
    @param first_available_us: Start of the first neural step that can still accept input.
    @type first_available_us: int
    @return: Timed phases, shifted together only if delivery arrived after integration.
    @rtype: list[tuple[int, int, float]]
    @raise ValueError: If phase fields differ in length, widths are invalid or currents are nonfinite.
    """
    start_us: int = max(stim.timestamp * SDK_FRAME_US, first_available_us)
    phases: list[tuple[int, int, float]] = []
    for duration_us, current_ua in zip(stim.phase_durations_us, stim.phase_currents_uA, strict=True):
        if duration_us <= 0 or not isfinite(current_ua):
            raise ValueError("A phase requires positive duration and finite current.")
        phases.append((start_us, duration_us, current_ua))
        start_us += duration_us
    return phases


@dataclass
class SequentialFrameClock:
    """Track the next SDK frame and detections waiting for their delivery frame."""

    neural_step_us: int
    next_frame: int = field(default=0, init=False)
    _pending: list[DataSourceSpike] = field(default_factory=list, init=False)

    def completed_time_for_read(self, from_timestamp: int, frame_count: int) -> int:
        """Return the last complete neural step boundary covered by a sequential read.

        @param from_timestamp: Inclusive SDK frame timestamp.
        @type from_timestamp: int
        @param frame_count: Positive number of SDK frames requested.
        @type frame_count: int
        @return: Absolute end time in whole microseconds to which Brian2 may advance.
        @rtype: int
        @raise ValueError: If the producer skips, repeats or requests an empty interval.
        """
        if from_timestamp != self.next_frame or frame_count <= 0:
            raise ValueError(f"Expected a positive read beginning at SDK frame {self.next_frame}.")
        stop_us: int = (from_timestamp + frame_count) * SDK_FRAME_US
        return stop_us - stop_us % self.neural_step_us

    def spike_delivery_frame(self, step_start_us: int) -> int:
        """Timestamp a Brian2 spike at the first SDK frame at or after step completion.

        @param step_start_us: Brian2 timestamp at the start of the integration step.
        @type step_start_us: int
        @return: Earliest SDK frame that can contain this completed observation.
        @rtype: int
        """
        step_end_us: int = step_start_us + self.neural_step_us
        return (step_end_us + SDK_FRAME_US - 1) // SDK_FRAME_US

    def finish_read(self, stop_frame: int, detections: Iterable[DataSourceSpike]) -> list[DataSourceSpike]:
        """Consume spikes in this read and retain later events for the next read.

        @param stop_frame: Exclusive SDK end frame of the validated read.
        @type stop_frame: int
        @param detections: Newly observed electrode spikes expressed in SDK frames.
        @type detections: Iterable[DataSourceSpike]
        @return: Events sorted by frame and channel in the half-open read interval.
        @rtype: list[DataSourceSpike]
        @raise ValueError: If a detection belongs to an already emitted interval.
        """
        events = sorted((*self._pending, *detections), key=lambda spike: (spike.timestamp, spike.channel))
        if events and events[0].timestamp < self.next_frame:
            raise ValueError("A detection falls in a previously delivered SDK batch.")
        due: list[DataSourceSpike] = [event for event in events if event.timestamp < stop_frame]
        self._pending = events[len(due):]
        self.next_frame = stop_frame
        return due

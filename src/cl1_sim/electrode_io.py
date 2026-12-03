"""Define the electrode records exchanged by the experiment, SDK and simulation."""

from dataclasses import dataclass

FRAME_US: int = 40  # One absolute SDK timestamp unit at 25 kHz.
LEAD_FRAMES: int = 2  # Minimum time from issuing a command to delivering it.


@dataclass(frozen=True)
class Phase:
    """Apply a signed current in microamps for a duration in microseconds."""

    duration_us: int
    current_ua: float


@dataclass(frozen=True)
class Pulse:
    """Deliver ordered waveform phases on one channel beginning at an absolute frame."""

    frame: int
    channel: int
    phases: tuple[Phase, ...]


@dataclass(frozen=True, order=True)
class ElectrodeEvent:
    """Identify a spike detection or pulse acknowledgment by absolute frame and channel."""

    frame: int
    channel: int


@dataclass(frozen=True)
class ElectrodeRead:
    """Separate detected spikes from acknowledged stimuli in one half-open read window."""

    spikes: tuple[ElectrodeEvent, ...]
    delivered: tuple[ElectrodeEvent, ...]

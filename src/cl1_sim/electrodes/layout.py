"""Locate the pinned CL SDK's common MEA channels on the model's culture plane."""

import numpy as np
from numpy.typing import NDArray

CHANNEL_COUNT: int = 64
GROUND_CHANNELS: tuple[int, ...] = (0, 7, 56, 63)
REFERENCE_CHANNEL: int = 4
ACTIVE_CHANNELS: tuple[int, ...] = tuple(
    channel for channel in range(CHANNEL_COUNT)
    if channel not in GROUND_CHANNELS and channel != REFERENCE_CHANNEL
)
CONTACT_PITCH_UM: float = 125.0  # Eight model contacts across the 1,000 µm culture.


def channel_positions_um() -> NDArray[np.float64]:
    """Return (x, y, z) coordinates indexed by SDK channel, including reserved sites.

    @return: One row per SDK channel, with the first contact half a pitch from the edge.
    @rtype: NDArray[np.float64]
    """
    channels = np.arange(CHANNEL_COUNT)
    columns, rows = np.divmod(channels, 8)  # SDK numbers down each column.
    return np.column_stack((columns + 0.5, rows + 0.5, np.zeros(CHANNEL_COUNT))) * CONTACT_PITCH_UM

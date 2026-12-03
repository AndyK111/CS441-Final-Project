"""Define culture footprints and center the fixed-pitch SDK electrode grid within them."""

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
DENSITY_PROTOCOL: str = "constant-density-v2"
COMPACT_PITCH_UM: float = 40.0  # A fixed 280 µm contact span fits the 100-cell culture.


def culture_dimensions_um(neuron_count: int, protocol: str) -> tuple[float, float, float]:
    """Return the square footprint and fixed depth for the selected experiment.

    @param neuron_count: Number of cells in the culture.
    @type neuron_count: int
    @param protocol: Versioned experiment name.
    @type protocol: str
    @return: Width, length and depth in micrometres.
    @rtype: tuple[float, float, float]
    @raise ValueError: For an unknown protocol or a footprint smaller than the probe.
    """
    if protocol == "binary-v1":
        return 1000.0, 1000.0, 100.0
    if protocol != DENSITY_PROTOCOL or neuron_count < 1:
        raise ValueError("Choose a supported protocol and positive neuron count.")
    width_um: float = 1000.0 * (neuron_count / 1000.0) ** 0.5
    if width_um < 7 * COMPACT_PITCH_UM:
        raise ValueError("The compact electrode grid requires at least 79 neurons at this density.")
    return width_um, width_um, 100.0


def channel_positions_um(
    width_um: float = 1000.0,
    pitch_um: float = CONTACT_PITCH_UM,
) -> NDArray[np.float64]:
    """Return (x, y, z) coordinates indexed by SDK channel, including reserved sites.

    @param width_um: Width of the square culture, used to center the probe.
    @type width_um: float
    @param pitch_um: Fixed horizontal and vertical spacing between contacts.
    @type pitch_um: float
    @return: One row per SDK channel in culture coordinates.
    @rtype: NDArray[np.float64]
    """
    channels = np.arange(CHANNEL_COUNT)
    columns, rows = np.divmod(channels, 8)  # SDK numbers down each column.
    offset_um: float = (width_um - 7 * pitch_um) / 2
    return np.column_stack((offset_um + columns * pitch_um, offset_um + rows * pitch_um, np.zeros(CHANNEL_COUNT)))

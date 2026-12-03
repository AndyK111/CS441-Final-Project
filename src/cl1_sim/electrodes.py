"""Place the 64 SDK electrode addresses on a centered planar grid."""

from math import isfinite

import numpy as np
from numpy.typing import NDArray

GRID_SIDE: int = 8
RESERVED_CHANNELS: tuple[int, ...] = (0, 4, 7, 56, 63)  # Four grounds and one reference.
ACTIVE_CHANNELS: tuple[int, ...] = tuple(ch for ch in range(64) if ch not in RESERVED_CHANNELS)


def place_electrodes(width_um: float, pitch_um: float) -> NDArray[np.float64]:
    """Center a fixed-pitch array and return (x, y) coordinates in SDK channel order.

    @param width_um: Width of the square culture in micrometers.
    @type width_um: float
    @param pitch_um: Distance between adjacent contacts in micrometers.
    @type pitch_um: float
    @return: Coordinates for all 64 addresses, including reserved contacts.
    @rtype: NDArray[np.float64]
    @raise ValueError: If the grid cannot fit inside the culture.
    """
    span_um: float = (GRID_SIDE - 1) * pitch_um
    if not isfinite(width_um) or not isfinite(pitch_um) or pitch_um <= 0 or span_um > width_um:
        raise ValueError("Choose a positive electrode pitch whose seven gaps fit inside the culture.")
    offset_um: float = (width_um - span_um) / 2
    columns, rows = np.divmod(np.arange(64), GRID_SIDE)  # SDK addresses run down each column.
    return offset_um + pitch_um * np.column_stack((columns, rows))


# Both rings run counterclockwise from east. Each number is a physical SDK channel.
SENSORY = (60, 61, 54, 47, 39, 23, 14, 5, 3, 2, 9, 16, 24, 40, 49, 58)
MOTOR = (59, 53, 45, 46, 38, 30, 22, 13, 11, 10, 18, 17, 25, 41, 50, 51)
REINFORCEMENT_CHANNEL: int = 27  # Model-wide signed modulation.

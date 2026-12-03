"""Place the 64 SDK electrode addresses on a centered planar grid."""

import numpy as np
from numpy.typing import NDArray

CHAMBER_DIAMETER_UM: float = 19_000.0
ELECTRODE_PITCH_UM: float = 200.0
ELECTRODE_DIAMETER_UM: float = 30.0
GRID_SIDE: int = 8
RESERVED_CHANNELS: tuple[int, ...] = (0, 4, 7, 56, 63)  # Four grounds and one reference.
ACTIVE_CHANNELS: tuple[int, ...] = tuple(ch for ch in range(64) if ch not in RESERVED_CHANNELS)


def place_electrodes() -> NDArray[np.float64]:
    """Center the hardware grid on the circular chamber floor.

    @return: Planar coordinates in micrometers for the 64 SDK addresses.
    @rtype: NDArray[np.float64]
    """
    span_um: float = (GRID_SIDE - 1) * ELECTRODE_PITCH_UM
    offset_um: float = (CHAMBER_DIAMETER_UM - span_um) / 2
    columns, rows = np.divmod(np.arange(64), GRID_SIDE)  # SDK addresses run down each column.
    return offset_um + ELECTRODE_PITCH_UM * np.column_stack((columns, rows))


# Heading indices run counterclockwise from east. Each number is a physical SDK channel.
SENSORY = (60, 61, 54, 47, 39, 23, 14, 5, 3, 2, 9, 16, 24, 40, 49, 58)
# Keep the original direction for each motor pin and pool nearby bearings in groups of two or three.
MOTOR_GROUPS: tuple[tuple[int, ...], ...] = (
    (52, 59), (44, 53), (36, 45, 62), (37, 46, 55),
    (31, 38), (15, 29, 30), (21, 22, 28), (6, 13, 20),
    (11, 12), (10, 19), (1, 8, 18), (17, 26),
    (25, 32, 33), (34, 41, 48), (35, 42, 50), (43, 51, 57),
)
REINFORCEMENT_CHANNEL: int = 27  # Model-wide signed modulation.

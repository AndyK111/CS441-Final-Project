"""Distribute a seeded population uniformly across a circular culture centered on the CL1 array."""

from math import isfinite, pi, sqrt

import numpy as np
from numpy.typing import NDArray

from cl1_sim.electrodes import CHAMBER_DIAMETER_UM, SENSORY, place_electrodes


def culture_radius_um(neuron_count: int, density_per_mm2: float | None) -> float:
    """Compute the radius of a disk with the requested average cell density.

    @param neuron_count: Number of cells in the disk.
    @type neuron_count: int
    @param density_per_mm2: Cells per square millimeter, or None for the original 19 mm disk.
    @type density_per_mm2: float | None
    @return: Culture radius in micrometers.
    @rtype: float
    @raise ValueError: For an invalid cell count, density or unrepresentable area.
    """
    if neuron_count < 1:
        raise ValueError("The culture must contain at least one neuron.")
    if density_per_mm2 is None:
        return CHAMBER_DIAMETER_UM / 2
    if type(density_per_mm2) not in (int, float) or not isfinite(density_per_mm2) or density_per_mm2 <= 0:
        raise ValueError("density_per_mm2 must be a positive finite number.")
    area_mm2: float = neuron_count / density_per_mm2
    if not isfinite(area_mm2):
        raise ValueError("The requested culture area exceeds the supported numeric range.")
    return 1000 * sqrt(area_mm2 / pi)


def place_neurons(neuron_count: int, seed: int, density_per_mm2: float | None = None) -> NDArray[np.float64]:
    """Sample the culture disk and index one distinct sensory cell per input contact.

    @param neuron_count: Total number of cells in the culture.
    @type neuron_count: int
    @param seed: Nonnegative seed for reproducible positions.
    @type seed: int
    @param density_per_mm2: Requested areal density, or None for the original chamber size.
    @type density_per_mm2: float | None
    @return: Cell centers in micrometers, with sensory cells first for the tracking circuit.
    @rtype: NDArray[np.float64]
    @raise ValueError: For fewer than 32 cells or invalid density or seed.
    """
    if neuron_count < 32:
        raise ValueError("Tracking requires at least 16 sensory cells and 16 motor cells.")
    generator: np.random.Generator = np.random.default_rng(seed)
    samples: NDArray[np.float64] = generator.random((neuron_count, 2))
    radius_um: float = culture_radius_um(neuron_count, density_per_mm2)

    # Disk area grows with radius squared. The square root gives equal density per unit area.
    radii_um: NDArray[np.float64] = radius_um * np.sqrt(samples[:, 0])
    angles: NDArray[np.float64] = 2 * np.pi * samples[:, 1]
    positions: NDArray[np.float64] = CHAMBER_DIAMETER_UM / 2 + radii_um[:, None] * np.column_stack(
        (np.cos(angles), np.sin(angles)),
    )

    # Assign the existing circuit roles without moving any cell toward an electrode.
    available: NDArray[np.bool_] = np.ones(neuron_count, dtype=bool)
    sensory_indices: list[int] = []
    for contact in place_electrodes()[list(SENSORY)]:
        distances: NDArray[np.float64] = np.linalg.norm(positions - contact, axis=1)
        distances[~available] = np.inf
        index: int = int(np.argmin(distances))
        sensory_indices.append(index)
        available[index] = False

    return positions[sensory_indices + np.flatnonzero(available).tolist()]

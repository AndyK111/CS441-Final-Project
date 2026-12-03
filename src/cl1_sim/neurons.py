"""Distribute a seeded population uniformly across the circular CL1 chamber floor."""

import numpy as np
from numpy.typing import NDArray

from cl1_sim.electrodes import CHAMBER_DIAMETER_UM, SENSORY, place_electrodes


def place_neurons(neuron_count: int, seed: int) -> NDArray[np.float64]:
    """Sample the chamber floor and index one distinct sensory cell per input contact.

    @param neuron_count: Total number of cells in the fixed chamber.
    @type neuron_count: int
    @param seed: Nonnegative seed for reproducible positions.
    @type seed: int
    @return: Cell centers in micrometers, with sensory cells first for the tracking circuit.
    @rtype: NDArray[np.float64]
    @raise ValueError: For fewer than 32 cells or a negative seed.
    """
    if neuron_count < 32:
        raise ValueError("Tracking requires at least 16 sensory cells and 16 motor cells.")
    generator: np.random.Generator = np.random.default_rng(seed)
    samples: NDArray[np.float64] = generator.random((neuron_count, 2))
    chamber_radius_um: float = CHAMBER_DIAMETER_UM / 2

    # Disk area grows with radius squared. The square root gives equal density per unit area.
    radii_um: NDArray[np.float64] = chamber_radius_um * np.sqrt(samples[:, 0])
    angles: NDArray[np.float64] = 2 * np.pi * samples[:, 1]
    positions: NDArray[np.float64] = chamber_radius_um + radii_um[:, None] * np.column_stack(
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

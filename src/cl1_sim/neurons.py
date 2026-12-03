"""Place neuron centers on a square culture at a fixed density per square millimeter."""

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from numpy.typing import NDArray

from cl1_sim.electrodes import MOTOR, SENSORY, place_electrodes


@dataclass(frozen=True)
class NeuronLayout:
    """Store chip width and one (x, y) coordinate in micrometers per neuron."""

    width_um: float
    xy_um: NDArray[np.float64]


def culture_width_um(neuron_count: int, density_per_mm2: float) -> float:
    """Compute the square footprint that preserves the requested areal density.

    @param neuron_count: Number of neurons.
    @type neuron_count: int
    @param density_per_mm2: Neurons per square millimeter.
    @type density_per_mm2: float
    @return: Side length in micrometers.
    @rtype: float
    @raise ValueError: For a nonpositive count or invalid density.
    """
    if neuron_count < 1 or not isfinite(density_per_mm2) or density_per_mm2 <= 0:
        raise ValueError("Use a positive count and finite positive density.")
    return 1000 * sqrt(neuron_count / density_per_mm2)


def place_neurons(neuron_count: int, density_per_mm2: float, seed: int, pitch_um: float = 40) -> NeuronLayout:
    """Place a cue neuron at each sensory contact and motor cells near their contacts.

    @param neuron_count: Number of neurons to place.
    @type neuron_count: int
    @param density_per_mm2: Neurons per square millimeter.
    @type density_per_mm2: float
    @param pitch_um: Contact spacing in micrometers.
    @type pitch_um: float
    @param seed: Nonnegative placement seed.
    @type seed: int
    @return: Reproducible coordinates in the square footprint.
    @rtype: NeuronLayout
    @raise ValueError: For invalid size, density or seed.
    """
    width_um: float = culture_width_um(neuron_count, density_per_mm2)
    generator: np.random.Generator = np.random.default_rng(seed)
    if neuron_count < 32:
        raise ValueError("Tracking requires at least 16 sensory cells and 16 motor cells.")
    contacts = place_electrodes(width_um, pitch_um)
    channels = list(SENSORY) + [MOTOR[i % 16] for i in range(neuron_count - 16)]
    jitter = generator.uniform(-0.03 * pitch_um, 0.03 * pitch_um, (neuron_count, 2))
    positions = np.clip(contacts[channels] + jitter, 0, width_um)
    return NeuronLayout(width_um, positions)

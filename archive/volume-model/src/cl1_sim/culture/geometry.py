"""Place stationary neurons and assign cell types in a fixed three-dimensional culture."""

from dataclasses import dataclass

import brian2 as b2
import numpy as np
from cleo.coords import assign_coords
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class CultureGeometry:
    """Index positions (x, y, z in µm) and cell types by the same Brian2 neuron ID."""

    positions_um: NDArray[np.float64]
    is_excitatory: NDArray[np.bool_]


def generate_culture_geometry(
    neuron_count: int,
    seed: int,
    dimensions_um: tuple[float, float, float] = (1000.0, 1000.0, 100.0),
    excitatory_fraction: float = 0.8,
) -> CultureGeometry:
    """Sample a uniform rectangular culture and shuffle a fixed number of cell types.

    @param neuron_count: Total neurons in the volume.
    @type neuron_count: int
    @param seed: Seed for reproducible placement and cell types.
    @type seed: int
    @param dimensions_um: Positive width, length and depth in micrometres.
    @type dimensions_um: tuple[float, float, float]
    @param excitatory_fraction: Fraction of excitatory cells, rounded to the nearest cell.
    @type excitatory_fraction: float
    @return: Read-only positions and population mask.
    @rtype: CultureGeometry
    @raise ValueError: If count, dimensions or fraction are outside their valid range.
    """
    bounds = np.asarray(dimensions_um, dtype=float)
    if neuron_count < 1 or not 0 <= excitatory_fraction <= 1:
        raise ValueError("Use a positive neuron count and an excitatory fraction in [0, 1].")
    if bounds.shape != (3,) or not np.all(np.isfinite(bounds) & (bounds > 0)):
        raise ValueError("Culture dimensions must be three finite, positive lengths.")
    generator = np.random.default_rng(seed)
    positions_um = generator.uniform(0.0, bounds, size=(neuron_count, 3))
    is_excitatory = np.arange(neuron_count) < round(neuron_count * excitatory_fraction)
    generator.shuffle(is_excitatory)
    positions_um.setflags(write=False)
    is_excitatory.setflags(write=False)
    return CultureGeometry(positions_um, is_excitatory)


def initialize_neuron_group(neurons: b2.NeuronGroup, geometry: CultureGeometry) -> None:
    """Attach Cleo coordinates and initialize the group's voltage and cell-type flag.

    @param neurons: Group declaring v in volts and is_excitatory as a constant boolean.
    @type neurons: brian2.NeuronGroup
    @param geometry: Geometry in the same neuron index order.
    @type geometry: CultureGeometry
    @raise ValueError: If the geometry and group sizes differ.
    """
    if len(neurons) != len(geometry.positions_um):
        raise ValueError("Each neuron must have one position.")
    assign_coords(neurons, geometry.positions_um * b2.um)
    neurons.is_excitatory = geometry.is_excitatory
    neurons.v = -65 * b2.mV  # Common initial potential for the structural model.

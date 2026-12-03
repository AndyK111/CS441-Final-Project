"""Sample recurrent Brian2 synapses from the distance between stationary neurons."""

import brian2 as b2
import numpy as np
from brian2.codegen.runtime.numpy_rt import NumpyCodeObject


def connect_culture_neurons(
    neurons: b2.NeuronGroup,
    seed: int,
    peak_probability: float = 0.4,
    distance_scale_um: float = 150.0,
) -> b2.Synapses:
    """Draw directed edges and initialize their signed weights and conduction delay.

    @param neurons: Spiking group initialized with culture coordinates and cell types.
    @type neurons: brian2.NeuronGroup
    @param seed: Brian2 connectivity seed in the unsigned 32-bit range.
    @type seed: int
    @param peak_probability: Connection probability at zero distance.
    @type peak_probability: float
    @param distance_scale_um: Gaussian length scale in micrometres.
    @type distance_scale_um: float
    @return: Synapses indexed by source i and target j, ready to add to a Network.
    @rtype: brian2.Synapses
    @raise ValueError: If probability or spatial scale is outside its valid range.
    """
    synapses = b2.Synapses(
        neurons,
        neurons,
        model="weight : volt",
        on_pre="v_post += weight",
        delay=1 * b2.ms,
        codeobj_class=NumpyCodeObject,
    )
    initialize_spatial_synapses(synapses, seed, peak_probability, distance_scale_um)
    return synapses


def initialize_spatial_synapses(
    synapses: b2.Synapses,
    seed: int,
    peak_probability: float = 0.4,
    distance_scale_um: float = 150.0,
) -> None:
    """Populate an empty recurrent synapse model using the approved structural rule.

    @param synapses: Unconnected synapses with a voltage-valued weight.
    @type synapses: brian2.Synapses
    @param seed: Random seed for directed edges.
    @type seed: int
    @param peak_probability: Probability at zero distance.
    @type peak_probability: float
    @param distance_scale_um: Gaussian length scale in micrometres.
    @type distance_scale_um: float
    @raise ValueError: If the spatial parameters are invalid or edges already exist.
    """
    if len(synapses):
        raise ValueError("Initialize the structural graph only once.")
    if not 0 <= peak_probability <= 1:
        raise ValueError("Peak probability must be in [0, 1].")
    if not np.isfinite(distance_scale_um) or distance_scale_um <= 0:
        raise ValueError("The spatial scale must be finite and positive.")

    squared_distance = "((x_pre-x_post)**2 + (y_pre-y_post)**2 + (z_pre-z_post)**2)"
    probability = f"peak_probability * exp(-{squared_distance} / (2 * sigma**2))"

    # Brian2 uses a process-wide generator. Isolate this draw from later activity.
    device = b2.get_device()
    previous_state = device.get_random_state()
    try:
        b2.seed(seed)
        synapses.connect(
            condition="i != j",
            p=probability,
            namespace={"peak_probability": peak_probability, "sigma": distance_scale_um * b2.um},
        )
    finally:
        device.set_random_state(previous_state)

    excitatory_sources = synapses.source.is_excitatory[:][synapses.i[:]]
    synapses.weight = np.where(excitatory_sources, 0.5, -0.5) * b2.mV

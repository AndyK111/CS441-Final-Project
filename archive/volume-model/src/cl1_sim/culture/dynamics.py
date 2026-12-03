"""Build a current-driven spiking culture from a fixed seeded geometry."""

from dataclasses import dataclass

import brian2 as b2
import numpy as np

from cl1_sim.culture.connectivity import initialize_spatial_synapses
from cl1_sim.culture.geometry import CultureGeometry, initialize_neuron_group
from cl1_sim.culture.plasticity import create_recurrent_synapse_model, set_plasticity_enabled


@dataclass
class SpikingCulture:
    """Expose the Brian2 network, current inputs, recurrent synapses and spike output."""

    network: b2.Network
    neurons: b2.NeuronGroup
    synapses: b2.Synapses
    spikes: b2.SpikeMonitor


def build_spiking_culture(
    geometry: CultureGeometry,
    connectivity_seed: int,
    background_seed: int,
    background_enabled: bool = True,
    plasticity_enabled: bool = True,
) -> SpikingCulture:
    """Initialize a leaky integrate-and-fire network on a private simulation clock.

    @param geometry: Fixed positions and excitatory/inhibitory assignments.
    @type geometry: CultureGeometry
    @param connectivity_seed: Seed for the existing spatial wiring rule.
    @type connectivity_seed: int
    @param background_seed: Independent seed for heterogeneous tonic currents.
    @type background_seed: int
    @param background_enabled: Enable spontaneous firing from tonic drive.
    @type background_enabled: bool
    @param plasticity_enabled: Allow excitatory STDP during this run.
    @type plasticity_enabled: bool
    @return: Culture initialized at rest, ready for current injection and recording.
    @rtype: SpikingCulture
    """
    clock = b2.Clock(dt=0.1 * b2.ms)
    neurons = b2.NeuronGroup(
        len(geometry.positions_um),
        """
        dv/dt = (-65*mV - v)/(20*ms) + (external_current + background_current + synaptic_current)/(200*pF) : volt (unless refractory)
        dsynaptic_current/dt = -synaptic_current/(5*ms) : amp
        external_current : amp
        background_current : amp (constant)
        is_excitatory : boolean (constant)
        """,
        threshold="v >= -50*mV",
        reset="v = -65*mV",
        refractory=2 * b2.ms,
        method="euler",
        clock=clock,
        codeobj_class=b2.NumpyCodeObject,
    )
    initialize_neuron_group(neurons, geometry)
    if background_enabled:
        generator = np.random.default_rng(background_seed)
        neurons.background_current = generator.uniform(95, 170, len(neurons)) * b2.pA

    synapses = create_recurrent_synapse_model(neurons)
    initialize_spatial_synapses(synapses, connectivity_seed)
    set_plasticity_enabled(synapses, plasticity_enabled)
    spikes = b2.SpikeMonitor(neurons, codeobj_class=b2.NumpyCodeObject)
    return SpikingCulture(b2.Network(neurons, synapses, spikes), neurons, synapses, spikes)

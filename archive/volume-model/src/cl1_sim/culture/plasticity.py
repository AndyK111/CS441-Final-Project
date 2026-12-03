"""Implement local spike-timing-dependent plasticity on fixed excitatory synapses."""

import brian2 as b2


def create_recurrent_synapse_model(neurons: b2.NeuronGroup) -> b2.Synapses:
    """Define transmission and learning for a graph populated by the spatial sampler.

    @param neurons: LIF group with a signed synaptic current and cell-type flag.
    @type neurons: brian2.NeuronGroup
    @return: Unconnected synapses with event-driven pre- and postsynaptic traces.
    @rtype: brian2.Synapses
    """
    return b2.Synapses(
        neurons,
        neurons,
        model="""
        weight : volt
        plasticity_enabled : boolean (shared)
        learn = int(plasticity_enabled) * int(is_excitatory_pre) : integer
        dpre_trace/dt = -pre_trace/(20*ms) : volt (event-driven)
        dpost_trace/dt = -post_trace/(20*ms) : volt (event-driven)
        """,
        # At spike arrival, transmit the existing weight and apply any recent post trace.
        on_pre="""
        synaptic_current_post += weight * (200*pF)/(5*ms)
        pre_trace += learn * 0.010*mV
        weight += learn * (clip(weight + post_trace, 0*mV, 1*mV) - weight)
        """,
        # A later postsynaptic spike strengthens connections with recent arrivals.
        on_post="""
        post_trace -= learn * 0.0105*mV
        weight += learn * (clip(weight + pre_trace, 0*mV, 1*mV) - weight)
        """,
        delay={"pre": 1 * b2.ms},
        clock=neurons.clock,
        codeobj_class=b2.NumpyCodeObject,
    )


def set_plasticity_enabled(synapses: b2.Synapses, enabled: bool) -> None:
    """Switch learning at a phase boundary while preserving spike transmission.

    @param synapses: Initialized recurrent synapse model.
    @type synapses: brian2.Synapses
    @param enabled: Enable excitatory weight updates when true.
    @type enabled: bool
    """
    if bool(synapses.plasticity_enabled[:]) != enabled:
        # Discard outstanding pairings so spikes cannot pair across a mode switch.
        synapses.pre_trace = 0 * b2.mV
        synapses.post_trace = 0 * b2.mV
        synapses.plasticity_enabled = enabled

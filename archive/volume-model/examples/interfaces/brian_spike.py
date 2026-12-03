"""Verify that Brian2 integrates a voltage ramp and records a threshold crossing."""

import brian2 as b2
import numpy as np


def verify_brian_threshold_crossing() -> None:
    """Drive one neuron for two milliseconds and check its recorded spike."""
    # 1. Use NumPy to evaluate the neuron equation on the CPU.
    b2.prefs.codegen.target = "numpy"
    # 2. Start at 0 mV and add 0.1 mV per step. At 1 mV the neuron fires
    #    and resets. The 5 ms refractory period prevents a second spike here.
    neuron = b2.NeuronGroup(
        1,
        "dv/dt = 1*mV/ms : volt",
        threshold="v >= 1*mV",
        reset="v = 0*mV",
        refractory=5*b2.ms,
        method="euler",
        dt=0.1*b2.ms,
    )
    # 3. Attach the recorder before advancing time so it sees the crossing.
    spikes = b2.SpikeMonitor(neuron)
    b2.Network(neuron, spikes).run(2 * b2.ms)

    # 4. A single index of 0 means the only neuron fired exactly once.
    assert spikes.i[:].tolist() == [0]
    # Brian timestamps the update at the start of the step that crosses threshold.
    np.testing.assert_allclose(spikes.t[:] / b2.ms, [0.9], atol=0.1)
    print(f"Neuron 0 crossed threshold at {spikes.t[0] / b2.ms:.1f} ms")


if __name__ == "__main__":
    verify_brian_threshold_crossing()

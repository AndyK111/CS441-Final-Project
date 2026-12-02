"""Check that applied current produces a spike on a nearby virtual electrode."""

import brian2 as b2
import numpy as np
from cleo import CLSimulator
from cleo.coords import assign_coords
from cleo.ephys import MultiUnitActivity, Probe
from cleo.stimulators import StateVariableSetter
from cleo.utilities import set_seed


def verify_spatial_current_recording() -> None:
    """Compare a silent baseline with the response to a controlled current."""
    b2.prefs.codegen.target = "numpy"
    set_seed(2)
    neuron = b2.NeuronGroup(
        1,
        "dv/dt = drive / (1*nF) : volt\ndrive : amp",
        threshold="v >= 1*mV",
        reset="v = 0*mV",
        refractory=5*b2.ms,
        method="euler",
        dt=0.1*b2.ms,
    )
    assign_coords(neuron, np.array([[0, 0, 5]]) * b2.um)
    simulator = CLSimulator(b2.Network(neuron))
    current = StateVariableSetter(variable_to_ctrl="drive", unit=b2.nA)
    probe = Probe(
        coords=np.array([[0, 0, 0], [1000, 0, 0]]) * b2.um,
        signals=[MultiUnitActivity(name="spikes", simulate_false_positives=False)],
    )
    simulator.inject(current, neuron)
    simulator.inject(probe, neuron)

    simulator.run(2 * b2.ms)
    _, _, baseline_counts = probe.get_state()["spikes"]
    np.testing.assert_array_equal(baseline_counts, [0, 0])

    current.update(1.0)  # The setter interprets this value in nanoamps.
    simulator.run(2 * b2.ms)
    channels, times, counts = probe.get_state()["spikes"]
    np.testing.assert_array_equal(channels, [0])
    np.testing.assert_array_equal(counts, [1, 0])
    assert 2 <= times[0] / b2.ms < 4
    print(f"Channel 0 detected a spike at {times[0] / b2.ms:.1f} ms; counts {counts.tolist()}")


if __name__ == "__main__":
    verify_spatial_current_recording()

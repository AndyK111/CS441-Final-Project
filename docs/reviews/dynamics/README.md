# Gate 3 review — spiking culture and local learning

**Decision for [issue #9](https://github.com/AndyK111/CS441-Final-Project/issues/9):** approve the membrane model, background drive, synapse model and freeze behavior as the starting point for electrode integration. This PR implements #7 and #8.

## Model and units

| Component | Proposed assumption |
| --- | --- |
| Membrane | Each cell leaks toward −65 mV with a 20 ms time constant and 200 pF capacitance. External, background and synaptic currents sum. Euler integration uses a dedicated 0.1 ms clock. |
| Spike | At −50 mV the neuron fires, resets to −65 mV, and holds its voltage through a 2 ms refractory period. |
| Background | Draw a constant current per cell uniformly from 95–170 pA using a separate seed. Cells above the 150 pA steady firing threshold can fire spontaneously. This approximates heterogeneous tonic drive. |
| Synaptic transmission | Reuse the gate #6 graph, 1 ms delay and signed initial weights (±0.5 mV). An arrival adds signed current equal to weight × 200 pF / 5 ms, initially ±20 pA. The current decays with a 5 ms time constant. |
| Plasticity | Only excitatory weights adapt. A presynaptic arrival before a postsynaptic spike strengthens the connection; reversed order weakens it. Spike traces decay over 20 ms, add across repeated spikes, and contribute +0.010 mV or −0.0105 mV at zero separation before decay. Excitatory weights clip to [0, 1] mV. Inhibitory weights stay at −0.5 mV. |

## Interface for the next stage

Build the culture with `build_spiking_culture(geometry, connectivity_seed, background_seed)`. Write one current per neuron to `culture.neurons.external_current` in amps, advance `culture.network.run(duration)`, and read neuron IDs and times from `culture.spikes.i` and `.t`. The electrode stage will turn these into channel-level events. The 0.1 ms neural step differs from the SDK's 40 µs frame; synchronization and substep pulse handling belong to the bridge and electrode stages.

Use `set_plasticity_enabled(culture.synapses, False)` to freeze weights while signals continue to propagate. Changing mode clears outstanding timing traces. A full training checkpoint must preserve and restore the pre-evaluation neural, synaptic and clock state. The freeze switch alone does not rewind a run.

## Controlled checks

- A resting cell stayed silent without drive and fired under 400 pA input. After current removal its spike count stayed fixed.
- An initial synaptic weight of ±0.5 mV produced a delayed current of ±20 pA. An excitatory input pushed a near-threshold target to fire; an inhibitory input delayed firing compared with the same driven target without that inhibitory spike.
- For forced spikes 6 ms apart, the tests account for conduction delay. A causal pair increased a weight by `0.010 × exp(−5/20)` mV. A reversed pair decreased it by `0.0105 × exp(−7/20)` mV.
- Tests exercised both weight limits, frozen and resumed learning, fixed inhibitory weights, and unchanged connectivity.

## Five-second baseline pilots

Each size was run at placement seeds 0–2 with the gate #6 connection rule, connectivity seed 100 + placement seed, and tonic-drive seed 200 + placement seed. Learning was enabled throughout. External stimulation was zero. Ranges below span the three runs.

| Neurons | Mean firing rate per neuron (Hz) | Neurons silent for all 5 s | Excitatory weights changed at 5 s |
| ---: | ---: | ---: | ---: |
| 100 | 3.45–5.49 | 65–79% | 2.3–14.8% |
| 500 | 8.71–13.67 | 24.4–46.0% | 33.8–66.3% |
| 1,000 | 44.76–45.81 | 0.4–1.2% | 98.6–99.8% |

**Review finding:** all nine cultures remained active. At 1,000 neurons the population rate fell from 53.0–55.9 Hz in the first second to 38.2–38.5 Hz in the fifth. The 500-neuron runs showed upward drift instead. Each run retained bounded weights, but a five-second baseline cannot establish a steady state for longer training. Retain spontaneous firing and weight drift as diagnostics in the later controls. No homeostatic rule was added at this stage.

![Spike raster, per-cell firing rates and excitatory weights for the 500-neuron seed-zero pilot](activity-and-weights.png)

[Measurements for all nine runs](pilot.csv) include one-second rates, maximum cell rate, silent-cell fraction and final weight summaries. Structural connections remain fixed. These pilots measure spontaneous activity and local adaptation; classification accuracy requires the downstream benchmark.

## Reproduce

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python scripts/measure_spiking_culture.py
```

The locked test suite passed all 14 cases on Apple Silicon macOS, Python 3.13.18 and Brian2 2.11.0. See the [neuron model](../../../src/cl1_sim/culture/dynamics.py), [STDP rules](../../../src/cl1_sim/culture/plasticity.py) and [pilot script](../../../scripts/measure_spiking_culture.py). Record explicit approval or requested changes on the PR or issue #9.

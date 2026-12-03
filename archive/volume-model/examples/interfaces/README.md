# Interface checks

Run each example from the repository root after `uv sync --locked`. Each command checks its result with assertions. Verified with Brian2 2.11.0, Cleo 0.20.1 and CL SDK 1.0.0 on Python 3.13.18.

| Command | Interface checked | Observed result |
| --- | --- | --- |
| `uv run --locked python -m examples.interfaces.brian_spike` | `Network.run(duration)` advances a neuron at 0.1 ms steps. `SpikeMonitor.i` and `.t` give the neuron index and time. | Neuron 0 fired once at 0.9 ms. |
| `uv run --locked python -m examples.interfaces.cleo_recording` | `assign_coords(group, coords)` takes an N × 3 array with length units. `StateVariableSetter.update(value)` uses the configured current unit. `Probe.get_state()["spikes"]` returns channel indices, times and per-channel counts. | A 2 ms baseline gave counts [0, 0]. With 1 nA applied, channel 0 detected a spike at 2.9 ms and channel 1 stayed silent. |
| `uv run --locked python -m examples.interfaces.cl1_round_trip` | `cl.open()`, `neurons.stim(channel, design)` and `neurons.read(count, start, analysis=True)` exercise an SDK client against a registered source. | One observed pulse on channel 8 at frame 5817 produced one synthetic spike at frame 6317. Absolute frames vary between runs. |

## SDK handoff

Register an importable source class with `set_simulator_data_source(EchoSource)`. Its metadata declares a sequential source. The SDK producer process calls `open()` to initialize pending events, forwards committed pulses through `on_stims` to `on_stim(stim)`, and calls `read(from_timestamp, frame_count)`. A source can return `DataSourceBatch(spikes=...)` with frames omitted. The SDK closes the source on shutdown; this example uses the inherited cleanup hook and clears the registration in the client.

One SDK frame is 40 µs (25 kHz). The two pulse phases carry durations in µs and signed currents in µA. A read includes its start frame and excludes its end frame. The client checks two adjacent reads at the echo frame. The spike appears only in the second read.

## Limits

Brian2 uses the NumPy backend. The Cleo check uses one seeded neuron, two contacts and disabled false positives. The SDK check uses a single pulse with a synthetic 20 ms delay. Connecting those components into a responsive culture belongs to the integration issues.

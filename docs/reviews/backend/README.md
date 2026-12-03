# Gate 5 review — CL1-compatible backend

**Decision requested in [#15](https://github.com/AndyK111/CS441-Final-Project/issues/15)**. Approve the spike-only backend and its timing convention for the binary discrimination benchmark.

## Public client result

A standard CL client opened the backend, stimulated it and read spike timestamps. The SDK's producer constructed the same Brian2 culture and Cleo probe used in the electrode review. The test used two seeded neurons with background drive disabled. One neuron lay 8 µm from channel 5. Both were over 250 µm from channel 45.

| Request | Observed result |
| --- | --- |
| Read 100 baseline frames | Zero spikes |
| Send a balanced pulse on distant channel 45 | One committed stimulus, zero spikes |
| Send the same pulse on channel 5 | Committed at frame **202**, detected at frame **205** |
| Read 16 consecutive one-frame windows | Exactly one detection, on channel 5 |
| Reread the interval ending at frame 205, then frame 205 itself | Earlier interval silent, same event available at frame 205 |

Both pulses used +1 µA for 200 µs and −1 µA for 200 µs. The observed 120 µs interval includes the model's step and SDK timestamp conventions. [Public client regression](../../../tests/test_bridge_client.py)

## Clock and delivery policy

| Boundary | Behavior |
| --- | --- |
| SDK → electrodes | Multiply the **committed** frame by 40 µs. Each phase begins at the preceding phase’s end. The electrode model averages signed charge over each 100 µs integration step. |
| Partial neural step | Leave it open until the client requests enough frames to finish it. A pulse arriving in that interval can still affect the step. |
| Cleo → SDK | Brian2 labels the **start** of the step that fires. The bridge publishes at the first SDK frame at or after its **end**. A spike labeled 0 µs becomes frame 3 (120 µs). A spike labeled 100 µs becomes frame 5 (200 µs). |
| Read boundary | The first frame is inclusive and the end frame is exclusive. A detection exactly at the end waits for the next read. Events sort by frame, then channel. Historical client reads use the SDK buffer. |
| Late input | An already integrated step cannot accept input. The bridge shifts all phases of a late pulse together to the first available step and logs the delay. Ground and reference contacts ignore stimuli. |

Use the SDK’s request-driven clock (`CL_SDK_ACCELERATED_TIME=1`) for benchmark runs. It publishes scheduled pulses before advancing the producer. In a separate check using the SDK’s default wall-clock scheduler, channel 5 received a pulse committed at frame 2 after the model had integrated through 400 µs. The bridge logged a **320 µs shift** and the client received a spike at frame 15. Wall-clock scheduling does not guarantee the original pulse onset.

## Performance

One warm SDK read covered **250 ms** of simulated activity after a 40 ms warm-up. Runs used the default seeds with background drive and plasticity enabled. These single observations on Apple Silicon macOS include transport and recording time. They measure simulator throughput.

| Neurons | Session startup | Wall time for 250 ms | Electrode detections |
| ---: | ---: | ---: | ---: |
| 100 | 1.480 s | 0.338 s | 13 |
| 500 | 1.112 s | 0.386 s | 162 |
| 1,000 | 1.132 s | 0.490 s | 1,217 |

All three reads took longer than the simulated interval. The SDK’s accelerated setting lets a client drive simulation time independently of wall time. The source emits electrode events. The SDK fills raw frame and waveform fields with zeroes. [Measurement script](../../../scripts/measure_sdk_backend.py) · [Recorded timings](performance.csv)

## Implementation and verification

| Issue | Files and evidence |
| --- | --- |
| [#14 — clock and batch boundaries](https://github.com/AndyK111/CS441-Final-Project/issues/14) | [Clock and phase conversion](../../../src/cl1_sim/bridge/clock.py) · [Timing tests](../../../tests/test_bridge_clock.py) |
| [#13 — SDK data source](https://github.com/AndyK111/CS441-Final-Project/issues/13) | [Factory and lifecycle](../../../src/cl1_sim/bridge/source.py) · [Close, reopen and late-delivery tests](../../../tests/test_bridge_source.py) · [Public SDK test](../../../tests/test_bridge_client.py) |

The full locked suite passed **27 tests**. The SDK test starts a producer subprocess and uses local shared memory.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked pytest -qs tests/test_bridge_client.py
uv run --locked python scripts/measure_sdk_backend.py
```

[Configure an existing CL client](../../../README.md#simulation-bridge)

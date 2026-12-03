# Gate 4 review — virtual electrodes

**Decision requested in [#12](https://github.com/AndyK111/CS441-Final-Project/issues/12)**. Approve the shared channel map, effective current model and pulse timing for the SDK bridge. The channel numbering comes from the SDK. Electrode spacing, coupling strength and decay length are proposed simulator settings.

## What the pulse test showed

Two quiet neurons sat 5 µm above channels 18 and 45, about 530 µm apart. Each contact received one pulse with a +1 µA phase for 200 µs followed by −1 µA for 200 µs. Background drive and plasticity were disabled. Cleo used seed 2.

| Window | Requested stimulus | Brian2 neuron spike | Cleo channel detection |
| --- | --- | --- | --- |
| 0–2 ms | Silent baseline | 0 spikes | 0 detections |
| 2–5 ms | Channel 18 at 2.040 ms | Neuron 0 at 2.100 ms | Channel 18 at 2.100 ms |
| 5–8 ms | Channel 45 at 5.040 ms | Neuron 1 at 5.100 ms | Channel 45 at 5.100 ms |

Peak applied current was **28.07 nA** at the neuron over the stimulated contact and **0.0255 nA** at the other neuron. All other channels reported zero events. This checks spatial selectivity in a controlled culture. Benchmark accuracy and training time require the later closed-loop experiment.

![SDK channel layout, requested pulses, applied neuron currents and corresponding Brian2 and Cleo spikes](electrode-response.png)

[Applied current by neural step](applied-current.csv) · [Spike times with neuron and channel IDs](spikes.csv)

## Proposed model

| Component | Behavior |
| --- | --- |
| Channel map | 8 × 8, with SDK ID = 8 × column + row. Ground channels are 0, 7, 56 and 63. Channel 4 is the reference. The remaining 59 channels can stimulate and record. [SDK 1.0.0 layout](https://github.com/Cortical-Labs/cl-sdk/blob/v1.0.0/src/cl/analysis/_metrics/_mea_layout.py) |
| Coordinates | Contacts lie at z = 0. The first center is at (62.5, 62.5) µm. Both axes advance by 125 µm per contact to fit the 1 mm culture. Physical pitch and orientation are unverified. |
| Current | Each neuron receives the sum of signed electrode currents, weighted by `0.03 × exp(−distance_um / 75)`. Distance includes depth. Positive current depolarizes. Gain and decay are phenomenological. Tissue conductivity, return paths and stimulation artifacts are outside this model. |
| Timing | Schedule each phase with an active SDK channel, absolute start in µs, duration in µs and signed amplitude in µA. Each 100 µs neural step receives the mean current over its overlap with all phases. This preserves signed charge and can move effective onset to the start of that step. Opposite phases within one step can cancel before the neuron responds. |
| Detection | Cleo applies inverse-square amplitude decay with a 5 µm offset, an 80 µm noise-floor radius, a 4σ threshold, 5% amplitude variation and a 0.001 recall cutoff. Its default same-channel collision window is 1 ms. Noise affects detection of real spikes. Noise-only false positives are disabled. |

## Interface for the bridge

1. Attach `ElectrodeStimulator(culture)` and `ElectrodeRecorder(culture)` before running the culture.
2. Call `schedule_phase(channel, start_us, duration_us, current_ua)` for each phase before Brian2 integrates the step containing its onset. Overlapping phases on the same or different contacts add.
3. Advance the culture to a complete 100 µs neural step, then call `read_new_spikes()`. It returns parallel arrays of SDK channel IDs and absolute spike times in ms, plus 64 integer counts for this read. Reserved entries stay zero. A repeated read at the same time is empty.

The bridge must buffer 40 µs SDK frames against the neural clock. Published event times have Brian2's 100 µs resolution. A finer pulse shape or spike latency requires a finer integration step.

## Verification

| Issue | Implementation | Checks |
| --- | --- | --- |
| [#10](https://github.com/AndyK111/CS441-Final-Project/issues/10) | [Channel map](../../../src/cl1_sim/electrodes/layout.py) and [Cleo recorder](../../../src/cl1_sim/electrodes/recording.py) | [Compare all SDK positions and reserved IDs, force known spikes, check counts and repeated reads](../../../tests/test_electrode_recording.py) |
| [#11](https://github.com/AndyK111/CS441-Final-Project/issues/11) | [Spatial coupling and pulse scheduling](../../../src/cl1_sim/electrodes/stimulation.py) | [Check horizontal and vertical falloff, signed charge, superposition, invalid phases and local response](../../../tests/test_electrode_stimulation.py) |

The full locked suite passed **20 tests**. Reproduce the tests and regenerate the figure and CSV files from the project root.

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python scripts/measure_electrode_response.py
```

[Measurement script](../../../scripts/measure_electrode_response.py)

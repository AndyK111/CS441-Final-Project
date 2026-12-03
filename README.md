# CL1 cursor tracking

A simulated culture steers a cursor toward an orbiting target. The target direction selects a sensory electrode. The motor readout sees only spikes recorded by a separate set of electrodes.

## Watch it

```sh
uv run --locked python -m cl1_sim watch --continuous
```

Click **Start**. The first 68 observation windows calibrate the electrodes. The teal cursor then follows the orange target. Each bar shows one motor contact’s spike count in the last 40 ms. **Speed** adjusts playback and **Stop** ends the session.

The default [demo](specs/tracking-demo.toml) uses 100 neurons. Pass another tracking TOML file after `watch` to use a different culture. Set `target_period_ticks = 0` for a stationary target.

## Follow the code

Start at **[iterate_tracking_ticks in tracking.py](src/cl1_sim/experiment/tracking.py)**. The same loop drives the viewer and the saved experiment.

1. **Calibrate once.** With the cursor parked, present each of 16 directions and silence four times in shuffled order. Average the 16 motor counts for each cue. These 17 patterns are the readout’s labeled training data.
2. **Send the target direction.** Compute the offset from cursor to target. Pulse the corresponding sensory contact four times during one 40 ms window. Within half a cursor step, send silence.
3. **Read the culture.** [The SDK](src/cl1_sim/sdk.py) delivers the pulses. [Brian2 and Cleo](src/cl1_sim/simulation.py) advance the neurons and detect nearby spikes. Read all 16 motor contacts.
4. **Move once.** Find the calibration pattern closest to the observed counts. Move 0.08 arena units in its direction. Silence, zero spikes or a tied match holds the cursor still. Repeat from step 2.

[Neuron placement](src/cl1_sim/neurons.py) determines the culture footprint. [Electrode placement](src/cl1_sim/electrodes.py) centers the grid. The two channel lists at the top of `tracking.py` select the physical sensory and motor contacts.

## Measure tracking

```sh
uv run --locked python -m cl1_sim run specs/tracking-demo.toml --output runs/demo
uv run --locked python -m cl1_sim report runs/demo --output runs/demo/report
uv run --locked pytest -q
```

Open `runs/demo/report/tracking.png` for the paths and distances, or `tracking.csv` for individual ticks. Batch runs compare plastic and frozen synapses, each with its own calibrated readout.

### Observed mean distance

Lower is better. A cursor parked at the origin scores **0.650** on every orbit.

| Seed | Orbit period (ticks) | Test ticks | Plastic | Frozen | Plastic with labels rotated 180° |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 96 | 192 | 0.038 | 0.255 | — |
| 3 | 64 | 128 | 0.057 | — | 1.356 |
| 4 | 64 | 128 | 0.054 | — | 1.358 |

The two faster-orbit checks started at heading 5. The rotated control gave each measured pattern the opposite movement label after calibration. The culture, sensory cues and target settings otherwise followed the same protocol. Dashes indicate unmeasured conditions.

This demonstration uses a supervised software readout of simulated neural activity. The earlier noise-only controller used different electrodes, cues and decoding. The new tracking results do not establish that a culture learned the task through noise avoidance. Earlier classification measurements remain in [the research dataset](data/neuron-count-v1).

# Planar CL1 simulator

CS 441 final project · Andy Kempf and Dominick Hudson

How does neuron count affect classification accuracy and the number of training repetitions needed for accuracy to stabilize? The simulator places neurons and electrodes on one plane. A separate cursor-tracking task measures how closely the culture can follow a target in two dimensions.

## Run a test

Install uv and run these commands from the repository root. The first command creates the project’s local Python 3.13 virtual environment.

```sh
uv sync --locked
uv run --locked python -m cl1_sim run specs/pulse-response.toml --output runs/pulse
uv run --locked python -m cl1_sim report runs/pulse --output runs/pulse/report
uv run --locked pytest -q
```

Open `runs/pulse/report/channel-response.png` to see which channels detected spikes. The CSV beside it contains the counts. Run the learning benchmark the same way using [neuron-count.toml](specs/neuron-count.toml) and a separate results directory.

## Implementation

**Start at [run_experiment() in experiment/run.py](src/cl1_sim/experiment/run.py).** It reads the test file, selects each neuron count, seed and condition, runs the task, and saves its measurements. The report command can run later from those saved files.

| Unit | Where to look | Decision or action |
| --- | --- | --- |
| 1. Neuron placement | [neurons.py](src/cl1_sim/neurons.py) | Compute square area from count and density. Draw one seeded `(x, y)` position per neuron. |
| 2. Electrode placement | [electrodes.py](src/cl1_sim/electrodes.py) | Center an 8 × 8 grid at the requested pitch. Map each contact to its SDK channel. |
| 3. Test execution | [experiment/run.py](src/cl1_sim/experiment/run.py) | Read a [specification](src/cl1_sim/experiment/specification.py), run a pulse schedule, [binary training](src/cl1_sim/experiment/binary.py) or [cursor tracking](src/cl1_sim/experiment/tracking.py), and write JSON. |
| 4. Electrode records | [electrode_io.py](src/cl1_sim/electrode_io.py) | Describe a pulse, a detected spike and a read window in shared units. |
| 5. CL1 SDK | [sdk.py](src/cl1_sim/sdk.py) | The client sends pulses through `cl.Neurons`. The SDK producer passes delivered pulses to the model and returns its detections to the client. |
| 6. Brian2 and Cleo | [simulation.py](src/cl1_sim/simulation.py) | Brian2 advances the neurons and synapses. The Cleo probe detects spikes near the contacts. |
| 7. Result exports | [reports.py](src/cl1_sim/reports.py) | Read saved measurements and export CSV tables and PNG graphs. |

```mermaid
flowchart LR
    test["Test specification"] --> runner["Experiment"]
    runner -->|Pulse| sdk["CL1 SDK"]
    sdk -->|Delivered pulse| model["Brian2 + Cleo"]
    model -->|Detected spikes| sdk
    sdk -->|Spikes and acknowledgments| runner
    runner --> files["Run JSON"]
    files --> report["CSV and PNG"]
    style test fill:#dbeafe,stroke:#2563eb,color:#172554
    style runner fill:#dbeafe,stroke:#2563eb,color:#172554
    style sdk fill:#fef3c7,stroke:#b45309,color:#451a03
    style model fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    style files fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    style report fill:#ccfbf1,stroke:#0f766e,color:#134e4a
```

### Electrode input and output

| Record | Fields | Example |
| --- | --- | --- |
| Input pulse | Absolute frame, channel, ordered phases of `[duration_us, current_ua]` | At frame 2, channel 18 receives +2 µA for 160 µs, then −2 µA for 160 µs. |
| Output spike | Absolute frame, channel | A spike at frame 12 on channel 18 was detected 480 µs after the session began. |
| Pulse acknowledgment | Absolute frame, channel | The SDK confirms when and where it delivered the pulse. |

One frame is 40 µs. Reads cover the start frame through the frame before the end. A neuron spike becomes observable when its integration step completes. Channels 0, 7, 56 and 63 are grounds. Channel 4 is the reference.

### Geometry and simulation

The test sets density in neurons/mm² and electrode pitch in µm. Doubling neuron count doubles the culture area. The centered electrode grid keeps the same physical size. Both placement units produce two coordinates. Cleo receives a zero height when the model attaches the probe.

The model uses leaky integrate-and-fire cells, 80% excitatory and 20% inhibitory. Nearby cells are more likely to connect. The connections form once, and spike timing can change excitatory weights during training. Stimulation falls off with distance from the contact. Coupling, background drive and synaptic parameters are model assumptions. The biological motivation for a planar culture comes from the original DishBrain monolayer experiment. [DishBrain study](https://doi.org/10.1016/j.neuron.2022.09.001)

## Test specifications

Every TOML file sets `neuron_counts`, `seeds`, `density_per_mm2`, `pitch_um` and `record`. Choose one task table. To use 100-neuron increments, set `neuron_counts = [100, 200, 300, 400]` and extend the list as needed.

### Cursor tracking

The culture controls a cursor using 16 headings, spaced **22.5°** apart. Heading 0 points right, 4 up, 8 left and 12 down. Each heading has one sensory contact and one motor contact on separate strips of the electrode grid.

| Array | Channel for heading `i` | Signal |
| --- | --- | --- |
| Sensory | `8 + i` (8–23) | Each contact gets two identical biphasic pulses per 40 ms tick. On the contact facing the target, delivery time jitters in proportion to distance, up to ±3.2 ms at one arena unit. At the target all pulses are regular. |
| Motor | `40 + i` (40–55) | Each spike votes along its contact’s heading. The net vote selects the nearest of the 16 headings and sets step length, up to 0.08 arena units. Silence or canceling votes leave the cursor still. |

For example, when the target lies northeast of the cursor, sensory channel 10 has irregular timing. A spike on motor channel 42 votes northeast. The cursor movement changes the offset used for the next tick. One SDK session runs continuously per culture and condition. Feedback comes from the changing target offset.

#### Watch the culture steer

```sh
uv run --locked python -m cl1_sim watch
```

Click **Start** in the desktop window. The orange cross is the target. The teal dot and trail show where motor spikes moved the cursor. Each bar counts spikes from one motor contact during the last 40 ms of simulated time. The next tick uses the updated cursor position. Wall-clock speed depends on how quickly the simulation finishes each tick.

The viewer uses the first neuron count and seed in `specs/cursor-tracking.toml`. Pass another tracking TOML file to watch its culture, or add `--condition frozen` to hold synaptic weights fixed. **Run again** restarts from the same seed.

Use the **Speed** slider during a run to request 0.1× to 4× real time. At 0.25×, a 40 ms tick takes at least 160 ms on screen. Check **Continuous** to keep the same neurons, synaptic weights and cursor across laps. Click **Stop** to finish after the current tick. The trail shows the latest 500 positions.

To open the viewer with continuous tracking and quarter speed selected, run `uv run --locked python -m cl1_sim watch --continuous --speed 0.25`.

#### Save a tracking experiment

```sh
uv run --locked python -m cl1_sim run specs/cursor-tracking.toml --output runs/tracking
uv run --locked python -m cl1_sim report runs/tracking --output runs/tracking/report
```

The [tracking specification](specs/cursor-tracking.toml) runs the same initial culture with plastic and frozen weights. Coordinates range from −1 to +1. The cursor starts at the origin. The example target completes a counterclockwise lap at a radius of 0.65. Set `target_period_ticks = 0` for a stationary target and `start_heading` to choose any of the 16 initial directions.

### Pulse response

[pulse-response.toml](specs/pulse-response.toml) specifies an observation duration and individual pulses. Each pulse gives the delivery frame, contact and waveform. Repeated pulses on one contact must allow the SDK’s 5 ms spacing and at least 80 µs of notice after the previous waveform. The run always saves spike counts per active channel. Request `layout`, `pulses` or `spikes` to save individual positions, waveforms or detections.

### Binary discrimination

[neuron-count.toml](specs/neuron-count.toml) specifies training repetitions, checkpoint spacing, evaluation size and conditions. The example has a small budget to exercise the pipeline.

1. **Calibrate.** Measure resting activity on a frozen copy. Directly pulse each output group ten times. Each group must win at least eight of its ten probes.
2. **Train.** Stimulate input A (17, 18) or B (45, 46). Count spikes over 20 ms at output A (11, 12) and B (51, 52). The larger count above rest is the prediction. The target mapping swaps on odd seeds. Silence and ties count as incorrect.
3. **Apply feedback.** In the primary condition a wrong response triggers pulses on a subset of feedback contacts. Fractional output error sets the dose. The second 20 ms window gives every trial the same recovery time. The other conditions are `none`, `frozen` and `replay`. Replay requires a paired primary run.
4. **Evaluate.** Rebuild the seeded training history to each checkpoint. Freeze the weights and score balanced trials with feedback off. Accuracy is the fraction correct. Evaluation trials do not advance the training count.

> [!IMPORTANT]
> A culture that fails the output probe records `calibration_failed`. Its accuracy and training time are missing. A culture that passes can still score zero. Keep both outcomes visible when comparing neuron counts.

### Project measures

The hypothesis is that larger cultures achieve higher stable accuracy. The direction of any change in training time is open. The null hypothesis for each outcome is that it has no systematic relationship with neuron count. The AI task is binary classification through an electrode interface.

| Saved result | Contents |
| --- | --- |
| Run JSON | Model version, physical settings, seed, condition and status. Binary runs include calibration counts, feedback exposure and frozen checkpoint scores. Optional `trials`, `spikes`, `pulses` and `layout` give finer detail. Binary records label calibration, training and evaluation separately. |
| Pulse report | `channel-response.csv` and `channel-response.png` give the count at every active contact. |
| Tracking report | `tracking.png` shows the cursor path and distance over time. `tracking.csv` gives positions, headings, motor counts and error per tick. `tracking-summary.csv` gives mean and final distance per culture. |
| Learning report | `runs.csv` gives neuron count, seed, condition, calibration, final accuracy, plateau accuracy and training repetitions to plateau. `checkpoints.csv` and `accuracy-by-repetition.png` show the trajectory. `plateau-by-neuron-count.png` plots both plateau measures against culture size. |

Plateau requires four successive checkpoint accuracies whose range is at most five percentage points. Training time is the repetition at the fourth checkpoint. Plateau accuracy is the mean of those four values. A completed run with no qualifying window has a blank plateau value.

Rerunning the same specification in its output directory reuses completed runs. An interrupted culture restarts from its seed. Each directory keeps a copy of the test file. Earlier volume-model code and measurements are indexed in the [historical archive](archive/volume-model/README.md).

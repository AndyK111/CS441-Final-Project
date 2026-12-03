# CL1 neural culture simulator

CS 441 final project · Andy Kempf and Dominick Hudson

How does neuron count affect the accuracy of a simulated neural culture and the number of training repetitions it takes for accuracy to stabilize? We will train cultures of different sizes to distinguish the same two electrical patterns.

> [!NOTE]
> The revised experiment holds neuron density fixed and checks whether both output regions can be read before training. [Calibration pilot](docs/reviews/readout/README.md) · [Original fixed-volume dataset review](docs/reviews/dataset/README.md)

## Local setup

Install uv and run these commands from the repository root. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked
uv run --locked pytest -q
```

The first command creates a local `.venv/` using the interpreter in `.python-version` and dependencies in `uv.lock`. The second runs the test suite, including a client session with the SDK’s shared-memory producer.

### Package layout

Shared package and test settings live in `pyproject.toml`. Tests live in `tests/`.

| Package under `src/cl1_sim/` | Responsibility |
| --- | --- |
| `culture` | Neuron geometry, connectivity, dynamics and plasticity |
| `electrodes` | Stimulation and spike recording |
| `bridge` | SDK clock, event batches and simulation data source |
| `benchmark` | Input patterns, decoding and feedback |
| `records` | Parameter sweeps, checkpoints and run records |
| `analysis` | Plateau metrics, tables and figures |

## Implementation

The benchmark sends stimulation commands and reads spikes through the standard Cortical Labs CL1 interface.

```mermaid
flowchart LR
    sdk("CL1 SDK") -->|Pulse command| bridge("SDK bridge")
    bridge -->|Electrode current| net("Brian2 culture")
    net -->|Neural spikes| probe("Cleo probe")
    probe -->|Detected spikes| bridge
    bridge -->|Channel and time| sdk
    style sdk fill:#dbeafe,stroke:#2563eb,color:#172554
    style bridge fill:#fef3c7,stroke:#b45309,color:#451a03
    style net fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    style probe fill:#ccfbf1,stroke:#0f766e,color:#134e4a
```

### Experiment driver

Start at [`benchmark/run.py`](src/cl1_sim/benchmark/run.py). Its `main()` parses the command and calls the following functions in order.

| Level | Entry point | Responsibility |
| --- | --- | --- |
| Experiment | [`run_sweep()`](src/cl1_sim/records/sweep.py) | Choose neuron count, seed and condition. Open or resume the run ledger. |
| One condition | [`run_control_condition()`](src/cl1_sim/benchmark/controls.py) | Select geometry, validate the readout and bind the feedback rule. |
| Training | [`train_with_checkpoints()`](src/cl1_sim/benchmark/training.py) | Alternate training blocks and frozen evaluations. |
| One trial | [`run_electrode_trial()`](src/cl1_sim/benchmark/trial.py) | Present one cue, count output spikes and apply feedback. |
| Simulator | [`CultureDataSource`](src/cl1_sim/bridge/source.py) | Own the Brian2 culture and Cleo electrodes inside the SDK producer. |

Run a small fixed-density experiment with the command below. The protocol name forms part of the run ID. The CLI default, `binary-v1`, reproduces the original fixed-volume experiment.

```sh
uv run --locked python -m cl1_sim.benchmark.run --protocol constant-density-v2 --output runs/density-pilot --neurons 100 500 1000 --seeds 2 --conditions primary --repetitions 4 --interval 2 --evaluation-trials 4
```

### Brian2

Brian2 simulates spiking neurons and their synapses. Our model places excitatory and inhibitory neurons in a three-dimensional culture, favors nearby connections, and lets spike timing change their strength. [Brian2 plasticity example](https://brian2.readthedocs.io/en/stable/examples/synapses.STDP.html)

### Cleo

Cleo models instruments around a Brian2 network. Its virtual probes detect nearby spikes and report the electrode channel and time of each detection. [Cleo electrode models](https://cleosim.readthedocs.io/stable/reference/ephys.html)

### CL1 simulator

The Cortical Labs SDK lets a CL1 application run locally with synthetic data or recorded activity. It also accepts a custom data source that can respond to stimulation from the application. [CL1 simulator API](https://docs.corticallabs.com/cl/sim)

### Simulation bridge

The bridge converts committed SDK pulses into electrode currents and advances Brian2 through completed 100 µs steps. Each SDK read returns the new Cleo detections in its frame interval. [Timing and batch boundaries](docs/reviews/backend/README.md)

To use the backend with an existing CL1 Python client, set these variables before starting the client from the project environment.

```sh
export CL_SDK_DATA_SOURCE=cl1_sim.bridge.source:CultureDataSource
export CL_SDK_ACCELERATED_TIME=1
```

The default culture has 100 neurons. To select a size and a placement seed, set `CL_SDK_DATA_SOURCE_CONFIG='{"neuron_count":500,"placement_seed":1}'` in the client environment.

## Project details

### Biological rationale

In the model, nearby neurons are more likely to connect, and the timing of their spikes can change the strength of those connections. The revised design adds neurons by increasing the culture area at a fixed depth and density. It measures how a larger network responds through the same central electrode array. Neurons near the culture boundary can still have fewer neighbors. The training protocol draws on DishBrain’s use of electrical feedback with living neuron cultures. [DishBrain study, Kagan et al. (2022)](https://doi.org/10.1016/j.neuron.2022.09.001)

### Hypotheses

| Outcome | Expected relationship with neuron count | Null hypothesis |
| --- | --- | --- |
| Accuracy at plateau | Cultures with more neurons will classify a larger fraction of patterns correctly. | Plateau accuracy has no systematic relationship with neuron count. |
| Training repetitions to plateau | Open question. Larger cultures could settle in fewer or more repetitions. | Repetitions to plateau have no systematic relationship with neuron count. |

### Relevance to AI

The culture acts as a binary classifier. Comparing neuron counts shows how model size relates to classification accuracy and how many training examples the classifier needs to reach stable performance.

### Benchmark problem

Every neuron count will use the same **binary pattern discrimination** task. The culture must identify which of two input electrode groups received a pulse pattern. Both patterns deliver the same energy and occur equally often in random order. A random A/B guess has 50% expected accuracy.

| Input | Correct response in an example run |
| --- | --- |
| Pattern A stimulates input group A | Output group 1 rises further above its resting activity |
| Pattern B stimulates input group B | Output group 2 rises further above its resting activity |

The two output groups have equal size and are separate from the input electrodes. The assignment stays fixed within a run and swaps across seeds to balance any advantage from electrode placement.

#### Readout calibration

A frozen copy of each seeded culture measures resting activity. The program then stimulates each output pair directly ten times. Each pair must be identified correctly at least eight times. A failed check is recorded as `calibration_failed`. Training starts in a fresh copy of a passing culture with the decoder fixed. Report calibration pass counts at every size alongside training outcomes. [Calibration protocol](docs/reviews/readout/README.md)

#### Training trial

1. **Stimulate.** Present one input pattern.
2. **Score.** Count output spikes in a fixed window after the stimulus and before feedback. Subtract each group’s mean resting count and clip at zero. The group with more excess spikes sets the prediction. Error is the fraction of excess spikes outside the expected group. A tie counts as incorrect with error 0.5, and silence counts as incorrect with error 1.
3. **Apply feedback.** After a wrong answer, deliver bounded random pulses scaled to the error. After a correct answer, skip the pulses. Allow the same recovery time before each new trial.

### Controls

Compare neuron counts under the same feedback rule, with cell density, culture depth, electrode pitch, electrode placement relative to the center, and trial timing held fixed. The additional control runs help interpret the primary results.

| Training condition | Synaptic weights | Feedback pulses |
| --- | --- | --- |
| Primary | Adapt | Triggered by the current error |
| No feedback | Adapt | None |
| Replayed feedback | Adapt | Copied from a paired primary run |
| Frozen weights | Fixed | Triggered by the current error |

### Data collection and evaluation

The experiment compares **100, 500, and 1,000 neurons** using five independent seeds per condition and the same maximum number of training repetitions. Each presentation of a training pattern counts as one repetition. Evaluation trials do not advance that count.

| Record | Data to collect |
| --- | --- |
| Each trial | Run ID, phase, training repetition count, simulated time, input pattern, spike count per output group, prediction, error, and pulses delivered |
| Each run | Seed, neuron count, condition, settings, software versions, hardware, simulated time, wall-clock time, and completion status |
| Network diagnostics | Synapse count, connections per neuron, firing rates, weight distributions, and rates of silence and ties |

Measure accuracy before training and after fixed numbers of repetitions using balanced evaluation trials with feedback off and weights frozen. The original benchmark used 48 training repetitions, evaluated every eight, and confirmed stability over three consecutive checkpoint intervals. The revised readout pilot checks the measurement before a new training sweep. [Original protocol](docs/reviews/benchmark/README.md#proposed-protocol-for-approval)

For each neuron count, report **accuracy at plateau** and **training repetitions to plateau** for each seed. If a run ends before accuracy stabilizes, report its final accuracy and mark the plateau as unreached.

> [!IMPORTANT]
> Report unreadable cultures separately. A calibration failure supplies no classification accuracy or training time. Accuracy among passing cultures describes that subset.

# CL1 neural culture simulator

CS 441 final project · Andy Kempf and Dominick Hudson

How does neuron count affect the accuracy of a simulated neural culture and the number of training repetitions it takes for accuracy to stabilize? We will train cultures of different sizes to distinguish the same two electrical patterns.

> [!NOTE]
> A standard CL1 client can stimulate the simulated culture and read electrode spikes. A two-seed pilot exercised the binary discrimination benchmark in four feedback and plasticity conditions. The neuron-count experiment awaits protocol approval. [Pilot results and proposed plateau rule](docs/reviews/benchmark/README.md)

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

### Brian2

Brian2 simulates spiking neurons and their synapses. Our model places excitatory and inhibitory neurons in a fixed 3D volume, favors nearby connections, and lets spike timing change their strength. [Brian2 plasticity example](https://brian2.readthedocs.io/en/stable/examples/synapses.STDP.html)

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

In the model, nearby neurons are more likely to connect, and the timing of their spikes can change the strength of those connections. Adding neurons to the same volume gives each cell more potential neighbors. The resulting connections may help the culture distinguish the two patterns. The training protocol draws on DishBrain’s use of electrical feedback with living neuron cultures. [DishBrain study, Kagan et al. (2022)](https://doi.org/10.1016/j.neuron.2022.09.001)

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
| Pattern A stimulates input group A | Output group 1 records more spikes than output group 2 |
| Pattern B stimulates input group B | Output group 2 records more spikes than output group 1 |

The two output groups have equal size and are separate from the input electrodes. The assignment stays fixed within a run and swaps across seeds to balance any advantage from electrode placement.

#### Training trial

1. **Stimulate.** Present one input pattern.
2. **Score.** Count output spikes in a fixed window after the stimulus and before feedback. The group with more spikes sets the prediction. Error is the fraction of spikes outside the expected group. A tie counts as incorrect with error 0.5, and silence counts as incorrect with error 1.
3. **Apply feedback.** After a wrong answer, deliver bounded random pulses scaled to the error. After a correct answer, skip the pulses. Allow the same recovery time before each new trial.

### Controls

Compare neuron counts under the same feedback rule, with culture volume, electrode layout, and trial timing held fixed. The additional control runs help interpret the primary results.

| Training condition | Synaptic weights | Feedback pulses |
| --- | --- | --- |
| Primary | Adapt | Triggered by the current error |
| No feedback | Adapt | None |
| Replayed feedback | Adapt | Copied from a paired primary run |
| Frozen weights | Fixed | Triggered by the current error |

### Data collection and evaluation

The proposed experiment compares **100, 500, and 1,000 neurons** using five independent seeds per condition and the same maximum number of training repetitions. Each presentation of a training pattern counts as one repetition. Evaluation trials do not advance that count.

| Record | Data to collect |
| --- | --- |
| Each trial | Run ID, phase, training repetition count, simulated time, input pattern, spike count per output group, prediction, error, and pulses delivered |
| Each run | Seed, neuron count, condition, settings, software versions, hardware, simulated time, wall-clock time, and completion status |
| Network diagnostics | Synapse count, connections per neuron, firing rates, weight distributions, and rates of silence and ties |

Measure accuracy before training and after fixed numbers of repetitions using balanced evaluation trials with feedback off and weights frozen. The proposed protocol uses 48 training repetitions, evaluates every eight, and confirms stability over three consecutive checkpoint intervals. [Protocol awaiting approval](docs/reviews/benchmark/README.md#proposed-protocol-for-approval)

For each neuron count, report **accuracy at plateau** and **training repetitions to plateau** for each seed. If a run ends before accuracy stabilizes, report its final accuracy and mark the plateau as unreached.

> [!IMPORTANT]
> Adding neurons to the same volume also increases the expected number of connections per neuron. Interpret any density effect with the measured connectivity of each run.

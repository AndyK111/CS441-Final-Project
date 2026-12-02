# CL1 neural culture simulator

CS 441 final project · Andy Kempf and Dominick Hudson

Can a simulated neural culture learn to distinguish two electrical patterns when a wrong answer triggers a pulse? This project will test how neuron density affects accuracy, variation between runs, and training time.

> [!NOTE]
> **Project status:** Design and planning. Implementation starts with dependency and API checks. [Open issues](https://github.com/AndyK111/CS441-Final-Project/issues) · [Milestones](https://github.com/AndyK111/CS441-Final-Project/milestones)

## Implementation

The benchmark sends stimulation commands and reads spikes through the standard Cortical Labs CL1 interface.

```mermaid
flowchart TD
    app["Benchmark application"] <-->|"CL1 SDK"| bridge["Planned simulation bridge"]
    bridge -->|"Pulse commands"| stim["Virtual stimulation electrodes"]
    stim -->|"Current falls with distance"| net["Brian2 neural culture"]
    net -->|"Spikes"| probe["Cleo recording electrodes"]
    probe -->|"Channel and spike time"| bridge
    classDef api fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef electrode fill:#ccfbf1,stroke:#0f766e,color:#134e4a
    classDef culture fill:#ede9fe,stroke:#7c3aed,color:#3b0764
    class app,bridge api
    class stim,probe electrode
    class net culture
```

### Brian2

Brian2 simulates spiking neurons and their synapses. Our model will place excitatory and inhibitory neurons in a fixed 3D volume, favor connections between nearby cells, and let spike timing change the strength of existing connections. [Brian2 plasticity example](https://brian2.readthedocs.io/en/stable/examples/synapses.STDP.html)

### Cleo

Cleo models instruments around a Brian2 network. Its virtual probes will detect nearby spikes and report the electrode channel and time of each detection. [Cleo electrode models](https://cleosim.readthedocs.io/stable/reference/ephys.html)

### CL1 simulator

The Cortical Labs SDK lets a CL1 application run locally with synthetic data or recorded activity. It also accepts a custom data source that can respond to stimulation from the application. [CL1 simulator API](https://docs.corticallabs.com/cl/sim)

### Simulation bridge (planned)

The bridge must implement that data source. It must queue each pulse on the requested electrode, apply current to nearby neurons at the scheduled time, and advance Brian2 on the SDK clock. For each read, it must return Cleo’s spikes in time order, with each detection included exactly once.

## Project details

### Biological rationale

The DishBrain experiment used predictable and unpredictable electrical feedback with living neuron cultures. We propose that extra pulses after an error may disrupt the activity that produced it, while a correct response can persist without that disturbance. If the pulses change the order and timing of spikes between connected neurons, their synapses may strengthen or weaken through spike-timing-dependent plasticity. The experiment tests whether those changes improve later responses. [DishBrain study, Kagan et al. (2022)](https://doi.org/10.1016/j.neuron.2022.09.001)

### Hypotheses

| Question | Hypothesis | Null hypothesis |
| --- | --- | --- |
| Does feedback help? | Error-triggered pulses produce a larger gain in accuracy than the controls. | Error-triggered pulses confer no learning advantage. |
| Does density help? | More neurons in the same volume increase accuracy and reduce variation in mean error across runs. | Increasing density yields no systematic improvement in either measure. |

Denser cultures offer more possible connections. How that affects time to a stable level of accuracy is an open question.

### Relevance to AI

The task is binary classification. The program scores each answer using a fixed rule. The network can learn only through changes at its own synapses. This tests whether local learning and feedback can improve a classifier’s decisions over repeated trials.

### Training trial

1. **Stimulate.** Present pattern A or B in random order. Both patterns occur equally often and deliver the same energy.
2. **Score.** Count spikes in two output electrode groups during a fixed response window. The group with more spikes sets the prediction. Ties and silence count as errors.
3. **Apply feedback.** After a wrong answer, deliver bounded random pulses scaled to the error. After a correct answer, skip the pulses. Allow the same recovery time before each new trial.

### Controls

| Training condition | Synaptic weights | Feedback pulses |
| --- | --- | --- |
| Primary | Adapt | Triggered by the current error |
| No feedback | Adapt | None |
| Replayed feedback | Adapt | Copied from a paired primary run |
| Frozen weights | Fixed | Triggered by the current error |

### Data collection and evaluation

The proposed experiment compares **100, 500, and 1,000 neurons** across five independent seeds per condition, with equal simulated training time. A pilot will check runtime and stability before the team sets the final run sizes.

| Record | Data to collect |
| --- | --- |
| Each trial | Run ID, phase, simulated time, input pattern, spike count per output group, prediction, error, and pulses delivered |
| Each run | Seed, neuron count, condition, settings, software versions, hardware, simulated time, wall-clock time, and completion status |
| Network diagnostics | Synapse count, connections per neuron, firing rates, weight distributions, and rates of silence and ties |

Measure accuracy before training and at checkpoints with feedback off and weights frozen. Compare final minus baseline accuracy, the spread of mean error across seeds, and simulated time to plateau. Define the plateau rule before analysis and flag runs that never reach it.

> [!IMPORTANT]
> Adding neurons to the same volume also increases the expected number of connections per neuron. Interpret any density effect with the measured connectivity of each run.

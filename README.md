# CL1 neural culture simulator

CS 441 final project · Andy Kempf and Dominick Hudson

How does neuron count affect the accuracy of a simulated neural culture and the number of training repetitions it takes for accuracy to stabilize? We will train cultures of different sizes to distinguish the same two electrical patterns.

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

In the model, nearby neurons are more likely to connect, and the timing of their spikes can change the strength of those connections. Adding neurons to the same volume gives each cell more potential neighbors. The resulting connections may help the culture distinguish the two patterns. The training protocol draws on DishBrain’s use of electrical feedback with living neuron cultures. [DishBrain study, Kagan et al. (2022)](https://doi.org/10.1016/j.neuron.2022.09.001)

### Hypotheses

| Outcome | Expected relationship with neuron count | Null hypothesis |
| --- | --- | --- |
| Accuracy at plateau | Cultures with more neurons will classify a larger fraction of patterns correctly. | Plateau accuracy has no systematic relationship with neuron count. |
| Training repetitions to plateau | Open question. Larger cultures could settle in fewer or more repetitions. | Repetitions to plateau have no systematic relationship with neuron count. |

### Relevance to AI

The culture acts as a binary classifier. Comparing neuron counts shows how model size relates to classification accuracy and how many training examples the classifier needs to reach stable performance.

### Training trial

1. **Stimulate.** Present pattern A or B in random order. Both patterns occur equally often and deliver the same energy.
2. **Score.** Count spikes in two output electrode groups during a fixed response window. The group with more spikes sets the prediction. Ties and silence count as errors.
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

Measure accuracy before training and after fixed numbers of repetitions using balanced evaluation trials with feedback off and weights frozen. Define the plateau tolerance and required number of consecutive stable checkpoints before the full runs.

For each neuron count, report **accuracy at plateau** and **training repetitions to plateau** for each seed. If a run ends before accuracy stabilizes, report its final accuracy and mark the plateau as unreached.

> [!IMPORTANT]
> Adding neurons to the same volume also increases the expected number of connections per neuron. Interpret any density effect with the measured connectivity of each run.

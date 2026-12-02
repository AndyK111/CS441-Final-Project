# CL1 neural culture simulator

CS 441 final project · Andy Kempf and Dominick Hudson

Can a simulated neural culture learn to distinguish two electrical patterns when a wrong answer triggers a pulse? This project will test how neuron density affects accuracy, variation between runs, and training time.

> [!NOTE]
> **Project status:** Design and planning. Implementation starts with dependency and API checks. [Open issues](https://github.com/AndyK111/CS441-Final-Project/issues) · [Milestones](https://github.com/AndyK111/CS441-Final-Project/milestones)

## Simulator design

The benchmark sends stimulation commands and reads spikes through the standard Cortical Labs CL1 interface.

```mermaid
flowchart TD
    app["Benchmark application"] <-->|"CL1 SDK"| bridge["Custom simulator data source"]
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

Brian2 models excitatory and inhibitory neurons in a fixed 3D volume. Nearby neurons are more likely to connect. During training, spike timing can strengthen or weaken existing connections within set bounds.

## Experiment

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

### Measurement

The proposed experiment compares **100, 500, and 1,000 neurons** across five independent seeds per condition, with equal simulated training time. A pilot will check runtime and stability before the team sets the final run sizes.

Measure accuracy before training and at checkpoints with feedback off and weights frozen. Report accuracy gain, variation in mean error across seeds, and simulated time to plateau. Flag runs that never reach a plateau.

> [!IMPORTANT]
> Adding neurons to the same volume also increases the expected number of connections per neuron. Interpret any density effect with the measured connectivity of each run.

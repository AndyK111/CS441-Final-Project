# Learning to steer with spiking synapses

A simulated neural circuit practices moving toward a target. Each motor electrode always votes for the same direction. The quantity that changes with experience is the strength of the connections from sensory neurons to motor neurons.

## Watch the learning test

```sh
uv run --locked python -m cl1_sim watch --continuous
```

Click **Start**. Watch each of the 256 practice moves from the origin. The orange cross marks that trial’s target, the teal segment shows the recorded movement, and the status line shows its signed feedback. The unassisted score is measured before practice and after each block of 64 trials. Drag **Speed** left to slow down either phase. Once practice ends, the teal cursor follows the orange target using sensory input alone. The bars show measured motor spikes. Use `--condition frozen` to disable weight changes or `--condition reversed` to reward movement away from the target.

## What the network learns

1. **Start with weak connections.** The [model](src/cl1_sim/simulation.py) has 16 sensory cells. The remaining cells sit near the 16 motor contacts. Every sensory cell connects to every motor cell with a small random weight. The fixed motor readout sums the directional votes of recorded spikes.
2. **Explore a movement.** In [practice_movements](src/cl1_sim/experiment/tracking.py), each trial starts at the origin with a stationary target. A pulse identifies the target bearing. A second pulse stimulates one motor contact to encourage exploration. The schedule tries all 256 cue and probe combinations in shuffled order. The environment measures the movement produced by the spikes.
3. **Update active synapses.** A motor spike within eight milliseconds of a synaptic input tags that connection. The next feedback pulse carries one signed number proportional to progress toward the target. Positive feedback strengthens recently tagged connections and negative feedback weakens them. Untagged connections retain their weights.
4. **Test without help.** Between practice blocks, the circuit receives each sensory cue once. The score counts movements within 22.5° of the target. After practice, the cursor starts at the origin and tracks an orbit it never practiced. All motor probes and weight updates end before tracking begins.

This is an engineered reinforcement-learning circuit. Channel 27 represents a model-wide reward signal, and the simulator supplies exploratory motor stimulation during practice. The result applies to this learning rule and structured wiring. Learning through unpredictable electrical stimulation alone remains an open question for this model.

## Record and compare runs

```sh
uv run --locked python -m cl1_sim run specs/tracking-demo.toml --output runs/learned
uv run --locked python -m cl1_sim report runs/learned --output runs/learned/report
uv run --locked pytest -q
```

The batch command runs matched plastic, frozen and reversed-feedback conditions. Open **learning.png** for the practice curve and **tracking.png** for the orbit and tracking error. **practice.csv** includes every checkpoint. **tracking-summary.csv** gives each culture’s mean distance in arena units. A cursor parked at the origin scores 0.650 on the default orbit.

The [demo specification](specs/tracking-demo.toml) sets neuron count, seed, electrode pitch and orbit. The minimum is 32 cells. [Electrode addresses](src/cl1_sim/electrodes.py) define cue and motor channels. The [CL1 SDK adapter](src/cl1_sim/sdk.py) routes pulses into Brian2 and returns Cleo’s spike detections. Earlier classification measurements are available in [the research dataset](data/neuron-count-v1).

## Measured learning

Nine runs used 100 neurons, seeds 2–4, and two 96-tick laps per evaluation. All three cultures started at 0/16 unassisted bearings correct.

| Training condition | Final bearings correct by seed | Mean tracking distance |
| --- | --- | ---: |
| Reward movement toward the target | 11, 14, 13 out of 16 | 0.045 |
| Freeze all synaptic weights | 0, 0, 0 out of 16 | 0.649 |
| Reward movement away from the target | 0, 0, 0 out of 16 | 1.378 |

Each distance averages the three culture means. The [checkpoint scores](docs/reviews/synaptic-steering/practice.csv) include intermediate declines as well as gains. The [tracking results](docs/reviews/synaptic-steering/tracking-summary.csv) give each seed and condition separately. To reproduce the comparison, set `seeds = [2, 3, 4]` in a copy of the demo specification.

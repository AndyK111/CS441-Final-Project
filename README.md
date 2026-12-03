# A cursor that learns while it tracks

```sh
uv run --locked python -m cl1_sim watch
```

Click **Start**. The orange target immediately begins its orbit. The teal cursor starts at the center with weak synapses. Its position and weights carry over from one tick and lap to the next until you click **Stop**. **Run again** starts a fresh seeded culture. The motor bars, signed feedback and distance plot update live. Use **Speed** to change the pace or uncheck **Continuous** to stop at the specification’s tick limit.

## Culture geometry

The simulated culture is a flat disk centered on the electrode array. The reference hardware chamber is 19 mm across. A centered 8 × 8 address grid has 59 active contacts and 200 µm spacing. The physical contacts are 30 µm across. The model calculates stimulation and recording distance from each contact center. [Documented CL1 array](https://huggingface.co/datasets/reply-area42/cl1-reply-unimi-v3) · [Manufacturer drawing](https://www.multichannelsystems.com/sites/multichannelsystems.com/files/documents/data_sheets/Standard_60MEA_Layout.pdf)

Set `density_per_mm2` and `neuron_counts` in the TOML file. Disk area in mm² equals neuron count divided by density. At 1,000 cells/mm², 10,000 cells occupy 10 mm² (3.57 mm diameter). The electrode grid stays 1.4 mm wide. Small disks can leave outer electrodes uncovered. The simulated disk can also grow beyond the reference chamber. Omitting density reproduces the original 19 mm disk. Each sensory contact is assigned the nearest available cell for the tracking circuit. A pulse can produce little or no response when cells are far from the contact. Batch results report density in cells/mm². Add `"layout"` to `record` to export cell and contact positions in µm.

## One feedback loop

[iterate_tracking_ticks](src/cl1_sim/experiment/tracking.py) runs the same loop for the viewer and the batch experiment.

1. Every 40 simulated milliseconds, the current target bearing selects one sensory electrode. Close to the target the cue falls silent.
2. All 59 active contacts have an assigned role: 16 sensory, 42 motor and one reinforcement. The 42 motor contacts form 16 directional groups of two or three. An exploratory pulse goes to every contact in the chosen group. Cleo records spikes across the groups. Each spike votes for its contact’s fixed direction. The vector sum moves the cursor. Random motor probes encourage exploration early on, falling from 80% toward an 8% floor. The viewer marks probe ticks.
3. The environment measures how much **that move** changed the distance to the target, holding the target fixed for the comparison. It divides the improvement by the maximum step length and rounds to tenths. The resulting signed feedback is displayed immediately and delivered at the start of the next tick.
4. In [the Brian2 circuit](src/cl1_sim/simulation.py), a motor spike shortly after a sensory spike tags their synapse. Positive feedback strengthens recently tagged connections. Negative feedback weakens them. The target advances, and the same circuit takes the next step.

Channel 27 represents a global reinforcement signal in this model. Exploration is supplied by the simulator. This experiment tests online reward-driven learning in a structured sensory-to-motor circuit. Learning through unpredictable stimulation alone remains an open question.

## Compare conditions

```sh
uv run --locked python -m cl1_sim run specs/tracking-demo.toml --output runs/online
uv run --locked python -m cl1_sim report runs/online --output runs/online/report
uv run --locked pytest -q
```

Each batch run lasts the specified number of ticks. Compare normal feedback (`plastic`), disabled weight updates (`frozen`), and opposite feedback polarity (`reversed`). Open **tracking.png** for the paths and distance curves. **tracking.csv** includes the exploratory heading index when a probe was used and the signed feedback earned on each move. A cursor parked at the origin scores a mean distance of 0.650 on the default orbit. Per-lap distance can rise as well as fall during learning.

The [tracking specification](specs/tracking-demo.toml) controls the orbit and the culture. Earlier [separate-practice measurements](docs/reviews/synaptic-steering) and [classification results](data/neuron-count-v1) came from different protocols.

### Historical eight-lap check with contact-centered cells

Mean distance in arena units, rounded to two decimals. Each run started with weak weights and kept one culture and one cursor for 768 ticks (96 per lap).

| Seed | Weight updates | Laps 1–4 | Laps 5–8 |
| ---: | --- | ---: | ---: |
| 2 | Enabled | 0.39 | 0.31 |
| 2 | Frozen | 0.69 | 0.77 |
| 3 | Enabled | 0.26 | 0.19 |
| 3 | Frozen | 0.86 | 0.97 |

These measurements used the earlier contact-centered geometry for two 100-neuron layouts at 1,000 neurons/mm² and 40 µm pitch. Seed 2’s last lap averaged 0.46 after a preceding lap at 0.19.

# Gate 2 review — culture geometry and connectivity

**Decision for issue #6:** approve the culture dimensions, cell mix and distance rule below as starting assumptions for the neural dynamics work. Issues #4 and #5 are implemented in this PR. Human approval is pending.

## Proposed model

| Setting | Implementation |
| --- | --- |
| Volume | Uniform random placement in a 1,000 × 1,000 × 100 µm box (0.1 mm³). All sizes use the same box. Coordinates are stationary; the origin is a corner of the box. |
| Population | 80% excitatory and 20% inhibitory, rounded to whole cells and shuffled. All cells start at −65 mV. |
| Wiring | For each ordered pair of different neurons, Brian2 draws a connection with probability `0.4 × exp(−d² / (2 × 150²))`, with distance d in µm. The reverse direction gets its own draw. |
| Initial synapses | Excitatory sources add 0.5 mV and inhibitory sources subtract 0.5 mV, each after 1 ms. These are provisional values for checking signed transmission and can be revisited when firing dynamics are tested. |
| Reproducibility | Placement/type seeds 0–4, paired with connectivity seeds 100–104, repeated at each neuron count. The generator takes coordinates and a seed; benchmark patterns and electrode labels play no part in wiring. |

These dimensions and electrical parameters are modeling assumptions. Calibration against a physical CL1 culture remains outside this review.

## Measured scaling

Means below are across five graphs per size. Potential edges count all ordered pairs except self-pairs. Outgoing degree is the number of targets of one neuron.

| Neurons | Potential edges | Mean realized synapses | Mean outgoing degree |
| ---: | ---: | ---: | ---: |
| 100 | 9,900 | 414.2 | 4.14 |
| 500 | 249,500 | 10,519.8 | 21.04 |
| 1,000 | 999,000 | 42,086.2 | 42.09 |

Adding neurons increases the number of neighbors within reach. The 100-neuron graphs had some cells with zero outgoing connections. That matters for the next activity checks. These measurements describe wiring only; accuracy and training repetitions require the later benchmark.

![Seeded culture in three dimensions and distributions of outgoing connections](culture-and-degree.png)

The left panel shows all 411 directed connections of the 100-neuron reference graph as lines. Depth is enlarged for legibility. The right panel gives the degree distribution for one graph at each size. [All 15 measured graphs](density.csv)

## Implementation and verification

- [Geometry](../../../src/cl1_sim/culture/geometry.py) returns coordinates in µm and a cell-type mask indexed by neuron ID. The initializer attaches coordinates with Cleo and writes the group's voltage and type flag.
- [Connectivity](../../../src/cl1_sim/culture/connectivity.py) returns native Brian2 synapses. Source and target indices, signed weights and delays are available to the dynamics implementation.
- [Geometry tests](../../../tests/test_culture_geometry.py) and [connectivity tests](../../../tests/test_culture_connectivity.py) check seed repeatability, bounds, spatial bias, self-edge exclusion, cell types, initial state, weights, delays and empty graphs.

From the repository root:

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python scripts/measure_culture_connectivity.py
```

Verified on Apple Silicon macOS with Python 3.13.18, Brian2 2.11.0 and Cleo 0.20.1. The suite passed all six tests. The measurement command regenerates the CSV and figure using a silent group to inspect the structural graph.

Record explicit approval or requested changes on the review PR or [issue #6](https://github.com/AndyK111/CS441-Final-Project/issues/6).

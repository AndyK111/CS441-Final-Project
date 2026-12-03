# Gate 7 review — experiment execution and dataset

**Decision requested in [#23](https://github.com/AndyK111/CS441-Final-Project/issues/23)**. Accept the recorded 60-run dataset for analysis of accuracy at plateau and training repetitions to plateau. The grid and trial protocol were approved in [PR #36](https://github.com/AndyK111/CS441-Final-Project/pull/36). [Run manifest](../../../data/neuron-count-v1/runs.csv) · [Checkpoint counts](../../../data/neuron-count-v1/checkpoints.csv)

## Coverage

| Neurons | Seeds | Primary | No feedback | Replayed feedback | Frozen weights | Frozen evaluations |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 2–6 | 5 | 5 | 5 | 5 | 140 |
| 500 | 2–6 | 5 | 5 | 5 | 5 | 140 |
| 1,000 | 2–6 | 5 | 5 | 5 | 5 | 140 |
| **Total** | | **15** | **15** | **15** | **15** | **420** |

Each run reached **48 training repetitions**. The seven frozen evaluations occurred at repetitions 0, 8, 16, 24, 32, 40 and 48. Each evaluation had 10 presentations per input pattern. This yielded 2,880 training and 8,400 evaluation presentations. The training clock advanced 1.92 simulated seconds per run. The seven isolated evaluations used another 5.60 simulated seconds. [Machine-readable coverage](../../../data/neuron-count-v1/coverage.json)

## Verification

- **Scoring and timing.** The auditor recomputed all 11,280 scores from raw electrode events in the approved response window, checked trial counters and timestamps, and verified input dose and feedback timing.
- **Controls.** Within each size and seed, all four conditions had matching initial geometry, connectivity diagnostics, stimulus orders and baseline observations. Replay received the paired primary pulse exposures shifted by one trial. All 420 evaluations had feedback disabled and identical weight hashes before and after. The 15 fixed-weight controls retained their initial weight hashes at every training checkpoint.
- **Reproduction.** A separate 500-neuron, seed-2 primary execution reproduced all 203 immutable ledger records. Its fingerprint matched across the raw spikes, committed pulses, scores, RNG diagnostics and model checkpoints. The independent ledger is inside the 500-neuron archive under `reproduction/` and is excluded from the 60-run totals.
- **Exceptions.** All planned cells completed on the first attempt. The worker logs contain no reported failures or timing shifts, and the audit found no protocol deviation. Silent trials and tied responses retain separate flags. Across 8,400 evaluation trials, 5,036 were silent on the output electrodes and 460 had a nonsilent tie. All 20 trials were silent at 162 of 420 checkpoints. A low or stable score remains a valid observation under the approved protocol.

## Execution

| Item | Recorded value |
| --- | --- |
| Simulator | [Approved model and benchmark](https://github.com/AndyK111/CS441-Final-Project/tree/b83cbbf75b1263f21b1cf1ffefa8cb481c8c2dfa) |
| Host | Apple M5 Pro, 18 CPU cores, 24 GiB RAM, macOS 27.0.1 (26A434) |
| Software | Python 3.13.18, Brian2 2.11.0, Cleo 0.20.1, CL SDK 1.0.0 |
| Scheduling | Up to ten independent size/seed workers. Within a pair, the four conditions ran in order. The independent reproduction ran separately. |
| Matrix elapsed | 15 min 27 s from first worker launch to last successful exit |
| Sum of run wall times | 2 h 5 min 44 s across the 60 cells, including SDK startup and checkpoint replay |
| Tests | 36 passed in the locked environment. Rebuilding from the distributed ledgers reproduced all seven package checksums. |

![Seed-two geometry and first four primary training trials at all three neuron counts](../../../data/neuron-count-v1/geometry-and-spikes.png)

Each column uses the same 1 mm square and the same 160 ms interval. In the upper row, squares indicate inputs and diamonds indicate outputs. Teal marks group A and orange marks group B. Each dot in the lower row is an SDK electrode detection. Vertical lines separate the four trials.

## Raw data

Download the archive for [100 neurons](../../../data/neuron-count-v1/neurons-100.zip), [500 neurons](../../../data/neuron-count-v1/neurons-500.zip) or [1,000 neurons](../../../data/neuron-count-v1/neurons-1000.zip). Each archive preserves 20 original SQLite ledgers and five worker logs. The manifest lists the archive member and SHA-256 for each run. The `status` table records the settings and execution environment. The `records` table holds the protocol, raw training and evaluation trials, geometry, degree, weight histograms and checkpoint diagnostics.

Verify the package from the repository root.

```sh
(cd data/neuron-count-v1 && shasum -a 256 -c SHA256SUMS)
```

Rebuild the review tables from the **saved measurements** in an empty destination.

```sh
uv sync --locked
mkdir -p /tmp/cl1-recorded
for archive in data/neuron-count-v1/neurons-*.zip; do
  unzip -oq "$archive" -d /tmp/cl1-recorded
done
uv run --locked python scripts/collect_experiment_dataset.py \
  /tmp/cl1-recorded /tmp/cl1-recorded/reproduction /tmp/cl1-dataset-review
```

To **rerun the simulations**, use `uv run --locked python scripts/run_approved_matrix.py --output /tmp/cl1-fresh`. It uses one worker by default. The original matrix used `--workers 10`. The independent check used `python -m cl1_sim.benchmark.run --neurons 500 --seeds 2 --conditions primary --repetitions 48 --interval 8 --evaluation-trials 20 --output /tmp/cl1-repeat` in the same locked environment. [Runner](../../../scripts/run_approved_matrix.py) · [Record checks](../../../src/cl1_sim/records/dataset.py) · [Dataset exporter](../../../scripts/collect_experiment_dataset.py)

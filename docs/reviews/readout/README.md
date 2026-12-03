# Fixed-density readout pilot

**Result.** All 15 cultures completed calibration. None met the two-sided readout criterion. The runner recorded all failures and started zero training trials. This pilot supplies calibration data only. [Results by size and seed](pilot.csv)

| Neurons | Culture width | Correct A probes | Correct B probes | Cultures passing both sides |
| ---: | ---: | ---: | ---: | ---: |
| 100 | 316.2 µm | 24 / 50 | 23 / 50 | 0 / 5 |
| 500 | 707.1 µm | 18 / 50 | 23 / 50 | 0 / 5 |
| 1,000 | 1,000 µm | 21 / 50 | 9 / 50 | 0 / 5 |

## Geometry

The square culture has a depth of 100 µm and a density of 10,000 cells/mm³. Its side length in µm is `1000 × sqrt(neurons / 1000)`. The revised model uses a centered 8 × 8 array at 40 µm pitch, spanning 280 µm at every size. Brian2 stimulation and Cleo recording use identical coordinates. Output A uses channels 11 and 12, and output B uses 51 and 52. The two sides are 200 µm apart. These are simulator settings. Physical CL1 electrode dimensions require separate verification.

## Calibration and scoring

1. Open a separate culture with the run’s seeds and plasticity disabled. Let it settle for 100 ms. Measure resting spikes on both output pairs for 400 ms, equivalent to twenty 20 ms response windows.
2. Deliver ten probes to each physical output pair in balanced, shuffled order. Apply the standard biphasic pulse directly to the selected pair. Count the first 20 ms from the probe request, including the immediate evoked response. Allow another 20 ms for recovery.
3. Subtract each pair’s mean resting count from its observed count. Clip each result at zero. The larger excess count wins. Equal excess counts yield no choice. Record raw silence separately.
4. Require at least eight correct probes out of ten **on each side**. This pilot threshold was selected before collecting the probe results. Record the resting counts, probe outcomes and pulse addresses in the run ledger.
5. For a passing culture, open a fresh copy with the original seeds. Use the frozen readout for training, evaluation and checkpoint replay. Task trials retain the response window from 2 to 22 ms after trial start. Feedback contacts and timing follow the original benchmark.

The direct probe tests the path from a requested pulse through the neurons to the decoded output. Failure can arise at stimulation, propagation or recording. To localize it, compare spikes from neurons near each output against simultaneous Cleo detections after the same probes. A subsequent design should be checked on fresh seeds. Per-size pass rates belong alongside any future learning results.

## Reproduce

```sh
uv run --locked python -m cl1_sim.benchmark.run --protocol constant-density-v2 --output runs/readout-review --neurons 100 500 1000 --seeds 2 3 4 5 6 --conditions primary --repetitions 4 --interval 2 --evaluation-trials 4
```

Each run writes a SQLite ledger. The `calibration` record contains the individual probes. The `status` table distinguishes a completed training run from a failed calibration. Repeating the same command reuses terminal outcomes.

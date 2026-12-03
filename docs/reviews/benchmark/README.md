# Gate 6 review — benchmark and training protocol

**Decision requested in [#19](https://github.com/AndyK111/CS441-Final-Project/issues/19)**. Approve the decoder, feedback controls, training budget and plateau definition below before running the neuron-count experiment. The pilot exercised the full training loop. Sparse activity on the output electrodes is the main risk to interpreting a plateau.

## Pilot result

Eight runs used **500 neurons**, two culture seeds, four conditions and eight training repetitions. Each run had eight balanced frozen trials at repetitions 0, 4 and 8. The table shows correct classifications out of eight.

| Training condition | Seed 0 at 0 → 4 → 8 repetitions | Seed 1 at 0 → 4 → 8 repetitions | Feedback pulses delivered, seeds 0 / 1 |
| --- | --- | --- | --- |
| Error-dependent | 0 → 0 → 0 | 5 → 2 → 4 | 22 / 18 |
| No feedback | 0 → 0 → 0 | 5 → 6 → 2 | 0 / 0 |
| Replayed exposure | 0 → 2 → 0 | 5 → 6 → 5 | 22 / 18 |
| Frozen training weights | 0 → 0 → 0 | 5 → 5 → 1 | 28 / 24 |

**Silence matters.** At the last primary evaluation, seed 0 was silent on all eight trials. Seed 1 was silent on three, tied on one and correct on four. At baseline the two seeds already differed by 5/8. Each seed changes both culture placement and target mapping, so these two runs cannot separate those effects. A stable score near zero can satisfy the plateau rule. Report silence, ties and initial accuracy alongside every plateau. [Checkpoint counts](checkpoints.csv)

![Seed-zero culture, electrode raster and accuracy by condition for both seeds](pilot.png)

## Proposed protocol for approval

| Decision | Proposed setting |
| --- | --- |
| Grid | 100, 500 and 1,000 neurons, four conditions, five fresh seeds (2–6) shared across all sizes and conditions. Total 60 runs. Even seeds use the direct mapping, odd seeds reverse it. |
| Training budget | 48 pattern presentations per run. One training pattern adds one repetition. Complete the same budget for every run, including runs that plateau early. |
| Evaluation | At baseline and every eight repetitions, score 20 balanced, freshly ordered trials with feedback and plasticity disabled. One correct trial changes checkpoint accuracy by five percentage points. |
| Stability | Find the first four successive checkpoint accuracies whose maximum minus minimum is at most five percentage points (at most one correct trial difference). This covers three consecutive stable intervals. Baseline is eligible. |
| Training time | Use the repetition count of the **fourth** checkpoint in that first stable window. With checkpoints eight repetitions apart, the earliest confirmed plateau is repetition 24. |
| Accuracy at plateau | Mean of the four frozen checkpoint accuracies in the qualifying window. Otherwise record “plateau unreached” and report final accuracy separately. |
| Evidence for learning | Report each seed and compare against its baseline and paired controls. The plateau records consistency at any level of accuracy. |

The pilot had only two checkpoint intervals. It cannot determine repetitions to plateau or the effect of neuron count. The full sweep awaits approval.

## One trial

| SDK frames from trial start | Operation |
| --- | --- |
| 2–12 | Stimulate both contacts in the selected pattern at frame 2. Each contact receives +1 µA for 200 µs then −1 µA for 200 µs. Inputs A and B have equal pulse counts and charge. |
| 50–549 | Count only spikes on the output contacts. Each frame is 40 µs. The 20 ms response window opens 1.52 ms after the stimulus ends. |
| 550 | Score the larger output group. Error is the fraction of output spikes on the wrong group. A nonzero tie is incorrect with error 0.5. Silence is incorrect with error 1. |
| 552–562 | On an error, choose `ceil(4 × error)` distinct feedback contacts uniformly without replacement. Deliver the same balanced waveform on each. Correct primary trials receive zero pulses. |
| Until 1,000 | Finish the fixed 40 ms trial before presenting the next pattern. Every condition has the same observation and recovery windows. |

| Role | SDK channel IDs |
| --- | --- |
| Inputs A / B | 18, 21 / 42, 45 |
| Outputs A / B | 26, 29 / 34, 37 |
| Feedback pool | 10, 13, 17, 22, 41, 46, 50, 53 |

The replay control takes the paired primary run's delivered schedule and shifts it forward by one training trial, wrapping the last exposure to the first. The shift preserves channel, pulse count, amplitude, width and within-trial timing. Current correctness never enters the replay decision. An independent generator chooses feedback contacts. Trial order, culture initialization and evaluation order are paired across conditions.

## Checkpoint and resume

A checkpoint consists of the seeded configuration, cumulative training count and exact SDK trial log. To restore it, a fresh SDK producer replays the training prefix with the original read boundaries and committed disturbances. It checks every public spike, pulse and score. Producer-side diagnostics independently compare the neural clock, cell and synapse state fingerprints, weights and Cleo RNG state. The decoder reads only public SDK events.

Evaluation freezes the restored culture at the checkpoint. Every evaluation in the pilot started and ended with identical weight hashes. Training resumes by restoring the pre-evaluation prefix. The frozen control also retained the initial weight hash at every training checkpoint. Reconstructing longer prefixes costs additional wall time.

Each run directory contains a SQLite ledger. The `status` table holds the settings, environment, wall time and completion state. The `records` table maps an immutable key to a JSON value. Keys prefixed with `train/` or `eval/` include the cumulative repetition count and raw channel events. Keys prefixed with `state/` and `frozen/` hold checkpoint diagnostics. Restart the same sweep to validate and extend an interrupted run. Completed configurations are skipped. [Raw trials](trials.jsonl) · [Run metadata, weights and firing rates](runs.json) · [Seeded geometry and degree](geometry.csv)

## Reproduce and review

```sh
uv sync --locked
uv run --locked pytest -q
uv run --locked python -m cl1_sim.benchmark.run --output /tmp/cl1-pilot --seeds 0 1
uv run --locked python scripts/export_benchmark_pilot.py /tmp/cl1-pilot /tmp/cl1-pilot-report
```

The locked suite passed **34 tests**. The eight runs recorded 256 presentations in 98 seconds of cumulative wall time. A second execution from fresh ledgers reproduced every checkpoint score. The resume regression interrupted a two-size, two-seed grid and verified immutable records after restart. The public SDK integration test covered baseline, training, frozen evaluation, restore and resumed training.

| Issue | Review entry point |
| --- | --- |
| [#16](https://github.com/AndyK111/CS441-Final-Project/issues/16) | [Balanced patterns and scoring](../../../src/cl1_sim/benchmark/task.py) |
| [#17](https://github.com/AndyK111/CS441-Final-Project/issues/17) | [Stimulation, score window and pulse log](../../../src/cl1_sim/benchmark/trial.py) |
| [#20](https://github.com/AndyK111/CS441-Final-Project/issues/20) | [Sweep and run ledger](../../../src/cl1_sim/records/sweep.py) |
| [#18](https://github.com/AndyK111/CS441-Final-Project/issues/18) | [Training loop](../../../src/cl1_sim/benchmark/training.py) · [Producer freeze and diagnostics](../../../src/cl1_sim/bridge/checkpoint.py) |
| [#21](https://github.com/AndyK111/CS441-Final-Project/issues/21) | [Paired controls](../../../src/cl1_sim/benchmark/controls.py) · [Pilot exporter](../../../scripts/export_benchmark_pilot.py) |

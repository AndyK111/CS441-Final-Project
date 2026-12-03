# Environment and API review

**Decision requested in [issue #3](https://github.com/AndyK111/CS441-Final-Project/issues/3):** Is the pinned environment suitable for building the simulated culture and SDK clock adapter?

## Evidence

The environment and package layout merged in [PR #29](https://github.com/AndyK111/CS441-Final-Project/pull/29/files). The runnable checks and interface notes merged in [PR #30](https://github.com/AndyK111/CS441-Final-Project/pull/30/files). Both prerequisite issues are closed.

The following commands ran on Apple Silicon macOS at commit `5f1e9df`, using Python 3.13.18, Brian2 2.11.0, Cleo 0.20.1, and CL SDK 1.0.0.

| Command | Observed result |
| --- | --- |
| `uv sync --locked` | Resolved the existing lock and checked the installed environment. |
| `uv run --locked pytest -q` | One import smoke test passed. |
| `uv run --locked python -m examples.interfaces.brian_spike` | Neuron 0 fired once at 0.9 ms. |
| `uv run --locked python -m examples.interfaces.cleo_recording` | Both contacts were silent at baseline. After direct current injection, the near contact detected one spike at 2.9 ms and the far contact detected zero. |
| `uv run --locked python -m examples.interfaces.cl1_round_trip` | The client sent a pulse on channel 8 at frame 5682 and received the synthetic spike at frame 6182. Adjacent reads counted it once. |

## Assumptions for approval

- Register an importable SDK source and initialize its live state inside the producer process.
- Use the 25 kHz frame clock (40 µs per frame). Include the first frame and exclude the end frame of each read.
- Use timestamped electrode spikes for the initial interface. The verified Cleo path applies current directly to a neuron. The verified SDK source generates a synthetic echo. Spatial electrical coupling and the full SDK-to-culture path still require implementation and integration tests.

Record the reviewer's explicit approval or requested changes on the PR or issue before closing the gate. [Interface signatures and runnable examples](../../examples/interfaces/README.md)

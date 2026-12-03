"""Execute the approved 60-run CL1 matrix and retain a log for each size and seed."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from itertools import product
from pathlib import Path


def run_paired_conditions(pair: tuple[int, int], output: Path) -> int:
    """Run the four controls in dependency order in their own SDK process.

    @param pair: Neuron count and paired seed.
    @type pair: tuple[int, int]
    @param output: Ledger and subprocess log directory.
    @type output: Path
    @return: Exit status of the benchmark worker.
    @rtype: int
    """
    neurons, seed = pair
    command: list[str] = [
        sys.executable, "-m", "cl1_sim.benchmark.run",
        "--output", str(output), "--neurons", str(neurons), "--seeds", str(seed),
        "--repetitions", "48", "--interval", "8", "--evaluation-trials", "20",
    ]
    path: Path = output / "logs" / f"n{neurons}-s{seed}.log"
    with path.open("a", encoding="utf-8", buffering=1) as log:
        print(f"START {datetime.now(UTC).isoformat()} {' '.join(command)}", file=log)
        environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1")
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=environment, check=False)
        print(f"EXIT {datetime.now(UTC).isoformat()} {result.returncode}", file=log)
    return result.returncode


def main() -> None:
    """Run independent culture pairs concurrently and propagate any incomplete worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    output = args.output.resolve()
    (output / "logs").mkdir(parents=True, exist_ok=True)
    pairs = product((1000, 500, 100), range(2, 7))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        statuses = list(pool.map(partial(run_paired_conditions, output=output), pairs))
    raise SystemExit(int(any(statuses)))


if __name__ == "__main__":
    main()

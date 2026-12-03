"""Run or resume a paired neuron-count sweep through the public SDK."""

import argparse
from pathlib import Path

from cl1_sim.benchmark.controls import CONDITIONS, run_control_condition
from cl1_sim.records.sweep import run_sweep
from cl1_sim.electrodes.layout import DENSITY_PROTOCOL


def main() -> None:
    """Parse the sweep dimensions and run the selected conditions in dependency order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--neurons", type=int, nargs="+", default=[500])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--conditions", choices=CONDITIONS, nargs="+", default=list(CONDITIONS))
    parser.add_argument("--repetitions", type=int, default=8)
    parser.add_argument("--interval", type=int, default=4)
    parser.add_argument("--evaluation-trials", type=int, default=8)
    parser.add_argument("--protocol", choices=("binary-v1", DENSITY_PROTOCOL), default="binary-v1")
    args = parser.parse_args()
    run_sweep(
        args.output,
        args.neurons,
        args.seeds,
        [name for name in CONDITIONS if name in args.conditions],
        args.repetitions,
        args.interval,
        args.evaluation_trials,
        run_control_condition,
        protocol=args.protocol,
    )


if __name__ == "__main__":
    main()

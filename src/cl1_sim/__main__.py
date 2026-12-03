"""Run a test specification or export reports from its saved measurements."""

import argparse
from pathlib import Path


def main() -> None:
    """Dispatch the run and report commands to their separate functional units."""
    parser = argparse.ArgumentParser(prog="python -m cl1_sim", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Execute a TOML test specification.")
    run.add_argument("specification", type=Path)
    run.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report", help="Export CSV tables and PNG graphs from saved results.")
    report.add_argument("results", type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        from cl1_sim.experiment.run import run_experiment

        run_experiment(args.specification, args.output)
    else:
        from cl1_sim.reports import export_reports

        export_reports(args.results, args.output)


if __name__ == "__main__":
    main()

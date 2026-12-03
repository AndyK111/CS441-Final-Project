"""Run a test, watch cursor tracking live or export reports from saved measurements."""

import argparse
from pathlib import Path


def main() -> None:
    """Dispatch a simulator command to its implementation."""
    parser = argparse.ArgumentParser(prog="python -m cl1_sim", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Execute a TOML test specification.")
    run.add_argument("specification", type=Path)
    run.add_argument("--output", type=Path, required=True)
    watch = commands.add_parser("watch", help="Watch a single cursor tracking session live.")
    watch.add_argument("specification", type=Path, nargs="?", default=Path("specs/tracking-demo.toml"))
    watch.add_argument("--condition", choices=("plastic", "frozen", "reversed"), default="plastic")
    watch.add_argument("--continuous", action="store_true", help="Keep the same culture running past the tick limit.")
    watch.add_argument("--speed", type=float, default=1.0, help="Initial playback speed, from 0.1 to 4 (default 1).")
    report = commands.add_parser("report", help="Export CSV tables and PNG graphs from saved results.")
    report.add_argument("results", type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        from cl1_sim.experiment.run import run_experiment

        run_experiment(args.specification, args.output)
    elif args.command == "watch":
        from cl1_sim.viewer import watch_cursor_tracking

        try:
            watch_cursor_tracking(args.specification, args.condition, args.continuous, args.speed)
        except (ValueError, OSError) as error:
            watch.error(str(error))
    else:
        from cl1_sim.reports import export_reports

        export_reports(args.results, args.output)


if __name__ == "__main__":
    main()

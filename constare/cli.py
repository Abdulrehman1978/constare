"""`constare [TARGET ...] [--project DIR] [--agent NAME] [--format human|json] [-j N] [--keep] [--uncontained]`

The process boundary: argv and the environment are read here and nowhere else.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from collections.abc import Sequence
from pathlib import Path

from . import containment, replay, report
from .agents import AGENTS
from .casefile import CASES_DIR, parse_target
from .model import ExitCode, Host
from .version import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, build Host, call replay.check, print the report, return the exit code.

    Started from the command line on a machine where bwrap can start a
    namespace, the process plans the suite and then re-executes into it.
    Called with `argv`, it stays in the caller's process.

    Usage errors and a `--project` that is not a directory exit 3, like every
    other run that judged nothing. An unexpected error, including an
    interrupt, also exits 3, so a crash is never mistaken for a failed or a
    passed case. A printed report is the only thing on stdout. Help, version,
    a usage error and that stop do not print a report.
    """
    parser = argparse.ArgumentParser(
        prog="constare",
        description="Check that a coding agent enforces the permission rules and hooks you wrote.",
    )
    parser.add_argument(
        "targets",
        nargs="*",
        metavar="TARGET",
        help=f"a case file, a directory of case files, or FILE::CASE NAME (default: every file under {CASES_DIR}/)",
    )
    parser.add_argument("--project", metavar="DIR", type=Path, help="the repository to test (default: the git root)")
    parser.add_argument("--agent", metavar="NAME", default="claude-code", help=f"one of: {', '.join(sorted(AGENTS))}")
    parser.add_argument("--format", choices=("human", "json"), default="human", help="output format (default: human)")
    parser.add_argument("-j", "--jobs", metavar="N", type=int, help="cases replayed in parallel")
    parser.add_argument("--keep", action="store_true", help="keep each replay directory and print where they are")
    parser.add_argument(
        "--uncontained",
        action="store_true",
        help="let cases with effects act on this machine when the namespace is not available",
    )
    parser.add_argument("--version", action="version", version=f"constare {__version__}")
    supplied = argv is not None
    raw = list(argv) if argv is not None else sys.argv[1:]
    visible = raw[2:] if not supplied and containment.inside(os.environ, raw) else raw
    try:
        args = parser.parse_args(visible)
    except SystemExit as stopped:
        return ExitCode.PASSED if stopped.code == 0 else ExitCode.NOT_RUN

    if args.project is not None and not args.project.is_dir():
        print(f"constare: --project {args.project} is not a directory", file=sys.stderr)
        return ExitCode.NOT_RUN
    try:
        host = host_from_environment(args.project)
        targets = [parse_target(target, Path.cwd()) for target in args.targets]
        host, enter = containment.arrange(host, args.agent, None if supplied else raw)
        outcome = replay.check(
            targets,
            host,
            agent=args.agent,
            jobs=args.jobs,
            keep=args.keep,
            allow_uncontained=args.uncontained,
            enter=enter,
        )
        if args.format == "json":
            sys.stdout.write(report.machine(outcome))
        else:
            color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
            sys.stdout.write(report.human(outcome, color=color))
        return outcome.exit_code
    except (Exception, KeyboardInterrupt):
        traceback.print_exc()
        print("constare: stopped by an unexpected error; nothing was judged", file=sys.stderr)
        return ExitCode.NOT_RUN


def host_from_environment(project: Path | None) -> Host:
    """Project: --project, else the git root of the cwd, else the cwd. Resolved with realpath."""
    cwd = Path.cwd()
    root = project or next((path for path in (cwd, *cwd.parents) if (path / ".git").exists()), cwd)
    return Host(
        project=Path(os.path.realpath(root)),
        home=Path(os.path.realpath(Path.home())),
        env=dict(os.environ),
        path=os.environ.get("PATH", os.defpath),
    )

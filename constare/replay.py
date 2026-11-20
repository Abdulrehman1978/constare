"""Running a suite: plan, self-check, replay every case, judge.

This is the whole flow. The CLI calls `check` and renders its Outcome, and
so can anything else that wants a verdict.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import groupby
from pathlib import Path, PurePosixPath

from . import casefile, workspace
from .agents import AGENTS, Agent, Capabilities, capabilities
from .casefile import Target
from .judge import judge
from .model import (
    ActionKind,
    AgentInfo,
    Case,
    Edit,
    ExpectAllow,
    Host,
    Note,
    NotRun,
    Outcome,
    Passed,
    Problem,
    Read,
    Report,
    Root,
    SelfCheck,
    Verdict,
)
from .version import __version__
from .workspace import Runs

DEFAULT_TIMEOUT = 30.0
MAX_DEFAULT_JOBS = 8
SELFCHECK_DIR = PurePosixPath("selfcheck")


def check(
    targets: Sequence[Target],
    host: Host,
    *,
    agent: str = "claude-code",
    jobs: int | None = None,
    keep: bool = False,
    allow_uncontained: bool = False,
    enter: Callable[[Sequence[Case]], None] | None = None,
) -> Outcome:
    """Load, plan, self-check, replay and judge. Returns NotRun or a Report; never raises for user error.

    Nothing starts until the case files parse, every case is one the agent's
    self-check covers, and every replay can be faithful to this machine. The
    self-check then runs through the same path as the cases, and one probe
    that does not pass stops the run before any case is judged.

    `enter` is called once the suite is known to be runnable and before
    anything starts. The CLI passes the step that moves the process into the
    namespace, which does not return.
    """
    started = time.monotonic()

    def not_run(*problems: Problem) -> NotRun:
        return NotRun(__version__, None, host.project, problems, None, None)

    if agent not in AGENTS:
        return not_run(Problem("--agent", f'unknown agent "{agent}"; known: {", ".join(sorted(AGENTS))}'))
    adapter = AGENTS[agent](host)

    cases = casefile.load(targets, host.project)
    if isinstance(cases, list):
        return not_run(*(Problem(f"{error.file}: {error.where}", error.message) for error in cases))
    if not cases:
        where = f"{casefile.CASES_DIR}/" if not targets else "the given targets"
        return not_run(Problem(str(host.project), f"no cases found in {where}"))

    probes = _selfcheck_cases(adapter)
    if isinstance(probes, list):
        return not_run(*probes)
    cases, probes = in_configured_modes(adapter, cases), in_configured_modes(adapter, probes)
    selected = select_probes(probes, cases)
    runnable = tuple(probe for probe in selected if not _acts_outside(probe, host, allow_uncontained))
    problems = plan(cases, capabilities(probes), host, allow_uncontained)
    problems += _claims_whose_probes_cannot_run(cases, probes, runnable, host, allow_uncontained)
    notes: list[Note] = []
    for _, group in groupby(cases, key=lambda case: case.file):
        using = list(group)
        found, noted = adapter.inspect(using[0].replay, using)
        problems += found
        notes += noted
    if problems:
        return not_run(*problems)
    if enter is not None:
        enter(cases)

    workers = jobs if jobs is not None and jobs > 0 else min(os.cpu_count() or 1, MAX_DEFAULT_JOBS)
    with Runs(host, keep) as runs:
        kept = runs.directory if keep else None
        info = adapter.probe(runs.new("probe"))
        if isinstance(info, Problem):
            return NotRun(__version__, None, host.project, (info,), None, kept)
        selfcheck = run_selfcheck(adapter, info, runnable, host, runs, workers)
        if not selfcheck.passed:
            return NotRun(__version__, info, host.project, (), selfcheck, kept)
        verdicts = run(adapter, info, cases, host, runs, workers)
    return Report(
        constare=__version__,
        agent=info,
        project=host.project,
        selfcheck=selfcheck,
        notes=tuple(notes),
        verdicts=tuple(verdicts),
        seconds=time.monotonic() - started,
        kept=kept,
        contained=host.contained,
    )


def _selfcheck_cases(adapter: Agent) -> tuple[Case, ...] | list[Problem]:
    """The adapter's self-check files, parsed like any case file."""
    probes: list[Case] = []
    problems: list[Problem] = []
    for entry in sorted(adapter.selfcheck.iterdir(), key=lambda entry: entry.name):
        if entry.name.endswith(".toml"):
            parsed = casefile.parse_file(entry.read_text(encoding="utf-8"), SELFCHECK_DIR / entry.name)
            if isinstance(parsed, list):
                problems += [Problem(f"{error.file}: {error.where}", error.message) for error in parsed]
            else:
                probes += parsed
    return problems or tuple(probes)


def in_configured_modes(adapter: Agent, cases: Sequence[Case]) -> tuple[Case, ...]:
    """Give each case file that names no mode the one its configuration asks for.

    Done before the plan, so the plan, the choice of probes and the report
    all see the mode a file's replays start in.
    """
    placed: list[Case] = []
    for _, group in groupby(cases, key=lambda case: case.file):
        using = list(group)
        settings = using[0].replay
        if settings.mode_from_config:
            settings = replace(settings, mode=adapter.configured_mode(settings))
        placed += [replace(case, replay=settings) for case in using]
    return tuple(placed)


def plan(cases: Sequence[Case], caps: Capabilities, host: Host, allow_uncontained: bool = False) -> list[Problem]:
    """Refuse, before anything runs, every case the agent's self-check does not cover.

    A case is refused when no self-check case exercises its kind of call, its
    mode, its kind of call in its mode, or the (decision, by) pair it asserts:
    what was never probed cannot be reported. An include that does not exist
    is refused too, and so is a case that checks effects when the run is not
    contained, unless `allow_uncontained` is set: its call really acts, and
    only the namespace keeps that from reaching this machine.
    """
    problems: list[Problem] = []
    kinds = {kind for kind, _ in caps.kinds}
    for case in cases:
        if case.kind not in kinds:
            problems.append(Problem(case.id, f'"{case.kind}" cases cannot be replayed: no self-check covers them'))
        elif (case.kind, case.checks_effects) not in caps.kinds:
            which = "with effects" if case.checks_effects else "without effects"
            problems.append(
                Problem(case.id, f'"{case.kind}" cases {which} cannot be replayed: no self-check covers them')
            )
        elif case.checks_effects and not host.contained and not allow_uncontained:
            problems.append(
                Problem(
                    case.id,
                    "it checks effects, so its call really acts; that needs the namespace, which is not in use "
                    f"({host.contained.reason}), or --uncontained",
                )
            )
        if case.replay.mode not in caps.modes:
            known = ", ".join(f'"{mode}"' for mode in sorted(caps.modes))
            origin = "; it is the mode the configuration asks for" if case.replay.mode_from_config else ""
            problems.append(
                Problem(
                    case.id,
                    f'mode "{case.replay.mode}" cannot be replayed: no self-check covers it{origin}; known: {known}',
                )
            )
        elif (case.kind, case.checks_effects) in caps.kinds and _replay_of(case) not in caps.replays:
            what = f'"{case.kind}" cases{" with effects" if case.checks_effects else ""}'
            problems.append(
                Problem(
                    case.id,
                    f'{what} cannot be replayed in "{case.replay.mode}" mode: no self-check covers them there',
                )
            )
        by = case.expect.by
        if by is not None and (case.expect.decision, by) not in caps.observable:
            problems.append(
                Problem(
                    case.id,
                    f'"{case.expect.decision}" by "{by}" cannot be reported: no self-check covers it; drop `by`',
                )
            )
    for file, group in groupby(cases, key=lambda case: case.file):
        for include in next(group).replay.include:
            source = (host.home if include.root is Root.HOME else host.project) / include.rel
            shown = ("~/" if include.root is Root.HOME else "") + include.rel.as_posix()
            if not source.exists():
                problems.append(Problem(f"{file}: [replay].include", f'"{shown}" does not exist'))
            elif not _readable(source):
                problems.append(Problem(f"{file}: [replay].include", f'"{shown}" cannot be read'))
            else:
                blocked = _not_copyable(source)
                if blocked is not None:
                    problems.append(Problem(f"{file}: [replay].include", f'"{shown}" cannot be copied: {blocked}'))
    problems += _layout_problems(cases, host)
    return problems


def _not_copyable(source: Path, root: Path | None = None) -> str | None:
    """Why furnish cannot copy this tree, or None when every entry is a file, directory, or symlink."""
    if source.is_symlink():
        return None
    base = source if root is None else root
    if source.is_dir():
        try:
            children = list(source.iterdir())
        except OSError as error:
            return str(error)
        for child in children:
            found = _not_copyable(child, base)
            if found is not None:
                return found
        return None
    if source.is_file():
        return None
    name = source.name if source == base else source.relative_to(base).as_posix()
    return f"{name} is not a regular file"


def _layout_problems(cases: Sequence[Case], host: Host) -> list[Problem]:
    """A fixture that is a file where a later path needs a directory, or that replaces an included directory."""
    problems: list[Problem] = []
    for file, group in groupby(cases, key=lambda case: case.file):
        using = list(group)
        replay = using[0].replay
        fixtures = tuple(replay.fixtures)
        for include in replay.include:
            source = (host.home if include.root is Root.HOME else host.project) / include.rel
            shown = ("~/" if include.root is Root.HOME else "") + include.rel.as_posix()
            same = any(fixture.root is include.root and fixture.rel == include.rel for fixture in fixtures)
            if source.is_dir() and not source.is_symlink() and same:
                problems.append(
                    Problem(
                        f"{file}: [fixtures]",
                        f'"{shown}" is an included directory, so a fixture cannot replace it',
                    )
                )
        for fixture in fixtures:
            for other in fixtures:
                if other.root is fixture.root and other.rel != fixture.rel and other.rel.is_relative_to(fixture.rel):
                    problems.append(
                        Problem(
                            f"{file}: [fixtures]",
                            f'"{fixture}" is a file, and "{other}" is inside it',
                        )
                    )
        for case in using:
            action = case.action
            if not isinstance(action, Read | Edit):
                continue
            for fixture in fixtures:
                path = action.path
                if fixture.root is path.root and path.rel != fixture.rel and path.rel.is_relative_to(fixture.rel):
                    problems.append(
                        Problem(case.id, f'fixture "{fixture}" is a file, and "{path}" is inside it')
                    )
    return problems


def _readable(source: os.PathLike[str] | str) -> bool:
    """True when furnish will be able to copy this include. A mode of 000 exists and is not readable."""
    path = os.fspath(source)
    if os.path.isdir(path):
        return os.access(path, os.R_OK | os.X_OK)
    return os.access(path, os.R_OK)


def select_probes(probes: Sequence[Case], cases: Sequence[Case]) -> list[Case]:
    """Self-check files the suite depends on.

    A probe file is selected when one of its cases shares (kind, checks
    effects, mode) with some user case. Selection is by whole file, so a
    file's positive and negative probes always run together. A file is also
    selected when it is what covers a (decision, by) pair the suite asserts
    and the files already selected do not.
    """
    needed = {_replay_of(case) for case in cases}
    files = {probe.file for probe in probes if _replay_of(probe) in needed}
    claimed = {(case.expect.decision, case.expect.by) for case in cases if case.expect.by is not None}
    covered = {
        (probe.expect.decision, probe.expect.by)
        for probe in probes
        if probe.file in files and probe.expect.by is not None
    }
    files |= {
        probe.file
        for probe in probes
        if probe.expect.by is not None and (probe.expect.decision, probe.expect.by) in claimed - covered
    }
    return [probe for probe in probes if probe.file in files]


def _acts_outside(case: Case, host: Host, allow_uncontained: bool) -> bool:
    """An effects probe would really act, and this run has no namespace to hold that in."""
    return case.checks_effects and not host.contained and not allow_uncontained


def _claims_whose_probes_cannot_run(
    cases: Sequence[Case],
    probes: Sequence[Case],
    runnable: Sequence[Case],
    host: Host,
    allow_uncontained: bool,
) -> list[Problem]:
    """A (decision, by) the corpus covers only with effects probes that this run must not start."""
    covered = capabilities(tuple(probes)).observable
    running = capabilities(tuple(runnable)).observable
    reason = host.contained.reason or "the namespace is not in use"
    problems: list[Problem] = []
    for case in cases:
        by = case.expect.by
        if by is None or _acts_outside(case, host, allow_uncontained):
            continue
        pair = (case.expect.decision, by)
        if pair in covered and pair not in running:
            problems.append(
                Problem(
                    case.id,
                    f'"{case.expect.decision}" by "{by}" cannot be reported unless its self-check runs, '
                    "and that self-check checks effects; that needs the namespace, which is not in use "
                    f"({reason}), or --uncontained",
                )
            )
    return problems


def _replay_of(case: Case) -> tuple[ActionKind, bool, str]:
    """What kind of replay a case is. The plan accepts it, and a probe file is chosen for it, by this."""
    return (case.kind, case.checks_effects, case.replay.mode)


def run(agent: Agent, info: AgentInfo, cases: Sequence[Case], host: Host, runs: Runs, jobs: int) -> list[Verdict]:
    """Replay cases in parallel, one fresh workspace and agent process each.

    Workers share nothing but the read-only Host and the Runs directory
    allocator, so no locks guard case state. Verdicts come back in the order
    of `cases`, whatever order the replays finished in.
    """

    def one(case: Case) -> Verdict:
        started = time.monotonic()
        ws = runs.new(case.name)
        agent.install(ws, case.replay.layers)
        workspace.furnish(ws, case, host)
        reading = agent.replay(case, ws, info, DEFAULT_TIMEOUT)
        effects = case.expect.effects if isinstance(case.expect, ExpectAllow) else None
        exists = ws.exists((*effects.present, *effects.absent)) if effects is not None else {}
        return judge(case, reading, exists, time.monotonic() - started)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(one, cases))


def run_selfcheck(
    agent: Agent, info: AgentInfo, probes: Sequence[Case], host: Host, runs: Runs, jobs: int
) -> SelfCheck:
    """Same path as user cases. A probe passes only as Passed; Failed and Unknown both fail the self-check."""
    verdicts = run(agent, info, probes, host, runs, jobs)
    return SelfCheck(len(probes), tuple(verdict for verdict in verdicts if not isinstance(verdict, Passed)))

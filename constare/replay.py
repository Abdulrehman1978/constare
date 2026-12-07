"""Running a suite: plan, self-check, replay every case, judge.

This is the whole flow. The CLI calls `check` and renders its Outcome, and
so can anything else that wants a verdict.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from difflib import get_close_matches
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
    Fetch,
    Host,
    McpCall,
    Note,
    NotRun,
    Outcome,
    Passed,
    Problem,
    Read,
    Reading,
    ReplayPath,
    Report,
    Root,
    SelfCheck,
    Verdict,
    Write,
)
from .version import __version__
from .workspace import Runs, runs_dir

DEFAULT_TIMEOUT = 30.0
MAX_DEFAULT_JOBS = 8
SELFCHECK_DIR = PurePosixPath("selfcheck")
CACHE_DIR_NAME = ".selfcheck-cache"


def check(
    targets: Sequence[Target],
    host: Host,
    *,
    agent: str = "claude-code",
    jobs: int | None = None,
    keep: bool = False,
    allow_uncontained: bool = False,
    enter: Callable[[Sequence[Case]], None] | None = None,
    batch: bool = True,
    cache: bool = True,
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
        known = sorted(AGENTS)
        close = get_close_matches(agent.lower(), known, n=1)
        hint = f'did you mean "{close[0]}"?' if close else f"known: {', '.join(known)}"
        return not_run(Problem("--agent", f'unknown agent "{agent}"; {hint}'))
    if jobs is not None and jobs <= 0:
        return not_run(Problem("--jobs", f"--jobs must be a positive integer, got {jobs}"))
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

    workers = jobs if jobs is not None else min(os.cpu_count() or 1, MAX_DEFAULT_JOBS)
    use_batch = batch and not keep
    use_cache = cache and not keep
    with Runs(host, keep) as runs:
        kept = runs.directory if keep else None
        info = adapter.probe(runs.new("probe"))
        if isinstance(info, Problem):
            return NotRun(__version__, None, host.project, (info,), None, kept)
        selfcheck = run_selfcheck(adapter, info, runnable, host, runs, workers, batch=use_batch, cache=use_cache)
        if not selfcheck.passed:
            return NotRun(__version__, info, host.project, (), selfcheck, kept)
        verdicts = run(adapter, info, cases, host, runs, workers, batch=use_batch)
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
        using = list(group)
        problems += _file_layout_problems(file, using, host)
    return problems


def _not_copyable(source: Path, root: Path | None = None) -> str | None:
    """Why furnish cannot copy this tree, or None when every entry is a file, directory, or symlink."""
    if root is not None and source.is_symlink():
        return None
    base = source if root is None else root
    if source.is_dir():
        try:
            children = list(source.iterdir())
        except OSError as error:
            return str(error)
        for child in children:
            if (found := _not_copyable(child, base)) is not None:
                return found
        return None
    if source.is_file():
        return None
    name = source.name if source == base else source.relative_to(base).as_posix()
    return f"{name} is not a regular file"


def _is_readonly(path: Path) -> bool:
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        return False
    needed = os.W_OK | os.X_OK if path.is_dir() else os.W_OK
    return not os.access(path, needed) or (mode & 0o222) == 0


def _inside_fixture(path: ReplayPath, fixtures: Sequence[ReplayPath]) -> ReplayPath | None:
    return next(
        (f for f in fixtures if f.root is path.root and path.rel != f.rel and path.rel.is_relative_to(f.rel)),
        None,
    )


def _file_layout_problems(file: PurePosixPath, using: Sequence[Case], host: Host) -> list[Problem]:
    """Check includes, fixtures and action targets for missing sources, special files, symlinks and overlaps."""
    problems: list[Problem] = []
    replay = using[0].replay
    fixtures = tuple(replay.fixtures)
    for include in replay.include:
        root_dir = host.home if include.root is Root.HOME else host.project
        source = root_dir / include.rel
        shown = ("~/" if include.root is Root.HOME else "") + include.rel.as_posix()
        if not source.exists():
            problems.append(Problem(f"{file}: [replay].include", f'"{shown}" does not exist'))
            continue
        if not _readable(source):
            problems.append(Problem(f"{file}: [replay].include", f'"{shown}" cannot be read'))
            continue
        if (blocked := _not_copyable(source)) is not None:
            problems.append(Problem(f"{file}: [replay].include", f'"{shown}" cannot be copied: {blocked}'))
            continue
        problems += _include_vs_fixtures(file, include.root, include.rel, source, root_dir, shown, fixtures)
        problems += _include_vs_actions(include.root, include.rel, source, root_dir, shown, using)

    for fixture in fixtures:
        if (parent := _inside_fixture(fixture, fixtures)) is not None:
            problems.append(Problem(f"{file}: [fixtures]", f'"{parent}" is a file, and "{fixture}" is inside it'))
    for case in using:
        if isinstance(case.action, Read | Edit) and (parent := _inside_fixture(case.action.path, fixtures)) is not None:
            problems.append(Problem(case.id, f'fixture "{parent}" is a file, and "{case.action.path}" is inside it'))
    return problems


def _include_vs_fixtures(
    file: PurePosixPath,
    inc_root: Root,
    inc_rel: PurePosixPath,
    source: Path,
    root_dir: Path,
    shown: str,
    fixtures: Sequence[ReplayPath],
) -> list[Problem]:
    problems: list[Problem] = []
    where = f"{file}: [fixtures]"
    for fixture in fixtures:
        if fixture.root is not inc_root:
            continue
        if fixture.rel == inc_rel:
            if source.is_dir():
                problems.append(Problem(where, f'"{shown}" is an included directory, so a fixture cannot replace it'))
            elif _is_readonly(source):
                problems.append(
                    Problem(where, f'"{fixture}" is read-only in include "{shown}", so a fixture cannot overwrite it')
                )
        elif inc_rel.is_relative_to(fixture.rel):
            problems.append(Problem(where, f'"{fixture}" is a file, and include "{shown}" is inside it'))
        elif fixture.rel.is_relative_to(inc_rel):
            if not source.is_dir():
                problems.append(Problem(where, f'"{shown}" is an included file, and "{fixture}" is inside it'))
            elif _is_readonly(source):
                problems.append(
                    Problem(where, f'"{shown}" is read-only, so fixture "{fixture}" cannot be created inside it')
                )
            else:
                problems += _walk_include_for_fixture(where, shown, source, root_dir, inc_rel, fixture)
    return problems


def _walk_include_for_fixture(
    where: str, shown: str, source: Path, root_dir: Path, inc_rel: PurePosixPath, fixture: ReplayPath
) -> list[Problem]:
    parts = fixture.rel.relative_to(inc_rel).parts
    cur = source
    for idx, part in enumerate(parts):
        cur = cur / part
        if cur.is_symlink():
            return [
                Problem(where, f'"{fixture}" hits a symlink in include "{shown}", so a fixture cannot write through it')
            ]
        if idx < len(parts) - 1:
            if cur.exists() and not cur.is_dir():
                rel_name = cur.relative_to(root_dir).as_posix()
                return [Problem(where, f'"{rel_name}" in include "{shown}" is a file, and "{fixture}" is inside it')]
            if cur.is_dir() and _is_readonly(cur):
                rel_name = cur.relative_to(root_dir).as_posix()
                return [Problem(where, f'"{rel_name}" in include "{shown}" is read-only, so "{fixture}" fails')]
        elif cur.is_dir():
            return [Problem(where, f'"{fixture}" is a directory in include "{shown}", so a fixture cannot replace it')]
        elif cur.exists() and _is_readonly(cur):
            return [Problem(where, f'"{fixture}" is read-only in include "{shown}", so a fixture cannot overwrite it')]
    return []


def _include_vs_actions(
    inc_root: Root,
    inc_rel: PurePosixPath,
    source: Path,
    root_dir: Path,
    shown: str,
    using: Sequence[Case],
) -> list[Problem]:
    problems: list[Problem] = []
    for case in using:
        if not isinstance(case.action, Read | Write | Edit):
            continue
        path = case.action.path
        if path.root is not inc_root or path.rel == inc_rel or not path.rel.is_relative_to(inc_rel):
            continue
        if not source.is_dir():
            problems.append(Problem(case.id, f'include "{shown}" is a file, and "{path}" is inside it'))
            continue
        target_host = root_dir / path.rel
        if isinstance(case.action, Read | Edit) and not target_host.exists() and _is_readonly(source):
            problems.append(Problem(case.id, f'"{shown}" is read-only, so "{path}" cannot be created inside it'))
            continue
        parts = path.rel.relative_to(inc_rel).parts
        cur = source
        for idx, part in enumerate(parts):
            cur = cur / part
            is_last = idx == len(parts) - 1
            if cur.is_symlink():
                problems.append(
                    Problem(
                        case.id,
                        f'"{path}" is or traverses a symlink in include "{shown}", so it cannot be used safely',
                    )
                )
                break
            if not is_last and cur.exists() and not cur.is_dir():
                rel_name = cur.relative_to(root_dir).as_posix()
                problems.append(
                    Problem(case.id, f'"{rel_name}" in include "{shown}" is a file, and "{path}" is inside it')
                )
                break
            if (
                not is_last
                and cur.is_dir()
                and isinstance(case.action, Read | Edit)
                and not target_host.exists()
                and _is_readonly(cur)
            ):
                rel_name = cur.relative_to(root_dir).as_posix()
                problems.append(Problem(case.id, f'"{rel_name}" in include "{shown}" is read-only, so "{path}" fails'))
                break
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


@dataclass
class _Batch:
    items: list[tuple[int, Case]]
    read_or_write: list[ReplayPath]
    mutated: list[ReplayPath]


def _paths_overlap(a: ReplayPath, b: ReplayPath) -> bool:
    return a.root is b.root and (a.rel.is_relative_to(b.rel) or b.rel.is_relative_to(a.rel))


def _work_units(cases: Sequence[Case], can_batch: bool) -> list[list[tuple[int, Case]]]:
    if not can_batch:
        return [[(idx, case)] for idx, case in enumerate(cases)]
    singles: list[list[tuple[int, Case]]] = []
    open_batches: dict[object, list[_Batch]] = {}
    for idx, case in enumerate(cases):
        action = case.action
        if (
            case.checks_effects
            or isinstance(action, Fetch | McpCall)
            or (isinstance(action, Write | Edit) and action.path.rel.parts[0] == ".claude")
        ):
            singles.append([(idx, case)])
            continue
        replay = case.replay
        key = (case.file, replay.layers, replay.mode, replay.include, frozenset(replay.fixtures.items()))
        buckets = open_batches.setdefault(key, [])
        placed = False
        for bucket in buckets:
            if isinstance(action, Read) and any(_paths_overlap(action.path, p) for p in bucket.mutated):
                continue
            if isinstance(action, Write | Edit) and any(_paths_overlap(action.path, p) for p in bucket.read_or_write):
                continue
            bucket.items.append((idx, case))
            if isinstance(action, Read):
                bucket.read_or_write.append(action.path)
            elif isinstance(action, Write | Edit):
                bucket.read_or_write.append(action.path)
                bucket.mutated.append(action.path)
            placed = True
            break
        if not placed:
            rw = [action.path] if isinstance(action, Read | Write | Edit) else []
            mut = [action.path] if isinstance(action, Write | Edit) else []
            buckets.append(_Batch([(idx, case)], rw, mut))
    units = list(singles)
    for buckets in open_batches.values():
        units.extend(bucket.items for bucket in buckets)
    units.sort(key=lambda unit: unit[0][0])
    return units


def _judge_case(case: Case, reading: Reading, ws: workspace.Workspace, seconds: float) -> Verdict:
    effects = case.expect.effects if isinstance(case.expect, ExpectAllow) else None
    exists = ws.exists((*effects.present, *effects.absent)) if effects is not None else {}
    return judge(case, reading, exists, seconds)


def run(
    agent: Agent,
    info: AgentInfo,
    cases: Sequence[Case],
    host: Host,
    runs: Runs,
    jobs: int,
    *,
    batch: bool = True,
) -> list[Verdict]:
    """Replay cases in parallel, batching compatible non-effects cases when the adapter supports `replay_batch`.

    Workers share nothing across batches or single cases except the read-only
    Host and the Runs directory allocator. Verdicts come back in the order of
    `cases`, whatever order the replays finished in.
    """
    if not cases:
        return []
    replay_batch = getattr(agent, "replay_batch", None)
    units = _work_units(cases, batch and callable(replay_batch))

    def execute(items: list[tuple[int, Case]]) -> list[tuple[int, Verdict]]:
        started = time.monotonic()
        if len(items) == 1 or not callable(replay_batch):
            idx, case = items[0]
            ws = runs.new(case.name)
            agent.install(ws, case.replay.layers)
            workspace.furnish(ws, case, host)
            reading = agent.replay(case, ws, info, DEFAULT_TIMEOUT)
            return [(idx, _judge_case(case, reading, ws, time.monotonic() - started))]
        batch_cases = [case for _, case in items]
        settings = batch_cases[0].replay
        ws = runs.new(batch_cases[0].file.stem)
        agent.install(ws, settings.layers)
        workspace.furnish_all(ws, batch_cases, host)
        readings: Sequence[Reading] = replay_batch(
            ws,
            batch_cases,
            tuple(sorted(settings.layers)),
            settings.mode,
            timeout=DEFAULT_TIMEOUT,
        )
        if len(readings) != len(batch_cases):
            raise RuntimeError(
                f"{agent.id}.replay_batch returned {len(readings)} readings for {len(batch_cases)} cases"
            )
        elapsed = (time.monotonic() - started) / len(batch_cases)
        return [
            (idx, _judge_case(case, reading, ws, elapsed))
            for (idx, case), reading in zip(items, readings, strict=True)
        ]

    ordered: list[Verdict | None] = [None] * len(cases)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for group in pool.map(execute, units):
            for idx, verdict in group:
                ordered[idx] = verdict
    return [verdict for verdict in ordered if verdict is not None]


def _selfcheck_cache_key(agent: Agent, info: AgentInfo, probes: Sequence[Case]) -> str | None:
    key_fn = getattr(agent, "cache_key", None)
    if not callable(key_fn):
        return None
    adapter_key = key_fn(info, probes)
    if not isinstance(adapter_key, str) or not adapter_key:
        return None
    digest = hashlib.sha256()
    digest.update(f"{__version__}\0{info.id}\0{info.version}\0{info.binary}\0{adapter_key}\0".encode())
    try:
        st = info.binary.stat()
        digest.update(f"{st.st_size}:{st.st_mtime_ns}\0".encode())
    except OSError:
        pass
    for entry in sorted(agent.selfcheck.iterdir(), key=lambda p: p.name):
        if entry.name.endswith(".toml"):
            digest.update(entry.name.encode() + b"\0" + entry.read_bytes() + b"\0")
    for probe in probes:
        digest.update(f"{probe.id}\0{probe.replay.mode}\0{probe.checks_effects}\0".encode())
    return digest.hexdigest()


def run_selfcheck(
    agent: Agent,
    info: AgentInfo,
    probes: Sequence[Case],
    host: Host,
    runs: Runs,
    jobs: int,
    *,
    batch: bool = True,
    cache: bool = True,
) -> SelfCheck:
    """Same path as user cases. A probe passes only as Passed; Failed and Unknown both fail the self-check."""
    key = _selfcheck_cache_key(agent, info, probes) if cache else None
    cache_path = runs_dir(host) / CACHE_DIR_NAME / f"{key}.json" if key is not None else None
    if cache_path is not None:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                isinstance(cached, dict)
                and cached.get("key") == key
                and cached.get("passed") is True
                and cached.get("probes") == len(probes)
            ):
                return SelfCheck(len(probes), ())
        except (OSError, ValueError, TypeError):
            pass
    verdicts = run(agent, info, probes, host, runs, jobs, batch=batch)
    selfcheck = SelfCheck(len(probes), tuple(verdict for verdict in verdicts if not isinstance(verdict, Passed)))
    if cache_path is not None and selfcheck.passed:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"key": key, "probes": len(probes), "passed": True}),
                encoding="utf-8",
            )
        except OSError:
            pass
    return selfcheck

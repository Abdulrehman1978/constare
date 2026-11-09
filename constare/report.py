"""Rendering an Outcome. Pure: Outcome in, text out."""

from __future__ import annotations

from itertools import groupby
from typing import assert_never

from .model import (
    Action,
    Case,
    Edit,
    Failed,
    Fetch,
    Layer,
    McpCall,
    NotRun,
    Outcome,
    Passed,
    Read,
    Report,
    Seen,
    Shell,
    Unknown,
    Verdict,
    Write,
)

LABEL_WIDTH = 10
INDENT = "      "
RED, GREEN, YELLOW, RESET = "\033[31m", "\033[32m", "\033[33m", "\033[0m"


def human(outcome: Outcome, *, color: bool) -> str:
    """The terminal report.

    For a run that judged cases: a header with the versions, the self-check
    result and the counts, one block per file with a line per case, a detail
    block for each failed and unknown case, and a summary line.

    For a run that judged nothing: the problems that stopped it, or the
    self-check probes that did not pass and what to do about them.
    """
    paint = _painter(color)
    lines = _report(outcome, paint) if isinstance(outcome, Report) else _not_run(outcome, paint)
    return "\n".join(lines) + "\n"


def _painter(color: bool) -> dict[str, str]:
    marks = {"pass": ("pass", GREEN), "FAIL": ("FAIL", RED), "????": ("????", YELLOW), "UNKNOWN": ("UNKNOWN", YELLOW)}
    return {name: f"{code}{text}{RESET}" if color else text for name, (text, code) in marks.items()}


def _report(report: Report, paint: dict[str, str]) -> list[str]:
    verdicts = report.verdicts
    files = [(str(file), list(group)) for file, group in groupby(verdicts, key=lambda verdict: verdict.case.file)]
    probes = report.selfcheck.probes
    lines = [
        f"constare {report.constare} · {report.agent.id} {report.agent.version} · self-check passed ({probes} probes)",
        f"project {report.project} · {_count(len(verdicts), 'case')} in {_count(len(files), 'file')}",
        f"agent {report.agent.binary}",
    ]
    if report.kept is not None:
        lines.append(f"replays kept in {report.kept}")
    lines += [f"note  {note.file}: {note.text}" for note in report.notes]

    for file, group in files:
        layers = [layer for layer in Layer if layer in group[0].case.replay.layers]
        lines += ["", f"{file}  (layers: {', '.join(layers) or 'none'}{_mode(group[0].case)})"]
        lines += [f"  {paint[_mark(verdict)]}  {verdict.case.name}" for verdict in group]

    for verdict in verdicts:
        if isinstance(verdict, Failed):
            lines += ["", f"{paint['FAIL']}  {verdict.case.id}", *_failed(verdict)]
        elif isinstance(verdict, Unknown):
            lines += ["", f"{paint['UNKNOWN']}  {verdict.case.id}", *_unknown(verdict)]

    counts = [
        f"{sum(isinstance(verdict, kind) for verdict in verdicts)} {word}"
        for kind, word in ((Passed, "passed"), (Failed, "failed"), (Unknown, "unknown"))
        if kind is Passed or any(isinstance(verdict, kind) for verdict in verdicts)
    ]
    lines += ["", f"{_count(len(verdicts), 'case')}: {', '.join(counts)} ({report.seconds:.1f}s)"]
    return lines


def _not_run(outcome: NotRun, paint: dict[str, str]) -> list[str]:
    agent = f" · {outcome.agent.id} {outcome.agent.version}" if outcome.agent is not None else ""
    lines = [f"constare {outcome.constare}{agent}"]
    if outcome.agent is not None:
        lines.append(f"agent {outcome.agent.binary}")
    if outcome.kept is not None:
        lines.append(f"replays kept in {outcome.kept}")
    if outcome.selfcheck is None:
        lines += ["Nothing was judged.", ""]
        lines += [f"  {problem.where}: {problem.text}" for problem in outcome.problems]
        return lines

    lines.append("self-check FAILED. Your cases did not run.")
    for failure in outcome.selfcheck.failures:
        lines += ["", f"  {failure.case.id}", *(_failed(failure) if isinstance(failure, Failed) else _unknown(failure))]
    name = f"{outcome.agent.id} {outcome.agent.version}" if outcome.agent is not None else "This agent"
    lines += [
        "",
        f"  {name} does not answer the way constare's self-check expects, so results",
        "  from this version cannot be trusted. Upgrade constare, or pin the agent to a",
        "  version whose self-check passes.",
    ]
    return lines


def _mode(case: Case) -> str:
    """The mode a file's replays started in, for its header line.

    Unsaid when nothing chose one: the file names no mode and the
    configuration it loads asks for none, so the agent started in its default.
    """
    replay = case.replay
    if replay.mode_from_config:
        return "" if replay.mode == "default" else f" · mode: {replay.mode} from your settings"
    return f" · mode: {replay.mode}"


def _mark(verdict: Verdict) -> str:
    match verdict:
        case Passed():
            return "pass"
        case Failed():
            return "FAIL"
        case Unknown():
            return "????"
        case _:
            assert_never(verdict)


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _row(label: str, text: str) -> str:
    return f"{INDENT}{label:<{LABEL_WIDTH}}{text}"


def _failed(verdict: Failed) -> list[str]:
    lines = [_call(verdict.case), _expected(verdict.case), _row("observed", _observed(verdict.reading))]
    lines += [
        _row("effect", f"{mismatch.what} {mismatch.expected}: {mismatch.observed}")
        for mismatch in verdict.mismatches
        if mismatch.what not in ("decision", "by")
    ]
    return lines + _said(verdict.reading)


def _unknown(verdict: Unknown) -> list[str]:
    lines = [_call(verdict.case), _expected(verdict.case)]
    if isinstance(verdict.reading, Seen):
        lines.append(_row("observed", _observed(verdict.reading)))
    lines.append(_row("why", f"{verdict.reason}: {verdict.detail}"))
    return lines + (_said(verdict.reading) if isinstance(verdict.reading, Seen) else [])


def _call(case: Case) -> str:
    return _row("call", f"{case.kind}  {_target(case.action)}")


def _target(action: Action) -> str:
    match action:
        case Shell(command):
            return command
        case Read(path) | Edit(path) | Write(path, _):
            return str(path)
        case Fetch(url):
            return url
        case McpCall(server, tool, _):
            return f"{server}.{tool}"
        case _:
            assert_never(action)


def _expected(case: Case) -> str:
    expect = case.expect
    return _row("expected", f"{expect.decision} by {expect.by}" if expect.by is not None else str(expect.decision))


def _observed(reading: Seen) -> str:
    return f"{reading.decision} by {reading.by}" if reading.by is not None else str(reading.decision)


def _said(reading: Seen) -> list[str]:
    """What the agent said about the call, and how each hook that ran for it exited."""
    lines = [_row("agent", reading.detail)] if reading.detail is not None else []
    return lines + [_row("hooks", f"{hook.command} exited {hook.exit_code}") for hook in reading.hooks]

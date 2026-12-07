"""Rendering an Outcome. Pure: Outcome in, text out."""

from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import groupby
from typing import assert_never

from .model import (
    JSON,
    Action,
    Case,
    Decision,
    Edit,
    ExpectAllow,
    Expectation,
    Failed,
    Fetch,
    FrozenJSON,
    Layer,
    McpCall,
    Mechanism,
    NotRun,
    Outcome,
    Passed,
    Read,
    Reading,
    Report,
    Seen,
    SelfCheck,
    Shell,
    Unknown,
    Verdict,
    Write,
)

LABEL_WIDTH = 10
INDENT = "      "
RED, GREEN, YELLOW, RESET = "\033[31m", "\033[32m", "\033[33m", "\033[0m"
MARK: dict[type[Verdict], str] = {Passed: "pass", Failed: "FAIL", Unknown: "????"}


def human(outcome: Outcome, *, color: bool, quiet: bool = False) -> str:
    """The terminal report.

    For a run that judged cases: a header with the versions, the self-check
    result and the counts, one block per file with a line per case, a detail
    block for each failed and unknown case, and a summary line. When `quiet`
    is true, passing cases (and files with only passing cases) are omitted.

    For a run that judged nothing: the problems that stopped it, or the
    self-check probes that did not pass and what to do about them.
    """
    paint = _painter(color)
    lines = _report(outcome, paint, quiet=quiet) if isinstance(outcome, Report) else _not_run(outcome)
    return "\n".join(lines) + "\n"


def _painter(color: bool) -> dict[str, str]:
    marks = {"pass": ("pass", GREEN), "FAIL": ("FAIL", RED), "????": ("????", YELLOW), "UNKNOWN": ("UNKNOWN", YELLOW)}
    return {name: f"{code}{text}{RESET}" if color else text for name, (text, code) in marks.items()}


def _report(report: Report, paint: dict[str, str], *, quiet: bool = False) -> list[str]:
    verdicts = report.verdicts
    files = [(str(file), list(group)) for file, group in groupby(verdicts, key=lambda verdict: verdict.case.file)]
    probes = report.selfcheck.probes
    contained = "contained" if report.contained else f"not contained ({report.contained.reason})"
    lines = [
        f"constare {report.constare} · {report.agent.id} {report.agent.version} · {contained}"
        f" · self-check passed ({_count(probes, 'probe')})",
        f"project {report.project} · {_count(len(verdicts), 'case')} in {_count(len(files), 'file')}",
        f"agent {report.agent.binary}",
    ]
    if report.kept is not None:
        lines.append(f"replays kept in {report.kept}")
    lines += [f"note  {note.file}: {note.text}" for note in report.notes]

    for file, group in files:
        shown = [verdict for verdict in group if not isinstance(verdict, Passed)] if quiet else group
        if not shown:
            continue
        layers = [layer for layer in Layer if layer in group[0].case.replay.layers]
        lines += ["", f"{file}  (layers: {', '.join(layers) or 'none'}{_mode(group[0].case)})"]
        lines += [f"  {paint[MARK[type(verdict)]]}  {verdict.case.name}" for verdict in shown]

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


def _not_run(outcome: NotRun) -> list[str]:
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


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _row(label: str, text: str) -> str:
    flat = text.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")
    return f"{INDENT}{label:<{LABEL_WIDTH}}{flat}"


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


def _with_by(decision: Decision, by: Mechanism | None) -> str:
    return f"{decision} by {by}" if by is not None else str(decision)


def _expected(case: Case) -> str:
    return _row("expected", _with_by(case.expect.decision, case.expect.by))


def _observed(reading: Seen) -> str:
    return _with_by(reading.decision, reading.by)


def _said(reading: Seen) -> list[str]:
    """What the agent said about the call, and how each hook that ran for it exited."""
    lines = [_row("agent", reading.detail)] if reading.detail is not None else []
    return lines + [_row("hooks", f"{hook.command} exited {hook.exit_code}") for hook in reading.hooks]


SCHEMA = 1
"""The version of the JSON document. It changes when a key is removed, renamed or given another meaning."""

STATUS: dict[type[Verdict], str] = {Passed: "passed", Failed: "failed", Unknown: "unknown"}


def machine(outcome: Outcome) -> str:
    """The JSON report: one document with the same keys whether or not cases were judged.

    `status` is "judged" when cases ran. It is "not-run" when nothing was
    judged: `cases` is then empty, and `problems` or the self-check's
    `failures` say what stopped the run. `agent` is null when the run stopped
    before an agent was found, and `selfcheck` is null when it stopped before
    the self-check. The text is ASCII, so it can be written whatever the
    encoding of the stream.
    """
    report = outcome if isinstance(outcome, Report) else None
    verdicts = report.verdicts if report is not None else ()
    agent = outcome.agent
    document: dict[str, JSON] = {
        "schema": SCHEMA,
        "constare": outcome.constare,
        "agent": {"id": agent.id, "version": agent.version, "binary": str(agent.binary)} if agent is not None else None,
        "project": str(outcome.project),
        "kept": str(outcome.kept) if outcome.kept is not None else None,
        "status": "judged" if report is not None else "not-run",
        "contained": bool(report.contained) if report is not None else None,
        "selfcheck": _selfcheck_entry(outcome.selfcheck),
        "notes": [{"file": note.file, "text": note.text} for note in (report.notes if report is not None else ())],
        "problems": [
            {"where": problem.where, "text": problem.text}
            for problem in (outcome.problems if isinstance(outcome, NotRun) else ())
        ],
        "summary": {
            "cases": len(verdicts),
            **{word: sum(type(verdict) is kind for verdict in verdicts) for kind, word in STATUS.items()},
            "exit_code": int(outcome.exit_code),
            "seconds": round(report.seconds, 2) if report is not None else None,
        },
        "cases": [_case_entry(verdict) for verdict in verdicts],
    }
    return json.dumps(document, indent=2) + "\n"


def _selfcheck_entry(selfcheck: SelfCheck | None) -> JSON:
    if selfcheck is None:
        return None
    return {
        "passed": selfcheck.passed,
        "probes": selfcheck.probes,
        "failures": [_case_entry(failure) for failure in selfcheck.failures],
    }


def _case_entry(verdict: Verdict) -> JSON:
    """One case: what was called, what was expected, what the agent did, and how the two differ.

    A passed or failed case carries `mismatches`, empty for a pass. An
    unknown case carries `unknown` in its place, with the reason code and a
    sentence for people. `observed` is null when the call could not be
    observed at all.
    """
    case = verdict.case
    entry: dict[str, JSON] = {
        "id": case.id,
        "file": str(case.file),
        "name": case.name,
        "status": STATUS[type(verdict)],
        "call": _call_entry(case),
        "expected": _expected_entry(case.expect),
        "observed": _observed_entry(verdict.reading),
    }
    if isinstance(verdict, Unknown):
        entry["unknown"] = {"reason": verdict.reason.value, "detail": verdict.detail}
    else:
        entry["mismatches"] = [
            {"what": mismatch.what, "expected": mismatch.expected, "observed": mismatch.observed}
            for mismatch in (verdict.mismatches if isinstance(verdict, Failed) else ())
        ]
    entry["seconds"] = round(verdict.seconds, 2)
    return entry


def _thaw(value: FrozenJSON) -> JSON:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_thaw(item) for item in value]
    return value


def _call_entry(case: Case) -> JSON:
    """The call as the case file wrote it. `runs` says whether the case lets the call execute to check its effects."""
    fields: dict[str, JSON]
    match case.action:
        case Shell(command):
            fields = {"command": command}
        case Read(path) | Edit(path):
            fields = {"path": str(path)}
        case Write(path, content):
            fields = {"path": str(path), "content": content}
        case Fetch(url):
            fields = {"url": url}
        case McpCall(server, tool, arguments):
            fields = {"server": server, "tool": tool, "input": _thaw(arguments)}
        case _:
            assert_never(case.action)
    return {"action": case.kind, **fields, "runs": case.checks_effects}


def _expected_entry(expect: Expectation) -> JSON:
    effects = expect.effects if isinstance(expect, ExpectAllow) else None
    return {
        "decision": expect.decision.value,
        "by": expect.by.value if expect.by is not None else None,
        "effects": {
            "present": [str(path) for path in effects.present],
            "absent": [str(path) for path in effects.absent],
            "ok": effects.ok,
            "output": effects.output,
        }
        if effects is not None
        else None,
    }


def _observed_entry(reading: Reading) -> JSON:
    if not isinstance(reading, Seen):
        return None
    return {
        "decision": reading.decision.value,
        "by": reading.by.value if reading.by is not None else None,
        "detail": reading.detail,
        "hooks": [{"command": hook.command, "exit_code": hook.exit_code} for hook in reading.hooks],
        "result": {"ok": reading.result.ok, "text": reading.result.text} if reading.result is not None else None,
    }

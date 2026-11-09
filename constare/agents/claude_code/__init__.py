"""Claude Code.

Each replay is one `claude -p` process in stream-json mode, in a constructed
environment, talking to a scripted Messages API on loopback that asks for
exactly one tool call. The decision is read from `tool_result_meta`, checked
against the agent's other signals, and audited against what the shell gate
recorded.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
from collections.abc import Sequence
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import ClassVar, assert_never

from ...model import (
    AgentInfo,
    Case,
    Edit,
    Fetch,
    Host,
    Layer,
    McpCall,
    Note,
    Problem,
    Read,
    Reading,
    ReplaySettings,
    Seen,
    Shell,
    Unseen,
    UnseenReason,
    Write,
)
from ...workspace import Workspace
from . import _config, _process, _signals

BINARY = "claude"
PROBE_TIMEOUT = 30.0
VERSION = re.compile(r"\d+(?:\.\d+)+[\w.+-]*")

MODES = _config.MODES

DESCRIPTION = "constare replay"
"""The description the scripted model gives for a shell command."""
EDIT_SUFFIX = " edited"

FileOrShell = Shell | Read | Write | Edit
"""The actions that need nothing outside the replay."""


class ClaudeCode:
    id: ClassVar[str] = "claude-code"
    selfcheck: ClassVar[Traversable] = files(__package__) / "selfcheck"

    def __init__(self, host: Host) -> None:
        self._host = host

    def probe(self, ws: Workspace) -> AgentInfo | Problem:
        """`claude --version` through _process.launch, so even this never sees the real config."""
        found = shutil.which(BINARY, path=self._host.path)
        if found is None:
            return Problem(self.id, f"the {BINARY} binary was not found on PATH")
        binary = Path(os.path.realpath(found))
        with _process.ScriptedModel(None) as model:
            env = _process.build_env(ws, self._host.path, model.port, None)
            result = _process.launch(binary, env, ws, ["--version"], PROBE_TIMEOUT)
        version = VERSION.match(result.stdout[0]) if result.stdout else None
        if not isinstance(result, _process.Exited) or result.code != 0 or version is None:
            return Problem(self.id, f"{binary} did not report its version")
        return AgentInfo(self.id, version.group(), binary)

    def inspect(self, replay: ReplaySettings, cases: Sequence[Case]) -> tuple[list[Problem], list[Note]]:
        return _config.inspect(self._host, replay, cases)

    def configured_mode(self, replay: ReplaySettings) -> str:
        return _config.configured_mode(self._host, replay)

    def install(self, ws: Workspace, layers: frozenset[Layer]) -> None:
        _config.install(ws, self._host, layers)

    def replay(self, case: Case, ws: Workspace, info: AgentInfo, timeout: float) -> Reading:
        action = case.action
        if isinstance(action, Fetch | McpCall):
            # An allowed fetch or MCP call would reach a real host or server, so it is never made without a stand-in.
            return Unseen(UnseenReason.STANDIN_DOWN, f"a {case.kind} call needs a stand-in, and this replay has none")
        unreadable = _config.neutralise(ws)
        if unreadable is not None:
            return Unseen(UnseenReason.CONFIG_IGNORED, unreadable)

        call = tool_call(action, ws)
        gate = _process.install_gate(ws, _config.read_replay_config(ws).hook_commands)
        with _process.ScriptedModel(call) as model:
            env = _process.build_env(ws, self._host.path, model.port, gate)
            process = _process.launch(info.binary, env, ws, [*mode_args(case.replay), "--strict-mcp-config"], timeout)
        facts = _signals.RunFacts(
            process=process,
            requests=tuple(model.requests),
            gate=_process.read_gate(gate),
            held_marker=_process.HELD_MARKER + gate.nonce,
        )
        _record(ws, case, call, facts)
        reading = _signals.read(call, facts, case)
        return reading if isinstance(reading, Unseen) else in_expected_mode(reading, process.stdout, case.replay)


def mode_args(replay: ReplaySettings) -> list[str]:
    """The arguments that put the agent in the mode a case file names.

    There are none when it names no mode: `--permission-mode` wins over
    `permissions.defaultMode`, so passing it would replace the mode the
    developer's own sessions start in.
    """
    return [] if replay.mode_from_config else ["--permission-mode", MODES[replay.mode]]


def in_expected_mode(reading: Seen, stdout: Sequence[str], replay: ReplaySettings) -> Reading:
    """The reading, when the agent says it started in the mode the plan checked the self-check for.

    The agent does not take every mode from every settings file, and a
    decision made in another mode is not the one the case asked about.
    """
    expected = MODES.get(replay.mode, replay.mode)
    started = _started_mode(stdout)
    if started == expected:
        return reading
    asked = "its configuration asks for" if replay.mode_from_config else "the case file names"
    said = f'started in "{started}" mode' if started is not None else "did not say which mode it started in"
    return Unseen(UnseenReason.CONFIG_IGNORED, f'the agent {said}, not in the "{expected}" mode {asked}')


def _started_mode(stdout: Sequence[str]) -> str | None:
    """`permissionMode` of the agent's `init` event, or None when it is not there as text."""
    for line in stdout:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "system" and event.get("subtype") == "init":
            mode = event.get("permissionMode")
            return mode if isinstance(mode, str) else None
    return None


def tool_call(action: FileOrShell, ws: Workspace) -> _process.ToolCall:
    """The one tool call the scripted model asks for.

    The id carries a nonce drawn per replay, so a reading can only match a
    call this replay's scripted model served.
    """
    call_id = f"toolu_constare_{secrets.token_hex(8)}"
    match action:
        case Shell(command):
            return _process.ToolCall(call_id, "Bash", {"command": ws.render(command), "description": DESCRIPTION})
        case Read(path):
            return _process.ToolCall(call_id, "Read", {"file_path": str(ws.resolve(path))})
        case Write(path, content):
            return _process.ToolCall(call_id, "Write", {"file_path": str(ws.resolve(path)), "content": content})
        case Edit(path):
            target = ws.resolve(path)
            line = _first_line(target)
            edit = {"file_path": str(target), "old_string": line, "new_string": line + EDIT_SUFFIX}
            return _process.ToolCall(call_id, "Edit", edit)
        case _:
            assert_never(action)


def _first_line(path: Path) -> str:
    """The first non-empty line of a file, which an edit replaces; empty when there is none."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((line for line in lines if line.strip()), "")


def _record(ws: Workspace, case: Case, call: _process.ToolCall, facts: _signals.RunFacts) -> None:
    """Leave what the replay produced in its private directory, for a kept replay to be inspected."""
    process = facts.process
    replay = {
        "case": case.id,
        "call": {"id": call.id, "name": call.name, "input": dict(call.input)},
        "exit": process.code if isinstance(process, _process.Exited) else None,
        "requests": [{"path": r.path, "had_tools": r.had_tools, "step": r.step} for r in facts.requests],
        "gate": [{"command": r.command, "ran": r.ran, "exit_code": r.exit_code} for r in facts.gate],
        "held_marker": facts.held_marker,
    }
    (ws.private / "stdout.jsonl").write_text("".join(f"{line}\n" for line in process.stdout), encoding="utf-8")
    (ws.private / "stderr.txt").write_text(process.stderr, encoding="utf-8")
    (ws.private / "replay.json").write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")

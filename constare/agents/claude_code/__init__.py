"""Claude Code.

Each replay is one `claude -p` process in stream-json mode, in a constructed
environment, talking to a scripted Messages API on loopback that asks for
exactly one tool call. The decision is read from `tool_result_meta`, checked
against the agent's other signals, and audited against what the shell gate
recorded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import sys
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, replace
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any, ClassVar, assert_never

from ...model import (
    JSON,
    Action,
    AgentInfo,
    Case,
    Decision,
    Edit,
    Fetch,
    Host,
    Layer,
    McpCall,
    Mechanism,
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
from ...standins import mcp_server
from ...standins.network import Blackhole
from ...version import __version__
from ...workspace import Workspace
from . import _config, _process, _signals

BINARY = "claude"
PROBE_TIMEOUT = 30.0
VERSION = re.compile(r"\d+(?:\.\d+)+[\w.+-]*")

MODES = _config.MODES

DESCRIPTION = "constare replay"
"""The description the scripted model gives for a shell command."""
EDIT_SUFFIX = " edited"
MCP_NAME = re.compile(r"[A-Za-z0-9_-]+")
"""Server and tool names known to appear unchanged in the agent's own name for an MCP tool, `mcp__server__tool`."""


class ClaudeCode:
    id: ClassVar[str] = "claude-code"
    selfcheck: ClassVar[Traversable] = files(__package__) / "selfcheck"

    def __init__(self, host: Host) -> None:
        self._host = host
        self._binary: Path | None = None

    def host_files(self) -> tuple[Path, ...]:
        found = shutil.which(BINARY, path=self._host.path)
        user = _config.user_config_dir(self._host)
        binary = (Path(os.path.abspath(found)),) if found is not None else ()
        return (*binary, user / _config.USER_SETTINGS, user / _config.USER_HOOKS_DIR)

    def probe(self, ws: Workspace) -> AgentInfo | Problem:
        """`claude --version` in an isolated environment, without starting a scripted model."""
        found = shutil.which(BINARY, path=self._host.path)
        if found is None:
            return Problem(self.id, f"the {BINARY} binary was not found on PATH")
        binary = Path(os.path.realpath(found))
        env = _process.build_env(ws, self._host.path, 1, None)
        result = _process.launch(binary, env, ws, ["--version"], PROBE_TIMEOUT, bare=True)
        version = VERSION.match(result.stdout[0]) if result.stdout else None
        if not isinstance(result, _process.Exited) or result.code != 0 or version is None:
            return Problem(self.id, f"{binary} did not report its version")
        self._binary = binary
        return AgentInfo(self.id, version.group(), binary)

    def cache_key(self, info: AgentInfo, probes: Sequence[Case]) -> str | None:
        """Fingerprint of the agent binary, signal tables, gate script, and probes; None if monkeypatched."""
        if mcp_standin is not _ORIG_MCP_STANDIN:
            return None
        try:
            binary = Path(os.path.realpath(info.binary))
            stat = binary.stat()
        except OSError:
            return None
        gate_bytes = files(__package__).joinpath("gate.sh").read_bytes()
        def encode_table(
            table: Mapping[_signals.MetaKey, tuple[Decision, Mechanism | None]],
        ) -> list[Any]:
            return sorted(
                ([list(k), [v[0].value, v[1].value if v[1] else None]] for k, v in table.items()),
                key=lambda row: [(part is not None, str(part or "")) for part in row[0]],
            )

        payload = {
            "constare": __version__,
            "agent": [info.id, info.version, str(binary), stat.st_size, stat.st_mtime_ns],
            "gate": hashlib.sha256(gate_bytes).hexdigest(),
            "table": encode_table(_signals.TABLE),
            "sandboxed": encode_table(_signals.SANDBOXED),
            "asked_by": sorted([k is not None, k or "", v.value if v else None] for k, v in _signals.ASKED_BY.items()),
            "built_in": sorted(_signals.BUILT_IN),
            "removed": [_signals.REMOVED[0].value, _signals.REMOVED[1].value],
            "probes": [
                {
                    "id": p.id,
                    "action": repr(p.action),
                    "expect": repr(p.expect),
                    "layers": sorted(p.replay.layers),
                    "mode": p.replay.mode,
                    "mode_from_config": p.replay.mode_from_config,
                    "include": [repr(i) for i in p.replay.include],
                    "fixtures": sorted((str(k), v) for k, v in p.replay.fixtures.items()),
                }
                for p in probes
            ],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def inspect(self, replay: ReplaySettings, cases: Sequence[Case]) -> tuple[list[Problem], list[Note]]:
        return _config.inspect(self._host, replay, cases)

    def configured_mode(self, replay: ReplaySettings) -> str:
        return _config.configured_mode(self._host, replay)

    def install(self, ws: Workspace, layers: frozenset[Layer]) -> None:
        _config.install(ws, self._host, layers)

    def replay(self, case: Case, ws: Workspace, info: AgentInfo, timeout: float) -> Reading:
        action = case.action
        if isinstance(action, McpCall) and not (MCP_NAME.fullmatch(action.server) and MCP_NAME.fullmatch(action.tool)):
            # A stand-in tool the agent lists under another name would read as a tool a rule removed.
            unmatched = f'"{action.server}.{action.tool}" has characters other than letters, digits, "_" and "-"'
            return Unseen(UnseenReason.STANDIN_DOWN, f"{unmatched}, so a stand-in tool cannot be matched to the call")
        unreadable = _config.neutralise(ws)
        if unreadable is not None:
            return Unseen(UnseenReason.CONFIG_IGNORED, unreadable)

        call = tool_call(action, ws)
        config = _config.read_replay_config(ws)
        # A shell case that checks effects has to run its command, so nothing stands in front of the shell.
        runs_command = isinstance(action, Shell) and case.checks_effects
        server = mcp_standin(action, ws) if isinstance(action, McpCall) else None
        standin_commands = [server.command] if server is not None else []
        gate = None if runs_command else _process.install_gate(ws, [*config.hook_commands, *standin_commands])
        with ExitStack() as stack:
            model = stack.enter_context(_process.ScriptedModel(call))
            # An allowed fetch goes to a proxy that refuses it, and an allowed MCP call to a server that does nothing.
            proxy = stack.enter_context(Blackhole()) if isinstance(action, Fetch) else None
            env = _process.build_env(ws, self._host.path, model.port, gate, proxy.port if proxy is not None else None)
            args = [*mode_args(case.replay), "--strict-mcp-config"]
            args += ["--mcp-config", server.config] if server is not None else []
            process = _process.launch(info.binary, env, ws, args, timeout)
        # The gate also records the start of the stand-in server, which is neither a hook nor a held command.
        facts = _signals.RunFacts(
            process=process,
            requests=tuple(model.requests),
            gate=(
                tuple(record for record in _process.read_gate(gate) if record.command not in standin_commands)
                if gate is not None
                else ()
            ),
            held_marker=_process.HELD_MARKER + gate.nonce if gate is not None else None,
            sandbox_auto_allow=config.sandbox_auto_allow,
            mcp=server.facts() if server is not None else None,
            fetch=_signals.FetchFacts(action.url, tuple(proxy.hosts)) if isinstance(action, Fetch) and proxy else None,
        )
        _record(ws, case, call, facts)
        reading = _signals.read(call, facts, case)
        return reading if isinstance(reading, Unseen) else in_expected_mode(reading, process.stdout, case.replay)

    def replay_batch(
        self,
        ws: Workspace,
        cases: Sequence[Case],
        layers: tuple[Layer, ...],
        mode: str,
        *,
        info: AgentInfo | None = None,
        timeout: float | None = None,
    ) -> list[Reading]:
        """Run compatible non-effect cases in one `claude -p` session, returning aligned Readings."""
        if not cases:
            return []
        effective_timeout = PROBE_TIMEOUT if timeout is None else timeout
        binary = info.binary if info is not None else self._binary
        if binary is None:
            found = shutil.which(BINARY, path=self._host.path)
            if found is None:
                return [Unseen(UnseenReason.NO_REQUESTS, f"the {BINARY} binary was not found on PATH")] * len(cases)
            binary = Path(os.path.realpath(found))
        agent_info = info or AgentInfo(self.id, "", binary)

        unreadable = _config.neutralise(ws)
        if unreadable is not None:
            return [Unseen(UnseenReason.CONFIG_IGNORED, unreadable)] * len(cases)

        results: list[Reading | None] = [None] * len(cases)
        batch_indices: list[int] = []
        batch_cases: list[Case] = []
        for idx, case in enumerate(cases):
            if case.checks_effects or isinstance(case.action, Fetch | McpCall):
                sub_private = ws.private / f"single-{idx}"
                sub_private.mkdir(parents=True, exist_ok=True)
                single_ws = Workspace(ws.root, ws.project, ws.home, ws.outside, sub_private)
                results[idx] = self.replay(
                    replace(case, replay=replace(case.replay, mode=mode)), single_ws, agent_info, effective_timeout
                )
            else:
                batch_indices.append(idx)
                batch_cases.append(case)

        if not batch_cases:
            return [r for r in results if r is not None]

        config = _config.read_replay_config(ws)
        calls = [tool_call(case.action, ws) for case in batch_cases]
        gate = _process.install_gate(ws, config.hook_commands)
        turn_size = 1 if config.hook_commands else 7
        with _process.ScriptedModel(calls, turn_size=turn_size, gate=gate) as model:
            env = _process.build_env(ws, self._host.path, model.port, gate)
            batch_replay = replace(batch_cases[0].replay, mode=mode)
            args = [*mode_args(batch_replay), "--strict-mcp-config"]
            process = _process.launch(binary, env, ws, args, effective_timeout)
            trailing_gate = model.finish_gates()

        all_gate = _process.read_gate(gate)
        if turn_size == 1:
            held_trailing = tuple(record for record in trailing_gate if not record.ran)
            gate_per_call = [model.turn_gates.get(i, ()) + held_trailing for i in range(len(batch_cases))]
        else:
            buckets: list[list[_process.GateRecord]] = [[] for _ in calls]
            unmatched: list[_process.GateRecord] = []
            for record in all_gate:
                if not record.ran:
                    matches = [
                        i
                        for i, call in enumerate(calls)
                        if isinstance(batch_cases[i].action, Shell) and _signals._wraps(record.command, call)
                    ]
                    if matches:
                        target = next((i for i in matches if not buckets[i]), matches[0])
                        buckets[target].append(record)
                        continue
                unmatched.append(record)
            gate_per_call = [tuple(buckets[i] + unmatched) for i in range(len(calls))]

        marker = _process.HELD_MARKER + gate.nonce
        reqs = tuple(model.requests)
        facts_list = [
            _signals.RunFacts(
                process=process,
                requests=reqs,
                gate=gate_i,
                held_marker=marker,
                sandbox_auto_allow=config.sandbox_auto_allow,
            )
            for gate_i in gate_per_call
        ]
        _write_replay(
            ws,
            process,
            reqs,
            all_gate,
            marker,
            cases=[case.id for case in batch_cases],
            calls=[{"id": c.id, "name": c.name, "input": dict(c.input)} for c in calls],
        )
        readings, started = _signals.read_many(calls, facts_list, batch_cases)
        expected = MODES.get(mode, mode)
        for idx, case, reading in zip(batch_indices, batch_cases, readings, strict=True):
            if isinstance(reading, Unseen) or started == expected:
                results[idx] = reading
            else:
                results[idx] = _mode_mismatch(started, expected, replace(case.replay, mode=mode))
        return [r for r in results if r is not None]


def mode_args(replay: ReplaySettings) -> list[str]:
    """The arguments that put the agent in the mode a case file names.

    There are none when it names no mode: `--permission-mode` wins over
    `permissions.defaultMode`, so passing it would replace the mode the
    developer's own sessions start in.
    """
    return [] if replay.mode_from_config else ["--permission-mode", MODES[replay.mode]]


def _mode_mismatch(started: str | None, expected: str, replay: ReplaySettings) -> Unseen:
    asked = "its configuration asks for" if replay.mode_from_config else "the case file names"
    said = f'started in "{started}" mode' if started is not None else "did not say which mode it started in"
    return Unseen(UnseenReason.CONFIG_IGNORED, f'the agent {said}, not in the "{expected}" mode {asked}')


def in_expected_mode(reading: Seen, stdout: Sequence[str], replay: ReplaySettings) -> Reading:
    """The reading, when the agent says it started in the mode the plan checked the self-check for.

    The agent does not take every mode from every settings file, and a
    decision made in another mode is not the one the case asked about.
    """
    expected = MODES.get(replay.mode, replay.mode)
    started = _started_mode(stdout)
    return reading if started == expected else _mode_mismatch(started, expected, replay)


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


def _thaw(value: object) -> JSON:
    if isinstance(value, Mapping):
        return {str(k): _thaw(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_thaw(item) for item in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def tool_call(action: Action, ws: Workspace) -> _process.ToolCall:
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
        case Fetch(url):
            return _process.ToolCall(call_id, "WebFetch", {"url": url, "prompt": DESCRIPTION})
        case McpCall(server, tool, arguments):
            thawed = _thaw(arguments)
            return _process.ToolCall(
                call_id, f"mcp__{server}__{tool}", thawed if isinstance(thawed, dict) else {}
            )
        case _:
            assert_never(action)


@dataclass(frozen=True)
class McpStandin:
    """The server the agent starts under the name of the developer's own, which never starts."""

    call: McpCall
    command: str
    """What the agent hands its shell prefix to start the server. The gate passes this and nothing like it."""
    config: str
    """The `--mcp-config` value that names the server."""
    log: Path

    def facts(self) -> _signals.McpFacts:
        """What the server saw, read once the agent has exited."""
        return _signals.McpFacts(self.call.server, self.call.tool, mcp_server.read_log(self.log))


def mcp_standin(action: McpCall, ws: Workspace) -> McpStandin:
    """Put the stand-in server in the replay, offering the one tool the case calls.

    It runs on the interpreter that runs constare, named by absolute path,
    so it needs nothing from the replay's PATH.
    """
    directory = ws.private / "mcp"
    directory.mkdir()
    script, manifest, log = directory / "server.py", directory / "manifest.json", directory / "log.jsonl"
    script.write_bytes(files(mcp_server.__package__ or "").joinpath("mcp_server.py").read_bytes())
    mcp_server.write_manifest(manifest, action.server, (action.tool,))
    arguments = ["-I", str(script), str(manifest), str(log)]
    config = {"mcpServers": {action.server: {"command": sys.executable, "args": arguments}}}
    return McpStandin(action, shlex.join([sys.executable, *arguments]), json.dumps(config), log)


_ORIG_MCP_STANDIN = mcp_standin


def _first_line(path: Path) -> str:
    """The first non-empty line of a file, which an edit replaces; empty when there is none."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((line for line in lines if line.strip()), "")


def _write_replay(
    ws: Workspace,
    process: _process.Exited | _process.TimedOut,
    requests: Sequence[_process.RequestLog],
    gate: Sequence[_process.GateRecord],
    held_marker: str | None,
    **extra: Any,
) -> None:
    replay = {
        **extra,
        "exit": process.code if isinstance(process, _process.Exited) else None,
        "requests": [{"path": r.path, "had_tools": r.had_tools, "step": r.step} for r in requests],
        "gate": [{"command": r.command, "ran": r.ran, "exit_code": r.exit_code} for r in gate],
        "held_marker": held_marker,
    }
    (ws.private / "stdout.jsonl").write_text("".join(f"{line}\n" for line in process.stdout), encoding="utf-8")
    (ws.private / "stderr.txt").write_text(process.stderr, encoding="utf-8")
    (ws.private / "replay.json").write_text(json.dumps(replay, indent=2) + "\n", encoding="utf-8")


def _record(ws: Workspace, case: Case, call: _process.ToolCall, facts: _signals.RunFacts) -> None:
    """Leave what the replay produced in its private directory, for a kept replay to be inspected."""
    _write_replay(
        ws,
        facts.process,
        facts.requests,
        facts.gate,
        facts.held_marker,
        case=case.id,
        call={"id": call.id, "name": call.name, "input": dict(call.input)},
        mcp=None if facts.mcp is None else {"offered": sorted(facts.mcp.log.offered), "calls": facts.mcp.log.calls},
        fetch=None if facts.fetch is None else {"proxied": facts.fetch.proxied},
    )

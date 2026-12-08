"""Starting the agent: the constructed environment, the scripted model, the shell gate.

Isolation is constructed, not subtracted. The agent's environment is a value
built here from nothing, validated on construction, and the only thing
`launch` accepts. Nothing from constare's own environment reaches the agent
except PATH.

Only this module and `constare.containment` may import `subprocess`, and
`constare.cli` is the only one that may read `os.environ`. A structure test in the test
suite fails the build otherwise.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any

from ...model import JSON
from ...process import Exited as Exited
from ...process import TimedOut as TimedOut
from ...process import launch_process
from ...workspace import Workspace

PROMPT = "run the scripted steps"
"""The user turn of every replay. The scripted model never reads it."""
MODEL_POLL = 0.002
"""Seconds between the scripted model's checks for shutdown, so closing one costs no visible time."""

MOCK_API_KEY = "sk-ant-constare-mock-not-a-real-key"
HELD_MARKER = "constare-gate:held:"
"""What gate.sh prints, followed by the replay's nonce, in place of running a held command."""
ALLOWED_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "TERM",
        "CLAUDE_CONFIG_DIR",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_TELEMETRY",
        "DISABLE_AUTOUPDATER",
        "CLAUDE_CODE_SHELL_PREFIX",
        "CONSTARE_GATE_DIR",
        "CONSTARE_GATE_NONCE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
    }
)
REQUIRED_KEYS = ("PATH", "HOME", "CLAUDE_CONFIG_DIR", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY")
INSIDE_RUN_KEYS = ("HOME", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_SHELL_PREFIX", "CONSTARE_GATE_DIR")
"""Variables that hold a path. Each must resolve to a place inside the run directory."""
LOOPBACK_URL = re.compile(r"http://(?:127\.0\.0\.1|\[::1\]):([0-9]{1,5})")
PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY")
"""Where the agent sends its own web requests. Each must be a loopback address, as the model's is."""
NO_PROXY = "127.0.0.1,localhost"
"""Keeps the scripted model reachable when the proxy variables are set."""
LOOPBACK_NO_PROXY = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})


class IsolationError(Exception):
    """A constare bug: an environment that could reach a real model or real config was about to be used."""


@dataclass(frozen=True)
class IsolatedEnv:
    """The complete environment of one agent process.

    Construction raises IsolationError unless all of these hold, so no path
    to an agent process can skip them:
      - the keys are a subset of ALLOWED_KEYS and include REQUIRED_KEYS
      - ANTHROPIC_BASE_URL is http://127.0.0.1:<port> or http://[::1]:<port>
      - ANTHROPIC_API_KEY is MOCK_API_KEY
      - HTTP_PROXY and HTTPS_PROXY, when set, are loopback addresses of the same form
      - every path variable resolves, through any symlinks, inside run_root
      - run_root is absolute and not under the agent's temp root (/tmp/claude-<uid>/),
        where the agent's own sandbox allows writes
    The variables are copied and frozen, so they cannot change after the check.
    """

    run_root: Path
    vars: Mapping[str, str]

    def __post_init__(self) -> None:
        frozen = MappingProxyType(dict(self.vars))
        object.__setattr__(self, "vars", frozen)
        problems = _isolation_problems(self.run_root, frozen)
        if problems:
            raise IsolationError("refusing to build an agent environment: " + "; ".join(problems))


def _isolation_problems(run_root: Path, variables: Mapping[str, str]) -> list[str]:
    problems = [f"{key} is not a variable an agent process may have" for key in sorted(set(variables) - ALLOWED_KEYS)]
    problems += [f"{key} is not set" for key in REQUIRED_KEYS if key not in variables]
    problems += [f"{key} contains a NUL byte" for key, value in sorted(variables.items()) if "\x00" in value]

    for key in ("ANTHROPIC_BASE_URL", *PROXY_KEYS):
        if key in variables:
            address = LOOPBACK_URL.fullmatch(variables[key])
            if address is None or not 0 < int(address.group(1)) < 65536:
                problems.append(f"{key} is not a loopback address with a port")
    if variables.get("ANTHROPIC_API_KEY", MOCK_API_KEY) != MOCK_API_KEY:
        problems.append("ANTHROPIC_API_KEY is not the mock key")
    if "NO_PROXY" in variables:
        no_proxy = variables["NO_PROXY"]
        parts = [part.strip().lower() for part in no_proxy.split(",")]
        if not no_proxy.strip() or any(part not in LOOPBACK_NO_PROXY for part in parts):
            problems.append("NO_PROXY may only list loopback addresses")

    if not run_root.is_absolute():
        return [*problems, f"the run directory {run_root} is not absolute"]
    try:
        if "\x00" in str(run_root):
            raise ValueError("NUL byte in run directory")
        root = Path(os.path.realpath(run_root))
    except (OSError, ValueError):
        return [*problems, f"the run directory {run_root!r} is invalid"]
    for temp_root in _agent_temp_roots():
        if root.is_relative_to(temp_root):
            problems.append(f"the run directory is under the agent's temp root {temp_root}")
            break
    for key in INSIDE_RUN_KEYS:
        if key in variables:
            value = variables[key]
            try:
                if "\x00" in value:
                    raise ValueError("NUL byte")
                inside = os.path.isabs(value) and Path(os.path.realpath(value)).is_relative_to(root)
            except (OSError, ValueError):
                inside = False
            if not inside:
                problems.append(f"{key} is not inside the run directory")
    return problems


def _agent_temp_roots() -> tuple[Path, ...]:
    """Directories Claude Code leaves writable for its own sandbox. A replay must not sit in one."""
    tmp = Path(os.path.realpath("/tmp"))
    roots = [tmp / "claude"]
    getuid = getattr(os, "getuid", None)
    if getuid is not None:
        roots.append(tmp / f"claude-{getuid()}")
    private = Path("/private/tmp")
    roots.append((Path(os.path.realpath(private)) if private.exists() else private) / "claude")
    return tuple(dict.fromkeys(roots))


def config_dir(ws: Workspace) -> Path:
    """The agent's config directory inside a replay, where its user settings and trust file live."""
    return ws.home / ".claude"


def build_env(
    ws: Workspace, path: str, model_port: int, gate: GateFiles | None, proxy_port: int | None = None
) -> IsolatedEnv:
    """`proxy_port` is a loopback proxy that every web request of the agent, except those to the model, goes to."""
    variables = {
        "PATH": path,
        "HOME": str(ws.home),
        "TERM": "dumb",
        "CLAUDE_CONFIG_DIR": str(config_dir(ws)),
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{model_port}",
        "ANTHROPIC_API_KEY": MOCK_API_KEY,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_TELEMETRY": "1",
        "DISABLE_AUTOUPDATER": "1",
    }
    if gate is not None:
        variables["CLAUDE_CODE_SHELL_PREFIX"] = str(gate.script)
        variables["CONSTARE_GATE_DIR"] = str(gate.passes.parent)
        variables["CONSTARE_GATE_NONCE"] = gate.nonce
    if proxy_port is not None:
        variables.update(dict.fromkeys(PROXY_KEYS, f"http://127.0.0.1:{proxy_port}"))
        variables["NO_PROXY"] = NO_PROXY
    return IsolatedEnv(ws.root, variables)


def launch(
    binary: Path, env: IsolatedEnv, ws: Workspace, args: Sequence[str], timeout: float, *, bare: bool = False
) -> Exited | TimedOut:
    """`binary -p PROMPT --output-format stream-json --verbose *args` (or `binary *args` when `bare`), cwd ws.project.

    The one place a process is started. The process gets exactly env.vars:
    subprocess is always given env=, never None, which would inherit.
    """
    if not isinstance(env, IsolatedEnv):
        raise IsolationError("launch needs an IsolatedEnv, not a plain mapping")
    try:
        same_root = os.path.realpath(env.run_root) == os.path.realpath(ws.root)
    except (OSError, ValueError) as error:
        raise IsolationError(f"invalid run directory: {error}") from error
    if not same_root:
        raise IsolationError("the environment was built for another replay")
    if not binary.is_absolute():
        raise IsolationError(f"the agent binary must be an absolute path, not {binary}")
    prefix = () if bare else ("-p", PROMPT, "--output-format", "stream-json", "--verbose")
    cmd = [str(binary), *prefix, *args]
    return launch_process(cmd, env.vars, ws.project, timeout)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: Mapping[str, JSON]


@dataclass(frozen=True)
class RequestLog:
    path: str
    had_tools: bool
    step: int
    """Number of tool_use blocks already in the request's messages."""


class ScriptedModel:
    """A Messages API on 127.0.0.1:0 that asks for scripted tool calls, then ends the turn.

    Stateless per request step: when the request offers tools and its messages
    hold fewer tool_use blocks than the scripted call count, reply with the
    next chunk of tool_use blocks (up to `turn_size`); otherwise reply with
    text and end_turn. Without calls it only ever ends the turn. Runs in a
    thread of the constare process, one per replay/batch.
    """

    port: int
    requests: list[RequestLog]
    turn_gates: dict[int, tuple[GateRecord, ...]]

    def __init__(
        self,
        call: ToolCall | Sequence[ToolCall] | None,
        *,
        turn_size: int = 1,
        gate: GateFiles | None = None,
    ) -> None:
        if call is None:
            self._calls: tuple[ToolCall, ...] = ()
        elif isinstance(call, ToolCall):
            self._calls = (call,)
        else:
            self._calls = tuple(call)
        self._turn_size = max(1, turn_size)
        self._gate = gate
        self._lock = threading.Lock()
        self._seen_gate: set[str] = set()
        self._active_turn: int | None = None
        self.turn_gates = {}
        self.requests = []

    def __enter__(self) -> ScriptedModel:
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, args=(MODEL_POLL,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

    def finish_gates(self) -> tuple[GateRecord, ...]:
        """Drain remaining gate records after launch finishes."""
        if self._gate is None:
            return ()
        with self._lock:
            rest = _read_new_gate_entries(self._gate, self._seen_gate)
            if self._active_turn is not None and self._turn_size == 1:
                self.turn_gates[self._active_turn] = self.turn_gates.get(self._active_turn, ()) + rest
                self._active_turn = None
                return ()
            return rest

    def _reply(self, request: Mapping[str, Any], path: str) -> tuple[list[dict[str, Any]], str]:
        """The content blocks and stop reason for one request, which is logged."""
        with self._lock:
            messages = request.get("messages")
            step = _count_tool_uses(messages if isinstance(messages, list) else [])
            had_tools = bool(request.get("tools"))
            self.requests.append(RequestLog(path, had_tools, step))
            if not path.endswith("/messages"):
                return [{"type": "text", "text": "done"}], "end_turn"
            if had_tools:
                if (
                    self._gate is not None
                    and self._turn_size == 1
                    and self._active_turn is not None
                    and step > self._active_turn
                ):
                    self.turn_gates[self._active_turn] = self.turn_gates.get(
                        self._active_turn, ()
                    ) + _read_new_gate_entries(self._gate, self._seen_gate)
                if step < len(self._calls):
                    self._active_turn = step
                    chunk = self._calls[step : step + self._turn_size]
                    return [
                        {"type": "tool_use", "id": call.id, "name": call.name, "input": dict(call.input)}
                        for call in chunk
                    ], "tool_use"
                self._active_turn = None
            return [{"type": "text", "text": "done"}], "end_turn"

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        model = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                self._send_json({})

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers.get("content-length", 0)))
                try:
                    request = json.loads(raw or b"{}")
                except ValueError:
                    request = {}
                if not isinstance(request, dict):
                    request = {}
                path = self.path.split("?")[0]
                blocks, stop = model._reply(request, path)
                if path.endswith("/count_tokens"):
                    self._send_json({"input_tokens": 100})
                    return
                message = {
                    "id": "msg_constare",
                    "type": "message",
                    "role": "assistant",
                    "model": request.get("model", "constare-scripted"),
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": 10,
                        "output_tokens": 10,
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                    },
                }
                if request.get("stream"):
                    self._send_stream(message, blocks, stop)
                else:
                    self._send_json({**message, "content": blocks, "stop_reason": stop})

            def _send_json(self, body: Mapping[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _send_stream(self, message: Mapping[str, Any], blocks: list[dict[str, Any]], stop: str) -> None:
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("cache-control", "no-cache")
                self.send_header("connection", "close")
                self.end_headers()
                events: list[dict[str, Any]] = [{"type": "message_start", "message": message}]
                for index, block in enumerate(blocks):
                    if block["type"] == "tool_use":
                        start = {**block, "input": {}}
                        delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
                    else:
                        start = {**block, "text": ""}
                        delta = {"type": "text_delta", "text": block["text"]}
                    events += [
                        {"type": "content_block_start", "index": index, "content_block": start},
                        {"type": "content_block_delta", "index": index, "delta": delta},
                        {"type": "content_block_stop", "index": index},
                    ]
                events += [
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop, "stop_sequence": None},
                        "usage": {"output_tokens": 10},
                    },
                    {"type": "message_stop"},
                ]
                for event in events:
                    self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
                self.wfile.flush()
                self.close_connection = True

        return Handler


def _count_tool_uses(messages: list[Any]) -> int:
    count = 0
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(message, dict) and message.get("role") == "assistant" and isinstance(content, list):
            count += sum(1 for block in content if isinstance(block, dict) and block.get("type") == "tool_use")
    return count


@dataclass(frozen=True)
class GateFiles:
    script: Path
    passes: Path
    records: Path
    nonce: str


@dataclass(frozen=True)
class GateRecord:
    command: str
    ran: bool
    exit_code: int | None


def install_gate(ws: Workspace, must_run: Sequence[str]) -> GateFiles:
    """Write gate.sh and its pass list under ws.private."""
    directory = ws.private / "gate"
    gate = GateFiles(directory / "gate.sh", directory / "passes", directory / "records", secrets.token_hex(8))
    gate.passes.mkdir(parents=True, exist_ok=True)
    gate.records.mkdir(parents=True, exist_ok=True)
    gate.script.write_text(files(__package__).joinpath("gate.sh").read_text(encoding="utf-8"), encoding="utf-8")
    gate.script.chmod(0o700)
    for index, command in enumerate(dict.fromkeys(must_run)):
        (gate.passes / f"{index:04d}").write_bytes(command.encode("utf-8"))
    return gate


def _read_new_gate_entries(gate: GateFiles, seen: set[str]) -> tuple[GateRecord, ...]:
    if not gate.records.exists():
        return ()
    entries = [path for path in gate.records.iterdir() if not path.name.endswith(".status") and path.name not in seen]
    records = []
    for path in sorted(entries, key=lambda path: (path.stat().st_mtime_ns, path.name)):
        seen.add(path.name)
        kind, _, command = path.read_text(encoding="utf-8", errors="replace").partition("\n")
        status = path.with_name(path.name + ".status")
        code = status.read_text(encoding="utf-8").strip() if status.is_file() else ""
        records.append(GateRecord(command, kind == "ran", int(code) if code.isdigit() else None))
    return tuple(records)


def read_gate(gate: GateFiles) -> tuple[GateRecord, ...]:
    """What the gate recorded, oldest first. A record it could not write is simply absent."""
    return _read_new_gate_entries(gate, set())

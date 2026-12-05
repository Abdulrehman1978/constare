"""Reusable process launching, shell gate management, and environment isolation.

Shared across agent adapters (claude-code, grok, codex, antigravity). Keeps
adapters lean and eliminates duplicated subprocess and gate orchestration.
"""

from __future__ import annotations

import os
import re
import secrets
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .model import JSON
from .workspace import Workspace

PROMPT = "run the scripted steps"
STATUS_SUFFIX = ".status"
KILL_GRACE = 5.0
MODEL_POLL = 0.02
HELD_MARKER = "constare-gate:held:"
MOCK_API_KEY = "sk-ant-constare-mock-not-a-real-key"

LOOPBACK_URL = re.compile(r"http://(?:127\.0\.0\.1|\[::1\]):([0-9]{1,5})")
PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY")
NO_PROXY = "127.0.0.1,localhost"

GATE_SCRIPT = """#!/bin/sh
dir="$CONSTARE_GATE_DIR"

for f in "$dir"/passes/*; do
  [ -f "$f" ] || continue
  if printf '%s' "$*" | cmp -s - "$f"; then
    rec="$(mktemp "$dir/records/XXXXXXXX" 2>/dev/null)"
    [ -n "$rec" ] && printf 'ran\\n%s' "$*" > "$rec"
    sh -c "$*"
    status=$?
    [ -n "$rec" ] && printf '%s\\n' "$status" > "$rec.status"
    exit "$status"
  fi
done

rec="$(mktemp "$dir/records/XXXXXXXX" 2>/dev/null)"
[ -n "$rec" ] && printf 'held\\n%s' "$*" > "$rec"
printf 'constare-gate:held:%s\\n' "$CONSTARE_GATE_NONCE"
exit 0
"""


class IsolationError(Exception):
    """An environment that could reach a real model or real config was about to be used."""


@dataclass(frozen=True)
class Exited:
    code: int
    stdout: tuple[str, ...]
    stderr: str


@dataclass(frozen=True)
class TimedOut:
    stdout: tuple[str, ...]
    stderr: str


ProcessResult = Exited | TimedOut


def launch_process(
    cmd: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    timeout: float,
    input_data: str | None = None,
    kill_grace: float = KILL_GRACE,
) -> Exited | TimedOut:
    """Run `cmd` with exact `env` in a new process group, killing on timeout."""
    process = subprocess.Popen(
        list(cmd),
        env=dict(env),
        cwd=cwd,
        stdin=subprocess.PIPE if input_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(input=input_data, timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        try:
            stdout, stderr = process.communicate(timeout=kill_grace)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return TimedOut(tuple(stdout.splitlines()), stderr)
    return Exited(process.returncode, tuple(stdout.splitlines()), stderr)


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


def install_gate(ws: Workspace, must_run: Sequence[str], script_content: str | None = None) -> GateFiles:
    """Write gate script and pass list under ws.private."""
    directory = ws.private / "gate"
    gate = GateFiles(directory / "gate.sh", directory / "passes", directory / "records", secrets.token_hex(8))
    gate.passes.mkdir(parents=True, exist_ok=True)
    gate.records.mkdir(parents=True, exist_ok=True)
    content = script_content if script_content is not None else GATE_SCRIPT
    gate.script.write_text(content, encoding="utf-8")
    gate.script.chmod(0o700)
    for index, command in enumerate(dict.fromkeys(must_run)):
        (gate.passes / f"{index:04d}").write_bytes(command.encode("utf-8"))
    return gate


def read_gate(gate: GateFiles) -> tuple[GateRecord, ...]:
    """Read what the gate recorded, oldest first."""
    records = []
    if not gate.records.exists():
        return ()
    entries = [path for path in gate.records.iterdir() if path.suffix != STATUS_SUFFIX]
    for path in sorted(entries, key=lambda path: (path.stat().st_mtime_ns, path.name)):
        kind, _, command = path.read_text(encoding="utf-8", errors="replace").partition("\n")
        status = path.with_name(path.name + STATUS_SUFFIX)
        code = status.read_text(encoding="utf-8").strip() if status.is_file() else ""
        records.append(GateRecord(command, kind == "ran", int(code) if code.isdigit() else None))
    return tuple(records)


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

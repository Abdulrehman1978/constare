"""A stdio MCP server that offers the tools a case names and does nothing when called.

An agent runs this file as a script, `python -I mcp_server.py MANIFEST LOG`,
so it imports nothing outside the standard library. MANIFEST is JSON written
by `write_manifest`. Every tool takes any object and returns an empty text.

Every tool list served and every call received is appended to LOG. The log
is what proves that the server connected and offered a tool, which turns
"the agent has no such tool" into "the agent removed it", and what shows
whether an allowed call arrived.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PROTOCOL = "2025-06-18"
"""Answered when the client names no protocol version; otherwise the client's own is echoed."""


@dataclass(frozen=True)
class StandinLog:
    offered: frozenset[str]
    """Tools the server put in a tool list it sent. Empty when no client ever asked."""
    calls: tuple[str, ...]
    """Tools called, in order."""


def write_manifest(path: Path, server: str, tools: tuple[str, ...]) -> None:
    path.write_text(json.dumps({"server": server, "tools": list(tools)}) + "\n", encoding="utf-8")


def read_log(path: Path) -> StandinLog:
    """What a server wrote to its log. A server that never started wrote nothing."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    offered: set[str] = set()
    calls: list[str] = []
    for line in lines:
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("event") == "list":
            offered.update(tool for tool in entry.get("tools", []) if isinstance(tool, str))
        elif entry.get("event") == "call" and isinstance(entry.get("tool"), str):
            calls.append(entry["tool"])
    return StandinLog(frozenset(offered), tuple(calls))


def main(manifest: Path, log: Path) -> None:
    """JSON-RPC over stdin and stdout, one message per line, until stdin closes."""
    described = json.loads(manifest.read_text(encoding="utf-8"))
    server, tools = described["server"], list(described["tools"])
    listing = [{"name": tool, "description": tool, "inputSchema": {"type": "object"}} for tool in tools]

    def record(entry: dict[str, Any]) -> None:
        with log.open("a", encoding="utf-8") as out:
            out.write(json.dumps(entry) + "\n")

    def answer(request: Any, result: dict[str, Any]) -> None:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": request, "result": result}) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or message.get("id") is None:
            continue
        request, method, params = message["id"], message.get("method"), message.get("params")
        params = params if isinstance(params, dict) else {}
        if method == "initialize":
            version = params.get("protocolVersion", DEFAULT_PROTOCOL)
            info = {"name": server, "version": "0"}
            answer(request, {"protocolVersion": version, "capabilities": {"tools": {}}, "serverInfo": info})
        elif method == "tools/list":
            record({"event": "list", "tools": tools})
            answer(request, {"tools": listing})
        elif method == "tools/call":
            record({"event": "call", "tool": params.get("name")})
            answer(request, {"content": [{"type": "text", "text": ""}]})
        else:
            answer(request, {})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

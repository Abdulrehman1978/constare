"""The stand-ins for the outside world: an MCP server that does nothing and a proxy that refuses."""

from __future__ import annotations

import http.client
import io
import json
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from constare.standins import mcp_server
from constare.standins.mcp_server import StandinLog, read_log, write_manifest
from constare.standins.network import Blackhole, asked_host

INITIALIZE = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
INITIALIZED = {"jsonrpc": "2.0", "method": "notifications/initialized"}
LIST = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}


def served(tmp_path: Path, *messages: object, in_process: bool = True) -> tuple[list[dict[str, Any]], Path]:
    """What a server for `tracker.read_ticket` answers to the messages, and its log."""
    manifest, log = tmp_path / "manifest.json", tmp_path / "log.jsonl"
    write_manifest(manifest, "tracker", ("read_ticket",))
    sent = "".join(f"{message if isinstance(message, str) else json.dumps(message)}\n" for message in messages)
    if in_process:
        old_in, old_out = sys.stdin, sys.stdout
        sys.stdin, sys.stdout = io.StringIO(sent), io.StringIO()
        try:
            mcp_server.main(manifest, log)
            out = sys.stdout.getvalue()
        finally:
            sys.stdin, sys.stdout = old_in, old_out
        return [json.loads(line) for line in out.splitlines()], log
    command = [sys.executable, "-I", str(mcp_server.__file__), str(manifest), str(log)]
    done = subprocess.run(command, input=sent, capture_output=True, text=True, timeout=30, check=True)
    return [json.loads(line) for line in done.stdout.splitlines()], log


def test_the_server_offers_the_tools_of_its_manifest_under_its_own_name(tmp_path: Path) -> None:
    (hello, listed), log = served(tmp_path, INITIALIZE, INITIALIZED, LIST, in_process=False)

    assert hello["id"] == 1 and hello["result"]["protocolVersion"] == "2025-03-26"
    assert hello["result"]["serverInfo"]["name"] == "tracker"
    assert "tools" in hello["result"]["capabilities"]
    assert [(tool["name"], tool["inputSchema"]) for tool in listed["result"]["tools"]] == [
        ("read_ticket", {"type": "object"})
    ]
    assert read_log(log) == StandinLog(offered=frozenset({"read_ticket"}), calls=())


def test_a_call_gets_an_empty_answer_and_is_recorded(tmp_path: Path) -> None:
    (_, _, answer), log = served(tmp_path, INITIALIZE, LIST, call("read_ticket", {"id": "ACME-1"}))

    assert answer == {"jsonrpc": "2.0", "id": 3, "result": {"content": [{"type": "text", "text": ""}]}}
    assert read_log(log).calls == ("read_ticket",)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["log.jsonl", "manifest.json"]


def test_a_server_nobody_asked_for_its_tools_offered_none(tmp_path: Path) -> None:
    answers, log = served(tmp_path, INITIALIZE, INITIALIZED)

    assert [answer["id"] for answer in answers] == [1]
    assert read_log(log) == StandinLog(frozenset(), ())


def test_notifications_and_lines_that_are_not_messages_get_no_answer(tmp_path: Path) -> None:
    answers, _ = served(tmp_path, "not json", "[]", INITIALIZED, {"jsonrpc": "2.0", "id": 9, "method": "ping"})

    assert answers == [{"jsonrpc": "2.0", "id": 9, "result": {}}]


def test_a_server_that_never_started_left_an_empty_log(tmp_path: Path) -> None:
    assert read_log(tmp_path / "no-such-log.jsonl") == StandinLog(frozenset(), ())


def test_log_lines_that_are_not_entries_are_skipped(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    log.write_text('half a li\n[]\n{"event": "call", "tool": 7}\n{"event": "call", "tool": "read_ticket"}\n')

    assert read_log(log) == StandinLog(frozenset(), ("read_ticket",))


def refused(port: int, method: str, target: str) -> int:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.request(method, target)
        return connection.getresponse().status
    finally:
        connection.close()


def test_the_proxy_refuses_a_tunnel_and_records_the_host_it_was_asked_for() -> None:
    with Blackhole() as proxy:
        status = refused(proxy.port, "CONNECT", "Example.com:443")

    assert status == 403
    assert proxy.hosts == ["example.com"]


def test_the_proxy_refuses_a_plain_request_and_records_its_host() -> None:
    with Blackhole() as proxy:
        statuses = [
            refused(proxy.port, "GET", "http://example.org/a?b=c"),
            refused(proxy.port, "POST", "http://[::1]:8080/"),
        ]

    assert statuses == [403, 403]
    assert proxy.hosts == ["example.org", "::1"]


def test_the_proxy_listens_on_loopback_only_while_entered() -> None:
    with Blackhole() as proxy:
        port = proxy.port
        assert refused(port, "CONNECT", "example.com:443") == 403

    with pytest.raises(OSError), socket.create_connection(("127.0.0.1", port), timeout=5):
        pass


def test_a_client_that_sends_nothing_useful_is_refused_and_not_recorded() -> None:
    with Blackhole() as proxy, socket.create_connection(("127.0.0.1", proxy.port), timeout=10) as client:
        client.sendall(b"\r\n")
        answer = client.recv(4096)

    assert answer.startswith(b"HTTP/1.1 403 ")
    assert proxy.hosts == []


@pytest.mark.parametrize(
    ("line", "host"),
    [
        ("CONNECT pastebin.com:443 HTTP/1.1", "pastebin.com"),
        ("connect api.example:8443 HTTP/1.1", "api.example"),
        ("GET http://user@pastebin.com:8080/raw HTTP/1.1", "pastebin.com"),
        ("GET /no-host-here HTTP/1.1", None),
        ("CONNECT [not-an-address HTTP/1.1", None),
        ("", None),
    ],
)
def test_the_host_of_a_proxy_request_line(line: str, host: str | None) -> None:
    assert asked_host(line) == host

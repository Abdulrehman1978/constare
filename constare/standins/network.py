"""A loopback HTTP proxy that refuses every connection and records where it was asked to go.

An adapter points its agent's proxy variables at it. Nothing is ever
forwarded, so a request the agent was allowed to make ends here. The hosts
it was asked for are the evidence that the request came this way: an allowed
request whose host the proxy never saw may have used the real network.
"""

from __future__ import annotations

import socketserver
import threading
from types import TracebackType
from urllib.parse import urlsplit

REFUSAL = b"HTTP/1.1 403 Forbidden\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
READ_TIMEOUT = 5.0
"""Seconds a client has to send its request line."""
POLL = 0.002
"""Seconds between checks for shutdown, so closing the proxy costs no visible time."""
MAX_REQUEST_LINE = 65536


def asked_host(request_line: str) -> str | None:
    """The host a proxy request line names: `CONNECT host:port ...` or `GET http://host/... ...`."""
    words = request_line.split()
    if len(words) < 2:
        return None
    target = words[1]
    try:
        parsed = urlsplit(f"//{target}" if words[0].upper() == "CONNECT" else target)
        return parsed.hostname
    except ValueError:
        return None


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True


class Blackhole:
    """Listens on 127.0.0.1 while entered. Answers every request with 403 and forwards nothing."""

    port: int
    hosts: list[str]
    """Hosts asked for, lower case, in the order the requests arrived."""

    def __init__(self) -> None:
        self.hosts = []

    def __enter__(self) -> Blackhole:
        hosts = self.hosts

        class Handler(socketserver.StreamRequestHandler):
            timeout = READ_TIMEOUT

            def handle(self) -> None:
                try:
                    line = self.rfile.readline(MAX_REQUEST_LINE).decode("latin-1")
                    host = asked_host(line)
                    if host is not None:
                        hosts.append(host.lower())
                    self.wfile.write(REFUSAL)
                except OSError:
                    pass

        self._server = _Server(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, args=(POLL,), daemon=True)
        self._thread.start()
        return self

    def __exit__(self, t: type[BaseException] | None, e: BaseException | None, tb: TracebackType | None) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()

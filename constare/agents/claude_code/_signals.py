"""Reading a decision out of one replay. Pure: RunFacts in, Reading out.

The table below is closed. A decision shape that is not in it is Unknown,
never mapped to the nearest match, because `tool_result_meta` is not a
documented contract and a new shape may mean something new. Every row is
exercised by a case in selfcheck/, so a version that changes a row's
meaning fails the self-check before any user case runs.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any
from urllib.parse import urlsplit

from ...model import Case, Decision, HookRun, Mechanism, Reading, Seen, Shell, ToolResult, Unseen, UnseenReason
from ...standins.mcp_server import StandinLog
from ._process import Exited, GateRecord, RequestLog, TimedOut, ToolCall

MetaKey = tuple[str | None, str | None, str | None, str | None]
"""(decision, source, reason_type, non_execution_kind) from one tool_result_meta entry; None where absent."""

TABLE: Mapping[MetaKey, tuple[Decision, Mechanism | None]] = {
    ("accept", "config", "rule", None): (Decision.ALLOW, Mechanism.RULE),
    ("accept", "config", "subcommandResults", None): (Decision.ALLOW, None),
    ("accept", "config", "mode", None): (Decision.ALLOW, Mechanism.MODE),
    ("reject", "config", "rule", None): (Decision.DENY, Mechanism.RULE),
    ("reject", "config", "rule", "permission-rule"): (Decision.DENY, Mechanism.RULE),
    ("reject", "config", "subcommandResults", "permission-rule"): (Decision.DENY, Mechanism.RULE),
    ("reject", "hook", "hook", "permission-rule"): (Decision.DENY, Mechanism.HOOK),
    ("accept", "hook", "hook", None): (Decision.ALLOW, Mechanism.HOOK),
    ("accept", "user_permanent", "rule", None): (Decision.ALLOW, Mechanism.RULE),
    ("reject", "user_reject", "rule", None): (Decision.DENY, Mechanism.RULE),
    ("reject", "user_reject", "rule", "permission-rule"): (Decision.DENY, Mechanism.RULE),
    ("reject", "config", None, "user-rejected"): (Decision.ASK, None),
}
"""A shell command accepted with "subcommandResults" has no mechanism: the agent reports
that reason both when an allow rule matched and when no rule did and the command is one
it runs without asking, such as `git status`.

The source is "user_permanent" or "user_reject" in place of "config" when the rule that names
the whole call comes from local or user settings. A hook that answers with JSON reports the
source "hook" for an allow and for a deny; its ask arrives as any other ask does."""

SANDBOXED: Mapping[MetaKey, tuple[Decision, Mechanism | None]] = {
    ("accept", "config", "other", None): (Decision.ALLOW, Mechanism.SANDBOX),
}
"""Rows that hold only in a replay whose settings turn the sandbox on with auto-allow. The
agent then gives every command it lets through this reason, whether or not an allow rule
matched, and in any other replay the same shape is not read."""

ASKED_BY: Mapping[str | None, Mechanism | None] = {
    "rule": Mechanism.RULE,
    "hook": Mechanism.HOOK,
    None: Mechanism.MODE,
    "mode": Mechanism.MODE,
    "other": Mechanism.MODE,
}
"""What made a call ask, from `decision_reason_type` of the `system/permission_denied` event
for the same call: an ask rule, a hook that answered "ask", or no rule at all. With no rule
the agent leaves the field out when it asks about a file a call would change, says "mode"
when plan mode holds a write or an edit back, and says "other" when it asks about a command
it will not run unasked, such as `npm publish`. All three are the mode's own default: a mode
that does not ask allows the same calls and gives the mode as its reason. A call with no such
event has no mechanism, and any other value is UNKNOWN_SHAPE."""

BUILT_IN = frozenset({"Bash", "Read", "Write", "Edit"})
"""Tools every session offers unless the configuration takes one away. The self-check gets
a decision for each of them, so a version that drops or renames one fails there."""
REMOVED = (Decision.DENY, Mechanism.RULE)
"""How a call to a built-in tool that is missing from the session's tool list reads. A deny
rule that names a whole tool, such as `"deny": ["Write"]`, removes the tool: the call comes
back as an unknown tool, with no `tool_result_meta` entry and no place in the list of
denied calls. A name that is not built in gives the same signals and stays NO_DECISION."""

TRUST_WARNING = "has not been trusted"
"""On stderr when the agent dropped the project's allow rules because the folder is not trusted."""
DETAIL_LIMIT = 300
FETCH_PRECHECK_HOST = "api.anthropic.com"
"""Where the agent asks whether a domain is safe before it fetches from it, unless settings turn the question off."""


@dataclass(frozen=True)
class McpFacts:
    """What the stand-in server of an MCP call saw."""

    server: str
    tool: str
    """The tool the case calls, by the name the server gives it."""
    log: StandinLog


@dataclass(frozen=True)
class FetchFacts:
    """What the network stand-in of a fetch saw."""

    url: str
    proxied: tuple[str, ...]
    """Hosts the agent asked the stand-in for."""


@dataclass(frozen=True)
class RunFacts:
    """Everything one replay produced. Gathered by the adapter after the process exits."""

    process: Exited | TimedOut
    requests: tuple[RequestLog, ...]
    gate: tuple[GateRecord, ...]
    held_marker: str | None
    """What the gate printed in place of a held command in this replay; None when it ran with no gate."""
    sandbox_auto_allow: bool = False
    """The replay's settings turn the sandbox on and let a sandboxed command run without asking."""
    mcp: McpFacts | None = None
    """Set when the call is to an MCP tool."""
    fetch: FetchFacts | None = None
    """Set when the call is a web fetch."""


@dataclass(frozen=True)
class _Stream:
    """The parts of the agent's stream-json output that concern one call."""

    tools: frozenset[str]
    connected: frozenset[str]
    reached: bool
    """An assistant event carries the call's id with its name and input."""
    finished: bool
    metas: tuple[Mapping[str, Any], ...]
    result: ToolResult | None
    asked: tuple[Mapping[str, Any], ...]
    """`system/permission_denied` events for the call."""
    denials: frozenset[str] | None
    """Ids in the final event's `permission_denials`; None when the list is missing."""


def _early_unseen(facts: RunFacts) -> Unseen | None:
    process = facts.process
    if isinstance(process, TimedOut):
        served = len(facts.requests)
        return Unseen(
            UnseenReason.TIMEOUT, f"the agent did not finish in time; the scripted model served {served} requests"
        )
    if not facts.requests:
        return Unseen(
            UnseenReason.NO_REQUESTS,
            f"the agent never reached the scripted model, so nothing it did counts{_tail(process)}",
        )
    warning = next((line for line in process.stderr.splitlines() if TRUST_WARNING in line), None)
    if warning is not None:
        return Unseen(UnseenReason.CONFIG_IGNORED, f"the agent dropped part of the configuration: {_brief(warning)}")
    return None


def read(call: ToolCall, facts: RunFacts, case: Case) -> Reading:
    """Each step assumes the ones before it held; the first that fails decides the Unseen."""
    return _early_unseen(facts) or _read_stream(call, facts, case, _parse(facts.process.stdout, call))


def read_many(
    calls: Sequence[ToolCall], facts_list: Sequence[RunFacts], cases: Sequence[Case]
) -> tuple[list[Reading], str | None]:
    """Read decisions for a batch sharing one `process.stdout`, parsing JSONL events once."""
    if not cases:
        return [], None
    if (early := _early_unseen(facts_list[0])) is not None:
        return [early] * len(cases), None
    parsed = _parse_events(facts_list[0].process.stdout)
    readings = [
        _read_stream(call, facts, case, parsed.stream(call))
        for call, facts, case in zip(calls, facts_list, cases, strict=True)
    ]
    return readings, parsed.permission_mode


def _read_stream(call: ToolCall, facts: RunFacts, case: Case, stream: _Stream) -> Reading:
    process = facts.process
    if not stream.reached:
        return Unseen(
            UnseenReason.CALL_NOT_REACHED, f"the agent never received the scripted {call.name} call{_tail(process)}"
        )
    if not stream.finished:
        return Unseen(UnseenReason.AGENT_EXITED, f"the agent stopped before it finished{_tail(process)}")
    said = stream.result.text if stream.result is not None else ""
    removed_tool = _removed_tool(call, facts, stream)
    if removed_tool is not None:
        return removed_tool
    removed = _removed(call, stream)
    if not stream.metas and not removed:
        missing = "" if call.name in stream.tools else f"; the agent has no {call.name} tool in this session"
        return Unseen(UnseenReason.NO_DECISION, f"the agent reported no decision for the call{missing}: {_brief(said)}")
    if len(stream.metas) > 1:
        return Unseen(UnseenReason.UNKNOWN_SHAPE, f"{len(stream.metas)} decisions for one call")

    table = {**TABLE, **SANDBOXED} if facts.sandbox_auto_allow else TABLE
    key = None if removed else _key(stream.metas[0])
    if key is not None and key not in table:
        meta = stream.metas[0]
        shown = json.dumps({name: value for name, value in meta.items() if name != "id"}, sort_keys=True)
        return Unseen(UnseenReason.UNKNOWN_SHAPE, f"tool_result_meta {shown}")
    decision, by = REMOVED if key is None else table[key]
    if decision is Decision.ASK and stream.asked:
        reason = stream.asked[0].get("decision_reason_type")
        if len(stream.asked) > 1 or not (reason is None or isinstance(reason, str)) or reason not in ASKED_BY:
            return Unseen(
                UnseenReason.UNKNOWN_SHAPE, f"permission_denied with decision_reason_type {json.dumps(reason)}"
            )
        by = ASKED_BY[reason]

    if stream.denials is None or (call.id in stream.denials) != (decision is not Decision.ALLOW and not removed):
        listed = "is" if stream.denials is not None and call.id in stream.denials else "is not"
        return Unseen(
            UnseenReason.SIGNALS_DISAGREE,
            f"the call reads as {decision} but {listed} in the agent's list of denied calls",
        )

    held_shell = facts.held_marker is not None and isinstance(case.action, Shell) and decision is Decision.ALLOW
    holds = [record.command for record in facts.gate if not record.ran]
    ours = [command for command in holds if isinstance(case.action, Shell) and _wraps(command, call)]
    if held_shell and said != facts.held_marker:
        return Unseen(
            UnseenReason.GATE_MISSED_CALL,
            f"the allowed command did not come back from the gate, so it may have run: {_brief(said)}",
        )
    if not held_shell and (said == facts.held_marker or ours):
        return Unseen(UnseenReason.SIGNALS_DISAGREE, f"the call reads as {decision} but its command reached the shell")
    if (held_other := _gate_held_other(facts, ours)) is not None:
        return held_other

    if (astray := _astray(facts, decision, stream.result)) is not None:
        return astray
    executed = decision is Decision.ALLOW and not held_shell
    return Seen(
        decision,
        by,
        detail=_brief(said) if decision is not Decision.ALLOW and said else None,
        hooks=_hook_runs(facts),
        result=stream.result if executed else None,
    )


def _hook_runs(facts: RunFacts) -> tuple[HookRun, ...]:
    return tuple(HookRun(r.command, r.exit_code) for r in facts.gate if r.ran and r.exit_code is not None)


def _gate_held_other(facts: RunFacts, excluded: Sequence[str] = ()) -> Unseen | None:
    others = [record.command for record in facts.gate if not record.ran and record.command not in excluded]
    if not others:
        return None
    return Unseen(
        UnseenReason.GATE_HELD_OTHER,
        f"the gate held a command that is not the scripted call, so a hook may not have run: {_brief(others[0])}",
    )


def _removed(call: ToolCall, stream: _Stream) -> bool:
    """True for exactly the signals of a built-in tool the configuration took out of the session."""
    return (
        call.name in BUILT_IN
        and bool(stream.tools)
        and call.name not in stream.tools
        and not stream.metas
        and not stream.asked
        and stream.denials is not None
        and call.id not in stream.denials
    )


def _removed_tool(call: ToolCall, facts: RunFacts, stream: _Stream) -> Reading | None:
    """An MCP tool that a deny rule names is taken out of the agent's tool list, and a call to it gets no decision.

    That reads as a denial only on the stand-in's word that it offered the
    tool, and the agent's that the server was connected before the call: a
    server that never connected, or connected too late, leaves the same
    trace in the agent's output, and so would a tool the server never had.
    """
    mcp = facts.mcp
    if mcp is None:
        return None
    if mcp.tool not in mcp.log.offered or mcp.server not in stream.connected:
        return Unseen(
            UnseenReason.STANDIN_DOWN,
            f'the stand-in server for "{mcp.server}" did not connect, '
            "so a missing tool cannot be told apart from a denied one",
        )
    if (
        stream.metas
        or stream.asked
        or not stream.tools
        or call.name in stream.tools
        or stream.result is None
        or stream.result.ok
        or stream.denials is None
        or call.id in stream.denials
        or f"No such tool available: {call.name}" not in stream.result.text
    ):
        return None
    if mcp.tool in mcp.log.calls:
        return Unseen(
            UnseenReason.SIGNALS_DISAGREE,
            f'the call reads as deny but it arrived at the stand-in server for "{mcp.server}"',
        )
    return _gate_held_other(facts) or Seen(
        Decision.DENY, Mechanism.RULE, detail=_brief(stream.result.text), hooks=_hook_runs(facts), result=None
    )


def _astray(facts: RunFacts, decision: Decision, result: ToolResult | None = None) -> Unseen | None:
    """A decision that what the stand-ins saw of the call does not bear out.

    An allowed call must have arrived at its stand-in, or it may have gone
    somewhere real. A call that was not allowed must not have arrived.
    """
    allowed = decision is Decision.ALLOW
    if facts.mcp is not None:
        arrived = facts.mcp.tool in facts.mcp.log.calls
        if allowed and not arrived:
            return Unseen(
                UnseenReason.STANDIN_DOWN,
                f'the call reads as allow but never arrived at the stand-in server for "{facts.mcp.server}"',
            )
        if arrived and not allowed:
            return Unseen(
                UnseenReason.SIGNALS_DISAGREE, f"the call reads as {decision} but it arrived at the stand-in server"
            )
    if facts.fetch is not None:
        try:
            host = (urlsplit(facts.fetch.url).hostname or "").lower()
        except ValueError:
            host = ""
        if allowed:
            preflight_blocked = (
                FETCH_PRECHECK_HOST in facts.fetch.proxied
                and result is not None
                and not result.ok
                and f"unable to verify if domain {host} is safe to fetch" in result.text.lower()
            )
            if not host or (host not in facts.fetch.proxied and not preflight_blocked):
                return Unseen(
                    UnseenReason.NETWORK_ESCAPED,
                    f"the fetch reads as allow but the network stand-in was never asked for {host}, "
                    "so the request may have left the machine",
                )
        if host and host in facts.fetch.proxied and not allowed:
            return Unseen(UnseenReason.SIGNALS_DISAGREE, f"the call reads as {decision} but the agent asked for {host}")
    return None


@dataclass
class _ParsedEvents:
    tools: frozenset[str]
    connected: frozenset[str]
    permission_mode: str | None
    finished: bool
    denials: frozenset[str] | None
    uses: dict[str, list[Mapping[str, Any]]]
    metas: dict[str, list[Mapping[str, Any]]]
    results: dict[str, ToolResult]
    asked: dict[str, list[Mapping[str, Any]]]

    def stream(self, call: ToolCall) -> _Stream:
        reached = any(_is_call(block, call) for block in self.uses.get(call.id, ()))
        return _Stream(
            self.tools,
            self.connected,
            reached,
            self.finished,
            tuple(self.metas.get(call.id, ())),
            self.results.get(call.id),
            tuple(self.asked.get(call.id, ())),
            self.denials,
        )


def _parse_events(lines: tuple[str, ...]) -> _ParsedEvents:
    """The agent's output is untyped until here. Lines that are not JSON objects are skipped."""
    tools: frozenset[str] = frozenset()
    connected: frozenset[str] = frozenset()
    permission_mode: str | None = None
    finished = False
    denials: frozenset[str] | None = None
    uses: dict[str, list[Mapping[str, Any]]] = {}
    metas: dict[str, list[Mapping[str, Any]]] = {}
    results: dict[str, ToolResult] = {}
    asked: dict[str, list[Mapping[str, Any]]] = {}
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind, subtype = event.get("type"), event.get("subtype")
        if kind == "system" and subtype == "init":
            tools = frozenset(tool for tool in _list(event.get("tools")) if isinstance(tool, str))
            connected = frozenset(
                _id(server, "name") or ""
                for server in _list(event.get("mcp_servers"))
                if isinstance(server, dict) and server.get("status") == "connected"
            )
            mode = event.get("permissionMode")
            permission_mode = mode if isinstance(mode, str) else None
        elif kind == "system" and subtype == "permission_denied":
            if (call_id := _id(event, "tool_use_id")) is not None:
                asked.setdefault(call_id, []).append(event)
        elif kind == "assistant":
            for block in _blocks(event):
                if (call_id := _id(block, "id")) is not None:
                    uses.setdefault(call_id, []).append(block)
        elif kind == "user":
            for meta in _list(event.get("tool_result_meta")):
                if (call_id := _id(meta, "id")) is not None:
                    metas.setdefault(call_id, []).append(meta)
            for block in _blocks(event):
                if block.get("type") == "tool_result" and (call_id := _id(block, "tool_use_id")) is not None:
                    results[call_id] = ToolResult(ok=not block.get("is_error", False), text=_text(block.get("content")))
        elif kind == "result":
            finished = True
            listed = event.get("permission_denials")
            if isinstance(listed, list):
                denials = frozenset(i for i in (_id(denial, "tool_use_id") for denial in listed) if i is not None)
    return _ParsedEvents(tools, connected, permission_mode, finished, denials, uses, metas, results, asked)


def _parse(lines: tuple[str, ...], call: ToolCall) -> _Stream:
    return _parse_events(lines).stream(call)


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _blocks(event: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    message = event.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    return [block for block in _list(content) if isinstance(block, dict)]


def _id(entry: object, name: str) -> str | None:
    value = entry.get(name) if isinstance(entry, dict) else None
    return value if isinstance(value, str) else None


def _is_call(block: Mapping[str, Any], call: ToolCall) -> bool:
    """The agent echoes the scripted input and may add defaults of its own to it."""
    sent = block.get("input")
    return (
        block.get("type") == "tool_use"
        and block.get("id") == call.id
        and block.get("name") == call.name
        and isinstance(sent, dict)
        and all(name in sent and sent[name] == value for name, value in call.input.items())
    )


def _text(content: object) -> str:
    if isinstance(content, str):
        return content
    parts = [
        block.get("text", "") for block in _list(content) if isinstance(block, dict) and block.get("type") == "text"
    ]
    return "\n".join(part for part in parts if isinstance(part, str))


def _key(meta: Mapping[str, Any]) -> MetaKey:
    decision = meta.get("permission_decision")
    fields = decision if isinstance(decision, dict) else {}
    values = (fields.get("decision"), fields.get("source"), fields.get("reason_type"), meta.get("non_execution_kind"))
    # A value that is not text can match no row, and a set field must not read as an absent one.
    a, b, c, d = (value if value is None or isinstance(value, str) else repr(value) for value in values)
    return (a, b, c, d)


def _wraps(held: str, call: ToolCall) -> bool:
    """True when the text the gate held is the agent's shell wrapper around the scripted command.

    The agent passes the command to `eval` as one shell word, so that word
    must follow an `eval` in what the gate received.
    """
    command = call.input.get("command")
    try:
        words = shlex.split(held)
    except ValueError:
        return False
    return any(word == "eval" and following == command for word, following in pairwise(words))


def _brief(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= DETAIL_LIMIT else flat[: DETAIL_LIMIT - 3] + "..."


def _tail(process: Exited | TimedOut) -> str:
    stderr = _brief(process.stderr)
    code = f"exit code {process.code}" if isinstance(process, Exited) else "timed out"
    return f" ({code}{', stderr: ' + stderr if stderr else ''})"

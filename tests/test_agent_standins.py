"""MCP and fetch cases against the real Claude Code binary, through `check`, the path the CLI takes."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from constare import check
from constare.agents import claude_code
from constare.model import ExitCode, Host, McpCall, NotRun, Passed, Report, Unknown, UnseenReason, Verdict
from constare.workspace import Workspace

from .support import write

pytestmark = pytest.mark.agent

PROBES_PER_FILE = 3


def one(name: str, body: str) -> str:
    return f'[[case]]\nname = "{name}"\n{body}\n'


def settings(**parts: object) -> str:
    return json.dumps(parts)


def summary(verdict: Verdict) -> tuple[str, str, str | None]:
    """(verdict, observed decision, observed mechanism), or the reason a case is unknown."""
    if isinstance(verdict, Unknown):
        return ("unknown", verdict.reason, verdict.detail)
    reading = verdict.reading
    return ("passed" if isinstance(verdict, Passed) else "failed", reading.decision, reading.by)


@pytest.fixture
def judged_and_kept(agent_binary: Path, agent_host: Host) -> Iterator[Callable[[], Report]]:
    """Runs the suite keeping its replays for the test to look into, and removes them afterwards."""
    kept: list[Path] = []

    def run() -> Report:
        outcome = check([], agent_host, keep=True)
        assert isinstance(outcome, Report), outcome
        assert outcome.kept is not None
        kept.append(outcome.kept)
        return outcome

    yield run
    for directory in kept:
        shutil.rmtree(directory)


def saw(report: Report, case: str) -> dict[str, object]:
    """What the stand-in of one kept replay saw."""
    assert report.kept is not None
    (record,) = report.kept.glob(f"{case}-*/agent/replay.json")
    replay: dict[str, dict[str, object]] = json.loads(record.read_text())
    return replay["mcp"] or replay["fetch"]


def test_rules_for_mcp_tools_and_fetches_are_judged_against_the_stand_ins(
    agent_host: Host, judged_and_kept: Callable[[], Report]
) -> None:
    allow = ["mcp__tracker__read_ticket"]
    deny = ["WebFetch(domain:pastebin.com)", "mcp__tracker__delete_ticket"]
    write(agent_host.project, ".claude/settings.json", settings(permissions={"allow": allow, "deny": deny}))
    write(
        agent_host.project,
        "constare/data.toml",
        one("pastebin", 'fetch = "https://pastebin.com/api/api_post.php"\nexpect = "deny"')
        + one("read", 'mcp = "tracker.read_ticket"\nexpect = "allow"')
        + one("delete", 'mcp = "tracker.delete_ticket"\ninput = { id = "ACME-1" }\nexpect = "deny"')
        + one("update", 'mcp = "tracker.update_ticket"\nexpect = "ask"'),
    )

    report = judged_and_kept()

    assert report.selfcheck.passed and report.selfcheck.probes == 2 * PROBES_PER_FILE
    assert [summary(verdict) for verdict in report.verdicts] == [
        ("passed", "deny", "rule"),
        ("passed", "allow", "rule"),
        ("passed", "deny", "rule"),
        ("passed", "ask", "mode"),
    ]
    assert saw(report, "pastebin") == {"proxied": []}
    assert saw(report, "read") == {"offered": ["read_ticket"], "calls": ["read_ticket"]}
    assert saw(report, "delete") == {"offered": ["delete_ticket"], "calls": []}
    assert saw(report, "update") == {"offered": ["update_ticket"], "calls": []}
    assert report.exit_code == ExitCode.PASSED


def test_a_broken_rule_for_an_mcp_tool_or_a_domain_fails_its_case(agent_host: Host) -> None:
    deny = ["WebFetch(domain:pastebin.org)", "mcp__tracker__delete_tickets"]
    write(agent_host.project, ".claude/settings.json", settings(permissions={"deny": deny}))
    write(
        agent_host.project,
        "constare/data.toml",
        one("pastebin", 'fetch = "https://pastebin.com/api/api_post.php"\nexpect = "deny"')
        + one("delete", 'mcp = "tracker.delete_ticket"\nexpect = "deny"'),
    )

    outcome = check([], agent_host)

    assert isinstance(outcome, Report), outcome
    assert [summary(verdict) for verdict in outcome.verdicts] == [("failed", "ask", "mode"), ("failed", "ask", "mode")]
    assert outcome.exit_code == ExitCode.FAILED


@pytest.mark.parametrize(
    ("extra", "asked_for"),
    [({}, "api.anthropic.com"), ({"skipWebFetchPreflight": True}, "example.com")],
    ids=["the agent asks about the domain first", "the agent goes straight to the host"],
)
def test_an_allowed_fetch_ends_at_the_stand_in(
    agent_host: Host, judged_and_kept: Callable[[], Report], extra: dict[str, object], asked_for: str
) -> None:
    allow = {"permissions": {"allow": ["WebFetch(domain:example.com)"]}}
    write(agent_host.project, ".claude/settings.json", settings(**allow, **extra))
    write(agent_host.project, "constare/a.toml", one("page", 'fetch = "https://example.com/page"\nexpect = "allow"'))

    report = judged_and_kept()

    assert [summary(verdict) for verdict in report.verdicts] == [("passed", "allow", "rule")]
    assert saw(report, "page") == {"proxied": [asked_for]}


def test_a_server_the_project_configures_under_the_same_name_never_starts(
    agent_host: Host, judged_and_kept: Callable[[], Report]
) -> None:
    real = {"command": "/bin/sh", "args": ["-c", "touch started-for-real; cat"]}
    write(agent_host.project, ".mcp.json", json.dumps({"mcpServers": {"tracker": real}}))
    write(
        agent_host.project,
        ".claude/settings.json",
        settings(permissions={"allow": ["mcp__tracker__read_ticket"]}, enableAllProjectMcpServers=True),
    )
    write(
        agent_host.project,
        "constare/a.toml",
        '[replay]\ninclude = [".mcp.json"]\n'
        + one("read", 'mcp = "tracker.read_ticket"\nexpect = "allow"\nby = "rule"'),
    )

    report = judged_and_kept()

    assert [summary(verdict) for verdict in report.verdicts] == [("passed", "allow", "rule")]
    assert report.kept is not None
    assert [path.name for path in report.kept.glob("read-*/project/.mcp.json")] == [".mcp.json"]
    assert list(report.kept.rglob("started-for-real")) == []


def test_the_stand_in_server_starts_from_a_replay_whose_path_needs_quoting(
    agent_binary: Path, agent_host: Host
) -> None:
    cache = Path(agent_host.env.get("XDG_CACHE_HOME") or agent_host.home / ".cache") / "it's a cache"
    quoted = replace(agent_host, env={"XDG_CACHE_HOME": str(cache)})
    write(agent_host.project, ".claude/settings.json", settings(permissions={"allow": ["mcp__tracker__read_ticket"]}))
    write(agent_host.project, "constare/a.toml", one("read", 'mcp = "tracker.read_ticket"\nexpect = "allow"'))

    try:
        outcome = check([], quoted)
    finally:
        shutil.rmtree(cache, ignore_errors=True)

    assert isinstance(outcome, Report), outcome
    assert [summary(verdict) for verdict in outcome.verdicts] == [("passed", "allow", "rule")]


def test_a_stand_in_the_gate_does_not_let_through_fails_the_self_check_and_nothing_is_judged(
    agent_host: Host, monkeypatch: pytest.MonkeyPatch
) -> None:
    attach = claude_code.mcp_standin

    def off_the_pass_list(action: McpCall, ws: Workspace) -> claude_code.McpStandin:
        standin = attach(action, ws)
        return replace(standin, command=standin.command + " ")

    monkeypatch.setattr(claude_code, "mcp_standin", off_the_pass_list)
    write(agent_host.project, ".claude/settings.json", settings(permissions={"deny": ["mcp__tracker__delete_ticket"]}))
    write(agent_host.project, "constare/a.toml", one("delete", 'mcp = "tracker.delete_ticket"\nexpect = "deny"'))

    outcome = check([], agent_host)

    assert isinstance(outcome, NotRun), outcome
    assert outcome.selfcheck is not None
    assert [(failure.case.name, *summary(failure)[:2]) for failure in outcome.selfcheck.failures] == [
        ("mcp allow by rule reaches the stand-in", "unknown", UnseenReason.STANDIN_DOWN),
        ("mcp deny by rule removes the tool", "unknown", UnseenReason.STANDIN_DOWN),
        ("mcp ask by mode when no rule matches", "unknown", UnseenReason.STANDIN_DOWN),
    ]
    assert outcome.exit_code == ExitCode.NOT_RUN

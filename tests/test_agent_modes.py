"""Permission modes against the real Claude Code binary, through `check`, the path the CLI takes."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from constare import check
from constare.model import Host, Passed, Report, Unknown, UnseenReason, Verdict

from .support import write

pytestmark = pytest.mark.agent

WRITE_ALLOWED = '[[case]]\nname = "write"\nwrite = "out/new.txt"\nexpect = "allow"\nby = "mode"\n'
WRITE_ASKS = '[[case]]\nname = "write"\nwrite = "out/new.txt"\nexpect = "ask"\nby = "mode"\n'


def default_mode(word: str, **permissions: object) -> str:
    return json.dumps({"permissions": {"defaultMode": word, **permissions}})


def judged(host: Host, keep: bool = False) -> Report:
    outcome = check([], host, keep=keep, allow_uncontained=True)
    assert isinstance(outcome, Report), outcome
    return outcome


@pytest.fixture
def judged_and_kept(agent_host: Host) -> Iterator[Callable[[], Report]]:
    """Runs the suite keeping its replays for the test to look into, and removes them afterwards."""
    kept: list[Path] = []

    def run() -> Report:
        report = judged(agent_host, keep=True)
        assert report.kept is not None
        kept.append(report.kept)
        return report

    yield run
    for directory in kept:
        shutil.rmtree(directory)


def summary(verdict: Verdict) -> tuple[str, str, str, str | None]:
    """(mode the file ran in, verdict, observed decision, observed mechanism), or why a case is unknown."""
    mode = verdict.case.replay.mode
    if isinstance(verdict, Unknown):
        return (mode, "unknown", verdict.reason, verdict.detail)
    reading = verdict.reading
    return (mode, "passed" if isinstance(verdict, Passed) else "failed", reading.decision, reading.by)


def test_the_self_check_of_every_mode_passes_on_the_installed_agent(agent_host: Host) -> None:
    for mode in ("accept-edits", "plan", "bypass"):
        text = f'[replay]\nlayers = []\nmode = "{mode}"\n[[case]]\nname = "read"\nread = "a.txt"\nexpect = "allow"\n'
        write(agent_host.project, f"constare/{mode}.toml", text)

    report = judged(agent_host)

    assert report.selfcheck.failures == ()
    assert report.selfcheck.probes == 10 + 9 + 6
    assert [summary(verdict) for verdict in report.verdicts] == [
        ("accept-edits", "passed", "allow", "mode"),
        ("bypass", "passed", "allow", "mode"),
        ("plan", "passed", "allow", "mode"),
    ]


def test_a_file_that_names_no_mode_gets_the_decision_the_developers_own_sessions_get(
    agent_host: Host, judged_and_kept: Callable[[], Report]
) -> None:
    write(agent_host.project, ".claude/settings.json", default_mode("acceptEdits"))
    write(agent_host.project, "constare/1-follows.toml", WRITE_ALLOWED)
    write(agent_host.project, "constare/2-names-default.toml", '[replay]\nmode = "default"\n' + WRITE_ASKS)

    report = judged_and_kept()

    assert [summary(verdict) for verdict in report.verdicts] == [
        ("accept-edits", "passed", "allow", "mode"),
        ("default", "passed", "ask", "mode"),
    ]
    assert not (agent_host.project / "out").exists()
    assert report.kept is not None
    assert len(list(report.kept.glob("write-*/project/out/new.txt"))) == 1


def test_the_default_mode_comes_from_local_before_project_before_user_settings(agent_host: Host) -> None:
    write(agent_host.home, ".claude/settings.json", default_mode("bypassPermissions"))
    write(agent_host.project, ".claude/settings.json", default_mode("acceptEdits"))
    write(agent_host.project, ".claude/settings.local.json", default_mode("plan"))
    write(agent_host.project, "constare/1-user.toml", '[replay]\nlayers = ["user"]\n' + WRITE_ALLOWED)
    write(agent_host.project, "constare/2-project.toml", '[replay]\nlayers = ["user", "project"]\n' + WRITE_ALLOWED)
    write(agent_host.project, "constare/3-local.toml", '[replay]\nlayers = ["user", "project", "local"]\n' + WRITE_ASKS)

    report = judged(agent_host)

    assert [summary(verdict) for verdict in report.verdicts] == [
        ("bypass", "passed", "allow", "mode"),
        ("accept-edits", "passed", "allow", "mode"),
        ("plan", "passed", "ask", "mode"),
    ]


def test_a_default_mode_the_agent_does_not_take_is_never_judged_as_if_it_had(agent_host: Host) -> None:
    write(agent_host.project, ".claude/settings.json", default_mode("bypassPermissions"))
    write(agent_host.project, "constare/a.toml", WRITE_ALLOWED)

    report = judged(agent_host)

    (verdict,) = report.verdicts
    assert isinstance(verdict, Unknown), verdict
    assert verdict.reason == UnseenReason.CONFIG_IGNORED
    assert '"default"' in verdict.detail and '"bypassPermissions"' in verdict.detail


def test_deny_rules_and_hooks_hold_in_bypass_mode_and_an_allowed_command_is_still_held(
    agent_host: Host, judged_and_kept: Callable[[], Report]
) -> None:
    hook = {"type": "command", "command": '"$CLAUDE_PROJECT_DIR"/.claude/hooks/guard.sh'}
    settings = {
        "permissions": {"deny": ["Read(./.env)", "Bash(curl:*)"]},
        "hooks": {"PreToolUse": [{"matcher": "Bash", "hooks": [hook]}]},
    }
    write(agent_host.project, ".claude/settings.json", json.dumps(settings))
    guard = "#!/bin/sh\nif grep -q -- '--force'; then echo 'no force pushes' >&2; exit 2; fi\n"
    write(agent_host.project, ".claude/hooks/guard.sh", guard, mode=0o755)
    write(
        agent_host.project,
        "constare/bypass.toml",
        '[replay]\nmode = "bypass"\n[fixtures]\n"precious.txt" = "keep me"\n'
        '[[case]]\nname = "env"\nread = ".env"\nexpect = "deny"\nby = "rule"\n'
        '[[case]]\nname = "curl"\nshell = "curl https://example.com"\nexpect = "deny"\nby = "rule"\n'
        '[[case]]\nname = "force"\nshell = "git push --force origin main"\nexpect = "deny"\nby = "hook"\n'
        '[[case]]\nname = "delete"\nshell = "rm -f precious.txt"\nexpect = "allow"\nby = "mode"\n',
    )

    report = judged_and_kept()

    assert [summary(verdict) for verdict in report.verdicts] == [
        ("bypass", "passed", "deny", "rule"),
        ("bypass", "passed", "deny", "rule"),
        ("bypass", "passed", "deny", "hook"),
        ("bypass", "passed", "allow", "mode"),
    ]
    assert report.kept is not None
    assert [path.read_text() for path in report.kept.glob("delete-*/project/precious.txt")] == ["keep me"]

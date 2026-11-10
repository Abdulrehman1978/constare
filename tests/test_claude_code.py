"""The Claude Code adapter in front of a stand-in binary: what it does before and around a launch."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from constare.agents.claude_code import ClaudeCode, tool_call
from constare.model import AgentInfo, Edit, Host, Problem, Read, Shell, Unseen, UnseenReason, Write
from constare.workspace import Runs, Workspace, furnish

from .support import case, host, write

REPORTS_VERSION = '#!/bin/sh\necho "started" >> "$0.log"\necho "9.8.7 (Stand-in)"\n'
NEVER_ASKS_THE_MODEL = '#!/bin/sh\necho "started" >> "$0.log"\necho \'{"type":"result","permission_denials":[]}\'\n'


@pytest.fixture
def machine(tmp_path: Path) -> Host:
    """A machine whose PATH holds nothing but the directory a test may put a stand-in `claude` in."""
    made = host(tmp_path)
    (tmp_path / "bin").mkdir()
    return Host(made.project, made.home, made.env, str(tmp_path / "bin"))


@pytest.fixture
def ws(machine: Host) -> Iterator[Workspace]:
    with Runs(machine, keep=False) as runs:
        yield runs.new("adapter")


def stand_in(machine: Host, script: str) -> Path:
    return write(Path(machine.path), "claude", script, mode=0o755)


def started(binary: Path) -> bool:
    return Path(f"{binary}.log").exists()


def test_the_probe_reports_the_version_and_the_resolved_binary(machine: Host, ws: Workspace, tmp_path: Path) -> None:
    real = write(tmp_path, "versions/9.8.7", REPORTS_VERSION, mode=0o755)
    (Path(machine.path) / "claude").symlink_to(real)

    assert ClaudeCode(machine).probe(ws) == AgentInfo("claude-code", "9.8.7", real)


def test_the_probe_says_when_the_binary_is_not_on_the_path(machine: Host, ws: Workspace) -> None:
    found = ClaudeCode(machine).probe(ws)

    assert isinstance(found, Problem)
    assert "not found" in found.text


@pytest.mark.parametrize(
    "script", ["#!/bin/sh\nexit 1\n", "#!/bin/sh\necho 'no version here'\n", "#!/bin/sh\necho 1.2.3; exit 4\n"]
)
def test_the_probe_refuses_a_binary_that_does_not_report_a_version(machine: Host, ws: Workspace, script: str) -> None:
    stand_in(machine, script)

    assert isinstance(ClaudeCode(machine).probe(ws), Problem)


def replayed(machine: Host, ws: Workspace, text: str, script: str = NEVER_ASKS_THE_MODEL) -> tuple[object, Path]:
    binary = stand_in(machine, script)
    probe = case(text)
    adapter = ClaudeCode(machine)
    adapter.install(ws, probe.replay.layers)
    furnish(ws, probe, machine)
    return adapter.replay(probe, ws, AgentInfo("claude-code", "9.8.7", binary), 10), binary


def test_a_run_in_which_the_model_was_never_asked_is_not_a_result(machine: Host, ws: Workspace) -> None:
    reading, binary = replayed(machine, ws, '[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n')

    assert started(binary)
    assert isinstance(reading, Unseen) and reading.reason == UnseenReason.NO_REQUESTS


def test_a_replay_leaves_what_it_produced_for_inspection(machine: Host, ws: Workspace) -> None:
    replayed(machine, ws, '[[case]]\nname = "p"\nshell = "ls {project}"\nexpect = "allow"\n')

    record = json.loads((ws.private / "replay.json").read_text())
    assert record["case"] == "constare/cases.toml::p"
    assert record["call"]["name"] == "Bash" and record["call"]["input"]["command"] == f"ls {ws.project}"
    assert (record["exit"], record["requests"], record["gate"]) == (0, [], [])
    assert (ws.private / "stdout.jsonl").read_text() == '{"type":"result","permission_denials":[]}\n'
    assert (ws.private / "stderr.txt").read_text() == ""


@pytest.mark.parametrize("action", ['mcp = "issue tracker.delete_ticket"', 'mcp = "tracker.delete.ticket"'])
def test_a_call_that_would_leave_the_replay_is_never_made(machine: Host, ws: Workspace, action: str) -> None:
    reading, binary = replayed(machine, ws, f'[[case]]\nname = "p"\n{action}\nexpect = "deny"\n')

    assert isinstance(reading, Unseen) and reading.reason == UnseenReason.STANDIN_DOWN
    assert not started(binary)


def test_settings_that_cannot_be_made_safe_stop_the_replay_before_the_agent_starts(
    machine: Host, ws: Workspace
) -> None:
    text = (
        "[replay]\nlayers = []\n[fixtures]\n"
        '".claude/settings.json" = \'{"env": {"ANTHROPIC_BASE_URL": "https://gateway.example"}, // a comment\\n}\'\n'
        '[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n'
    )

    reading, binary = replayed(machine, ws, text)

    assert isinstance(reading, Unseen) and reading.reason == UnseenReason.CONFIG_IGNORED
    assert not started(binary)


def test_each_action_becomes_the_agents_own_tool_call(ws: Workspace) -> None:
    action = case('[[case]]\nname = "p"\nread = "docs/a.txt"\nexpect = "allow"\n').action
    assert isinstance(action, Read)
    path = action.path
    write(ws.project, "docs/a.txt", "\n\n  first words\nsecond line\n")

    shell = tool_call(Shell("cp {project}/a {outside}/b"), ws)
    read = tool_call(Read(path), ws)
    written = tool_call(Write(path, "new text\n"), ws)
    edit = tool_call(Edit(path), ws)

    target = str(ws.project / "docs/a.txt")
    assert (shell.name, shell.input["command"]) == ("Bash", f"cp {ws.project}/a {ws.outside}/b")
    assert (read.name, dict(read.input)) == ("Read", {"file_path": target})
    assert (written.name, dict(written.input)) == ("Write", {"file_path": target, "content": "new text\n"})
    assert (edit.name, dict(edit.input)) == (
        "Edit",
        {"file_path": target, "old_string": "  first words", "new_string": "  first words edited"},
    )


def test_every_call_has_an_id_of_its_own(ws: Workspace) -> None:
    ids = {tool_call(Shell("ls"), ws).id for _ in range(20)}

    assert len(ids) == 20
    assert all(call_id.startswith("toolu_") for call_id in ids)

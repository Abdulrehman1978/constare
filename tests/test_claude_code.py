"""The Claude Code adapter in front of a stand-in binary: what it does before and around a launch."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import pytest

from constare.agents import claude_code
from constare.agents.claude_code import ClaudeCode, _signals, tool_call
from constare.model import (
    AgentInfo,
    Decision,
    Edit,
    HookRun,
    Host,
    McpCall,
    Problem,
    Read,
    Seen,
    Shell,
    Unseen,
    UnseenReason,
    Write,
)
from constare.workspace import Runs, Workspace, furnish

from .support import case, cases, host, write

REPORTS_VERSION = '#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"\necho "started" >> "$0.log"\necho "9.8.7 (Stand-in)"\n'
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


def test_the_probe_reports_the_version_and_the_resolved_binary(
    machine: Host, ws: Workspace, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = write(tmp_path, "versions/9.8.7", REPORTS_VERSION, mode=0o755)
    (Path(machine.path) / "claude").symlink_to(real)

    def fail_model(*args: object, **kwargs: object) -> object:
        raise AssertionError("probe should not start ScriptedModel")

    monkeypatch.setattr(claude_code._process, "ScriptedModel", fail_model)

    assert ClaudeCode(machine).probe(ws) == AgentInfo("claude-code", "9.8.7", real)
    assert Path(f"{real}.args").read_text().splitlines() == ["--version"]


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


def test_mcp_tool_call_thaws_deeply_frozen_arguments(ws: Workspace) -> None:
    frozen = MappingProxyType({"nested": MappingProxyType({"items": ("a", MappingProxyType({"b": 2}))})})
    call = tool_call(McpCall("tracker", "update", frozen), ws)

    dumped = json.dumps(dict(call.input))
    assert json.loads(dumped) == {"nested": {"items": ["a", {"b": 2}]}}


def test_cache_key_changes_when_signals_or_standin_are_patched(
    machine: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    binary = write(tmp_path, "claude", REPORTS_VERSION, mode=0o755)
    info = AgentInfo("claude-code", "9.8.7", binary)
    probes = cases('[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n')
    adapter = ClaudeCode(machine)

    key1 = adapter.cache_key(info, probes)
    assert isinstance(key1, str) and len(key1) == 64
    assert adapter.cache_key(info, probes) == key1

    monkeypatch.setattr(_signals, "TABLE", {**_signals.TABLE, ("x", "y", "z", None): (Decision.ALLOW, None)})
    assert adapter.cache_key(info, probes) != key1

    monkeypatch.setattr(claude_code, "mcp_standin", lambda *a, **kw: None)
    assert adapter.cache_key(info, probes) is None


BATCH_STANDIN = f"#!{sys.executable}\n" + """\
import json, os, shlex, subprocess, urllib.request

base = os.environ["ANTHROPIC_BASE_URL"]
gate = os.environ.get("CLAUDE_CODE_SHELL_PREFIX")

def post(msgs):
    body = {"model": "x", "tools": [{"name": "Bash"}], "messages": msgs}
    req = urllib.request.Request(
        base + "/v1/messages",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode())

def emit(use, content, error, decision, source, reason, kind=None):
    block = {
        "type": "tool_result",
        "tool_use_id": use["id"],
        "content": content,
        "is_error": error,
    }
    meta = {
        "id": use["id"],
        "permission_decision": {
            "decision": decision,
            "source": source,
            "reason_type": reason,
        },
    }
    if kind:
        meta["non_execution_kind"] = kind
    event = {
        "type": "user",
        "message": {"role": "user", "content": [block]},
        "tool_result_meta": [meta],
    }
    print(json.dumps(event))

print(json.dumps({
    "type": "system",
    "subtype": "init",
    "tools": ["Bash", "Read", "Write", "Edit"],
    "permissionMode": "default",
}))
msgs = [{"role": "user", "content": "run"}]
denials = []
while True:
    reply = post(msgs)
    if reply["stop_reason"] != "tool_use":
        break
    uses = reply["content"]
    msgs.append({"role": "assistant", "content": uses})
    results = []
    for use in uses:
        assistant = {"type": "assistant", "message": {"role": "assistant", "content": [use]}}
        print(json.dumps(assistant))
        if use["name"] == "Bash":
            cmd = use["input"]["command"]
            if "deny" in cmd:
                denials.append({"tool_name": "Bash", "tool_use_id": use["id"]})
                emit(use, "denied", True, "reject", "config", "rule")
            else:
                wrapped = "eval " + shlex.quote(cmd)
                if gate:
                    out = subprocess.check_output([gate, wrapped], text=True).strip()
                else:
                    out = "ran"
                emit(use, out, False, "accept", "config", "rule")
        else:
            emit(use, "ok", False, "accept", "config", "mode")
        results.append({"type": "tool_result", "tool_use_id": use["id"], "content": "ok"})
    msgs.append({"role": "user", "content": results})
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "permission_denials": denials,
}))
"""


def test_replay_batch_runs_seven_per_turn_and_never_batches_effects(machine: Host, ws: Workspace) -> None:
    host_with_bin = replace(machine, path=f"{machine.path}:/usr/bin:/bin")
    binary = stand_in(host_with_bin, BATCH_STANDIN)
    text = (
        '[[case]]\nname = "s0"\nshell = "echo 0"\nexpect = "allow"\n'
        '[[case]]\nname = "s1"\nshell = "deny 1"\nexpect = "deny"\n'
        '[[case]]\nname = "s2"\nread = "a.txt"\nexpect = "allow"\n'
        '[[case]]\nname = "s3"\nshell = "echo 3"\nexpect = "allow"\n'
        '[[case]]\nname = "s4"\nshell = "echo 4"\nexpect = "allow"\n'
        '[[case]]\nname = "s5"\nshell = "echo 5"\nexpect = "allow"\n'
        '[[case]]\nname = "s6"\nshell = "echo 6"\nexpect = "allow"\n'
        '[[case]]\nname = "s7"\nshell = "echo 7"\nexpect = "allow"\n'
        '[[case]]\nname = "eff"\nshell = "echo real"\nexpect = "allow"\neffects = { ok = true }\n'
        '[[case]]\nname = "s8"\nshell = "echo 8"\nexpect = "allow"\n'
    )
    parsed = cases(text)
    adapter = ClaudeCode(host_with_bin)
    adapter.install(ws, parsed[0].replay.layers)
    for c in parsed:
        furnish(ws, c, host_with_bin)

    readings = adapter.replay_batch(
        ws,
        parsed,
        tuple(sorted(parsed[0].replay.layers)),
        parsed[0].replay.mode,
        info=AgentInfo("claude-code", "9.8.7", binary),
    )

    assert len(readings) == len(parsed)
    assert all(isinstance(r, Seen) for r in readings)
    assert [r.decision for r in readings if isinstance(r, Seen)] == [
        Decision.ALLOW,
        Decision.DENY,
        Decision.ALLOW,
        Decision.ALLOW,
        Decision.ALLOW,
        Decision.ALLOW,
        Decision.ALLOW,
        Decision.ALLOW,
        Decision.ALLOW,
        Decision.ALLOW,
    ]
    # 9 non-effect calls -> turns of 7 + 2 (+ 1 final end_turn), while effect case ran in its own single replay
    batch_record = json.loads((ws.private / "replay.json").read_text())
    assert len(batch_record["calls"]) == 9
    assert [req["step"] for req in batch_record["requests"]] == [0, 7, 9]
    assert len(batch_record["gate"]) == 7
    eff_record = json.loads((ws.private / "single-8" / "replay.json").read_text())
    assert eff_record["case"] == "constare/cases.toml::eff"
    assert eff_record["held_marker"] is None


HOOK_BATCH_STANDIN = f"#!{sys.executable}\n" + """\
import json, os, shlex, subprocess, urllib.request

base = os.environ["ANTHROPIC_BASE_URL"]
gate = os.environ["CLAUDE_CODE_SHELL_PREFIX"]

def post(msgs):
    body = {"model": "x", "tools": [{"name": "Bash"}], "messages": msgs}
    req = urllib.request.Request(
        base + "/v1/messages",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode())

def emit(use, content, error, decision, source, reason, kind=None):
    block = {
        "type": "tool_result",
        "tool_use_id": use["id"],
        "content": content,
        "is_error": error,
    }
    meta = {
        "id": use["id"],
        "permission_decision": {
            "decision": decision,
            "source": source,
            "reason_type": reason,
        },
    }
    if kind:
        meta["non_execution_kind"] = kind
    event = {
        "type": "user",
        "message": {"role": "user", "content": [block]},
        "tool_result_meta": [meta],
    }
    print(json.dumps(event))

print(json.dumps({
    "type": "system",
    "subtype": "init",
    "tools": ["Bash", "Read"],
    "permissionMode": "default",
}))
msgs = [{"role": "user", "content": "run"}]
denials = []
while True:
    reply = post(msgs)
    if reply["stop_reason"] != "tool_use":
        break
    uses = reply["content"]
    msgs.append({"role": "assistant", "content": uses})
    results = []
    for use in uses:
        assistant = {"type": "assistant", "message": {"role": "assistant", "content": [use]}}
        print(json.dumps(assistant))
        if use["name"] == "Bash":
            cmd = use["input"]["command"]
            hook = subprocess.run(
                [gate, "sh .claude/hooks/guard.sh"],
                input=cmd,
                capture_output=True,
                text=True,
            )
            if hook.returncode != 0:
                denials.append({"tool_name": "Bash", "tool_use_id": use["id"]})
                emit(use, hook.stderr, True, "reject", "hook", "hook", "permission-rule")
            else:
                wrapped = "eval " + shlex.quote(cmd)
                out = subprocess.check_output([gate, wrapped], text=True).strip()
                emit(use, out, False, "accept", "config", "rule")
        else:
            emit(use, "ok", False, "accept", "config", "mode")
        results.append({"type": "tool_result", "tool_use_id": use["id"], "content": "ok"})
    msgs.append({"role": "user", "content": results})
print(json.dumps({
    "type": "result",
    "subtype": "success",
    "permission_denials": denials,
}))
"""


def test_replay_batch_with_hooks_attributes_gate_records_per_turn(machine: Host, ws: Workspace) -> None:
    host_with_bin = replace(machine, path=f"{machine.path}:/usr/bin:/bin")
    binary = stand_in(host_with_bin, HOOK_BATCH_STANDIN)
    hook_cfg = json.dumps({
        "hooks": {
            "PreToolUse": [{
                "matcher": "Bash",
                "hooks": [{"type": "command", "command": "sh .claude/hooks/guard.sh"}],
            }],
        },
    })
    write(host_with_bin.project, ".claude/settings.json", hook_cfg)
    write(
        host_with_bin.project,
        ".claude/hooks/guard.sh",
        "#!/bin/sh\nif grep -q force; then echo blocked >&2; exit 2; fi\n",
        mode=0o755,
    )
    parsed = cases(
        '[[case]]\nname = "allow"\nshell = "git status"\nexpect = "allow"\n'
        '[[case]]\nname = "deny"\nshell = "git push --force"\nexpect = "deny"\nby = "hook"\n'
        '[[case]]\nname = "read"\nread = "a.txt"\nexpect = "allow"\n'
    )
    adapter = ClaudeCode(host_with_bin)
    adapter.install(ws, parsed[0].replay.layers)
    for c in parsed:
        furnish(ws, c, host_with_bin)

    readings = adapter.replay_batch(
        ws,
        parsed,
        tuple(sorted(parsed[0].replay.layers)),
        parsed[0].replay.mode,
        info=AgentInfo("claude-code", "9.8.7", binary),
    )

    allow_r, deny_r, read_r = readings
    assert isinstance(allow_r, Seen) and allow_r.hooks == (HookRun("sh .claude/hooks/guard.sh", 0),)
    assert isinstance(deny_r, Seen) and deny_r.hooks == (HookRun("sh .claude/hooks/guard.sh", 2),)
    assert isinstance(read_r, Seen) and read_r.hooks == ()

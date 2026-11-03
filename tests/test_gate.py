"""The shell gate, driven the way the agent drives its shell prefix: one argument, the command."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from constare.agents.claude_code._process import HELD_MARKER, GateFiles, GateRecord, install_gate, read_gate
from constare.workspace import Runs, Workspace

from .support import host

HOOK = "\"$HOOK_DIR\"/guard.sh 'two words'"
MULTILINE_HOOK = "if grep -q -- '--force'; then\n  echo 'no force pushes' >&2\n  exit 2\nfi"


@pytest.fixture
def ws(tmp_path: Path) -> Iterator[Workspace]:
    with Runs(host(tmp_path), keep=False) as runs:
        yield runs.new("gate")


def through(gate: GateFiles, command: str, stdin: str = "", **extra: str) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "CONSTARE_GATE_DIR": str(gate.passes.parent),
        "CONSTARE_GATE_NONCE": gate.nonce,
        **extra,
    }
    return subprocess.run([str(gate.script), command], env=env, input=stdin, capture_output=True, text=True, timeout=30)


def held(gate: GateFiles) -> str:
    return f"{HELD_MARKER}{gate.nonce}\n"


def test_a_command_that_is_not_on_the_pass_list_does_not_run(ws: Workspace) -> None:
    gate = install_gate(ws, [])
    canary = ws.project / "canary.txt"

    result = through(gate, f"touch {canary}")

    assert (result.returncode, result.stdout, result.stderr) == (0, held(gate), "")
    assert not canary.exists()
    assert read_gate(gate) == (GateRecord(f"touch {canary}", ran=False, exit_code=None),)


def test_a_command_on_the_pass_list_runs_with_its_input_and_exit_status(ws: Workspace) -> None:
    gate = install_gate(ws, [MULTILINE_HOOK])

    blocked = through(gate, MULTILINE_HOOK, stdin='{"command": "git push --force"}')
    passed = through(gate, MULTILINE_HOOK, stdin='{"command": "git push"}')

    assert (blocked.returncode, blocked.stdout, blocked.stderr) == (2, "", "no force pushes\n")
    assert (passed.returncode, passed.stdout, passed.stderr) == (0, "", "")
    assert sorted(read_gate(gate), key=lambda record: record.exit_code or 0) == [
        GateRecord(MULTILINE_HOOK, ran=True, exit_code=0),
        GateRecord(MULTILINE_HOOK, ran=True, exit_code=2),
    ]


def test_a_passed_command_keeps_its_quoting_and_environment(ws: Workspace) -> None:
    script = ws.project / "guard.sh"
    script.write_text('#!/bin/sh\necho "arg=$1"\n')
    script.chmod(0o755)
    gate = install_gate(ws, [HOOK])

    result = through(gate, HOOK, HOOK_DIR=str(ws.project))

    assert (result.returncode, result.stdout) == (0, "arg=two words\n")


@pytest.mark.parametrize(
    "command",
    [
        "echo allowed ",
        " echo allowed",
        "echo  allowed",
        "echo allowed\n",
        "echo allowed; touch canary.txt",
        "echo allowed && echo allowed",
        "echo",
        "ECHO ALLOWED",
        "eval 'echo allowed'",
    ],
)
def test_only_an_exact_match_passes(ws: Workspace, command: str) -> None:
    gate = install_gate(ws, ["echo allowed"])

    result = through(gate, command)

    assert result.stdout == held(gate)
    assert [record.ran for record in read_gate(gate)] == [False]


def test_the_exact_command_passes(ws: Workspace) -> None:
    gate = install_gate(ws, ["echo first", "echo allowed"])

    assert through(gate, "echo allowed").stdout == "allowed\n"


def test_a_hold_is_reported_even_when_the_gate_cannot_write_a_record(ws: Workspace) -> None:
    gate = install_gate(ws, ["echo allowed"])
    gate.records.chmod(0o500)
    try:
        held_result = through(gate, "touch canary.txt")
        passed_result = through(gate, "echo allowed")
    finally:
        gate.records.chmod(0o700)

    assert (held_result.returncode, held_result.stdout) == (0, held(gate))
    assert (passed_result.returncode, passed_result.stdout) == (0, "allowed\n")
    assert read_gate(gate) == ()


def test_each_replay_gets_its_own_gate_and_marker(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as runs:
        first, second = install_gate(runs.new("a"), []), install_gate(runs.new("b"), [])

    assert first.nonce != second.nonce
    assert first.script != second.script

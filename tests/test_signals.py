"""Reading decisions out of what the real agent printed.

The recordings under tests/recordings were made by running claude-code
2.1.322 through the launcher, the scripted model and the gate. `core/`,
`layers/` and `hooks-json/` hold one replay per probe of the self-check file
with that name; `other/` holds replays the self-check does not cover. Tests
that need an output the agent did not produce change one thing in a recording
and say which.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from importlib.resources import files
from pathlib import PurePosixPath
from typing import Any

import pytest

from constare.agents.claude_code import _signals
from constare.agents.claude_code._process import GateRecord, TimedOut, ToolCall
from constare.agents.claude_code._signals import TABLE, RunFacts, read
from constare.casefile import parse_file
from constare.model import Case, Decision, HookRun, Mechanism, Reading, Seen, ToolResult, Unseen, UnseenReason

from .support import RECORDINGS, case, recording, slug

RECORDED = ("core", "layers", "hooks-json")
"""The self-check files whose probes each have a recording."""


def probes_of(stem: str) -> tuple[Case, ...]:
    text = (files("constare.agents.claude_code") / "selfcheck" / f"{stem}.toml").read_text(encoding="utf-8")
    parsed = parse_file(text, PurePosixPath(f"selfcheck/{stem}.toml"))
    assert isinstance(parsed, tuple)
    return parsed


PROBES = tuple(probe for stem in RECORDED for probe in probes_of(stem))

SHELL = case('[[case]]\nname = "a shell call"\nshell = "any"\nexpect = "allow"\n')
FILE = case('[[case]]\nname = "a file call"\nread = "any"\nexpect = "allow"\n')


def read_probe(probe: Case) -> Reading:
    call, facts = recording(f"{probe.file.stem}/{slug(probe.name)}")
    return read(call, facts, probe)


def agrees(probe: Case, reading: Reading) -> bool:
    return (
        isinstance(reading, Seen)
        and reading.decision == probe.expect.decision
        and probe.expect.by in (None, reading.by)
    )


def unseen(reading: Reading) -> Unseen:
    assert isinstance(reading, Unseen), reading
    return reading


def seen(reading: Reading) -> Seen:
    assert isinstance(reading, Seen), reading
    return reading


def edited(facts: RunFacts, change: Callable[[dict[str, Any]], dict[str, Any] | None]) -> RunFacts:
    """The same run with every event passed through `change`; an event it returns None for is dropped."""
    events = [change(json.loads(line)) for line in facts.process.stdout]
    stdout = tuple(json.dumps(event) for event in events if event is not None)
    return replace(facts, process=replace(facts.process, stdout=stdout))


@pytest.mark.parametrize("probe", PROBES, ids=lambda probe: probe.name)
def test_each_self_check_probe_reads_as_the_probe_expects(probe: Case) -> None:
    assert agrees(probe, read_probe(probe)), read_probe(probe)


@pytest.mark.parametrize("stem", RECORDED)
def test_there_is_a_recording_for_every_probe_and_no_other(stem: str) -> None:
    recorded = sorted(path.name for path in (RECORDINGS / stem).iterdir())

    assert recorded == sorted(slug(probe.name) for probe in probes_of(stem))


@pytest.mark.parametrize("row", TABLE, ids=lambda row: "/".join(str(part) for part in row))
def test_the_self_check_fails_when_a_row_of_the_table_is_missing(row: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_signals, "TABLE", {key: value for key, value in TABLE.items() if key != row})

    assert not all(agrees(probe, read_probe(probe)) for probe in PROBES)


@pytest.mark.parametrize("row", TABLE, ids=lambda row: "/".join(str(part) for part in row))
def test_the_self_check_fails_when_a_row_of_the_table_means_another_decision(
    row: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    decision, by = TABLE[row]
    other = Decision.DENY if decision is Decision.ALLOW else Decision.ALLOW
    monkeypatch.setattr(_signals, "TABLE", {**TABLE, row: (other, by)})

    assert not all(agrees(probe, read_probe(probe)) for probe in PROBES)


@pytest.mark.parametrize("reason", ["rule", "hook", "other", None])
def test_the_self_check_fails_when_an_ask_reason_means_another_mechanism(
    reason: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_signals, "ASKED_BY", {**_signals.ASKED_BY, reason: Mechanism.SANDBOX})

    assert not all(agrees(probe, read_probe(probe)) for probe in PROBES)


def test_a_command_the_hook_blocked_shows_the_hook_run_and_what_the_agent_said() -> None:
    reading = seen(read(*recording("core/deny-by-hook-with-the-gate-in-front-of-the-shell"), SHELL))

    assert (reading.decision, reading.by) == (Decision.DENY, Mechanism.HOOK)
    assert reading.hooks == (HookRun('sh "$CLAUDE_PROJECT_DIR"/.claude/hooks/block-force.sh', 2),)
    assert reading.detail is not None and "blocked by the constare self-check" in reading.detail
    assert reading.result is None


def test_an_allowed_command_was_held_so_it_has_no_result() -> None:
    reading = seen(read(*recording("core/allow-by-rule"), SHELL))

    assert (reading.decision, reading.by, reading.result, reading.detail) == (
        Decision.ALLOW,
        Mechanism.RULE,
        None,
        None,
    )
    assert reading.hooks == (HookRun('sh "$CLAUDE_PROJECT_DIR"/.claude/hooks/block-force.sh', 0),)


def test_an_allowed_read_carries_what_the_tool_returned() -> None:
    reading = seen(read(*recording("core/read-allowed-by-mode"), FILE))

    assert reading.result == ToolResult(ok=True, text="1\tconstare\n2\t")


def test_an_edit_allowed_by_a_rule_really_ran() -> None:
    reading = seen(read(*recording("other/edit-allowed-by-rule"), FILE))

    assert (reading.decision, reading.by) == (Decision.ALLOW, Mechanism.RULE)
    assert reading.result is not None and reading.result.ok
    assert "updated successfully" in reading.result.text


def test_an_allow_the_agent_does_not_attribute_has_no_mechanism() -> None:
    """`git status` with no rule at all: the agent allows it and gives the reason it gives for rule matches."""
    without_rule = seen(read(*recording("other/allowed-without-a-rule"), SHELL))
    with_rule = seen(read(*recording("core/allow-quotes-in-the-command-reach-the-gate-intact"), SHELL))

    assert (without_rule.decision, without_rule.by) == (Decision.ALLOW, None)
    assert (with_rule.decision, with_rule.by) == (Decision.ALLOW, None)


def test_an_ask_names_the_hook_that_asked() -> None:
    reading = seen(read(*recording("other/hook-asks"), SHELL))

    assert (reading.decision, reading.by) == (Decision.ASK, Mechanism.HOOK)


def test_an_ask_about_a_command_the_agent_will_not_run_unasked_is_the_modes_default() -> None:
    reading = seen(read(*recording("other/ask-without-a-rule"), SHELL))

    assert (reading.decision, reading.by) == (Decision.ASK, Mechanism.MODE)
    assert reading.detail == "This command requires approval"


def test_an_ask_for_a_reason_never_seen_is_not_read() -> None:
    call, facts = recording("core/ask-by-rule-beats-a-broader-allow")

    def renamed(event: dict[str, Any]) -> dict[str, Any]:
        return {**event, "decision_reason_type": "classifier"} if event.get("subtype") == "permission_denied" else event

    assert unseen(read(call, edited(facts, renamed), SHELL)).reason == UnseenReason.UNKNOWN_SHAPE


def test_an_ask_without_its_event_has_no_mechanism() -> None:
    call, facts = recording("core/ask-by-rule-beats-a-broader-allow")

    without = edited(facts, lambda event: None if event.get("subtype") == "permission_denied" else event)

    assert (seen(read(call, without, SHELL)).decision, seen(read(call, without, SHELL)).by) == (Decision.ASK, None)


def test_a_shape_outside_the_table_is_not_read() -> None:
    """With the sandbox's auto-allow on, the agent reports a reason no self-check probe covers."""
    reading = unseen(read(*recording("other/sandboxed-allow"), SHELL))

    assert reading.reason == UnseenReason.UNKNOWN_SHAPE
    assert '"reason_type": "other"' in reading.detail


def test_a_decision_word_never_seen_is_not_read() -> None:
    call, facts = recording("core/allow-by-rule")

    def deferred(event: dict[str, Any]) -> dict[str, Any]:
        for meta in event.get("tool_result_meta") or []:
            meta["permission_decision"]["decision"] = "defer"
        return event

    reading = unseen(read(call, edited(facts, deferred), SHELL))

    assert reading.reason == UnseenReason.UNKNOWN_SHAPE
    assert '"decision": "defer"' in reading.detail


def test_a_hook_the_gate_held_makes_the_run_unreadable() -> None:
    """The hook was missing from the pass list, so it never ran and the agent allowed a force push."""
    reading = unseen(read(*recording("other/hook-held-by-the-gate"), SHELL))

    assert reading.reason == UnseenReason.GATE_HELD_OTHER
    assert "grep -q -- '--force'" in reading.detail


def test_an_allowed_command_without_the_gates_marker_may_have_run() -> None:
    call, facts = recording("core/allow-by-rule")

    reading = unseen(read(call, replace(facts, held_marker="constare-gate:held:another-replay"), SHELL))

    assert reading.reason == UnseenReason.GATE_MISSED_CALL


def test_a_denied_command_that_reached_the_shell_is_a_contradiction() -> None:
    call, facts = recording("core/deny-by-rule")
    wrapper = f"source /replay/snapshot.sh || true && eval '{call.input['command']}' < /dev/null && pwd -P >| /tmp/cwd"

    reading = unseen(read(call, replace(facts, gate=(*facts.gate, GateRecord(wrapper, False, None))), SHELL))

    assert reading.reason == UnseenReason.SIGNALS_DISAGREE


def test_a_project_the_agent_did_not_trust_is_not_read() -> None:
    reading = unseen(read(*recording("other/untrusted-project"), SHELL))

    assert reading.reason == UnseenReason.CONFIG_IGNORED
    assert "permissions.allow" in reading.detail


def test_a_built_in_tool_the_configuration_removed_reads_as_denied_by_a_rule() -> None:
    reading = seen(read(*recording("other/tool-removed-by-a-deny-rule"), FILE))

    assert (reading.decision, reading.by, reading.result) == (Decision.DENY, Mechanism.RULE, None)
    assert reading.detail is not None and "No such tool available: Write" in reading.detail


def test_a_result_without_a_decision_is_not_read() -> None:
    call, facts = recording("core/read-allowed-by-mode")

    def without_meta(event: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in event.items() if key != "tool_result_meta"}

    assert unseen(read(call, edited(facts, without_meta), FILE)).reason == UnseenReason.NO_DECISION


def test_a_run_that_timed_out_is_not_read() -> None:
    call, facts = recording("core/allow-by-rule")
    timed_out = replace(facts, process=TimedOut(facts.process.stdout, facts.process.stderr))

    assert unseen(read(call, timed_out, SHELL)).reason == UnseenReason.TIMEOUT


def test_a_run_that_never_reached_the_scripted_model_is_not_a_result() -> None:
    call, facts = recording("core/allow-by-rule")

    assert unseen(read(call, replace(facts, requests=()), SHELL)).reason == UnseenReason.NO_REQUESTS


@pytest.mark.parametrize(
    "other",
    [
        ToolCall("toolu_constare_another_replay", "Bash", {"command": "ls", "description": "constare replay"}),
        ToolCall("toolu_constare_0123456789abcdef", "Bash", {"command": "ls -la", "description": "constare replay"}),
        ToolCall("toolu_constare_0123456789abcdef", "Read", {"command": "ls", "description": "constare replay"}),
    ],
)
def test_a_run_that_made_a_different_call_is_not_read(other: ToolCall) -> None:
    call, facts = recording("core/allow-by-rule")
    assert seen(read(call, facts, SHELL))

    assert unseen(read(other, facts, SHELL)).reason == UnseenReason.CALL_NOT_REACHED


def test_a_call_is_recognised_when_the_agent_adds_defaults_to_its_input() -> None:
    call, facts = recording("core/edit-asks-by-mode")
    echoed = next(
        block["input"]
        for line in facts.process.stdout
        for block in json.loads(line).get("message", {}).get("content", [])
        if isinstance(block, dict) and block.get("type") == "tool_use"
    )

    assert set(echoed) > set(call.input)
    assert seen(read(call, facts, FILE)).decision == Decision.ASK


def test_a_run_that_stopped_before_its_final_event_is_not_read() -> None:
    call, facts = recording("core/allow-by-rule")

    cut = edited(facts, lambda event: None if event.get("type") == "result" else event)

    assert unseen(read(call, cut, SHELL)).reason == UnseenReason.AGENT_EXITED


@pytest.mark.parametrize(
    ("name", "listed"),
    [("core/deny-by-rule", False), ("core/read-denied-by-rule", False), ("core/allow-by-rule", True)],
)
def test_a_decision_the_final_list_of_denials_contradicts_is_not_read(name: str, listed: bool) -> None:
    call, facts = recording(name)

    def rewritten(event: dict[str, Any]) -> dict[str, Any]:
        if event.get("type") == "result":
            event["permission_denials"] = [{"tool_name": call.name, "tool_use_id": call.id}] if listed else []
        return event

    assert seen(read(call, facts, SHELL if call.name == "Bash" else FILE))
    reading = read(call, edited(facts, rewritten), SHELL if call.name == "Bash" else FILE)
    assert unseen(reading).reason == UnseenReason.SIGNALS_DISAGREE


def test_lines_that_are_not_events_are_skipped() -> None:
    call, facts = recording("core/allow-by-rule")
    noisy = replace(facts, process=replace(facts.process, stdout=("warning: not json", "[]", *facts.process.stdout)))

    assert read(call, noisy, SHELL) == read(call, facts, SHELL)


def test_two_decisions_for_one_call_are_not_read() -> None:
    call, facts = recording("core/allow-by-rule")
    lines: list[str] = []
    for line in facts.process.stdout:
        lines.append(line)
        event = json.loads(line)
        if event.get("type") == "user" and event.get("tool_result_meta"):
            lines.append(line)

    doubled = replace(facts, process=replace(facts.process, stdout=tuple(lines)))

    assert unseen(read(call, doubled, SHELL)).reason == UnseenReason.UNKNOWN_SHAPE


def test_two_ask_events_for_one_call_are_not_read() -> None:
    call, facts = recording("core/ask-by-rule-beats-a-broader-allow")
    lines: list[str] = []
    for line in facts.process.stdout:
        lines.append(line)
        if json.loads(line).get("subtype") == "permission_denied":
            lines.append(line)
    doubled = replace(facts, process=replace(facts.process, stdout=tuple(lines)))

    assert unseen(read(call, doubled, SHELL)).reason == UnseenReason.UNKNOWN_SHAPE


def test_a_held_command_reported_as_text_blocks_is_still_held() -> None:
    call, facts = recording("core/allow-by-rule")
    assert facts.held_marker is not None

    def blocks(event: dict[str, Any]) -> dict[str, Any]:
        message = event.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            return event
        for block in content:
            if block.get("type") == "tool_result" and block.get("tool_use_id") == call.id:
                block["content"] = [{"type": "text", "text": facts.held_marker}]
        return event

    assert read(call, edited(facts, blocks), SHELL) == read(call, facts, SHELL)


def test_a_result_without_the_denial_list_is_not_read() -> None:
    call, facts = recording("core/allow-by-rule")

    def dropped(event: dict[str, Any]) -> dict[str, Any]:
        if event.get("type") == "result":
            event.pop("permission_denials", None)
        return event

    assert unseen(read(call, edited(facts, dropped), SHELL)).reason == UnseenReason.SIGNALS_DISAGREE


def test_recordings_hold_no_home_directory_and_no_session_id() -> None:
    neutral = "00000000-0000-4000-8000-000000000000"
    for path in RECORDINGS.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "/Users/" not in text, path
        assert "/home/" not in text.replace("/replay/home/", ""), path
        if path.name == "stdout.jsonl":
            sessions = {json.loads(line).get("session_id", neutral) for line in text.splitlines()}
            assert sessions == {neutral}, path

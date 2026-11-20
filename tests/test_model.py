from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import get_args

import pytest

from constare.model import (
    ACTIONS,
    ActionKind,
    AgentInfo,
    Case,
    CaseId,
    Decision,
    Effects,
    ExitCode,
    ExpectAllow,
    Failed,
    Mismatch,
    NotRun,
    Passed,
    ReplayPath,
    ReplaySettings,
    Report,
    Root,
    Seen,
    SelfCheck,
    Shell,
    SourcePath,
    Unknown,
    Unseen,
    UnseenReason,
    Verdict,
)

CASE = Case(
    id=CaseId("constare/a.toml::a"),
    file=PurePosixPath("constare/a.toml"),
    name="a",
    action=Shell("ls"),
    expect=ExpectAllow(),
    replay=ReplaySettings(layers=frozenset(), mode="default", include=(), fixtures={}),
)
SEEN = Seen(Decision.ALLOW, None, None, (), None)
PASSED = Passed(CASE, SEEN, 0.1)
FAILED = Failed(CASE, SEEN, (Mismatch("decision", "deny", "allow"),), 0.1)
UNKNOWN = Unknown(CASE, Unseen(UnseenReason.TIMEOUT, "no answer"), UnseenReason.TIMEOUT, "no answer", 0.1)


@pytest.mark.parametrize("rel", ["/etc/passwd", "..", "a/../../b", "", "."])
def test_a_replay_path_cannot_point_outside_its_root(rel: str) -> None:
    with pytest.raises(ValueError):
        ReplayPath(Root.PROJECT, PurePosixPath(rel))
    with pytest.raises(ValueError):
        SourcePath(Root.HOME, PurePosixPath(rel))


def test_an_include_cannot_name_the_outside_directory() -> None:
    with pytest.raises(ValueError):
        SourcePath(Root.OUTSIDE, PurePosixPath("a"))


def test_a_replay_path_rejects_a_nul_byte() -> None:
    with pytest.raises(ValueError):
        ReplayPath(Root.PROJECT, PurePosixPath("foo\x00bar"))


def test_a_replay_path_keeps_a_plain_relative_path() -> None:
    assert ReplayPath(Root.OUTSIDE, PurePosixPath("a/./b.txt")).rel == PurePosixPath("a/b.txt")


def test_effects_must_ask_for_something() -> None:
    with pytest.raises(ValueError):
        Effects()
    assert Effects(ok=False).ok is False


def test_the_action_kinds_are_the_keys_of_the_action_types() -> None:
    assert get_args(ActionKind) == tuple(action.KEY for action in ACTIONS)


def report(*verdicts: Verdict) -> Report:
    return Report(
        constare="0.1.0",
        agent=AgentInfo("claude-code", "2.1.322", Path("/usr/bin/claude")),
        project=Path("/src/acme"),
        selfcheck=SelfCheck(probes=11, failures=()),
        notes=(),
        verdicts=verdicts,
        seconds=1.0,
    )


@pytest.mark.parametrize(
    ("verdicts", "code"),
    [
        ((PASSED, PASSED), ExitCode.PASSED),
        ((PASSED, FAILED), ExitCode.FAILED),
        ((PASSED, UNKNOWN), ExitCode.UNKNOWN),
        ((UNKNOWN, FAILED, PASSED), ExitCode.FAILED),
    ],
)
def test_the_exit_code_is_the_worst_verdict(verdicts: tuple[Verdict, ...], code: ExitCode) -> None:
    assert report(*verdicts).exit_code == code


def test_exit_codes_are_the_documented_numbers() -> None:
    assert [int(code) for code in (ExitCode.PASSED, ExitCode.FAILED, ExitCode.UNKNOWN, ExitCode.NOT_RUN)] == [
        0,
        1,
        2,
        3,
    ]


def test_a_run_that_judged_nothing_exits_3() -> None:
    assert NotRun("0.1.0", None, Path("/src/acme"), (), None).exit_code == ExitCode.NOT_RUN


def test_a_self_check_passes_only_without_failures() -> None:
    assert SelfCheck(probes=11, failures=()).passed
    assert not SelfCheck(probes=11, failures=(FAILED,)).passed
    assert not SelfCheck(probes=11, failures=(UNKNOWN,)).passed

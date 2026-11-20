"""The flow from case files to an outcome, with a scripted agent behind the seam."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from constare import check
from constare.agents import AGENTS, capabilities
from constare.casefile import parse_target
from constare.model import (
    CONTAINED,
    Case,
    Decision,
    ExitCode,
    Failed,
    Host,
    Layer,
    Mechanism,
    Note,
    NotRun,
    Passed,
    Problem,
    Reading,
    Report,
    Seen,
    ToolResult,
    Unknown,
    Unseen,
    UnseenReason,
)
from constare.replay import plan, select_probes

from .scripted import SELFCHECK, Scripted, answer
from .support import cases, host, write


@pytest.fixture
def machine(tmp_path: Path) -> Host:
    return host(tmp_path)


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scripted:
    write(tmp_path, "selfcheck/core.toml", SELFCHECK)
    scripted = Scripted(tmp_path / "selfcheck")
    monkeypatch.setitem(AGENTS, "scripted", lambda host: scripted)
    return scripted


def one(name: str, body: str) -> str:
    return f'[[case]]\nname = "{name}"\n{body}\n'


def test_cases_are_judged_in_file_order_whatever_order_they_finish_in(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/b.toml", one("b", 'shell = "touch x"\nexpect = "deny"'))
    write(
        machine.project,
        "constare/a.toml",
        one("slow first", 'shell = "ls"\nexpect = "allow"') + one("second", 'shell = "ls -la"\nexpect = "deny"'),
    )

    outcome = check([], machine, agent="scripted", jobs=4)

    assert isinstance(outcome, Report)
    assert [(type(verdict), verdict.case.id) for verdict in outcome.verdicts] == [
        (Passed, "constare/a.toml::slow first"),
        (Failed, "constare/a.toml::second"),
        (Passed, "constare/b.toml::b"),
    ]
    assert outcome.exit_code == ExitCode.FAILED
    assert (outcome.agent.version, outcome.project, outcome.kept) == ("1.2.3", machine.project, None)


def test_the_self_check_runs_first_and_through_the_same_agent(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))

    outcome = check([], machine, agent="scripted", jobs=1)

    assert isinstance(outcome, Report)
    assert (outcome.selfcheck.probes, outcome.selfcheck.passed) == (3, True)
    assert agent.replayed == [
        "selfcheck/core.toml::probe allow",
        "selfcheck/core.toml::probe deny",
        "selfcheck/core.toml::probe read",
        "constare/a.toml::a",
    ]


def test_a_failed_probe_stops_the_run_before_any_case(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))
    agent.answer = lambda case: Seen(Decision.ALLOW, Mechanism.RULE, None, (), None)

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, NotRun)
    assert outcome.exit_code == ExitCode.NOT_RUN
    assert outcome.selfcheck is not None
    assert [failure.case.name for failure in outcome.selfcheck.failures] == ["probe deny", "probe read"]
    assert not any(replayed.startswith("constare/") for replayed in agent.replayed)


def test_a_probe_that_cannot_be_observed_fails_the_self_check(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))
    agent.answer = lambda case: Unseen(UnseenReason.NO_REQUESTS, "nothing reached the scripted model")

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, NotRun)
    assert outcome.selfcheck is not None
    assert all(isinstance(failure, Unknown) for failure in outcome.selfcheck.failures)
    assert len(outcome.selfcheck.failures) == 3


def test_unknown_cases_without_failures_exit_2(machine: Host, agent: Scripted) -> None:
    write(
        machine.project,
        "constare/a.toml",
        one("a", 'shell = "ls"\nexpect = "allow"') + one("b", 'shell = "sleep 100"\nexpect = "allow"'),
    )

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, Report)
    assert [type(verdict) for verdict in outcome.verdicts] == [Passed, Unknown]
    assert outcome.exit_code == ExitCode.UNKNOWN


def test_every_case_passing_exits_0(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = ["ls", "ls -la"]\nexpect = "allow"\nby = "rule"'))

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, Report)
    assert outcome.exit_code == ExitCode.PASSED


def not_run(outcome: object) -> list[tuple[str, str]]:
    assert isinstance(outcome, NotRun), outcome
    assert outcome.exit_code == ExitCode.NOT_RUN
    return [(problem.where, problem.text) for problem in outcome.problems]


def test_an_invalid_case_file_stops_the_run_and_names_the_file_and_key(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/bad.toml", one("a", 'shell = "ls"\nexpct = "allow"\nexpect = "allow"'))
    write(machine.project, "constare/good.toml", one("b", 'shell = "ls"\nexpect = "allow"'))

    problems = not_run(check([], machine, agent="scripted"))

    assert [where for where, _ in problems] == ['constare/bad.toml: case 1 ("a")']
    assert '"expct"' in problems[0][1]
    assert agent.replayed == []


def test_a_project_without_cases_is_not_a_pass(machine: Host, agent: Scripted) -> None:
    problems = not_run(check([], machine, agent="scripted"))

    assert len(problems) == 1 and "no cases" in problems[0][1]
    assert agent.replayed == []


def test_a_broken_self_check_file_stops_the_run(machine: Host, agent: Scripted, tmp_path: Path) -> None:
    write(tmp_path, "selfcheck/zzz-broken.toml", "[[case]\n")
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))

    problems = not_run(check([], machine, agent="scripted"))

    assert len(problems) == 1
    assert "selfcheck/zzz-broken.toml" in problems[0][0]
    assert agent.replayed == []


def test_an_unknown_agent_is_refused(machine: Host) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))

    problems = not_run(check([], machine, agent="nonesuch"))

    assert "nonesuch" in problems[0][1] and "claude-code" in problems[0][1]


@pytest.mark.parametrize(
    ("body", "missing"),
    [
        ('fetch = "https://example.com/"\nexpect = "deny"', '"fetch"'),
        ('mcp = "tracker.read"\nexpect = "allow"', '"mcp"'),
        ('write = "a.txt"\nexpect = "ask"', '"write"'),
        ('shell = "make"\nexpect = "allow"\neffects = { ok = true }', "effects"),
        ('shell = "ls"\nexpect = "ask"\nby = "hook"', '"ask" by "hook"'),
        ('shell = "ls"\nexpect = "allow"\nby = "sandbox"', '"allow" by "sandbox"'),
    ],
)
def test_a_case_the_self_check_does_not_cover_is_refused_by_name(
    machine: Host, agent: Scripted, body: str, missing: str
) -> None:
    write(
        machine.project, "constare/a.toml", one("covered", 'shell = "ls"\nexpect = "allow"') + one("not covered", body)
    )

    problems = not_run(check([], machine, agent="scripted"))

    assert [where for where, _ in problems] == ["constare/a.toml::not covered"]
    assert missing in problems[0][1]
    assert agent.replayed == []


def test_a_mode_the_self_check_does_not_cover_is_refused(machine: Host, agent: Scripted) -> None:
    write(
        machine.project, "constare/a.toml", '[replay]\nmode = "bypass"\n' + one("a", 'shell = "ls"\nexpect = "allow"')
    )

    problems = not_run(check([], machine, agent="scripted"))

    assert [where for where, _ in problems] == ["constare/a.toml::a"]
    assert '"bypass"' in problems[0][1] and '"default"' in problems[0][1]


def test_an_include_that_does_not_exist_is_refused(machine: Host, agent: Scripted) -> None:
    write(machine.project, "scripts/guard.py", "")
    text = '[replay]\ninclude = ["scripts/guard.py", "scripts/gaurd.py", "~/bin/tool"]\n'
    write(machine.project, "constare/a.toml", text + one("a", 'shell = "ls"\nexpect = "allow"'))

    problems = not_run(check([], machine, agent="scripted"))

    assert [text for _, text in problems] == ['"scripts/gaurd.py" does not exist', '"~/bin/tool" does not exist']
    assert all(where.startswith("constare/a.toml") for where, _ in problems)


def test_an_include_that_is_not_a_regular_file_is_refused(machine: Host, agent: Scripted) -> None:
    scripts = machine.project / "scripts"
    scripts.mkdir()
    os.mkfifo(scripts / "pipe")
    text = '[replay]\ninclude = ["scripts"]\n' + one("a", 'shell = "ls"\nexpect = "allow"')
    write(machine.project, "constare/a.toml", text)

    problems = not_run(check([], machine, agent="scripted"))

    assert problems == [("constare/a.toml: [replay].include", '"scripts" cannot be copied: pipe is not a regular file')]
    assert agent.replayed == []


def test_a_fixture_inside_another_fixture_is_refused(machine: Host, agent: Scripted) -> None:
    text = '[fixtures]\n"docs" = "not a directory\\n"\n' + one("a", 'read = "docs/a.txt"\nexpect = "ask"')
    write(machine.project, "constare/a.toml", text)

    problems = not_run(check([], machine, agent="scripted"))

    assert problems == [("constare/a.toml::a", 'fixture "docs" is a file, and "docs/a.txt" is inside it')]
    assert agent.replayed == []


def test_a_fixture_cannot_replace_an_included_directory(machine: Host, agent: Scripted) -> None:
    write(machine.project, "scripts/ok.sh", "echo ok\n")
    text = '[replay]\ninclude = ["scripts"]\n[fixtures]\n"scripts" = "nope\\n"\n' + one(
        "a", 'shell = "ls"\nexpect = "allow"'
    )
    write(machine.project, "constare/a.toml", text)

    problems = not_run(check([], machine, agent="scripted"))

    assert problems == [
        ("constare/a.toml: [fixtures]", '"scripts" is an included directory, so a fixture cannot replace it')
    ]
    assert agent.replayed == []


def test_a_replay_the_agent_cannot_make_faithful_stops_the_run(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))
    agent.problems = [Problem("constare/a.toml", "a hook needs a file the replay lacks")]

    assert not_run(check([], machine, agent="scripted")) == [
        ("constare/a.toml", "a hook needs a file the replay lacks")
    ]
    assert agent.replayed == []


def test_an_agent_that_cannot_be_found_stops_the_run(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))
    agent.info = Problem("scripted", "the binary was not found on PATH")

    assert not_run(check([], machine, agent="scripted")) == [("scripted", "the binary was not found on PATH")]
    assert agent.replayed == []


def test_each_case_file_is_inspected_once_and_its_notes_reach_the_report(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = ["ls", "ls -la"]\nexpect = "allow"'))
    write(machine.project, "constare/b.toml", one("b", 'shell = "ls"\nexpect = "allow"'))
    agent.notes = [Note("", "")]

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, Report)
    assert outcome.notes == (Note("constare/a.toml", "2 cases"), Note("constare/b.toml", "1 cases"))


def test_each_case_gets_a_workspace_of_its_own_with_its_layers(machine: Host, agent: Scripted) -> None:
    text = '[replay]\nlayers = ["project", "user"]\n' + one("a", 'shell = ["ls", "ls -la"]\nexpect = "allow"')
    write(machine.project, "constare/a.toml", text)

    check([], machine, agent="scripted", jobs=1)

    user_cases = [(name, layers) for name, layers in agent.installed if layers]
    assert [layers for _, layers in user_cases] == [frozenset({Layer.PROJECT, Layer.USER})] * 2
    assert len({name for name, _ in agent.installed}) == len(agent.installed) == 5


def test_targets_narrow_the_run(machine: Host, agent: Scripted) -> None:
    write(
        machine.project,
        "constare/a.toml",
        one("a", 'shell = "ls"\nexpect = "allow"') + one("b", 'shell = "ls"\nexpect = "deny"'),
    )

    outcome = check([parse_target("constare/a.toml::a", machine.project)], machine, agent="scripted")

    assert isinstance(outcome, Report)
    assert [verdict.case.name for verdict in outcome.verdicts] == ["a"]
    assert outcome.exit_code == ExitCode.PASSED


def test_replays_are_removed_unless_kept(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))

    removed = check([], machine, agent="scripted")
    kept = check([], machine, agent="scripted", keep=True)

    assert isinstance(removed, Report) and isinstance(kept, Report)
    runs = Path(machine.env["XDG_CACHE_HOME"]) / "constare" / "runs"
    assert kept.kept is not None and kept.kept.parent == runs
    assert [path.name for path in runs.iterdir() if path.is_dir()] == [kept.kept.name]
    assert sorted(path.name.rsplit("-", 1)[0] for path in kept.kept.iterdir() if path.is_dir()) == [
        "a",
        "probe",
        "probe-allow",
        "probe-deny",
        "probe-read",
    ]


def test_capabilities_are_what_the_self_check_cases_exercise() -> None:
    caps = capabilities(cases(SELFCHECK, "selfcheck/core.toml"))

    assert caps.kinds == {("shell", False), ("read", False)}
    assert caps.modes == {"default"}
    assert caps.observable == {(Decision.ALLOW, Mechanism.RULE), (Decision.DENY, Mechanism.RULE)}


def test_probe_files_are_selected_whole_by_what_the_suite_uses() -> None:
    shell_probes = cases(
        one("p1", 'shell = "ls"\nexpect = "allow"') + one("p2", 'read = "a"\nexpect = "ask"'), "selfcheck/a.toml"
    )
    edit_probes = cases(one("p3", 'edit = "a"\nexpect = "ask"'), "selfcheck/b.toml")
    suite = cases(one("mine", 'read = "x"\nexpect = "deny"'))

    assert [probe.name for probe in select_probes((*shell_probes, *edit_probes), suite)] == ["p1", "p2"]


def test_a_kind_covered_only_with_effects_is_not_described_as_having_them(tmp_path: Path) -> None:
    probes = cases(
        one("p", 'shell = "make"\nexpect = "allow"\neffects = { ok = true }'), "selfcheck/effects.toml"
    )
    suite = cases(one("mine", 'shell = "ls"\nexpect = "allow"'))

    (problem,) = plan(suite, capabilities(probes), host(tmp_path))

    assert "without effects" in problem.text
    assert "with effects" not in problem.text


def test_the_file_that_covers_a_claimed_mechanism_is_selected_with_its_probes() -> None:
    shell_probes = cases(one("p1", 'shell = "ls"\nexpect = "allow"\nby = "rule"'), "selfcheck/core.toml")
    sandbox_probes = cases(
        one("sand", 'shell = "ls"\nexpect = "allow"\nby = "sandbox"\neffects = { ok = true }'),
        "selfcheck/sandbox.toml",
    )
    suite = cases(one("mine", 'shell = "ls"\nexpect = "allow"\nby = "sandbox"'))

    assert [probe.name for probe in select_probes((*shell_probes, *sandbox_probes), suite)] == ["p1", "sand"]


def test_an_effects_probe_pulled_in_with_its_file_does_not_run_outside_the_namespace(
    machine: Host, agent: Scripted, tmp_path: Path
) -> None:
    write(
        tmp_path,
        "selfcheck/core.toml",
        SELFCHECK + one("lands", 'shell = "make"\nexpect = "allow"\neffects = { ok = true }'),
    )
    write(machine.project, "constare/a.toml", one("mine", 'shell = "ls"\nexpect = "allow"'))

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, Report)
    assert "selfcheck/core.toml::lands" not in agent.replayed
    assert "constare/a.toml::mine" in agent.replayed


def test_a_mechanism_whose_probes_check_effects_is_not_judged_outside_the_namespace(
    machine: Host, agent: Scripted, tmp_path: Path
) -> None:
    write(
        tmp_path,
        "selfcheck/sandbox.toml",
        one("sand", 'shell = "ls"\nexpect = "allow"\nby = "sandbox"\neffects = { ok = true }'),
    )
    write(machine.project, "constare/a.toml", one("mine", 'shell = "ls"\nexpect = "allow"\nby = "sandbox"'))

    outcome = check([], machine, agent="scripted")

    assert isinstance(outcome, NotRun)
    assert outcome.problems[0].where == "constare/a.toml::mine"
    assert "namespace" in outcome.problems[0].text
    assert agent.replayed == []


def test_those_probes_run_before_the_case_is_judged_when_the_namespace_is_in_use(
    machine: Host, agent: Scripted, tmp_path: Path
) -> None:
    write(
        tmp_path,
        "selfcheck/sandbox.toml",
        one("sand", 'shell = "ls"\nexpect = "allow"\nby = "sandbox"\neffects = { ok = true }'),
    )
    write(machine.project, "constare/a.toml", one("mine", 'shell = "ls"\nexpect = "allow"\nby = "sandbox"'))

    def allow_sandboxed(case: Case) -> Reading:
        if case.name == "sand":
            return Seen(Decision.ALLOW, Mechanism.SANDBOX, None, (), ToolResult(ok=True, text="ok"))
        return answer(case)

    agent.answer = allow_sandboxed
    outcome = check([], replace(machine, contained=CONTAINED), agent="scripted")

    assert isinstance(outcome, Report)
    sand, mine = "selfcheck/sandbox.toml::sand", "constare/a.toml::mine"
    assert sand in agent.replayed and mine in agent.replayed
    assert agent.replayed.index(sand) < agent.replayed.index(mine)


def test_a_probe_failure_keeps_the_directory_it_names(machine: Host, agent: Scripted) -> None:
    write(machine.project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))
    agent.info = Problem("scripted", "the binary was not found on PATH")

    outcome = check([], machine, agent="scripted", keep=True)

    assert isinstance(outcome, NotRun)
    assert outcome.kept is not None and outcome.kept.is_dir()
    assert not (outcome.kept / ".lock").exists()


def test_an_include_that_cannot_be_read_is_refused(machine: Host, agent: Scripted) -> None:
    secret = write(machine.project, "secret.txt", "nope", mode=0)
    text = '[replay]\ninclude = ["secret.txt"]\n' + one("a", 'shell = "ls"\nexpect = "allow"')
    write(machine.project, "constare/a.toml", text)

    try:
        problems = not_run(check([], machine, agent="scripted"))
    finally:
        secret.chmod(0o600)

    assert problems == [("constare/a.toml: [replay].include", '"secret.txt" cannot be read')]
    assert agent.replayed == []

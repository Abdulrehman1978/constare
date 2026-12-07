"""The command line: arguments and the environment in, a report and an exit code out."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from constare import replay
from constare.agents import AGENTS
from constare.cli import host_from_environment, main

from .scripted import SELFCHECK, Scripted
from .support import write


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project directory that is also the working directory, with a cache directory of its own."""
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return root


@pytest.fixture
def agent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Scripted:
    write(tmp_path, "selfcheck/core.toml", SELFCHECK)
    scripted = Scripted(tmp_path / "selfcheck")
    monkeypatch.setitem(AGENTS, "scripted", lambda host: scripted)
    return scripted


def one(name: str, body: str) -> str:
    return f'[[case]]\nname = "{name}"\n{body}\n'


def test_a_run_where_every_case_passes_prints_the_report_and_exits_0(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str]
) -> None:
    write(project, "constare/a.toml", one("listing is allowed", 'shell = "ls"\nexpect = "allow"'))

    code = main(["--agent", "scripted"])

    out = capsys.readouterr().out
    assert code == 0
    assert (
        out.startswith("constare ")
        and "scripted 1.2.3 · not contained (called from another program) · self-check passed (3 probes)" in out
    )
    assert "  pass  listing is allowed\n" in out
    assert out.splitlines()[-1].startswith("1 case: 1 passed (")


def test_quiet_flag_suppresses_passing_rows_in_human_output(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str]
) -> None:
    write(
        project,
        "constare/a.toml",
        one("listing is allowed", 'shell = "ls"\nexpect = "allow"')
        + one("deletion is denied", 'shell = "ls"\nexpect = "deny"'),
    )

    code = main(["--agent", "scripted", "--quiet"])

    out = capsys.readouterr().out
    assert code == 1
    assert "  pass  listing is allowed\n" not in out
    assert "  FAIL  deletion is denied\n" in out
    assert "FAIL  constare/a.toml::deletion is denied" in out
    assert out.splitlines()[-1].startswith("2 cases: 1 passed, 1 failed (")

    code_short = main(["--agent", "scripted", "-q"])
    out_short = capsys.readouterr().out
    assert code_short == 1
    assert "  pass  listing is allowed\n" not in out_short
    assert "  FAIL  deletion is denied\n" in out_short


def test_a_failed_case_exits_1_and_an_unknown_case_exits_2(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str]
) -> None:
    write(project, "constare/fail.toml", one("deletion is denied", 'shell = "ls"\nexpect = "deny"'))
    write(project, "constare/unknown.toml", one("slow", 'shell = "sleep 100"\nexpect = "allow"'))

    assert main(["--agent", "scripted"]) == 1
    assert "FAIL  constare/fail.toml::deletion is denied" in capsys.readouterr().out
    assert main(["--agent", "scripted", "constare/unknown.toml"]) == 2
    assert "UNKNOWN  constare/unknown.toml::slow" in capsys.readouterr().out


def test_an_invalid_case_file_exits_3_and_names_the_file_and_the_key(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str]
) -> None:
    write(project, "constare/bad.toml", one("a", 'shell = "ls"\nexpct = "allow"\nexpect = "allow"'))

    code = main(["--agent", "scripted"])

    out = capsys.readouterr().out
    assert code == 3
    assert 'constare/bad.toml: case 1 ("a"): unknown key "expct"' in out
    assert agent.replayed == []


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("claude", 'did you mean "claude-code"?'),
        ("Claude", 'did you mean "claude-code"?'),
        ("CODEX", 'did you mean "codex"?'),
        ("zzzz", f"known: {', '.join(sorted(AGENTS))}"),
    ],
)
def test_an_unknown_agent_exits_3_and_shows_a_helpful_hint(
    project: Path, capsys: pytest.CaptureFixture[str], name: str, hint: str
) -> None:
    assert main(["--agent", name]) == 3
    assert f'--agent: unknown agent "{name}"; {hint}' in capsys.readouterr().out


def test_a_target_names_one_case_relative_to_the_working_directory(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(
        project,
        "constare/a.toml",
        one("kept", 'shell = "ls"\nexpect = "allow"') + one("left out", 'shell = "ls"\nexpect = "deny"'),
    )
    monkeypatch.chdir(project / "constare")

    code = main(["--agent", "scripted", "--project", str(project), "a.toml::kept"])

    out = capsys.readouterr().out
    assert code == 0
    assert "kept" in out and "left out" not in out


def test_the_project_defaults_to_the_git_root_above_the_working_directory(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (project / ".git").mkdir()
    (project / "src" / "deep").mkdir(parents=True)
    monkeypatch.chdir(project / "src" / "deep")

    assert host_from_environment(None).project == project.resolve()
    assert host_from_environment(project / "src").project == (project / "src").resolve()


def test_without_a_git_root_the_project_is_the_working_directory(project: Path) -> None:
    assert host_from_environment(None).project == project.resolve()


def test_the_host_carries_the_home_the_path_and_the_environment(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "/opt/tools/bin:/usr/bin")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "/somewhere/else")

    found = host_from_environment(None)

    assert (found.home, found.path) == ((tmp_path / "home").resolve(), "/opt/tools/bin:/usr/bin")
    assert found.env["CLAUDE_CONFIG_DIR"] == "/somewhere/else"


def test_kept_replays_go_under_the_cache_directory_and_the_report_says_where(
    project: Path, tmp_path: Path, agent: Scripted, capsys: pytest.CaptureFixture[str]
) -> None:
    write(project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))

    assert main(["--agent", "scripted", "--keep"]) == 0

    (kept,) = (tmp_path / "cache" / "constare" / "runs").glob("run-*")
    assert f"replays kept in {kept}\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    "arguments",
    [["--no-such-flag"], ["--jobs", "many"], ["--jobs", "0"], ["--jobs", "-5"], ["--project", "/no/such/directory"]],
)
def test_a_usage_error_exits_3(
    project: Path, agent: Scripted, arguments: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--agent", "scripted", *arguments]) == 3
    assert capsys.readouterr().out == ""
    assert agent.replayed == []


def test_no_cache_flag_is_forwarded_to_replay_check(
    project: Path, agent: Scripted, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(project, "constare/a.toml", one("a", 'shell = "ls"\nexpect = "allow"'))
    seen_cache: list[bool] = []
    original = replay.check

    def capture(*args: object, **kwargs: object) -> object:
        seen_cache.append(bool(kwargs.get("cache", True)))
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(replay, "check", capture)
    assert main(["--agent", "scripted", "--no-cache"]) == 0
    assert seen_cache == [False]


def test_version_does_not_eagerly_import_replay_or_agents() -> None:
    script = (
        "import sys; "
        "from constare.cli import main; "
        "assert main(['--version']) == 0; "
        "assert 'constare.replay' not in sys.modules; "
        "assert 'constare.agents' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("argument", ["--help", "--version"])
def test_asking_for_help_or_the_version_exits_0(argument: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([argument]) == 0
    assert "constare" in capsys.readouterr().out


def test_a_crash_while_printing_the_report_exits_3(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    write(project, "constare/a.toml", one("listing is allowed", 'shell = "ls"\nexpect = "allow"'))

    def explode(*args: object, **options: object) -> str:
        raise RuntimeError("render exploded")

    monkeypatch.setattr("constare.cli.report.human", explode)

    assert main(["--agent", "scripted"]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "render exploded" in captured.err and "nothing was judged" in captured.err


def test_an_interrupt_exits_3_and_prints_no_report(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: object, **options: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(replay, "check", interrupted)

    assert main(["--agent", "scripted"]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "nothing was judged" in captured.err


def test_an_unexpected_error_exits_3_and_is_not_a_verdict(
    project: Path, agent: Scripted, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: object, **options: object) -> None:
        raise RuntimeError("the disk is full")

    monkeypatch.setattr(replay, "check", broken)

    assert main(["--agent", "scripted"]) == 3
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "the disk is full" in captured.err and "nothing was judged" in captured.err

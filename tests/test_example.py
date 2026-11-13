"""The example project and the README that quotes it."""

from __future__ import annotations

import re
import shutil
from importlib.resources import files
from pathlib import Path, PurePosixPath

import pytest

from constare.agents import Capabilities, capabilities
from constare.agents.claude_code import ClaudeCode, _config
from constare.casefile import load, parse_file
from constare.cli import main
from constare.model import Decision, Host, Mechanism
from constare.replay import plan

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "acme-api"
README = (ROOT / "README.md").read_text(encoding="utf-8")
QUOTED = [".claude/settings.json", ".claude/hooks/no-force-push.sh", "constare/git.toml", "constare/files.toml"]


def code_blocks() -> list[str]:
    return re.findall(r"^```[a-z]*\n(.*?)^```$", README, flags=re.DOTALL | re.MULTILINE)


def block_starting(first_line: str) -> str:
    (block,) = [block for block in code_blocks() if block.startswith(first_line)]
    return block


def example_host(tmp_path: Path, project: Path = EXAMPLE) -> Host:
    return Host(project, tmp_path / "home", {"XDG_CACHE_HOME": str(tmp_path / "cache")}, "/usr/bin:/bin")


def selfcheck_capabilities() -> Capabilities:
    probes = []
    shipped = files("constare.agents.claude_code") / "selfcheck"
    for entry in sorted(shipped.iterdir(), key=lambda entry: entry.name):
        parsed = parse_file(entry.read_text(encoding="utf-8"), PurePosixPath("selfcheck") / entry.name)
        assert isinstance(parsed, tuple)
        probes += parsed
    return capabilities(tuple(probes))


@pytest.mark.parametrize("name", QUOTED)
def test_the_readme_quotes_the_example_files_exactly(name: str) -> None:
    assert (EXAMPLE / name).read_text(encoding="utf-8") in code_blocks()


def test_the_example_hook_is_executable() -> None:
    assert (EXAMPLE / ".claude/hooks/no-force-push.sh").stat().st_mode & 0o111 == 0o111


def test_the_example_can_be_replayed_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "MANAGED_SETTINGS", tmp_path / "no-managed-settings.json")
    host = example_host(tmp_path)
    cases = load([], EXAMPLE)
    assert isinstance(cases, tuple)

    assert len(cases) == 17
    assert plan(cases, selfcheck_capabilities(), host) == []
    for file in {case.file for case in cases}:
        using = [case for case in cases if case.file == file]
        assert ClaudeCode(host).inspect(using[0].replay, using) == ([], [])


def test_the_readme_lists_the_mechanisms_the_self_check_covers() -> None:
    rows = re.findall(r"^\| `(allow|ask|deny)` \| (.+) \|$", README, flags=re.MULTILINE)
    listed = {(Decision(decision), Mechanism(by)) for decision, cell in rows for by in re.findall(r"`(\w+)`", cell)}

    assert listed == selfcheck_capabilities().observable


def test_the_readme_shows_what_a_misspelt_key_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A case file that does not parse stops the run before the agent is looked for;
    # the empty PATH keeps this test from ever finding one.
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    project = tmp_path / "acme-api"
    shutil.copytree(EXAMPLE, project)
    git = project / "constare" / "git.toml"
    git.write_text(git.read_text().replace('expect = "ask"', 'expct = "ask"\nexpect = "ask"'))

    code = main(["--project", str(project)])

    assert code == 3
    assert "$ constare\n" + capsys.readouterr().out == block_starting("$ constare\nconstare 0.1.0\nNothing was judged.")

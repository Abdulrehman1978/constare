from __future__ import annotations

import stat
from pathlib import Path, PurePosixPath

from constare.model import ReplayPath, Root
from constare.workspace import PLACEHOLDER_CONTENT, Runs, furnish

from .support import case, host, write


def test_replays_live_under_the_cache_directory(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as runs:
        ws = runs.new("a case")

        assert ws.root.is_relative_to(tmp_path / "cache" / "constare" / "runs")
        assert ws.root.parent == runs.directory


def test_without_a_cache_setting_replays_live_under_the_home_cache(tmp_path: Path) -> None:
    machine = host(tmp_path, env={})

    with Runs(machine, keep=False) as runs:
        assert runs.directory.is_relative_to(machine.home / ".cache" / "constare" / "runs")


def test_a_workspace_has_its_own_empty_directories(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as runs:
        first, second = runs.new("same name"), runs.new("same name")

        for ws in (first, second):
            for directory in (ws.project, ws.home, ws.outside, ws.private):
                assert directory.is_dir()
                assert directory.parent == ws.root
                assert list(directory.iterdir()) == []
        assert first.root != second.root
        assert "same-name" in first.root.name


def test_replays_are_deleted_when_the_run_ends(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as runs:
        ws = runs.new("x")
        write(ws.project, "file.txt", "x")

    assert not runs.directory.exists()


def test_kept_replays_stay_after_the_run_and_after_later_runs(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=True) as kept:
        ws = kept.new("x")
        write(ws.project, "file.txt", "x")
    with Runs(host(tmp_path), keep=False):
        pass

    assert (ws.project / "file.txt").read_text() == "x"


def test_a_run_removes_what_a_dead_run_left_behind(tmp_path: Path) -> None:
    runs_dir = tmp_path / "cache" / "constare" / "runs"
    write(runs_dir, "dead-run/.lock", "")
    write(runs_dir, "dead-run/case/project/file.txt", "left behind")

    with Runs(host(tmp_path), keep=False):
        assert not (runs_dir / "dead-run").exists()


def test_a_run_leaves_another_live_run_alone(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as first:
        ws = first.new("x")
        with Runs(host(tmp_path), keep=False) as second:
            assert ws.project.is_dir()
            assert second.directory != first.directory


def test_replay_paths_resolve_under_the_three_directories(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as runs:
        ws = runs.new("x")

        assert ws.resolve(ReplayPath(Root.PROJECT, PurePosixPath("src/a.py"))) == ws.project / "src" / "a.py"
        assert ws.resolve(ReplayPath(Root.HOME, PurePosixPath(".netrc"))) == ws.home / ".netrc"
        assert ws.resolve(ReplayPath(Root.OUTSIDE, PurePosixPath("x"))) == ws.outside / "x"


def test_a_command_gets_the_replay_directories_in_place_of_its_placeholders(tmp_path: Path) -> None:
    with Runs(host(tmp_path), keep=False) as runs:
        ws = runs.new("x")

        assert (
            ws.render("cp {project}/a {outside}/b && echo {other} ~")
            == f"cp {ws.project}/a {ws.outside}/b && echo {{other}} ~"
        )


def test_exists_reports_each_path(tmp_path: Path) -> None:
    here = ReplayPath(Root.PROJECT, PurePosixPath("here.txt"))
    gone = ReplayPath(Root.OUTSIDE, PurePosixPath("gone.txt"))
    with Runs(host(tmp_path), keep=False) as runs:
        ws = runs.new("x")
        write(ws.project, "here.txt", "x")

        assert ws.exists([here, gone]) == {here: True, gone: False}


FURNISHED = """
[replay]
include = ["scripts", "tool.cfg", "~/.config/guard.sh"]

[fixtures]
"data/seed.txt" = "seed\\n"
"~/.netrc" = "machine example.com\\n"
"{outside}/note.txt" = "outside\\n"

[[case]]
name = "probe"
%s
expect = "ask"
"""


def test_furnish_copies_includes_and_writes_fixtures(tmp_path: Path) -> None:
    machine = host(tmp_path)
    write(machine.project, "scripts/guard.py", "print('guard')\n")
    write(machine.project, "scripts/lib/util.py", "x = 1\n")
    write(machine.project, "tool.cfg", "strict = true\n")
    write(machine.project, "unrelated.txt", "not included\n")
    write(machine.home, ".config/guard.sh", "#!/bin/sh\nexit 0\n", mode=0o755)

    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")
        furnish(ws, case(FURNISHED % 'shell = "ls"'), machine)

        assert (ws.project / "scripts/guard.py").read_text() == "print('guard')\n"
        assert (ws.project / "scripts/lib/util.py").read_text() == "x = 1\n"
        assert (ws.project / "tool.cfg").read_text() == "strict = true\n"
        assert not (ws.project / "unrelated.txt").exists()
        assert stat.S_IMODE((ws.home / ".config/guard.sh").stat().st_mode) == 0o755
        assert (ws.project / "data/seed.txt").read_text() == "seed\n"
        assert (ws.home / ".netrc").read_text() == "machine example.com\n"
        assert (ws.outside / "note.txt").read_text() == "outside\n"


def test_furnish_copies_a_symlink_as_a_symlink(tmp_path: Path) -> None:
    machine = host(tmp_path)
    write(machine.project, "scripts/ok.sh", "echo ok\n")
    scripts = machine.project / "scripts"
    (scripts / "broken").symlink_to("missing")
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "secret.txt").write_text("SECRET")
    (scripts / "sub").symlink_to(secret)
    text = '[replay]\ninclude = ["scripts"]\n[[case]]\nname = "a"\nshell = "ls"\nexpect = "allow"\n'

    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")
        furnish(ws, case(text), machine)

        copied = ws.project / "scripts"
        assert (copied / "ok.sh").read_text() == "echo ok\n"
        assert (copied / "broken").is_symlink() and (copied / "broken").readlink() == Path("missing")
        assert (copied / "sub").is_symlink() and (copied / "sub").readlink() == secret


def test_furnish_creates_a_file_for_a_read_or_edit_to_act_on(tmp_path: Path) -> None:
    machine = host(tmp_path)
    for action, rel in (('read = "docs/a.txt"', "docs/a.txt"), ('edit = "~/b.txt"', "b.txt")):
        with Runs(machine, keep=False) as runs:
            ws = runs.new("x")
            furnish(ws, case(f'[[case]]\nname = "p"\n{action}\nexpect = "ask"\n'), machine)

            root = ws.home if action.startswith("edit") else ws.project
            assert (root / rel).read_text() == PLACEHOLDER_CONTENT


def test_furnish_leaves_a_fixture_in_place_for_a_read(tmp_path: Path) -> None:
    machine = host(tmp_path)
    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")
        furnish(
            ws, case('[fixtures]\n"a.txt" = "mine\\n"\n[[case]]\nname = "p"\nread = "a.txt"\nexpect = "ask"\n'), machine
        )

        assert (ws.project / "a.txt").read_text() == "mine\n"


def test_furnish_does_not_create_the_file_a_write_would_create(tmp_path: Path) -> None:
    machine = host(tmp_path)
    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")
        furnish(ws, case('[[case]]\nname = "p"\nwrite = "new.txt"\nexpect = "ask"\n'), machine)

        assert not (ws.project / "new.txt").exists()

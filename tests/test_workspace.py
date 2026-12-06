from __future__ import annotations

import stat
from pathlib import Path, PurePosixPath

import pytest

from constare.model import ReplayPath, Root
from constare.workspace import PLACEHOLDER_CONTENT, Runs, furnish, furnish_all

from .support import case, cases, host, write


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


def test_render_does_not_double_substitute_placeholders_in_workspace_paths(tmp_path: Path) -> None:
    marked = tmp_path / "{outside}" / "cache"
    machine = host(tmp_path, env={"XDG_CACHE_HOME": str(marked)})
    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")

        rendered = ws.render("echo {project} {home} {outside}")
        assert rendered == f"echo {ws.project} {ws.home} {ws.outside}"


def test_furnish_refuses_to_write_through_dangling_or_parent_symlinks(tmp_path: Path) -> None:
    machine = host(tmp_path)
    victim = tmp_path / "host_victim.txt"
    (machine.project / "scripts").mkdir()
    (machine.project / "scripts" / "link.txt").symlink_to(victim)
    ext_dir = tmp_path / "ext_dir"
    ext_dir.mkdir()
    (machine.project / "scripts" / "sub").symlink_to(ext_dir)

    with Runs(machine, keep=False) as runs:
        ws1 = runs.new("dangling-read")
        dangling_case = case(
            '[replay]\ninclude = ["scripts"]\n[[case]]\nname = "r"\nread = "scripts/link.txt"\nexpect = "ask"\n'
        )
        with pytest.raises(OSError):
            furnish(ws1, dangling_case, machine)
        assert not victim.exists()

        ws2 = runs.new("fixture-parent-sym")
        sym_fixture = case(
            '[replay]\ninclude = ["scripts"]\n[fixtures]\n"scripts/sub/pwn.txt" = "bad"\n'
            '[[case]]\nname = "s"\nshell = "ls"\nexpect = "allow"\n'
        )
        with pytest.raises(OSError):
            furnish(ws2, sym_fixture, machine)
        assert not (ext_dir / "pwn.txt").exists()


def test_furnish_all_shares_includes_fixtures_and_placeholders(tmp_path: Path) -> None:
    machine = host(tmp_path)
    write(machine.project, "scripts/ok.sh", "echo ok\n")
    shared = cases(
        '[replay]\ninclude = ["scripts"]\n[fixtures]\n"seed.txt" = "hi\\n"\n'
        '[[case]]\nname = "a"\nread = "a.txt"\nexpect = "allow"\n'
        '[[case]]\nname = "b"\nedit = "b.txt"\nexpect = "ask"\n'
    )
    with Runs(machine, keep=False) as runs:
        ws = runs.new("batch")
        furnish_all(ws, shared, machine)

        assert (ws.project / "scripts/ok.sh").read_text() == "echo ok\n"
        assert (ws.project / "seed.txt").read_text() == "hi\n"
        assert (ws.project / "a.txt").read_text() == PLACEHOLDER_CONTENT
        assert (ws.project / "b.txt").read_text() == PLACEHOLDER_CONTENT


def test_furnish_handles_overlapping_readonly_includes(tmp_path: Path) -> None:
    machine = host(tmp_path)
    ro_file = write(machine.project, "inc_ov/f.txt", "locked\n", mode=0o444)
    try:
        for order in ('["inc_ov", "inc_ov/f.txt"]', '["inc_ov/f.txt", "inc_ov"]'):
            with Runs(machine, keep=False) as runs:
                ws = runs.new("ov")
                furnish(
                    ws,
                    case(f'[replay]\ninclude = {order}\n[[case]]\nname = "a"\nshell = "ls"\nexpect = "allow"\n'),
                    machine,
                )
                assert (ws.project / "inc_ov/f.txt").read_text() == "locked\n"
    finally:
        ro_file.chmod(0o644)

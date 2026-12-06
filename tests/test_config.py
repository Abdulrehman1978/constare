"""How the developer's Claude Code configuration gets into a replay, and what stops a replay."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from constare.agents.claude_code import _config
from constare.agents.claude_code._config import inspect, install, map_paths, neutralise, read_replay_config
from constare.model import Host, Layer, Note, Problem
from constare.workspace import Runs, Workspace, furnish

from .support import case, cases, host, write

HOOK = '"$CLAUDE_PROJECT_DIR"/.claude/hooks/guard.sh'


def settings(**parts: Any) -> str:
    return json.dumps(parts)


def literal(text: str) -> str:
    """A TOML string holding `text` exactly."""
    return f"'''{text}'''"


def hooks(*commands: str, event: str = "PreToolUse", kind: str = "command") -> dict[str, Any]:
    return {event: [{"matcher": "Bash", "hooks": [{"type": kind, "command": command} for command in commands]}]}


@pytest.fixture
def machine(tmp_path: Path) -> Host:
    return host(tmp_path)


@pytest.fixture
def ws(machine: Host) -> Iterator[Workspace]:
    with Runs(machine, keep=False) as runs:
        yield runs.new("config")


def tree(root: Path) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file())


def loaded(path: Path) -> Any:
    return json.loads(path.read_text())


def a_project(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", settings(permissions={"allow": ["Bash(git:*)"]}, hooks=hooks(HOOK)))
    write(machine.project, ".claude/settings.local.json", settings(permissions={"deny": ["Bash(curl:*)"]}))
    write(machine.project, ".claude/hooks/guard.sh", "#!/bin/sh\nexit 0\n", mode=0o755)
    write(machine.project, ".claude/commands/review.md", "review\n")
    write(machine.project, ".claude/worktrees/feature/big.bin", "agent state\n")
    write(machine.project, "src/app.py", "print('app')\n")
    write(machine.home, ".claude/settings.json", settings(permissions={"allow": ["Bash(ls:*)"]}))
    write(machine.home, ".claude/hooks/user-guard.sh", "#!/bin/sh\nexit 0\n", mode=0o755)
    write(machine.home, ".claude/.credentials.json", '{"token": "secret"}')
    write(machine.home, ".claude/projects/session.jsonl", "history\n")


def test_the_project_layer_copies_the_config_directory_without_local_settings_or_agent_state(
    machine: Host, ws: Workspace
) -> None:
    a_project(machine)

    install(ws, machine, frozenset({Layer.PROJECT}))

    assert tree(ws.project) == [".claude/commands/review.md", ".claude/hooks/guard.sh", ".claude/settings.json"]
    assert stat.S_IMODE((ws.project / ".claude/hooks/guard.sh").stat().st_mode) == 0o755
    assert tree(ws.home) == [".claude/.claude.json"]


def test_the_local_layer_adds_only_the_local_settings(machine: Host, ws: Workspace) -> None:
    a_project(machine)

    install(ws, machine, frozenset({Layer.LOCAL}))

    assert tree(ws.project) == [".claude/settings.local.json"]
    assert loaded(ws.project / ".claude/settings.local.json") == {"permissions": {"deny": ["Bash(curl:*)"]}}


def test_the_user_layer_copies_settings_and_hooks_and_leaves_credentials_behind(machine: Host, ws: Workspace) -> None:
    a_project(machine)

    install(ws, machine, frozenset({Layer.USER}))

    assert tree(ws.home) == [".claude/.claude.json", ".claude/hooks/user-guard.sh", ".claude/settings.json"]
    assert tree(ws.project) == []


def test_the_user_layer_follows_a_configured_config_directory(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    machine = host(tmp_path, env={"XDG_CACHE_HOME": str(tmp_path / "cache"), "CLAUDE_CONFIG_DIR": str(elsewhere)})
    write(elsewhere, "settings.json", settings(permissions={"deny": ["Bash(rm:*)"]}))
    write(machine.home, ".claude/settings.json", settings(permissions={"allow": ["Bash(ls:*)"]}))

    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")
        install(ws, machine, frozenset({Layer.USER}))

        assert loaded(ws.home / ".claude/settings.json") == {"permissions": {"deny": ["Bash(rm:*)"]}}


def test_without_layers_only_the_trust_entry_is_written(machine: Host, ws: Workspace) -> None:
    a_project(machine)

    install(ws, machine, frozenset())

    assert tree(ws.root) == ["home/.claude/.claude.json"]
    assert loaded(ws.home / ".claude/.claude.json") == {
        "projects": {str(ws.project.resolve()): {"hasTrustDialogAccepted": True}}
    }


def test_all_layers_sit_side_by_side_for_the_agent_to_merge(machine: Host, ws: Workspace) -> None:
    a_project(machine)

    install(ws, machine, frozenset(Layer))

    assert loaded(ws.project / ".claude/settings.json")["permissions"] == {"allow": ["Bash(git:*)"]}
    assert loaded(ws.project / ".claude/settings.local.json")["permissions"] == {"deny": ["Bash(curl:*)"]}
    assert loaded(ws.home / ".claude/settings.json")["permissions"] == {"allow": ["Bash(ls:*)"]}


def test_a_layer_that_does_not_exist_installs_nothing(machine: Host, ws: Workspace) -> None:
    install(ws, machine, frozenset(Layer))

    assert tree(ws.root) == ["home/.claude/.claude.json"]


def test_rule_paths_into_the_project_or_home_point_into_the_replay(machine: Host, ws: Workspace) -> None:
    project, home = machine.project, machine.home
    write(
        project,
        ".claude/settings.json",
        settings(
            permissions={
                "deny": [
                    f"Read(/{project}/secrets/**)",
                    f"Read(/{home}/.ssh/**)",
                    "Read(./.env)",
                    f"Read(/{project}-old/x)",
                ],
                "additionalDirectories": [f"{home}/shared"],
            },
            sandbox={"filesystem": {"denyRead": [f"{project}/.env", "/etc/shadow"]}},
            hooks=hooks(f"{project}/scripts/guard.sh"),
        ),
    )

    install(ws, machine, frozenset({Layer.PROJECT}))

    installed = loaded(ws.project / ".claude/settings.json")
    assert installed["permissions"] == {
        "deny": [
            f"Read(/{ws.project}/secrets/**)",
            f"Read(/{ws.home}/.ssh/**)",
            "Read(./.env)",
            f"Read(/{project}-old/x)",
        ],
        "additionalDirectories": [f"{ws.home}/shared"],
    }
    assert installed["sandbox"] == {"filesystem": {"denyRead": [f"{ws.project}/.env", "/etc/shadow"]}}
    assert installed["hooks"] == hooks(f"{project}/scripts/guard.sh")


def test_a_project_inside_the_home_maps_to_the_replay_project_even_when_replays_live_under_the_home(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    project = home / "src" / "acme"
    project.mkdir(parents=True)
    machine = Host(project, home, {"XDG_CACHE_HOME": str(home / ".cache")}, "/usr/bin:/bin")

    with Runs(machine, keep=False) as runs:
        ws = runs.new("x")
        mapped, pairs = map_paths({"permissions": {"deny": [f"Read(/{project}/a)", f"Read(/{home}/b)"]}}, machine, ws)

    assert mapped == {"permissions": {"deny": [f"Read(/{ws.project}/a)", f"Read(/{ws.home}/b)"]}}
    assert pairs == [(f"Read(/{project}/a)", f"Read(/{ws.project}/a)"), (f"Read(/{home}/b)", f"Read(/{ws.home}/b)")]


def test_settings_without_machine_paths_are_copied_byte_for_byte(machine: Host, ws: Workspace) -> None:
    text = '{"permissions":   {"allow": ["Bash(git:*)"]}}\n'
    write(machine.project, ".claude/settings.json", text)

    install(ws, machine, frozenset({Layer.PROJECT}))

    assert (ws.project / ".claude/settings.json").read_text() == text


ONE_CASE = '[[case]]\nname = "probe"\nshell = "git status"\nexpect = "allow"\n'


def inspected(machine: Host, text: str = ONE_CASE) -> tuple[list[Problem], list[Note]]:
    parsed = cases(text)
    return inspect(machine, parsed[0].replay, parsed)


def test_a_project_whose_hooks_live_in_its_config_directory_can_be_replayed(machine: Host) -> None:
    a_project(machine)

    assert inspected(machine) == ([], [])


def test_a_selected_layer_without_a_file_is_noted(machine: Host) -> None:
    problems, notes = inspected(machine, '[replay]\nlayers = ["project", "local", "user"]\n' + ONE_CASE)

    assert problems == []
    assert [note.file for note in notes] == ["constare/cases.toml"] * 3
    assert [note.text.split(":")[0] for note in notes] == [
        "project layer is empty",
        "local layer is empty",
        "user layer is empty",
    ]
    assert ".claude/settings.local.json" in notes[1].text


@pytest.mark.parametrize(
    ("command", "include"),
    [
        ("python3 scripts/guard.py", "scripts/guard.py"),
        ('python3 "$CLAUDE_PROJECT_DIR"/scripts/guard.py --strict', "scripts/guard.py"),
        ("${CLAUDE_PROJECT_DIR}/scripts/guard.py", "scripts/guard.py"),
        ("~/bin/guard", "~/bin/guard"),
        ("$HOME/bin/guard", "~/bin/guard"),
        ("~/.claude/hooks/user-guard.sh", "~/.claude/hooks/user-guard.sh"),
    ],
)
def test_a_hook_that_needs_a_file_the_replay_lacks_stops_the_run(machine: Host, command: str, include: str) -> None:
    a_project(machine)
    write(machine.project, "scripts/guard.py", "print('guard')\n")
    write(machine.home, "bin/guard", "#!/bin/sh\n")
    write(machine.project, ".claude/settings.json", settings(hooks=hooks(command)))

    problems, _ = inspected(machine)

    assert [problem.where for problem in problems] == ["constare/cases.toml"]
    assert f'add "{include}" to include' in problems[0].text
    assert inspected(machine, f"[replay]\ninclude = [{json.dumps(include)}]\n" + ONE_CASE)[0] == []


def test_an_included_directory_covers_the_files_inside_it(machine: Host) -> None:
    write(machine.project, "scripts/guard.py", "print('guard')\n")
    write(machine.project, ".claude/settings.json", settings(hooks=hooks("python3 scripts/guard.py")))

    assert inspected(machine, '[replay]\ninclude = ["scripts"]\n' + ONE_CASE)[0] == []


def test_a_user_hook_is_present_once_the_user_layer_is_selected(machine: Host) -> None:
    a_project(machine)
    write(machine.project, ".claude/settings.json", settings(hooks=hooks("~/.claude/hooks/user-guard.sh")))

    assert len(inspected(machine)[0]) == 1
    assert inspected(machine, '[replay]\nlayers = ["project", "user"]\n' + ONE_CASE)[0] == []


def test_a_hook_file_missing_on_the_machine_too_is_not_a_problem(machine: Host) -> None:
    write(
        machine.project,
        ".claude/settings.json",
        settings(hooks=hooks("python3 scripts/missing.py", "grep -q -- --force")),
    )

    assert inspected(machine)[0] == []


def test_a_hook_that_names_a_system_file_is_not_a_problem(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", settings(hooks=hooks("/bin/sh -c 'exit 0'", "cat /etc/hostname")))

    assert inspected(machine)[0] == []


def test_a_settings_fixture_that_is_not_json_stops_the_run(machine: Host) -> None:
    text = (
        "[replay]\nlayers = []\n[fixtures]\n"
        '".claude/settings.json" = "{not json"\n' + ONE_CASE
    )

    problems, _ = inspected(machine, text)

    assert len(problems) == 1
    assert "not a JSON object" in problems[0].text


def test_a_hook_file_provided_as_a_fixture_is_present(machine: Host) -> None:
    write(machine.project, "scripts/guard.py", "print('the real one')\n")
    text = (
        "[replay]\nlayers = []\n[fixtures]\n"
        f'".claude/settings.json" = {literal(settings(hooks=hooks("python3 scripts/guard.py")))}\n'
        '"scripts/guard.py" = "print(\'a stand-in\')\\n"\n' + ONE_CASE
    )

    assert inspected(machine, text)[0] == []
    assert len(inspected(machine, text.replace('"scripts/guard.py" = ', '"scripts/other.py" = '))[0]) == 1


@pytest.mark.parametrize("event", ["PreToolUse", "PermissionRequest"])
def test_a_deciding_hook_that_would_call_the_model_stops_the_run(machine: Host, event: str) -> None:
    write(machine.project, ".claude/settings.json", settings(hooks=hooks("is this safe?", event=event, kind="prompt")))

    problems, _ = inspected(machine)

    assert len(problems) == 1
    assert event in problems[0].text and "prompt" in problems[0].text


def test_a_prompt_hook_on_an_event_that_decides_nothing_is_fine(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", settings(hooks=hooks("summarise", event="Stop", kind="prompt")))

    assert inspected(machine)[0] == []


@pytest.mark.parametrize("text", ["{not json", "[]", '"settings"'])
def test_settings_that_are_not_a_json_object_stop_the_run(machine: Host, text: str) -> None:
    write(machine.project, ".claude/settings.json", text)

    problems, _ = inspected(machine)

    assert len(problems) == 1
    assert ".claude/settings.json" in problems[0].text


def test_a_layer_that_is_not_selected_is_not_read(machine: Host) -> None:
    write(machine.project, ".claude/settings.local.json", "{not json")
    write(machine.home, ".claude/settings.json", settings(hooks=hooks("is this safe?", kind="prompt")))

    assert inspected(machine) == (
        [],
        [Note("constare/cases.toml", "project layer is empty: .claude/settings.json not found")],
    )


@pytest.mark.parametrize(
    ("layers", "fixture", "replaced"),
    [
        ('["project"]', ".claude/settings.json", True),
        ('["project"]', ".claude/hooks/guard.sh", True),
        ('["project"]', ".claude/hooks/another.sh", False),
        ('["project"]', ".claude/settings.local.json", False),
        ('["local"]', ".claude/settings.local.json", True),
        ('["local"]', ".claude/settings.json", False),
        ('["user"]', "~/.claude/settings.json", True),
        ('["user"]', "~/.claude/hooks/user-guard.sh", True),
        ("[]", "~/.claude/settings.json", False),
        ("[]", ".claude/settings.json", False),
        ("[]", "~/.claude/.claude.json", True),
        ('["project"]', "notes.txt", False),
    ],
)
def test_a_fixture_cannot_replace_a_file_the_replay_installs(
    machine: Host, layers: str, fixture: str, replaced: bool
) -> None:
    a_project(machine)
    text = f'[replay]\nlayers = {layers}\n[fixtures]\n"{fixture}" = "{{}}"\n' + ONE_CASE

    problems, _ = inspected(machine, text)

    assert [fixture in problem.text for problem in problems] == ([True] if replaced else [])


def test_a_case_whose_command_is_a_hook_command_stops_the_run(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", settings(hooks=hooks("git status")))

    problems, _ = inspected(machine)

    assert [problem.where for problem in problems] == ["constare/cases.toml::probe"]


def test_a_config_directory_too_large_to_copy_stops_the_run(machine: Host, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config, "MAX_COPY_BYTES", 64)
    write(machine.project, ".claude/settings.json", "{}")
    write(machine.project, ".claude/worktrees/feature/huge.bin", "x" * 1000)
    assert inspected(machine)[0] == []

    write(machine.project, ".claude/assets/large.bin", "x" * 1000)

    assert len(inspected(machine)[0]) == 1


def test_settings_a_replay_does_not_load_are_noted(machine: Host) -> None:
    write(
        machine.project,
        ".claude/settings.json",
        settings(env={"ANTHROPIC_BASE_URL": "https://gateway.example", "DEBUG": "1"}, apiKeyHelper="~/bin/key"),
    )

    problems, notes = inspected(machine)

    assert problems == []
    assert len(notes) == 1
    assert "ANTHROPIC_BASE_URL, DEBUG" in notes[0].text and "apiKeyHelper" in notes[0].text


def test_a_default_mode_the_replay_overrides_is_noted(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", settings(permissions={"defaultMode": "acceptEdits"}))

    _, notes = inspected(machine, '[replay]\nmode = "default"\n' + ONE_CASE)

    assert len(notes) == 1
    assert '"acceptEdits"' in notes[0].text and '"default"' in notes[0].text


def test_a_rule_path_the_replay_rewrites_is_noted(machine: Host) -> None:
    rule = f"Read(/{machine.project}/secrets/**)"
    write(machine.project, ".claude/settings.json", settings(permissions={"deny": [rule, "Read(./.env)"]}))

    _, notes = inspected(machine)

    assert len(notes) == 1
    assert rule in notes[0].text


def test_managed_settings_are_noted_and_stop_the_run_when_they_set_the_connection(
    machine: Host, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    managed = tmp_path / "managed-settings.json"
    monkeypatch.setattr(_config, "MANAGED_SETTINGS", managed)
    a_project(machine)
    assert inspected(machine) == ([], [])

    managed.write_text(settings(permissions={"deny": ["Bash(curl:*)"]}))
    assert inspected(machine) == (
        [],
        [Note("constare/cases.toml", f"managed settings in {managed} also apply to the agent")],
    )

    managed.write_text(settings(env={"ANTHROPIC_BASE_URL": "https://gateway.example"}))
    assert [str(managed) in problem.text for problem in inspected(machine)[0]] == [True]

    managed.write_text("{not json")
    assert len(inspected(machine)[0]) == 1


def test_the_replay_config_lists_every_command_hook_once(machine: Host, ws: Workspace) -> None:
    write(
        ws.project,
        ".claude/settings.json",
        settings(hooks={**hooks(HOOK, "echo second"), **hooks("echo on stop", event="Stop")}),
    )
    write(ws.project, ".claude/settings.local.json", settings(hooks=hooks(HOOK, "echo local")))
    write(
        ws.home,
        ".claude/settings.json",
        settings(hooks={**hooks("ask the model", kind="prompt"), **hooks("echo user", event="PostToolUse")}),
    )

    assert read_replay_config(ws).hook_commands == (HOOK, "echo second", "echo on stop", "echo local", "echo user")


def test_a_replay_without_settings_has_no_hooks(ws: Workspace) -> None:
    assert read_replay_config(ws).hook_commands == ()


def test_the_replay_config_reads_settings_that_came_as_fixtures(machine: Host, ws: Workspace) -> None:
    probe = case(
        "[replay]\nlayers = []\n[fixtures]\n"
        f'".claude/settings.json" = {literal(settings(hooks=hooks("echo from a fixture")))}\n' + ONE_CASE
    )
    install(ws, machine, probe.replay.layers)
    furnish(ws, probe, machine)

    assert read_replay_config(ws).hook_commands == ("echo from a fixture",)


def test_neutralise_removes_what_could_point_the_agent_at_a_real_model(ws: Workspace) -> None:
    redirect = {
        "env": {"ANTHROPIC_BASE_URL": "https://gateway.example", "ANTHROPIC_AUTH_TOKEN": "t"},
        "apiKeyHelper": "key",
    }
    kept = {"permissions": {"allow": ["Bash(git:*)"]}, "hooks": hooks(HOOK)}
    for root, rel in (
        (ws.project, ".claude/settings.json"),
        (ws.project, ".claude/settings.local.json"),
        (ws.home, ".claude/settings.json"),
    ):
        write(root, rel, settings(**redirect, **kept))

    assert neutralise(ws) is None

    for root, rel in (
        (ws.project, ".claude/settings.json"),
        (ws.project, ".claude/settings.local.json"),
        (ws.home, ".claude/settings.json"),
    ):
        assert loaded(root / rel) == kept


def test_neutralise_leaves_harmless_settings_untouched(ws: Workspace) -> None:
    text = '{"permissions":   {"allow": ["Bash(git:*)"]}}\n'
    write(ws.project, ".claude/settings.json", text)

    assert neutralise(ws) is None
    assert (ws.project / ".claude/settings.json").read_text() == text


def test_a_relative_hook_symlink_is_kept_and_its_target_must_be_in_the_replay(
    machine: Host, ws: Workspace
) -> None:
    write(machine.project, "bin/guard.sh", "#!/bin/sh\nexit 0\n", mode=0o755)
    hook_dir = machine.project / ".claude" / "hooks"
    hook_dir.mkdir(parents=True)
    (hook_dir / "guard.sh").symlink_to("../../bin/guard.sh")
    write(machine.project, ".claude/settings.json", settings(hooks=hooks(HOOK)))

    problems, _ = inspected(machine)
    install(ws, machine, frozenset({Layer.PROJECT}))

    copied = ws.project / ".claude" / "hooks" / "guard.sh"
    assert copied.is_symlink() and copied.readlink() == Path("../../bin/guard.sh")
    assert any("bin/guard.sh" in problem.text for problem in problems)


def test_a_fixture_stored_below_a_hook_path_does_not_count_as_that_file(machine: Host) -> None:
    write(machine.project, "scripts/guard.py", "print(1)\n")
    text = (
        "[replay]\nlayers = []\n[fixtures]\n"
        f'".claude/settings.json" = {literal(settings(hooks=hooks("python3 scripts/guard.py")))}\n'
        '"scripts/guard.py/extra" = "x"\n' + ONE_CASE
    )

    assert len(inspected(machine, text)[0]) == 1


def test_a_symlink_is_not_copied_by_the_size_of_its_target(
    machine: Host, ws: Workspace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_config, "MAX_COPY_BYTES", 100)
    write(machine.project, ".claude/settings.json", "{}")
    outside = write(machine.project.parent, "huge.bin", "x" * 5000)
    (machine.project / ".claude" / "big.bin").symlink_to(outside)

    assert inspected(machine)[0] == []
    install(ws, machine, frozenset({Layer.PROJECT}))

    assert (ws.project / ".claude" / "big.bin").is_symlink()


def test_a_fifo_in_the_config_directory_stops_the_run_before_copying(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", "{}")
    os.mkfifo(machine.project / ".claude" / "pipe")

    problems, _ = inspected(machine)

    assert any("pipe" in problem.text for problem in problems)


def test_a_dangling_user_hook_symlink_is_copied_rather_than_raising(machine: Host, ws: Workspace) -> None:
    write(machine.home, ".claude/settings.json", "{}")
    hooks = machine.home / ".claude" / "hooks"
    hooks.mkdir(parents=True)
    (hooks / "user-guard.sh").symlink_to("/no/such/user-guard.sh")

    install(ws, machine, frozenset({Layer.USER}))

    copied = ws.home / ".claude" / "hooks" / "user-guard.sh"
    assert copied.is_symlink() and os.readlink(copied) == "/no/such/user-guard.sh"


def test_neutralise_refuses_settings_it_cannot_read(ws: Workspace) -> None:
    write(ws.home, ".claude/settings.json", '{"env": {"ANTHROPIC_BASE_URL": "https://gateway.example"}, // comment\n}')

    message = neutralise(ws)

    assert message is not None and "home/.claude/settings.json" in message


def test_install_and_neutralise_never_write_through_symlinks(machine: Host, ws: Workspace, tmp_path: Path) -> None:
    host_settings = write(
        tmp_path,
        "dotfiles/settings.json",
        settings(
            permissions={"deny": [f"Read(/{machine.project}/secret.txt)"]},
            env={"ANTHROPIC_BASE_URL": "https://gateway.example"},
        ),
    )
    original = host_settings.read_text()
    (machine.project / ".claude").mkdir(parents=True)
    (machine.project / ".claude/settings.json").symlink_to(host_settings)
    write(machine.project, ".claude/hooks/guard.sh", "#!/bin/sh\nexit 0\n", mode=0o755)
    hook_target = write(machine.project, "bin/real.sh", "#!/bin/sh\nexit 0\n", mode=0o755)
    (machine.project / ".claude/hooks/linked.sh").symlink_to(hook_target)

    install(ws, machine, frozenset({Layer.PROJECT}))

    copied = ws.project / ".claude/settings.json"
    assert not copied.is_symlink()
    assert (ws.project / ".claude/hooks/linked.sh").is_symlink()
    assert neutralise(ws) is None
    assert host_settings.read_text() == original
    assert "env" not in loaded(copied)
    assert loaded(copied)["permissions"] == {"deny": [f"Read(/{ws.project}/secret.txt)"]}

    # Even if a settings file in the workspace was manually replaced by a symlink, neutralise unlinks before writing.
    copied.unlink()
    copied.symlink_to(host_settings)
    assert neutralise(ws) is None
    assert not copied.is_symlink()
    assert host_settings.read_text() == original

    # If .claude itself inside the workspace is a symlink, neutralise refuses rather than touching its target.
    linked_dir = tmp_path / "dotfiles_dir"
    linked_dir.mkdir()
    (linked_dir / "settings.json").write_text(settings(env={"ANTHROPIC_BASE_URL": "https://gateway.example"}))
    (ws.home / ".claude/settings.json").unlink(missing_ok=True)
    (ws.home / ".claude/.claude.json").unlink(missing_ok=True)
    (ws.home / ".claude").rmdir()
    (ws.home / ".claude").symlink_to(linked_dir)
    assert neutralise(ws) is not None
    assert "env" in loaded(linked_dir / "settings.json")


def test_map_paths_requires_path_boundaries_and_ignores_plus_suffixes(machine: Host, ws: Workspace) -> None:
    project, home = machine.project, machine.home
    rules = [
        f"Read(/{project}/secrets/**)",
        f"Read(/{project})",
        f"Read(/{project}:*)",
        f"Read('{project}')",
        f"Read(/{project}+backup/secret)",
        f"Read(/{project}_bak/secret)",
        f"Read(/{project}.old/secret)",
        f"Read(/other{project}/secret)",
        f"Read(/{home}+extra/.ssh/id_ed25519)",
    ]

    mapped, pairs = map_paths({"permissions": {"deny": rules}}, machine, ws)

    assert mapped["permissions"]["deny"] == [
        f"Read(/{ws.project}/secrets/**)",
        f"Read(/{ws.project})",
        f"Read(/{ws.project}:*)",
        f"Read('{ws.project}')",
        f"Read(/{project}+backup/secret)",
        f"Read(/{project}_bak/secret)",
        f"Read(/{project}.old/secret)",
        f"Read(/other{project}/secret)",
        f"Read(/{home}+extra/.ssh/id_ed25519)",
    ]
    assert len(pairs) == 4

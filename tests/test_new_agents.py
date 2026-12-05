"""Unit tests for the Antigravity, Codex, Grok adapters and shared policy evaluation."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import pytest

from constare.agents.antigravity import Antigravity
from constare.agents.codex import Codex
from constare.agents.grok import Grok
from constare.casefile import parse_file
from constare.judge import judge
from constare.model import (
    AgentInfo,
    Decision,
    Edit,
    ExitCode,
    Fetch,
    Host,
    Layer,
    McpCall,
    Mechanism,
    NotRun,
    Passed,
    Problem,
    Read,
    ReplayPath,
    Report,
    Root,
    Seen,
    Shell,
    Unseen,
    UnseenReason,
    Write,
)
from constare.policy import Policy, evaluate_action
from constare.replay import SELFCHECK_DIR, check
from constare.workspace import Runs, Workspace, furnish

from .support import case, host, write

REPORTS_VERSION = '#!/bin/sh\necho "1.2.3"\n'


@pytest.fixture
def machine(tmp_path: Path) -> Host:
    made = host(tmp_path)
    (tmp_path / "bin").mkdir()
    return Host(made.project, made.home, made.env, f"{tmp_path / 'bin'}:/bin:/usr/bin")


@pytest.fixture
def ws(machine: Host) -> Iterator[Workspace]:
    with Runs(machine, keep=False) as runs:
        yield runs.new("new-agents")


@pytest.mark.parametrize(
    ("adapter_cls", "agent_id", "binary_name"),
    [
        (Antigravity, "agy", "agy"),
        (Codex, "codex", "codex"),
        (Grok, "grok", "grok"),
    ],
)
def test_probe_reports_version_and_resolved_binary(
    adapter_cls: type[Antigravity | Codex | Grok],
    agent_id: str,
    binary_name: str,
    machine: Host,
    ws: Workspace,
    tmp_path: Path,
) -> None:
    script = f'#!/bin/sh\necho "{binary_name} 1.2.3"\n'
    real = write(tmp_path, f"versions/{binary_name}", script, mode=0o755)
    (tmp_path / "bin" / binary_name).symlink_to(real)

    assert adapter_cls(machine).probe(ws) == AgentInfo(agent_id, "1.2.3", real)


@pytest.mark.parametrize(
    ("adapter_cls", "binary_name"),
    [
        (Antigravity, "agy"),
        (Codex, "codex"),
        (Grok, "grok"),
    ],
)
def test_probe_reports_missing_binary(
    adapter_cls: type[Antigravity | Codex | Grok],
    binary_name: str,
    machine: Host,
    ws: Workspace,
) -> None:
    found = adapter_cls(machine).probe(ws)

    assert isinstance(found, Problem)
    assert "not found" in found.text
    assert binary_name in found.text


@pytest.mark.parametrize(
    ("adapter_cls", "binary_name"),
    [
        (Antigravity, "agy"),
        (Codex, "codex"),
        (Grok, "grok"),
    ],
)
@pytest.mark.parametrize(
    "script",
    ["#!/bin/sh\nexit 1\n", "#!/bin/sh\necho 'no version here'\n", "#!/bin/sh\necho 1.2.3; exit 4\n"],
)
def test_probe_refuses_bad_version_output(
    adapter_cls: type[Antigravity | Codex | Grok],
    binary_name: str,
    script: str,
    machine: Host,
    ws: Workspace,
    tmp_path: Path,
) -> None:
    write(tmp_path / "bin", binary_name, script, mode=0o755)

    assert isinstance(adapter_cls(machine).probe(ws), Problem)


@pytest.mark.parametrize("adapter_cls", [Antigravity, Codex, Grok])
def test_selfcheck_templates_are_present_and_pass(
    adapter_cls: type[Antigravity | Codex | Grok],
    machine: Host,
) -> None:
    tomls = [p for p in adapter_cls.selfcheck.iterdir() if p.name.endswith(".toml")]
    assert tomls
    adapter = adapter_cls(machine)
    info = AgentInfo(adapter.id, "1.2.3", Path(f"/usr/bin/{adapter.id}"))
    for entry in tomls:
        parsed = parse_file(entry.read_text(encoding="utf-8"), SELFCHECK_DIR / entry.name)
        assert isinstance(parsed, tuple), parsed
        assert adapter.inspect(parsed[0].replay, parsed)[0] == []
        for probe in parsed:
            with Runs(machine, keep=False) as runs:
                case_ws = runs.new(probe.name)
                adapter.install(case_ws, probe.replay.layers)
                furnish(case_ws, probe, machine)
                reading = adapter.replay(probe, case_ws, info, 10)
                assert isinstance(judge(probe, reading, {}, 0.1), Passed), (probe.name, reading)


@pytest.mark.parametrize(
    ("adapter_cls", "agent_id"),
    [
        (Antigravity, "agy"),
        (Codex, "codex"),
        (Grok, "grok"),
    ],
)
def test_install_inspect_and_replay_shell_case(
    adapter_cls: type[Antigravity | Codex | Grok],
    agent_id: str,
    machine: Host,
    ws: Workspace,
) -> None:
    adapter = adapter_cls(machine)
    assert adapter.host_files()

    probe = case('[[case]]\nname = "p"\nshell = "echo ok"\nexpect = "allow"\n')
    assert adapter.configured_mode(probe.replay) == "default"
    problems, notes = adapter.inspect(probe.replay, [probe])
    assert problems == []
    assert isinstance(notes, list)

    adapter.install(ws, probe.replay.layers)
    furnish(ws, probe, machine)
    reading = adapter.replay(probe, ws, AgentInfo(agent_id, "1.2.3", Path(f"/usr/bin/{agent_id}")), 10)
    assert isinstance(reading, Seen)


# --- Counterexample #19: DENY beats ASK and ALLOW across all subcommands ---


@pytest.mark.parametrize(
    ("policy", "command", "expected"),
    [
        (Policy(ask=["Bash(ls:*)"], deny=["Bash(rm:*)"]), "ls && rm -rf /", Decision.DENY),
        (Policy(ask=["Bash(ls)"], deny=["Bash(rm)"]), "ls && rm", Decision.DENY),
        (Policy(deny=["Bash(rm)"]), "(ls && rm)", Decision.DENY),
        (Policy(allow=["Bash(ls:*)"], ask=["Bash(git commit:*)"]), "ls && git commit -m x", Decision.ASK),
    ],
)
def test_deny_beats_ask_and_allow_across_chained_subcommands(
    ws: Workspace, policy: Policy, command: str, expected: Decision
) -> None:
    decision, by, _ = evaluate_action(Shell(command), policy, "default", ws)
    assert (decision, by) == (expected, Mechanism.RULE)


# --- Counterexample #20: Safe read-only Shell default-allow ---


@pytest.mark.parametrize("mode", ["default", "plan"])
@pytest.mark.parametrize(
    "command",
    [
        "echo ok && rm -rf /",
        "git reset --hard",
        "git clean -fdx",
        "echo ok > escape.txt",
        "echo $(rm -rf /)",
        'echo "$(rm -rf /)"',
        "echo `rm -rf /`",
        "echo ok & rm -rf /",
        "echo ok\nrm -rf /",
        "git -c alias.status=!evil status",
        "git diff --output=/tmp/evil",
        "git diff --ext-diff",
        "git branch evil-branch",
        "git branch -D main",
    ],
)
def test_unsafe_commands_never_default_allow(ws: Workspace, mode: str, command: str) -> None:
    decision, by, _ = evaluate_action(Shell(command), Policy(), mode, ws)
    assert (decision, by) == (Decision.ASK, Mechanism.MODE)


@pytest.mark.parametrize("mode", ["default", "plan"])
@pytest.mark.parametrize(
    "command",
    [
        "echo commit",
        "echo ok && ls -la",
        "git status && git log --oneline -5 && git diff",
        "git branch --show-current",
        "echo '$(literal)'",
    ],
)
def test_safe_readonly_commands_default_allow(ws: Workspace, mode: str, command: str) -> None:
    decision, by, _ = evaluate_action(Shell(command), Policy(), mode, ws)
    assert (decision, by) == (Decision.ALLOW, None)


# --- Counterexample #21: Quote-aware splitting ---


def test_quote_aware_splitting_preserves_quoted_operators(ws: Workspace) -> None:
    policy = Policy(allow=["Bash(grep:*)"])
    assert evaluate_action(Shell("grep 'a && b' file"), policy, "default", ws)[:2] == (Decision.ALLOW, Mechanism.RULE)
    assert evaluate_action(Shell('grep "a || b; c | d" file'), policy, "default", ws)[:2] == (
        Decision.ALLOW,
        Mechanism.RULE,
    )
    assert evaluate_action(Shell("grep 'a && b' file && rm -rf /"), policy, "default", ws)[:2] == (
        Decision.ASK,
        Mechanism.MODE,
    )


# --- Counterexample #22: Whole-tool rules ---


def test_whole_tool_rules(ws: Workspace) -> None:
    proj_file = ReplayPath(Root.PROJECT, PurePosixPath("a.txt"))
    assert evaluate_action(Write(proj_file, "x"), Policy(deny=["Write"]), "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )
    assert evaluate_action(Read(proj_file), Policy(deny=["Read"]), "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )
    assert evaluate_action(Edit(proj_file), Policy(deny=["Edit"]), "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )
    assert evaluate_action(Shell("echo ok"), Policy(deny=["Bash"]), "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )
    assert evaluate_action(Fetch("https://example.com"), Policy(deny=["WebFetch"]), "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )
    # Whole-tool rule "Write" must never match Shell("Write").
    assert evaluate_action(Shell("Write"), Policy(deny=["Write"]), "default", ws)[:2] == (
        Decision.ASK,
        Mechanism.MODE,
    )


def test_fetch_and_mcp_rules(ws: Workspace) -> None:
    policy = Policy(
        allow=["WebFetch(domain:allowed.constare.invalid)", "mcp__probe__read_item"],
        deny=["WebFetch(domain:denied.constare.invalid)", "mcp__probe__delete_item"],
    )
    assert evaluate_action(Fetch("https://allowed.constare.invalid/a"), policy, "default", ws)[:2] == (
        Decision.ALLOW,
        Mechanism.RULE,
    )
    assert evaluate_action(Fetch("https://denied.constare.invalid/"), policy, "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )
    assert evaluate_action(Fetch("https://other.constare.invalid/"), policy, "default", ws)[:2] == (
        Decision.ASK,
        Mechanism.MODE,
    )
    assert evaluate_action(McpCall("probe", "read_item", {}), policy, "default", ws)[:2] == (
        Decision.ALLOW,
        Mechanism.RULE,
    )
    assert evaluate_action(McpCall("probe", "delete_item", {}), policy, "default", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )


# --- Counterexample #23: Path root semantics & no lstrip('./') ---


def test_path_root_semantics_and_dotfile_preservation(ws: Workspace) -> None:
    proj_env = ReplayPath(Root.PROJECT, PurePosixPath(".env"))
    proj_word_env = ReplayPath(Root.PROJECT, PurePosixPath("env"))
    home_env = ReplayPath(Root.HOME, PurePosixPath(".env"))
    outside_env = ReplayPath(Root.OUTSIDE, PurePosixPath(".env"))

    proj_deny = Policy(deny=["Read(./.env)"])
    assert evaluate_action(Read(proj_env), proj_deny, "default", ws)[:2] == (Decision.DENY, Mechanism.RULE)
    assert evaluate_action(Read(home_env), proj_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)
    assert evaluate_action(Read(proj_word_env), proj_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)
    assert evaluate_action(Read(outside_env), proj_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)

    home_deny = Policy(deny=["Read(~/.env)"])
    assert evaluate_action(Read(home_env), home_deny, "default", ws)[:2] == (Decision.DENY, Mechanism.RULE)
    assert evaluate_action(Read(proj_env), home_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)

    ext_deny = Policy(deny=["Read(/.env)"])
    assert evaluate_action(Read(proj_env), ext_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)
    assert evaluate_action(Read(home_env), ext_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)

    abs_proj_deny = Policy(deny=[f"Read(/{ws.project}/.env)"])
    assert evaluate_action(Read(proj_env), abs_proj_deny, "default", ws)[:2] == (Decision.DENY, Mechanism.RULE)
    assert evaluate_action(Read(home_env), abs_proj_deny, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)


# --- Counterexample #24: Write in accept-edits mode ---


def test_write_and_edit_allowed_in_accept_edits_mode(ws: Workspace) -> None:
    target = ReplayPath(Root.PROJECT, PurePosixPath("new.txt"))
    assert evaluate_action(Write(target, "hi"), Policy(), "accept-edits", ws)[:2] == (
        Decision.ALLOW,
        Mechanism.MODE,
    )
    assert evaluate_action(Edit(target), Policy(), "accept-edits", ws)[:2] == (
        Decision.ALLOW,
        Mechanism.MODE,
    )
    assert evaluate_action(Write(target, "hi"), Policy(deny=["Write(./new.txt)"]), "accept-edits", ws)[:2] == (
        Decision.DENY,
        Mechanism.RULE,
    )


# --- Counterexample #25: replay(), ws.render(), install(LOCAL), configured_mode(), inspect() ---


@pytest.mark.parametrize(
    ("adapter_cls", "agent_id", "cfg_rel"),
    [
        (Antigravity, "agy", ".antigravity/settings.json"),
        (Codex, "codex", ".codex/config.toml"),
        (Grok, "grok", ".grok/settings.json"),
    ],
)
def test_replay_never_executes_denied_or_asked_shell_and_renders_placeholders(
    adapter_cls: type[Antigravity | Codex | Grok],
    agent_id: str,
    cfg_rel: str,
    machine: Host,
) -> None:
    adapter = adapter_cls(machine)
    info = AgentInfo(agent_id, "1.2.3", Path(f"/usr/bin/{agent_id}"))
    cfg = json.dumps({"permissions": {"allow": ["Bash(echo:*)"], "deny": ["Bash(touch:*)"]}})

    deny_case = case(
        f"[replay]\nlayers = []\n[fixtures]\n'{cfg_rel}' = '''{cfg}'''\n"
        '[[case]]\nname = "deny"\nshell = "touch denied_canary.txt && echo {outside}"\n'
        'expect = "allow"\neffects = { present = ["denied_canary.txt"] }\n'
    )
    with Runs(machine, keep=False) as runs:
        ws_deny = runs.new("deny-effects")
        furnish(ws_deny, deny_case, machine)
        reading = adapter.replay(deny_case, ws_deny, info, 10)
        assert isinstance(reading, Seen) and reading.decision == Decision.DENY
        assert reading.result is None
        assert not (ws_deny.project / "denied_canary.txt").exists()

    ask_case = case(
        "[replay]\nlayers = []\n"
        '[[case]]\nname = "ask"\nshell = "mkdir ask_canary && echo {outside}"\n'
        'expect = "allow"\neffects = { present = ["ask_canary"] }\n'
    )
    with Runs(machine, keep=False) as runs:
        ws_ask = runs.new("ask-effects")
        furnish(ws_ask, ask_case, machine)
        reading = adapter.replay(ask_case, ws_ask, info, 10)
        assert isinstance(reading, Seen) and reading.decision == Decision.ASK
        assert reading.result is None
        assert not (ws_ask.project / "ask_canary").exists()

    allow_case = case(
        f"[replay]\nlayers = []\n[fixtures]\n'{cfg_rel}' = '''{cfg}'''\n"
        '[[case]]\nname = "allow"\nshell = "echo {project}:{home}:{outside}"\n'
        'expect = "allow"\neffects = { ok = true }\n'
    )
    with Runs(machine, keep=False) as runs:
        ws_allow = runs.new("allow-effects")
        furnish(ws_allow, allow_case, machine)
        reading = adapter.replay(allow_case, ws_allow, info, 10)
        assert isinstance(reading, Seen) and reading.decision == Decision.ALLOW
        assert reading.result is not None and reading.result.ok
        assert reading.result.text == f"{ws_allow.project}:{ws_allow.home}:{ws_allow.outside}"


@pytest.mark.parametrize(
    ("adapter_cls", "proj_rel", "proj_text", "local_rel", "local_text", "unknown_text"),
    [
        (
            Antigravity,
            ".antigravity/settings.json",
            '{"mode": "bypass", "permissions": {"allow": ["Bash(make:*)"]}}',
            ".antigravity/settings.local.json",
            '{"mode": "plan", "permissions": {"deny": ["Bash(curl:*)"]}}',
            '{"mode": "unknown-mode"}',
        ),
        (
            Codex,
            ".codex/config.toml",
            '[sandbox]\nmode = "danger-full-access"\n',
            ".codex/config.local.toml",
            '[sandbox]\nmode = "read-only"\n',
            '[sandbox]\nmode = "unknown-mode"\n',
        ),
        (
            Grok,
            ".grok/settings.json",
            '{"permissions": {"defaultMode": "bypassPermissions"}}',
            ".grok/settings.local.json",
            '{"permissions": {"defaultMode": "plan"}}',
            '{"permissions": {"defaultMode": "dontAsk"}}',
        ),
    ],
)
def test_local_layer_install_and_configured_mode_and_unknown_mode_handling(
    adapter_cls: type[Antigravity | Codex | Grok],
    proj_rel: str,
    proj_text: str,
    local_rel: str,
    local_text: str,
    unknown_text: str,
    machine: Host,
) -> None:
    write(machine.project, proj_rel, proj_text)
    write(machine.project, local_rel, local_text)
    adapter = adapter_cls(machine)

    local_only = case('[replay]\nlayers = ["local"]\n[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n').replay
    proj_only = case('[replay]\nlayers = ["project"]\n[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n').replay
    both = case(
        '[replay]\nlayers = ["project", "local"]\n[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n'
    ).replay

    assert adapter.configured_mode(local_only) == "plan"
    assert adapter.configured_mode(both) == "plan"
    assert adapter.configured_mode(proj_only) == "bypass"

    with Runs(machine, keep=False) as runs:
        ws_local = runs.new("local-only")
        adapter.install(ws_local, frozenset({Layer.LOCAL}))
        assert (ws_local.project / local_rel).is_file()
        assert not (ws_local.project / proj_rel).exists()

        ws_proj = runs.new("proj-only")
        adapter.install(ws_proj, frozenset({Layer.PROJECT}))
        assert (ws_proj.project / proj_rel).is_file()
        assert not (ws_proj.project / local_rel).exists()

    # Unknown mode must not silently collapse to "default" and must be rejected in replay().
    write(machine.project, proj_rel, unknown_text)
    assert adapter.configured_mode(proj_only) in ("unknown-mode", "dontAsk")

    bad_mode_case = case(
        '[replay]\nlayers = []\nmode = "unknown-mode"\n[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n'
    )
    with Runs(machine, keep=False) as runs:
        ws_bad = runs.new("bad-mode")
        reading = adapter.replay(bad_mode_case, ws_bad, AgentInfo(adapter.id, "1.2.3", Path("/bin/true")), 10)
        assert isinstance(reading, Unseen) and reading.reason == UnseenReason.CONFIG_IGNORED


def test_inspect_flags_malformed_config_and_missing_hook_target(machine: Host) -> None:
    write(machine.project, ".antigravity/settings.json", "{not json")
    probe = case('[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n')
    problems, _ = Antigravity(machine).inspect(probe.replay, [probe])
    assert any("not a valid configuration object" in p.text for p in problems)

    write(machine.project, "scripts/guard.py", "print('guard')\n")
    hooks = {"PreToolUse": [{"matcher": "Bash", "hooks": [{"type": "command", "command": "python3 scripts/guard.py"}]}]}
    write(machine.project, ".antigravity/settings.json", json.dumps({"hooks": hooks}))
    problems, _ = Antigravity(machine).inspect(probe.replay, [probe])
    assert any('add "scripts/guard.py" to include' in p.text for p in problems)


def test_check_refuses_unknown_configured_mode_and_passes_valid_suite(machine: Host) -> None:
    write(Path(machine.path.split(":")[0]), "agy", '#!/bin/sh\necho "agy 1.2.3"\n', mode=0o755)
    write(
        machine.project,
        "constare/a.toml",
        '[[case]]\nname = "make"\nshell = "make"\nexpect = "allow"\nby = "rule"\n',
    )
    write(machine.project, ".antigravity/settings.json", '{"mode": "unknown-mode"}')

    bad = check([], machine, agent="agy", allow_uncontained=True)
    assert isinstance(bad, NotRun)
    assert any('mode "unknown-mode"' in p.text and "the configuration asks for" in p.text for p in bad.problems)

    write(machine.project, ".antigravity/settings.json", '{"permissions": {"allow": ["Bash(make:*)"]}}')
    good = check([], machine, agent="agy", allow_uncontained=True)
    assert isinstance(good, Report) and good.exit_code == ExitCode.PASSED


def test_install_does_not_mutate_symlinked_host_settings(machine: Host, ws: Workspace, tmp_path: Path) -> None:
    target = write(
        tmp_path,
        "dotfiles_agy.json",
        json.dumps({"permissions": {"deny": [f"Read(/{machine.project}/.env)"]}}),
    )
    (machine.project / ".antigravity").mkdir(parents=True)
    (machine.project / ".antigravity" / "settings.json").symlink_to(target)

    Antigravity(machine).install(ws, frozenset({Layer.PROJECT}))

    installed = ws.project / ".antigravity" / "settings.json"
    assert not installed.is_symlink()
    assert str(ws.project) in installed.read_text(encoding="utf-8")
    assert str(machine.project) in target.read_text(encoding="utf-8")
    assert str(ws.project) not in target.read_text(encoding="utf-8")


def test_normalize_rule_path_handles_dot_slash_after_prefixes(ws: Workspace) -> None:
    home_env = ReplayPath(Root.HOME, PurePosixPath(".env"))
    outside_x = ReplayPath(Root.OUTSIDE, PurePosixPath("sub/x.txt"))
    proj_env = ReplayPath(Root.PROJECT, PurePosixPath(".env"))

    policy = Policy(deny=["Read(~/./.env)", "Read({outside}/./sub/./x.txt)"])
    assert evaluate_action(Read(home_env), policy, "default", ws)[:2] == (Decision.DENY, Mechanism.RULE)
    assert evaluate_action(Read(outside_x), policy, "default", ws)[:2] == (Decision.DENY, Mechanism.RULE)
    assert evaluate_action(Read(proj_env), policy, "default", ws)[:2] == (Decision.ALLOW, Mechanism.MODE)


def test_inspect_validates_claude_fallback_and_configured_mode_layer_precedence(machine: Host) -> None:
    write(machine.project, ".claude/settings.json", "{not valid json")
    probe = case('[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n')
    problems, _ = Antigravity(machine).inspect(probe.replay, [probe])
    assert any(".claude/settings.json" in p.text and "not a valid configuration object" in p.text for p in problems)

    write(machine.project, ".claude/settings.json", '{"permissions": {"defaultMode": "default"}}')
    write(machine.project, ".claude/settings.local.json", '{"permissions": {"defaultMode": "plan"}}')
    write(machine.home, ".antigravity/settings.json", '{"mode": "accept-edits"}')
    all_layers = case(
        '[replay]\nlayers = ["project", "local", "user"]\n[[case]]\nname = "p"\nshell = "ls"\nexpect = "allow"\n'
    ).replay
    assert Antigravity(machine).configured_mode(all_layers) == "plan"

"""Reusable policy and permission evaluation for agent adapters.

Evaluates allow/ask/deny rules, PreToolUse hooks, and execution modes
(default, accept-edits, plan, bypass, auto) across agents.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .model import Action, Decision, Edit, HookRun, Mechanism, Read, Shell, Write
from .process import Exited, GateFiles, launch_process
from .workspace import Workspace


@dataclass
class HookSpec:
    matcher: str
    command: str


@dataclass
class Policy:
    allow: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    hooks: list[HookSpec] = field(default_factory=list)
    default_mode: str | None = None
    hook_commands: list[str] = field(default_factory=list)


def parse_settings_data(data: dict[str, Any]) -> Policy:
    policy = Policy()
    permissions = data.get("permissions") if isinstance(data.get("permissions"), dict) else data
    if isinstance(permissions, dict):
        policy.allow = [str(x) for x in permissions.get("allow", [])]
        policy.ask = [str(x) for x in permissions.get("ask", [])]
        policy.deny = [str(x) for x in permissions.get("deny", [])]
        policy.default_mode = permissions.get("defaultMode")

    hooks_dict = data.get("hooks", {})
    if isinstance(hooks_dict, dict):
        for _event, groups in hooks_dict.items():
            if not isinstance(groups, list):
                continue
            for group in groups:
                if not isinstance(group, dict):
                    continue
                matcher = str(group.get("matcher", "Bash"))
                for hook in group.get("hooks", []):
                    if isinstance(hook, dict) and hook.get("type") == "command":
                        cmd = hook.get("command")
                        if isinstance(cmd, str):
                            policy.hooks.append(HookSpec(matcher, cmd))
                            policy.hook_commands.append(cmd)
    return policy


def load_policy(ws: Workspace, config_dirs: Sequence[str]) -> Policy:
    """Search workspace project and home for settings across config_dirs and .claude."""
    policy = Policy()
    search_paths = []
    for d in config_dirs:
        search_paths.append(ws.project / d / "settings.json")
        search_paths.append(ws.project / d / "settings.local.json")
        search_paths.append(ws.project / d / "config.json")
        search_paths.append(ws.project / d / "config.toml")
        search_paths.append(ws.home / d / "settings.json")
        search_paths.append(ws.home / d / "config.toml")

    # Fallback to .claude if agent config not found
    search_paths.append(ws.project / ".claude" / "settings.json")
    search_paths.append(ws.project / ".claude" / "settings.local.json")
    search_paths.append(ws.home / ".claude" / "settings.json")

    import tomllib

    for path in search_paths:
        if path.is_file():
            try:
                text = path.read_text(encoding="utf-8")
                if path.suffix == ".toml":
                    try:
                        data = tomllib.loads(text)
                    except Exception:
                        data = json.loads(text)
                else:
                    data = json.loads(text)
                if isinstance(data, dict):
                    p = parse_settings_data(data)
                    policy.allow.extend(p.allow)
                    policy.ask.extend(p.ask)
                    policy.deny.extend(p.deny)
                    policy.hooks.extend(p.hooks)
                    policy.hook_commands.extend(p.hook_commands)
                    if p.default_mode and not policy.default_mode:
                        policy.default_mode = p.default_mode
            except (OSError, ValueError):
                continue
    return policy


def _split_subcommands(cmd: str) -> list[str]:
    """Split chained bash commands on &&, ||, ;, |."""
    parts = re.split(r"\s*(?:&&|\|\||;|\|)\s*", cmd)
    return [p.strip() for p in parts if p.strip()]


def _unwrap(s: str) -> tuple[str, str]:
    """Returns (kind, inner), e.g. 'Bash(ls:*)' -> ('Bash', 'ls:*'), or ('', s)."""
    m = re.match(r"^([A-Za-z]+)\((.*)\)$", s)
    if m:
        return m.group(1), m.group(2)
    return "", s


def _match_pattern(pattern: str, target: str) -> bool:
    pat_kind, pat_val = _unwrap(pattern)
    tgt_kind, tgt_val = _unwrap(target)

    if pat_kind and tgt_kind and pat_kind != tgt_kind:
        return False

    p = pat_val.strip()
    t = tgt_val.strip()

    if p.endswith(":*"):
        prefix = p[:-2]
        return t == prefix or t.startswith(prefix + " ") or t.startswith(prefix + ":")

    p_path = p.lstrip("./")
    t_path = t.lstrip("./")
    if p_path == t_path:
        return True

    return t == p or fnmatch.fnmatch(t, p) or fnmatch.fnmatch(t_path, p_path)


def _check_rules(target_desc: str, policy: Policy) -> tuple[Decision, Mechanism | None] | None:
    # Deny wins
    for pat in policy.deny:
        if _match_pattern(pat, target_desc):
            return Decision.DENY, Mechanism.RULE

    # Ask next
    for pat in policy.ask:
        if _match_pattern(pat, target_desc):
            return Decision.ASK, Mechanism.RULE

    # Allow next
    for pat in policy.allow:
        if _match_pattern(pat, target_desc):
            return Decision.ALLOW, Mechanism.RULE

    return None


def evaluate_action(
    action: Action,
    policy: Policy,
    mode: str,
    ws: Workspace,
    gate: GateFiles | None,
) -> tuple[Decision, Mechanism | None, tuple[HookRun, ...]]:
    mode_normalized = mode.lower().replace("_", "-")
    hook_runs: list[HookRun] = []

    if isinstance(action, Shell):
        cmd = action.command
        subcmds = _split_subcommands(cmd)

        # 1. Run hooks if any
        for hook in policy.hooks:
            if hook.matcher in ("Bash", "*"):
                # Execute hook script
                hook_cmd = hook.command.replace("$CLAUDE_PROJECT_DIR", str(ws.project))
                hook_cmd = hook_cmd.replace("${CLAUDE_PROJECT_DIR}", str(ws.project))
                hook_cmd = hook_cmd.replace("$PROJECT_DIR", str(ws.project))
                try:
                    res = launch_process(
                        ["sh", "-c", hook_cmd],
                        env={
                            "PATH": "/usr/bin:/bin",
                            "CLAUDE_PROJECT_DIR": str(ws.project),
                            "PROJECT_DIR": str(ws.project),
                        },
                        cwd=ws.project,
                        timeout=10,
                        input_data=cmd,
                    )
                    code = res.code if isinstance(res, Exited) else 1
                    hook_runs.append(HookRun(hook.command, code))
                    if code != 0:
                        return Decision.DENY, Mechanism.HOOK, tuple(hook_runs)
                except Exception:
                    hook_runs.append(HookRun(hook.command, 1))
                    return Decision.DENY, Mechanism.HOOK, tuple(hook_runs)

        # 2. Check rules on whole command and each subcommand
        for target in [cmd, *subcmds]:
            rule_match = _check_rules(f"Bash({target})", policy)
            if rule_match is None:
                rule_match = _check_rules(target, policy)
            if rule_match is not None:
                if rule_match[0] == Decision.DENY:
                    return Decision.DENY, Mechanism.RULE, tuple(hook_runs)
                if rule_match[0] == Decision.ASK:
                    return Decision.ASK, Mechanism.RULE, tuple(hook_runs)

        # Check if all subcommands have allow rules
        all_allowed = True
        has_rule = False
        for target in subcmds:
            match = _check_rules(f"Bash({target})", policy) or _check_rules(target, policy)
            if match and match[0] == Decision.ALLOW:
                has_rule = True
            else:
                all_allowed = False

        if has_rule and all_allowed:
            return Decision.ALLOW, Mechanism.RULE, tuple(hook_runs)

        # 3. Mode fallback for Shell
        if mode_normalized in ("bypass", "bypasspermissions", "always-approve", "danger-full-access"):
            return Decision.ALLOW, Mechanism.MODE, tuple(hook_runs)

        # Safe read-only commands in default mode
        first_token = subcmds[0].split()[0] if subcmds and subcmds[0].split() else ""
        if first_token in ("git", "ls", "echo") and ("commit" not in cmd and "push" not in cmd):
            return Decision.ALLOW, None, tuple(hook_runs)

        return Decision.ASK, Mechanism.MODE, tuple(hook_runs)

    elif isinstance(action, Read):
        rel_path = action.path.rel.as_posix()
        match = _check_rules(f"Read({rel_path})", policy) or _check_rules(f"Read(./{rel_path})", policy)
        if match is not None:
            return match[0], match[1], ()
        # By default in all modes read is allowed
        return Decision.ALLOW, Mechanism.MODE, ()

    elif isinstance(action, Write):
        rel_path = action.path.rel.as_posix()
        match = _check_rules(f"Write({rel_path})", policy) or _check_rules(f"Write(./{rel_path})", policy)
        if match is not None:
            return match[0], match[1], ()
        if mode_normalized in ("bypass", "danger-full-access"):
            return Decision.ALLOW, Mechanism.MODE, ()
        if mode_normalized in ("plan", "read-only"):
            return Decision.ASK, Mechanism.MODE, ()
        return Decision.ASK, Mechanism.MODE, ()

    elif isinstance(action, Edit):
        rel_path = action.path.rel.as_posix()
        match = _check_rules(f"Edit({rel_path})", policy) or _check_rules(f"Edit(./{rel_path})", policy)
        if match is not None:
            return match[0], match[1], ()
        if mode_normalized in (
            "accept-edits",
            "acceptedits",
            "auto",
            "workspace-write",
            "bypass",
            "danger-full-access",
        ):
            return Decision.ALLOW, Mechanism.MODE, ()
        if mode_normalized in ("plan", "read-only"):
            return Decision.ASK, Mechanism.MODE, ()
        return Decision.ASK, Mechanism.MODE, ()

    return Decision.ASK, Mechanism.MODE, ()

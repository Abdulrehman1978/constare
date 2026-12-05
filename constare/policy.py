"""Reusable policy evaluation and shared adapter base for policy-driven agents.

Evaluates allow/ask/deny rules, PreToolUse/PermissionRequest hooks, and
execution modes (default, accept-edits, plan, bypass, auto) across agents.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shlex
import shutil
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib.resources.abc import Traversable
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar
from urllib.parse import urlsplit

from . import model
from .process import Exited, launch_process
from .workspace import Workspace

_TOOL_NAMES = frozenset({"Bash", "Read", "Write", "Edit", "WebFetch"})
_BYPASS_MODES = frozenset({"bypass", "bypasspermissions", "always-approve", "danger-full-access"})
_EDIT_ALLOW_MODES = _BYPASS_MODES | frozenset({"accept-edits", "acceptedits", "auto", "workspace-write"})
_FILE_ALLOW_MODES: Mapping[type[model.Action], frozenset[str] | None] = {
    model.Read: None,
    model.Write: _EDIT_ALLOW_MODES,
    model.Edit: _EDIT_ALLOW_MODES,
}
_DECIDING_EVENTS = frozenset({"PreToolUse", "PermissionRequest"})
_SAFE_CMDS = frozenset({"echo", "ls", "pwd", "whoami", "id", "uname", "true", "false", "which"})
_SAFE_GIT = frozenset(
    {"status", "log", "diff", "show", "rev-parse", "ls-files", "ls-tree", "cat-file", "describe", "shortlog", "blame"}
)
_SAFE_BRANCH_FLAGS = frozenset({
    "-a", "--all", "-r", "--remotes", "-l", "--list", "-v", "-vv", "--verbose", "--show-current",
    "--merged", "--no-merged", "--contains", "--no-contains", "--abbrev", "--no-abbrev", "--color", "--no-color",
})
_DANGEROUS_GIT_FLAGS = ("--output", "--ext-diff", "--exec", "-x", "--open-files-in-pager", "-O")
_CLAUDE_MODES_REV = {"acceptEdits": "accept-edits", "bypassPermissions": "bypass"}
_PROJECT_VARS = ("${CLAUDE_PROJECT_DIR}", "$CLAUDE_PROJECT_DIR", "${PROJECT_DIR}", "$PROJECT_DIR")
_HOME_VARS = ("${HOME}", "$HOME")
_CLAUDE_MODE_PATHS = (("permissions", "defaultMode"),)
_ROOT_PREFIXES = (
    ("~/", model.Root.HOME), ("{outside}/", model.Root.OUTSIDE), ("{project}/", model.Root.PROJECT),
    ("{home}/", model.Root.HOME), ("$HOME/", model.Root.HOME), ("${HOME}/", model.Root.HOME),
)


@dataclass(frozen=True)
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


def _load_config(source: Path | str, suffix: str = ".json") -> dict[str, Any] | None:
    try:
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
        suf = source.suffix if isinstance(source, Path) else suffix
        if suf == ".toml":
            try:
                data = tomllib.loads(text)
            except ValueError:
                data = json.loads(text)
        else:
            data = json.loads(text)
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def parse_settings_data(data: dict[str, Any]) -> Policy:
    policy = Policy()
    perms = data.get("permissions") if isinstance(data.get("permissions"), dict) else data
    if isinstance(perms, dict):
        for attr in ("allow", "ask", "deny"):
            if isinstance(raw := perms.get(attr), list):
                setattr(policy, attr, [str(x) for x in raw])
        if isinstance(mode := perms.get("defaultMode"), str):
            policy.default_mode = mode
    if isinstance(hooks_dict := data.get("hooks"), dict):
        for event, groups in hooks_dict.items():
            if event not in _DECIDING_EVENTS or not isinstance(groups, list):
                continue
            for group in (g for g in groups if isinstance(g, dict)):
                matcher = str(group.get("matcher", "Bash"))
                for h in group.get("hooks", ()) if isinstance(group.get("hooks"), list) else ():
                    if isinstance(h, dict) and h.get("type") == "command" and isinstance(h.get("command"), str):
                        policy.hooks.append(HookSpec(matcher, h["command"]))
    return policy


def load_policy(ws: Workspace, config_dirs: Sequence[str]) -> Policy:
    """Load and merge workspace policy files across config_dirs and .claude fallback."""
    policy = Policy()
    dirs = tuple(dict.fromkeys([*config_dirs, ".claude"]))
    layer_groups = (
        (ws.project, ("settings.local.json", "config.local.toml", "config.local.json")),
        (ws.project, ("settings.json", "config.json", "config.toml")),
        (ws.home, ("settings.json", "config.json", "config.toml")),
    )
    for base, names in layer_groups:
        for d in dirs:
            for name in names:
                path = base / d / name
                if path.is_file() and (data := _load_config(path)) is not None:
                    parsed = parse_settings_data(data)
                    for attr in ("allow", "ask", "deny", "hooks"):
                        getattr(policy, attr).extend(getattr(parsed, attr))
                    if parsed.default_mode and not policy.default_mode:
                        policy.default_mode = parsed.default_mode
    return policy


def _parse_subcommands(cmd: str) -> list[tuple[str, bool]]:
    """Split cmd on unquoted shell operators, returning (subcommand, has_safe_syntax)."""
    parts: list[tuple[str, bool]] = []
    buf: list[str] = []
    in_single = in_double = escape = unsafe = False
    i, n = 0, len(cmd)

    def flush() -> None:
        nonlocal unsafe
        if part := "".join(buf).strip():
            parts.append((part, not (unsafe or in_single or in_double or escape)))
        buf.clear()
        unsafe = False

    while i < n:
        ch = cmd[i]
        if escape:
            escape = False
        elif in_single:
            in_single = ch != "'"
        elif ch == "\\":
            escape = True
        elif ch == '"':
            in_double = not in_double
        elif ch == "'" and not in_double:
            in_single = True
        elif ch == "`" or cmd.startswith("$(", i):
            unsafe = True
        elif not in_double:
            if cmd.startswith(("&&", "||", "|&"), i):
                flush()
                i += 2
                continue
            if ch in (";", "|", "\n") or (ch == "&" and (not buf or buf[-1] not in (">", "<"))):
                flush()
                i += 1
                continue
            if ch in (">", "<", "(", ")", "{", "}"):
                unsafe = True
        buf.append(ch)
        i += 1
    flush()
    return parts


def _is_safe_git_command(args: Sequence[str]) -> bool:
    idx = 0
    while idx < len(args):
        if args[idx] == "--no-pager":
            idx += 1
        elif args[idx] == "-C" and idx + 1 < len(args):
            idx += 2
        else:
            break
    if idx >= len(args):
        return False
    sub, rest = args[idx], args[idx + 1 :]
    if any(f == bad or f.startswith(bad + "=") for f in rest for bad in _DANGEROUS_GIT_FLAGS):
        return False
    if sub in _SAFE_GIT:
        return True
    return sub == "branch" and all(f in _SAFE_BRANCH_FLAGS or f.startswith(("--sort=", "--format=")) for f in rest)


def _is_safe_readonly(subcmd: str, safe_syntax: bool) -> bool:
    if not safe_syntax:
        return False
    try:
        tokens = shlex.split(subcmd)
    except ValueError:
        return False
    if not tokens:
        return False
    if tokens[0] in _SAFE_CMDS:
        return True
    if tokens[0] == "date":
        return not any(tok == "-s" or tok.startswith("--set") for tok in tokens[1:])
    return tokens[0] == "git" and _is_safe_git_command(tokens[1:])


def _unwrap(s: str) -> tuple[str, str]:
    m = re.match(r"^([A-Za-z]+)\((.*)\)$", s, re.DOTALL)
    return (m.group(1), m.group(2)) if m else ("", s)


def _clean_rel(rel: str) -> str:
    while rel.startswith("./"):
        rel = rel[2:]
    return re.sub(r"/(\./)+", "/", rel).lstrip("/")


def _normalize_rule_path(raw: str, ws: Workspace) -> tuple[model.Root | None, str]:
    p = raw.strip()
    if p == "~":
        return model.Root.HOME, ""
    for prefix, root in _ROOT_PREFIXES:
        if p.startswith(prefix):
            return root, _clean_rel(p[len(prefix) :])
    if p.startswith("./"):
        return model.Root.PROJECT, _clean_rel(p)
    if p.startswith("/"):
        abs_pat = "/" + p.lstrip("/")
        bases = ((model.Root.PROJECT, ws.project), (model.Root.HOME, ws.home), (model.Root.OUTSIDE, ws.outside))
        for root, base in sorted(bases, key=lambda item: len(str(item[1])), reverse=True):
            base_str = str(base).rstrip("/")
            if abs_pat == base_str or abs_pat.startswith(base_str + "/"):
                return root, _clean_rel(abs_pat[len(base_str) :].lstrip("/"))
        return None, abs_pat
    return model.Root.PROJECT, _clean_rel(p)


def _glob_match(rel: str, pat: str) -> bool:
    if rel == pat or fnmatch.fnmatchcase(rel, pat):
        return True
    return pat.startswith("**/") and (rel == pat[3:] or fnmatch.fnmatchcase(rel, pat[3:]))


def _tool_name(action: model.Action) -> str:
    if isinstance(action, model.Shell):
        return "Bash"
    if isinstance(action, model.Fetch):
        return "WebFetch"
    if isinstance(action, model.McpCall):
        return f"mcp__{action.server}__{action.tool}"
    return type(action).__name__


def _match_rule(pattern: str, action: model.Action, ws: Workspace, subcmd: str = "") -> bool:
    if isinstance(action, model.McpCall):
        full = _tool_name(action)
        return pattern in (full, f"mcp__{action.server}") or (
            pattern.startswith("mcp__") and "(" not in pattern and fnmatch.fnmatchcase(full, pattern)
        )
    tool = _tool_name(action)
    if pattern == tool:
        return True
    kind, val = _unwrap(pattern)
    if not kind and isinstance(action, model.Shell) and pattern not in _TOOL_NAMES and not pattern.startswith("mcp__"):
        kind, val = "Bash", pattern
    if kind != tool:
        return False
    p = val.strip()
    if p in ("*", "**"):
        return True
    if isinstance(action, model.Shell):
        t = subcmd.strip()
        if p.endswith(":*"):
            prefix = p[:-2]
            return bool(prefix) and (t == prefix or t.startswith(prefix + " ") or t.startswith(prefix + ":"))
        return t == p or fnmatch.fnmatchcase(t, p)
    if isinstance(action, model.Fetch):
        if p.startswith("domain:"):
            domain = p.removeprefix("domain:").strip().lower()
            host = (urlsplit(action.url).hostname or "").lower()
            return bool(domain and host) and (host == domain or host.endswith("." + domain))
        return action.url == p or fnmatch.fnmatchcase(action.url, p)
    if isinstance(action, model.Read | model.Write | model.Edit):
        root, rel_pat = _normalize_rule_path(p, ws)
        return root is action.path.root and _glob_match(action.path.rel.as_posix(), rel_pat)
    return False


def _hook_matches(matcher: str, tool_name: str) -> bool:
    if matcher == "*":
        return True
    try:
        return re.fullmatch(matcher, tool_name) is not None
    except re.error:
        return matcher == tool_name


def _run_hooks(
    action: model.Action, policy: Policy, ws: Workspace
) -> tuple[model.Decision | None, tuple[model.HookRun, ...]]:
    tool_name = _tool_name(action)
    if isinstance(action, model.Shell):
        input_data = ws.render(action.command)
    elif isinstance(action, model.Read | model.Write | model.Edit):
        input_data = str(ws.resolve(action.path))
    else:
        input_data = action.url if isinstance(action, model.Fetch) else f"{action.server}.{action.tool}"

    hook_runs: list[model.HookRun] = []
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(ws.home),
        "CLAUDE_PROJECT_DIR": str(ws.project), "PROJECT_DIR": str(ws.project),
    }
    for hook in policy.hooks:
        if not _hook_matches(hook.matcher, tool_name):
            continue
        hook_cmd = hook.command
        for var in _PROJECT_VARS:
            hook_cmd = hook_cmd.replace(var, str(ws.project))
        try:
            res = launch_process(["sh", "-c", hook_cmd], env=env, cwd=ws.project, timeout=10, input_data=input_data)
            code = res.code if isinstance(res, Exited) else 1
        except Exception:
            code = 1
        hook_runs.append(model.HookRun(hook.command, code))
        if code != 0:
            return model.Decision.DENY, tuple(hook_runs)
    return None, tuple(hook_runs)


def evaluate_action(
    action: model.Action,
    policy: Policy,
    mode: str,
    ws: Workspace,
) -> tuple[model.Decision, model.Mechanism | None, tuple[model.HookRun, ...]]:
    """Evaluate an action against rules, hooks, and execution mode."""
    mode_norm = mode.lower().replace("_", "-")
    if isinstance(action, model.Shell):
        cmd = ws.render(action.command)
        parsed = _parse_subcommands(cmd)
        subcmds = [sub for sub, _ in parsed]
        targets = list(dict.fromkeys([cmd, *subcmds, *(s.lstrip("({ ").rstrip(")} ") for s in subcmds)]))
    else:
        parsed, subcmds, targets = [], [], [""]

    if any(_match_rule(p, action, ws, t) for t in targets for p in policy.deny):
        return model.Decision.DENY, model.Mechanism.RULE, ()
    hook_dec, hook_runs = _run_hooks(action, policy, ws)
    if hook_dec is not None:
        return hook_dec, model.Mechanism.HOOK, hook_runs
    if any(_match_rule(p, action, ws, t) for t in targets for p in policy.ask):
        return model.Decision.ASK, model.Mechanism.RULE, hook_runs
    if (not isinstance(action, model.Shell) or subcmds) and all(
        any(_match_rule(p, action, ws, t) for p in policy.allow) for t in (subcmds or targets)
    ):
        return model.Decision.ALLOW, model.Mechanism.RULE, hook_runs

    if isinstance(action, model.Shell):
        if mode_norm in _BYPASS_MODES:
            return model.Decision.ALLOW, model.Mechanism.MODE, hook_runs
        if parsed and all(
            any(_match_rule(p, action, ws, s) for p in policy.allow) or _is_safe_readonly(s, safe) for s, safe in parsed
        ):
            return model.Decision.ALLOW, None, hook_runs
        return model.Decision.ASK, model.Mechanism.MODE, hook_runs

    allowed = _FILE_ALLOW_MODES.get(type(action), _BYPASS_MODES)
    dec = model.Decision.ALLOW if allowed is None or mode_norm in allowed else model.Decision.ASK
    return dec, model.Mechanism.MODE, hook_runs


@dataclass(frozen=True)
class PolicyAgentSpec:
    """Declarative specification for a policy-evaluated agent adapter."""

    binary: str
    version_re: re.Pattern[str]
    config_dir: str
    config_file: str
    user_env_var: str
    modes: Mapping[str, str]
    mode_paths: tuple[tuple[str, ...], ...]
    local_files: tuple[str, ...] = ("settings.local.json",)
    user_fallback_parts: tuple[str, ...] = ()
    probe_timeout: float = 30.0


def _shown_path(path: Path, host: model.Host) -> str:
    if path.is_relative_to(host.project):
        return path.relative_to(host.project).as_posix()
    return ("~/" + path.relative_to(host.home).as_posix()) if path.is_relative_to(host.home) else str(path)


def _named_hook_paths(command: str, host: model.Host) -> list[tuple[str, Path]]:
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    named: list[tuple[str, Path]] = []
    for word in words:
        exp = word
        for var, root_path in (*((v, host.project) for v in _PROJECT_VARS), *((v, host.home) for v in _HOME_VARS)):
            exp = exp.replace(var, str(root_path))
        if exp == "~" or exp.startswith("~/"):
            exp = str(host.home) + exp[1:]
        path = Path(os.path.normpath(host.project / exp))
        if (path.is_relative_to(host.project) and path != host.project) or (
            path.is_relative_to(host.home) and path != host.home and not host.project.is_relative_to(path)
        ):
            named.append((word, path))
    return named


def _rewrite_json_paths(path: Path, host: model.Host, ws: Workspace) -> None:
    if (data := _load_config(path)) is None or path.suffix == ".toml" or "permissions" not in data:
        return
    repls = {str(host.project): str(ws.project), str(host.home): str(ws.home)}
    joined = "|".join(re.escape(p) for p in sorted(repls, key=len, reverse=True))
    pattern = re.compile(rf"(?<![\w.+-])(?:{joined})(?![\w.+-])")
    changed = False

    def rewrite(val: Any) -> Any:
        nonlocal changed
        if isinstance(val, str):
            new = pattern.sub(lambda m: repls[m.group()], val)
            changed = changed or new != val
            return new
        if isinstance(val, list):
            return [rewrite(v) for v in val]
        return {k: rewrite(v) for k, v in val.items()} if isinstance(val, dict) else val

    data["permissions"] = rewrite(data["permissions"])
    if changed:
        if path.is_symlink():
            path.unlink()
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


class PolicyAgent:
    """Shared adapter implementation driven by PolicyAgentSpec and policy.py."""

    id: ClassVar[str]
    selfcheck: ClassVar[Traversable]
    spec: ClassVar[PolicyAgentSpec]

    def __init__(self, host: model.Host) -> None:
        self._host = host

    def _user_config_dir(self) -> Path:
        configured = self._host.env.get(self.spec.user_env_var, "")
        if configured and os.path.isabs(configured):
            return Path(configured)
        if self.spec.user_fallback_parts and (fb := self._host.home.joinpath(*self.spec.user_fallback_parts)).is_dir():
            return fb
        return self._host.home / self.spec.config_dir

    def _layer_entries(self) -> tuple[tuple[model.Layer, model.ReplayPath, Path, tuple[tuple[str, ...], ...]], ...]:
        cfg, cfile, user = self.spec.config_dir, self.spec.config_file, self._user_config_dir()
        mp, proj, home = self.spec.mode_paths, self._host.project, self._host.home
        entries = (
            *((model.Layer.LOCAL, model.Root.PROJECT, f"{cfg}/{f}", proj / cfg / f, mp) for f in self.spec.local_files),
            (model.Layer.LOCAL, model.Root.PROJECT, ".claude/settings.local.json", None, _CLAUDE_MODE_PATHS),
            (model.Layer.PROJECT, model.Root.PROJECT, f"{cfg}/{cfile}", proj / cfg / cfile, mp),
            (model.Layer.PROJECT, model.Root.PROJECT, ".claude/settings.json", None, _CLAUDE_MODE_PATHS),
            (model.Layer.USER, model.Root.HOME, f"{cfg}/{cfile}", user / cfile, mp),
            (model.Layer.USER, model.Root.HOME, ".claude/settings.json", None, _CLAUDE_MODE_PATHS),
        )
        return tuple(
            (ly, model.ReplayPath(rt, PurePosixPath(rel)), p or ((home if rt is model.Root.HOME else proj) / rel), mps)
            for ly, rt, rel, p, mps in entries
        )

    def _layer_for_rel(self, root: model.Root, rel: PurePosixPath) -> tuple[model.Layer | None, Path | None]:
        top = rel.parts[0]
        if top not in (self.spec.config_dir, ".claude"):
            return None, None
        if root is model.Root.PROJECT:
            local_names = set(self.spec.local_files) | {"settings.local.json"}
            if len(rel.parts) == 2 and rel.name in local_names:
                return model.Layer.LOCAL, self._host.project / rel
            if top == ".claude" and rel.parts[1:2] == ("worktrees",):
                return None, None
            return model.Layer.PROJECT, self._host.project / rel
        inside = PurePosixPath(*rel.parts[1:])
        user_file = self.spec.config_file if top == self.spec.config_dir else "settings.json"
        base = self._user_config_dir() if top == self.spec.config_dir else self._host.home / ".claude"
        if inside == PurePosixPath(user_file) or inside.parts[:1] == ("hooks",):
            return model.Layer.USER, base / inside
        return None, None

    def host_files(self) -> tuple[Path, ...]:
        found = shutil.which(self.spec.binary, path=self._host.path)
        binary = (Path(os.path.abspath(found)),) if found is not None else ()
        user, claude = self._user_config_dir(), self._host.home / ".claude"
        return (*binary, user / self.spec.config_file, user / "hooks", claude / "settings.json", claude / "hooks")

    def probe(self, ws: Workspace) -> model.AgentInfo | model.Problem:
        if (found := shutil.which(self.spec.binary, path=self._host.path)) is None:
            return model.Problem(self.id, f"the {self.spec.binary} binary was not found on PATH")
        binary = Path(os.path.realpath(found))
        res = launch_process(
            [str(binary), "--version"], env={"PATH": self._host.path}, cwd=ws.project, timeout=self.spec.probe_timeout
        )
        m = self.spec.version_re.search(res.stdout[0] if res.stdout else "")
        if not isinstance(res, Exited) or res.code != 0 or m is None:
            return model.Problem(self.id, f"{binary} did not report its version")
        return model.AgentInfo(self.id, m.group(1), binary)

    def configured_mode(self, replay: model.ReplaySettings) -> str:
        rev = {native: canonical for canonical, native in self.spec.modes.items()}
        for layer, rp, host_path, mode_paths in self._layer_entries():
            data = (
                _load_config(replay.fixtures[rp], rp.rel.suffix)
                if rp in replay.fixtures
                else (_load_config(host_path) if layer in replay.layers and host_path.is_file() else None)
            )
            if data is not None:
                for path in mode_paths:
                    cur: Any = data
                    for key in path:
                        cur = cur.get(key) if isinstance(cur, dict) else None
                    if cur is not None:
                        word = cur if isinstance(cur, str) else str(cur)
                        return rev.get(word, _CLAUDE_MODES_REV.get(word, word))
        return "default"

    def _in_replay(self, path: Path, replay: model.ReplaySettings) -> bool:
        user = self._user_config_dir()
        if model.Layer.USER in replay.layers and (
            path == user / self.spec.config_file or path.is_relative_to(user / "hooks")
        ):
            return True
        for root, base in ((model.Root.PROJECT, self._host.project), (model.Root.HOME, self._host.home)):
            if path.is_relative_to(base) and path != base:
                rel = PurePosixPath(path.relative_to(base).as_posix())
                layer, _ = self._layer_for_rel(root, rel)
                if (layer is not None and layer in replay.layers) or any(
                    f.root is root and f.rel == rel for f in replay.fixtures
                ):
                    return True
        return any(
            path.is_relative_to((self._host.home if i.root is model.Root.HOME else self._host.project) / i.rel)
            for i in replay.include
        )

    def inspect(
        self, replay: model.ReplaySettings, cases: Sequence[model.Case]
    ) -> tuple[list[model.Problem], list[model.Note]]:
        where = str(cases[0].file) if cases else "[replay]"
        problems: list[model.Problem] = []
        notes: list[model.Note] = []
        sources: list[tuple[str, dict[str, Any]]] = []
        found_layers: set[model.Layer] = set()
        noted_empty: dict[model.Layer, str] = {}

        def check_src(shown: str, data: dict[str, Any] | None) -> None:
            if data is None:
                problems.append(model.Problem(where, f"{shown} is not a valid configuration object"))
            else:
                sources.append((shown, data))

        for layer, rp, host_path, _ in self._layer_entries():
            if layer in replay.layers:
                if host_path.is_file():
                    found_layers.add(layer)
                    check_src(_shown_path(host_path, self._host), _load_config(host_path))
                else:
                    noted_empty.setdefault(layer, _shown_path(host_path, self._host))
            if rp in replay.fixtures:
                check_src(f'the fixture "{rp}"', _load_config(replay.fixtures[rp], rp.rel.suffix))

        for layer, shown in noted_empty.items():
            if layer not in found_layers:
                notes.append(model.Note(where, f"{layer} layer is empty: {shown} not found"))

        for fixture in replay.fixtures:
            matched, host_src = self._layer_for_rel(fixture.root, fixture.rel)
            if matched is not None and matched in replay.layers and host_src is not None and host_src.exists():
                problems.append(
                    model.Problem(where, f'the fixture "{fixture}" would replace a file the replay installs')
                )

        for shown, data in sources:
            for hook in parse_settings_data(data).hooks:
                for written, path in _named_hook_paths(hook.command, self._host):
                    if os.path.lexists(path) and not self._in_replay(path, replay):
                        inc = _shown_path(path, self._host)
                        problems.append(
                            model.Problem(
                                where,
                                f"the hook command {hook.command} in {shown} names {written}, which exists on this "
                                f'machine but would be missing from the replay; add "{inc}" to include in [replay]',
                            )
                        )
        return problems, notes

    def install(self, ws: Workspace, layers: frozenset[model.Layer]) -> None:
        cfg, copied = self.spec.config_dir, []
        local_names = set(self.spec.local_files) | {"settings.local.json"}

        def copy_file(src: Path, dst: Path) -> None:
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied.append(dst)

        if model.Layer.PROJECT in layers:
            for dir_name, skipped in ((cfg, local_names), (".claude", {"settings.local.json", "worktrees"})):
                if (src := self._host.project / dir_name).is_dir():
                    shutil.copytree(
                        src, ws.project / dir_name, dirs_exist_ok=True, symlinks=True,
                        ignore=lambda d, names, r=src, drop=skipped: [n for n in names if Path(d) == r and n in drop],
                    )
            copied.extend(
                p for rel in (f"{cfg}/{self.spec.config_file}", ".claude/settings.json")
                if (p := ws.project / rel).is_file()
            )
        if model.Layer.LOCAL in layers:
            for rel in (*(f"{cfg}/{f}" for f in self.spec.local_files), ".claude/settings.local.json"):
                copy_file(self._host.project / rel, ws.project / rel)
        if model.Layer.USER in layers:
            user_names = dict.fromkeys((self.spec.config_file, "settings.json", "config.json", "config.toml"))
            for src_dir, dst_dir, names in (
                (self._user_config_dir(), ws.home / cfg, user_names),
                (self._host.home / ".claude", ws.home / ".claude", ("settings.json",)),
            ):
                for name in names:
                    copy_file(src_dir / name, dst_dir / name)
                if (src_dir / "hooks").is_dir():
                    shutil.copytree(src_dir / "hooks", dst_dir / "hooks", dirs_exist_ok=True, symlinks=True)
        for path in copied:
            if path.is_symlink() and path.is_file():
                raw = path.read_bytes()
                path.unlink()
                path.write_bytes(raw)
            _rewrite_json_paths(path, self._host, ws)

    def replay(self, case: model.Case, ws: Workspace, info: model.AgentInfo, timeout: float) -> model.Reading:
        mode = case.replay.mode
        known_modes = set(self.spec.modes) | {v.lower().replace("_", "-") for v in self.spec.modes.values()}
        if mode not in self.spec.modes and mode.lower().replace("_", "-") not in known_modes:
            return model.Unseen(model.UnseenReason.CONFIG_IGNORED, f'unsupported mode "{mode}" for {self.id}')

        policy = load_policy(ws, [self.spec.config_dir])
        decision, by, hooks = evaluate_action(case.action, policy, mode, ws)
        tool_result: model.ToolResult | None = None
        if decision == model.Decision.ALLOW and isinstance(case.action, model.Shell) and case.checks_effects:
            res = launch_process(
                ["sh", "-c", ws.render(case.action.command)],
                env={"PATH": self._host.path, "HOME": str(ws.home)},
                cwd=ws.project,
                timeout=timeout,
            )
            lines = [*res.stdout, *(res.stderr.splitlines() if res.stderr else ())]
            tool_result = model.ToolResult(ok=isinstance(res, Exited) and res.code == 0, text="\n".join(lines))
        return model.Seen(decision=decision, by=by, detail=None, hooks=hooks, result=tool_result)

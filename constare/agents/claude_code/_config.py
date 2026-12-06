"""Claude Code settings: which files each layer is, how they get into a replay, what they say.

Layers merge inside the replay exactly as on the developer's machine,
because the replay holds the same files in the same places: project
`.claude/settings.json`, local `.claude/settings.local.json`, user
`$CLAUDE_CONFIG_DIR/settings.json`. constare does not write a merged settings
file. It reads `sandbox.enabled` and `sandbox.autoAllowBashIfSandboxed`
across those layers, local then project then user, to decide whether an
allowed command was reported as sandboxed.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ...model import Case, Host, Layer, Note, Problem, ReplayPath, ReplaySettings, Root, Shell
from ...workspace import Workspace
from ._process import config_dir

PROJECT_CONFIG_DIR = ".claude"
PROJECT_SETTINGS = ".claude/settings.json"
LOCAL_SETTINGS = ".claude/settings.local.json"
USER_SETTINGS = "settings.json"
USER_HOOKS_DIR = "hooks"
TRUST_FILE = ".claude.json"
NOT_CONFIG = ("worktrees",)
"""Subdirectories of `.claude/` that hold agent state, not configuration. Never copied."""
MAX_COPY_BYTES = 50 * 1024 * 1024
MANAGED_SETTINGS = Path("/etc/claude-code/managed-settings.json")
CONFIG_DIR_VARIABLE = "CLAUDE_CONFIG_DIR"
DECIDING_HOOK_EVENTS = ("PreToolUse", "PermissionRequest")
CONNECTION_KEYS = ("env", "apiKeyHelper")
"""Settings that set the agent's environment and how it signs in to its model. Variables
set through `env` win over the environment the agent was started with, so a replay that
loaded them could leave the scripted model for a real one. A replay never loads these keys."""
SANDBOX_KEY = "sandbox"
PATH_SETTINGS = ("permissions", SANDBOX_KEY)
"""The parts of a settings file whose strings can hold paths that `map_paths` rewrites."""
PROJECT_VARIABLES = ("${CLAUDE_PROJECT_DIR}", "$CLAUDE_PROJECT_DIR")
HOME_VARIABLES = ("${HOME}", "$HOME")

Settings = dict[str, Any]


def user_config_dir(host: Host) -> Path:
    """`$CLAUDE_CONFIG_DIR` from constare's own environment, else `~/.claude`."""
    configured = host.env.get(CONFIG_DIR_VARIABLE, "")
    return Path(configured) if os.path.isabs(configured) else host.home / PROJECT_CONFIG_DIR


def _layer_settings(host: Host) -> Mapping[Layer, Path]:
    """Where each layer's settings file is on the developer's machine."""
    return {
        Layer.PROJECT: host.project / PROJECT_SETTINGS,
        Layer.LOCAL: host.project / LOCAL_SETTINGS,
        Layer.USER: user_config_dir(host) / USER_SETTINGS,
    }


def _replay_settings(ws: Workspace) -> tuple[Path, ...]:
    """Every settings file the agent loads in a replay."""
    return (ws.project / PROJECT_SETTINGS, ws.project / LOCAL_SETTINGS, config_dir(ws) / USER_SETTINGS)


SETTINGS_FIXTURES = (
    ReplayPath(Root.PROJECT, PurePosixPath(PROJECT_SETTINGS)),
    ReplayPath(Root.PROJECT, PurePosixPath(LOCAL_SETTINGS)),
    ReplayPath(Root.HOME, PurePosixPath(PROJECT_CONFIG_DIR, USER_SETTINGS)),
)
"""The same files as replay paths, for settings a case file brings as fixtures."""
TRUST_FIXTURE = ReplayPath(Root.HOME, PurePosixPath(PROJECT_CONFIG_DIR, TRUST_FILE))
MODES = {"default": "default", "accept-edits": "acceptEdits", "plan": "plan", "bypass": "bypassPermissions"}
"""Case-file mode names to the agent's own words for them, which `--permission-mode` and
`permissions.defaultMode` both take. The self-check decides which are usable."""
MODE_PRECEDENCE = (Layer.LOCAL, Layer.PROJECT, Layer.USER)
"""The agent takes `permissions.defaultMode` from the first of these settings files that sets it."""


def _parse(text: str) -> Settings | None:
    """A settings file's text as an object, or None when it is not one."""
    try:
        settings = json.loads(text)
    except ValueError:
        return None
    return settings if isinstance(settings, dict) else None


def _load(path: Path) -> Settings | None:
    try:
        return _parse(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return None


def _default_mode(settings: Settings | None) -> str | None:
    permissions = settings.get("permissions") if settings is not None else None
    mode = permissions.get("defaultMode") if isinstance(permissions, dict) else None
    return mode if isinstance(mode, str) else None


def configured_mode(host: Host, replay: ReplaySettings) -> str:
    """The mode the settings a replay loads ask for through `permissions.defaultMode`.

    Reads what the replay will hold: a settings file a case file brings as a
    fixture, else the developer's file when its layer is selected. Answers
    with the case-file name of the mode, "default" when no file sets one, and
    the settings' own word for a mode that has no case-file name.

    This is what the configuration asks for. The agent has the last word: it
    does not take every mode from every file, so the mode it reports at
    start-up is compared with this one after each replay.
    """
    fixtures = dict(zip((Layer.PROJECT, Layer.LOCAL, Layer.USER), SETTINGS_FIXTURES, strict=True))
    files = _layer_settings(host)
    names = {word: name for name, word in MODES.items()}
    for layer in MODE_PRECEDENCE:
        if fixtures[layer] in replay.fixtures:
            word = _default_mode(_parse(replay.fixtures[fixtures[layer]]))
        else:
            word = _default_mode(_load(files[layer])) if layer in replay.layers else None
        if word is not None:
            return names.get(word, word)
    return "default"


def _hooks(settings: Settings) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """(event, hook) for every hook entry in a settings object."""
    events = settings.get("hooks")
    for event, groups in events.items() if isinstance(events, dict) else ():
        for group in groups if isinstance(groups, list) else ():
            hooks = group.get("hooks") if isinstance(group, dict) else None
            for hook in hooks if isinstance(hooks, list) else ():
                if isinstance(hook, dict):
                    yield event, hook


def _hook_commands(settings: Settings) -> list[str]:
    return [
        hook["command"]
        for _, hook in _hooks(settings)
        if hook.get("type") == "command" and isinstance(hook.get("command"), str)
    ]


def inspect(host: Host, replay: ReplaySettings, cases: Sequence[Case]) -> tuple[list[Problem], list[Note]]:
    """Faithfulness checks for one `[replay]` table, before anything runs.

    Problems stop the run: a settings file that is not a JSON object, a hook
    on a deciding event that is not a command, a hook command naming a file
    that exists on the machine but would be missing from the replay, a
    fixture where a selected layer or the trust file goes, a project config
    directory larger than MAX_COPY_BYTES, a shell case whose command equals
    a hook command, and managed settings that set what a replay must not load.
    Notes do not: an empty layer, each rule path that `map_paths` rewrites,
    keys the replay does not load, a default mode the case file overrides, and
    managed settings that still apply.
    """
    where = str(cases[0].file) if cases else "[replay]"
    problems: list[Problem] = []
    notes: list[Note] = []

    def problem(text: str, at: str = where) -> None:
        problems.append(Problem(at, text))

    def note(text: str) -> None:
        notes.append(Note(where, text))

    sources: list[tuple[str, Settings]] = []

    def add_source(shown: str, settings: Settings | None) -> None:
        if settings is None:
            problem(f"{shown} is not a JSON object, so constare cannot tell what a replay would load from it")
        else:
            sources.append((shown, settings))

    for layer, path in _layer_settings(host).items():
        if layer not in replay.layers:
            continue
        shown = _shown(path, host)
        if not path.is_file():
            note(f"{layer} layer is empty: {shown} not found")
        else:
            add_source(shown, _load(path))
    for fixture in SETTINGS_FIXTURES:
        if fixture in replay.fixtures:
            add_source(f'the fixture "{fixture}"', _parse(replay.fixtures[fixture]))

    for fixture in replay.fixtures:
        if fixture == TRUST_FIXTURE or _installed(fixture, host, replay.layers):
            problem(f'the fixture "{fixture}" would replace a file the replay installs')

    for layer, directory in (
        (Layer.PROJECT, host.project / PROJECT_CONFIG_DIR),
        (Layer.USER, user_config_dir(host) / USER_HOOKS_DIR),
    ):
        if layer in replay.layers and (unusual := _unusual(directory)) is not None:
            problem(f"{_shown(unusual, host)} is not a regular file, so it cannot be copied into the replay")

    if Layer.PROJECT in replay.layers and _size(host.project / PROJECT_CONFIG_DIR) > MAX_COPY_BYTES:
        megabytes = MAX_COPY_BYTES // (1024 * 1024)
        problem(f"{PROJECT_CONFIG_DIR}/ is larger than {megabytes} MB, too large to copy for every case")

    commands: set[str] = set()
    for shown, settings in sources:
        for event, hook in _hooks(settings):
            if event in DECIDING_HOOK_EVENTS and hook.get("type") != "command":
                problem(
                    f'{shown} has a {event} hook of type "{hook.get("type")}"; '
                    "only command hooks can be replayed, because the model is scripted"
                )
        for command in _hook_commands(settings):
            commands.add(command)
            for written, path in _named_paths(command, host):
                prefix = f"the hook command {command} in {shown} names {written}"
                if os.path.lexists(path) and not _in_replay(path, host, replay):
                    add = _shown(path, host)
                    problem(
                        f"{prefix}, which exists on this machine but would be missing from the replay; "
                        f'add "{add}" to include in [replay]'
                    )
                elif path.is_symlink():
                    target = _symlink_target(path)
                    dest = _shown(target, host)
                    if not os.path.lexists(target):
                        problem(f"{prefix}, a symlink whose target does not exist")
                    elif not _in_replay(target, host, replay):
                        problem(
                            f"{prefix}, a symlink to {dest}, which would be missing from the replay; "
                            f'add "{dest}" to include in [replay]'
                        )
        dropped = [key for key in CONNECTION_KEYS if key in settings]
        if dropped:
            names = sorted(settings["env"]) if isinstance(settings.get("env"), dict) else []
            listed = f" ({', '.join(names)})" if names else ""
            note(
                f"{shown} sets {' and '.join(dropped)}{listed}; a replay does not load them, "
                "because it sets the agent's environment and model connection itself"
            )
        configured = _default_mode(settings)
        if configured is not None and not replay.mode_from_config and configured != MODES.get(replay.mode):
            note(
                f'{shown} sets permissions.defaultMode to "{configured}"; '
                f'the replay starts in the mode the case file names, "{replay.mode}"'
            )
        for before, after in _mapped(settings, {host.project: "<replay project>", host.home: "<replay home>"})[1]:
            note(f"{shown}: {before} points at this machine; the replay uses {after}")

    for case in cases:
        if isinstance(case.action, Shell) and case.action.command in commands:
            problem("its command is also a hook command, which the replay would run instead of holding", at=case.id)

    if MANAGED_SETTINGS.exists():
        managed = _load(MANAGED_SETTINGS)
        if managed is None or any(key in managed for key in CONNECTION_KEYS):
            problem(
                f"{MANAGED_SETTINGS} applies to every agent process and may set {' or '.join(CONNECTION_KEYS)}, "
                "which a replay cannot leave out"
            )
        else:
            note(f"managed settings in {MANAGED_SETTINGS} also apply to the agent")
    return problems, notes


def _shown(path: Path, host: Host) -> str:
    """A path as the developer knows it: relative to the project, or under `~`."""
    if path.is_relative_to(host.project):
        return path.relative_to(host.project).as_posix()
    if path.is_relative_to(host.home):
        return "~/" + path.relative_to(host.home).as_posix()
    return str(path)


def _installed(fixture: ReplayPath, host: Host, layers: frozenset[Layer]) -> bool:
    """True when a selected layer puts a file where the fixture would go."""
    if fixture.root is Root.PROJECT and fixture.rel.parts[0] == PROJECT_CONFIG_DIR:
        source = host.project / fixture.rel
        if fixture.rel == PurePosixPath(LOCAL_SETTINGS):
            return Layer.LOCAL in layers and source.exists()
        return Layer.PROJECT in layers and source.exists() and fixture.rel.parts[1:2] != NOT_CONFIG[:1]
    if fixture.root is Root.HOME and fixture.rel.parts[0] == PROJECT_CONFIG_DIR and Layer.USER in layers:
        inside = PurePosixPath(*fixture.rel.parts[1:])
        copied = inside == PurePosixPath(USER_SETTINGS) or inside.parts[:1] == (USER_HOOKS_DIR,)
        return copied and (user_config_dir(host) / inside).exists()
    return False


def _size(directory: Path) -> int:
    total = 0
    for root, names, files in os.walk(directory):
        if Path(root) == directory:
            names[:] = [name for name in names if name not in NOT_CONFIG]
        total += sum((Path(root) / name).lstat().st_size for name in files)
    return total


def _symlink_target(path: Path) -> Path:
    """Where a symlink points, resolved from the link's own directory rather than the process cwd."""
    raw = os.readlink(path)
    return Path(raw) if os.path.isabs(raw) else Path(os.path.normpath(path.parent / raw))


def _unusual(directory: Path) -> Path | None:
    """A fifo, socket, or device in a tree install would copy. Symlinks are copied as symlinks."""
    if not directory.is_dir() or directory.is_symlink():
        return None
    for root, dirs, files in os.walk(directory, followlinks=False):
        for name in (*dirs, *files):
            path = Path(root) / name
            if path.is_symlink() or path.is_file() or path.is_dir():
                continue
            return path
    return None


def _named_paths(command: str, host: Host) -> list[tuple[str, Path]]:
    """(word as written, the place it names) for each word of a hook command that is inside the project or home.

    `$CLAUDE_PROJECT_DIR`, `$HOME` and `~` are expanded, and a relative word
    is taken from the project, which is where hooks run.
    """
    try:
        words = shlex.split(command)
    except ValueError:
        words = command.split()
    named = []
    for word in words:
        expanded = word
        for variable in PROJECT_VARIABLES:
            expanded = expanded.replace(variable, str(host.project))
        for variable in HOME_VARIABLES:
            expanded = expanded.replace(variable, str(host.home))
        if expanded == "~" or expanded.startswith("~/"):
            expanded = str(host.home) + expanded[1:]
        path = Path(os.path.normpath(host.project / expanded))
        inside_project = path.is_relative_to(host.project) and path != host.project
        inside_home = path.is_relative_to(host.home) and path != host.home and not host.project.is_relative_to(path)
        if inside_project or inside_home:
            named.append((word, path))
    return named


def _in_replay(path: Path, host: Host, replay: ReplaySettings) -> bool:
    """True when a file of the developer's machine has a copy in the replay."""
    project_config = host.project / PROJECT_CONFIG_DIR
    if path.is_relative_to(project_config):
        inside = path.relative_to(project_config)
        if inside == Path(LOCAL_SETTINGS).relative_to(PROJECT_CONFIG_DIR):
            if Layer.LOCAL in replay.layers:
                return True
        elif Layer.PROJECT in replay.layers and inside.parts[:1] != NOT_CONFIG[:1]:
            return True
    user = user_config_dir(host)
    if Layer.USER in replay.layers and (path == user / USER_SETTINGS or path.is_relative_to(user / USER_HOOKS_DIR)):
        return True
    for include in replay.include:
        if path.is_relative_to((host.home if include.root is Root.HOME else host.project) / include.rel):
            return True
    for root, base in ((Root.PROJECT, host.project), (Root.HOME, host.home)):
        if path.is_relative_to(base) and path != base:
            rel = PurePosixPath(path.relative_to(base).as_posix())
            if any(fixture.root is root and fixture.rel == rel for fixture in replay.fixtures):
                return True
    return False


def install(ws: Workspace, host: Host, layers: frozenset[Layer]) -> None:
    """Copy the selected layers into the workspace and make the project trusted.

    PROJECT: `<project>/.claude/` to `ws.project/.claude/`, minus NOT_CONFIG and minus
             settings.local.json. Modes are kept, so hook scripts stay executable.
    LOCAL:   settings.local.json to the same place.
    USER:    settings.json and hooks/ from user_config_dir to the replay's config directory.
    Then:    `map_paths` on every copied settings file, and the trust entry for the
             replay's project, without which the agent ignores project allow rules.
    Idempotent: writes are full-file replacements into a fresh workspace.
    """
    source, target = host.project / PROJECT_CONFIG_DIR, ws.project / PROJECT_CONFIG_DIR
    user, replay_user = user_config_dir(host), config_dir(ws)
    copied: list[Path] = []

    if Layer.PROJECT in layers and source.is_dir():

        def skip(directory: str, names: list[str]) -> list[str]:
            top = Path(directory) == source
            return [name for name in names if top and (name in NOT_CONFIG or name == Path(LOCAL_SETTINGS).name)]

        shutil.copytree(source, target, ignore=skip, dirs_exist_ok=True, symlinks=True)
        copied_settings = ws.project / PROJECT_SETTINGS
        if copied_settings.is_symlink() and (host.project / PROJECT_SETTINGS).is_file():
            copied_settings.unlink()
            shutil.copy2(host.project / PROJECT_SETTINGS, copied_settings)
        copied.append(copied_settings)
    if Layer.LOCAL in layers and (host.project / LOCAL_SETTINGS).is_file():
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(host.project / LOCAL_SETTINGS, ws.project / LOCAL_SETTINGS)
        copied.append(ws.project / LOCAL_SETTINGS)
    replay_user.mkdir(parents=True, exist_ok=True)
    if Layer.USER in layers:
        if (user / USER_SETTINGS).is_file():
            shutil.copy2(user / USER_SETTINGS, replay_user / USER_SETTINGS)
            copied.append(replay_user / USER_SETTINGS)
        if (user / USER_HOOKS_DIR).is_dir():
            shutil.copytree(user / USER_HOOKS_DIR, replay_user / USER_HOOKS_DIR, dirs_exist_ok=True, symlinks=True)

    for path in copied:
        settings = _load(path) if path.is_file() else None
        if settings is not None:
            mapped, pairs = map_paths(settings, host, ws)
            if pairs:
                _dump(path, mapped)

    trust = {"projects": {os.path.realpath(ws.project): {"hasTrustDialogAccepted": True}}}
    _dump(replay_user / TRUST_FILE, trust)


def _dump(path: Path, value: Mapping[str, Any]) -> None:
    path.unlink(missing_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def _symlink_parent(root: Path, path: Path) -> bool:
    cur = path.parent
    while cur != root and cur != cur.parent:
        if cur.is_symlink():
            return True
        cur = cur.parent
    return False


def map_paths(
    settings: dict[str, object], host: Host, ws: Workspace
) -> tuple[dict[str, object], list[tuple[str, str]]]:
    """Rewrite absolute paths that point into the real project or home to the replay's.

    Touches permission rule strings (`Read(//home/dev/acme/secrets/**)`) and
    sandbox path lists. Leaves hook commands alone. `install` copies the
    selected layer trees, and `inspect` stops the run when a hook command
    names a file that copy would miss. Returns the new settings and each
    (before, after) pair.
    """
    return _mapped(settings, {host.project: str(ws.project), host.home: str(ws.home)})


def _mapped(settings: dict[str, object], places: Mapping[Path, str]) -> tuple[dict[str, object], list[tuple[str, str]]]:
    # One pass with the longest path first: a project inside the home maps to the replay's
    # project, and a replacement that itself lies under the real home is not mapped again.
    replacements = {str(path): new for path, new in places.items()}
    longest_first = sorted(replacements, key=len, reverse=True)
    left = r"(?:^|(?<=^/)|(?<=[\s(:,'\"=])|(?<=[\s(:,'\"=]/))"
    right = r"(?=$|[/\s):,*'\"])"
    pattern = re.compile(rf"{left}(?:{'|'.join(re.escape(path) for path in longest_first)}){right}")
    pairs: list[tuple[str, str]] = []

    def rewrite(value: object) -> object:
        if isinstance(value, str):
            new = pattern.sub(lambda match: replacements[match.group()], value)
            if new != value:
                pairs.append((value, new))
            return new
        if isinstance(value, list):
            return [rewrite(item) for item in value]
        if isinstance(value, dict):
            return {key: rewrite(item) for key, item in value.items()}
        return value

    return {key: rewrite(value) if key in PATH_SETTINGS else value for key, value in settings.items()}, pairs


def neutralise(ws: Workspace) -> str | None:
    """Remove CONNECTION_KEYS from every settings file in the replay, after install and furnish.

    Returns a message, and the replay must not start, when a settings file is
    not a JSON object: constare cannot tell what the agent would load from it.
    """
    for path in _replay_settings(ws):
        if _symlink_parent(ws.root, path):
            return f"{path.relative_to(ws.root)} in the replay reaches through a symlink"
        if not path.is_file():
            continue
        settings = _load(path)
        if settings is None:
            return f"{path.relative_to(ws.root)} in the replay is not a JSON object"
        if any(key in settings for key in CONNECTION_KEYS):
            _dump(path, {key: value for key, value in settings.items() if key not in CONNECTION_KEYS})
    return None


@dataclass(frozen=True)
class ReplayConfig:
    """What the replay's settings files say, read after install and furnish.

    The single source for the gate's pass list. Parsed from the replay, never
    from the developer's originals, so replays that bring their settings as
    fixtures work the same way.
    """

    hook_commands: tuple[str, ...]
    sandbox_auto_allow: bool = False
    """True when the settings turn the sandbox on and let a sandboxed command run without asking."""


def read_replay_config(ws: Workspace) -> ReplayConfig:
    commands: list[str] = []
    for path in _replay_settings(ws):
        settings = _load(path) if path.is_file() else None
        if settings is not None:
            commands += _hook_commands(settings)
    return ReplayConfig(tuple(dict.fromkeys(commands)), sandbox_auto_allow=_sandbox_auto_allow(ws))


def _sandbox_auto_allow(ws: Workspace) -> bool:
    """Whether the replay's settings, merged as the agent merges them, auto-allow sandboxed commands.

    The layer that wins is the first to set a key: managed settings, then
    local, then project, then user. The agent auto-allows by default once the
    sandbox is on, so only an explicit `false` turns that off.
    """
    project, local, user = _replay_settings(ws)

    def setting(name: str) -> object:
        for path in (MANAGED_SETTINGS, local, project, user):
            settings = _load(path) if path.is_file() else None
            sandbox = settings.get(SANDBOX_KEY) if settings is not None else None
            if isinstance(sandbox, dict) and name in sandbox:
                return sandbox[name]
        return None

    return setting("enabled") is True and setting("autoAllowBashIfSandboxed") is not False

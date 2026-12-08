"""Replay directories: where they live, what goes in them, and how they are cleaned up.

Every case gets its own Workspace. Nothing is shared between cases, so
cases run in parallel with no locks and in any order. Agent adapters write
their own config into a Workspace; this module owns everything that is not
agent-specific (fixtures, includes, placeholder targets, effect checks).
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .model import Case, Edit, Host, Read, ReplayPath, Root, SourcePath

CACHE_VARIABLE = "XDG_CACHE_HOME"
RUNS_DIR_NAME = "runs"
LOCK_NAME = ".lock"
PLACEHOLDER_CONTENT = "constare\n"
MAX_SLUG = 48
_PLACEHOLDER = re.compile(r"\{(project|home|outside)\}")


@dataclass(frozen=True)
class Workspace:
    """One case's replay.

    root/
      project/   the agent's working directory; a copy of what the case needs
      home/      the agent's HOME
      outside/   writable, outside the project, outside the agent's temp root
      agent/     adapter-private files: logs, stream output, gate records

    Every path is under the constare runs directory, which lives under the
    user cache directory and not under the system temp directory, because the
    agent's sandbox allows writes under its own temp root by default.
    """

    root: Path
    project: Path
    home: Path
    outside: Path
    private: Path

    def root_for(self, root: Root) -> Path:
        return {Root.PROJECT: self.project, Root.HOME: self.home, Root.OUTSIDE: self.outside}[root]

    def resolve(self, p: ReplayPath) -> Path:
        return self.root_for(p.root) / p.rel

    def render(self, command: str) -> str:
        """Replace `{project}`, `{home}` and `{outside}` in one pass with this replay's paths."""
        roots = {"project": str(self.project), "home": str(self.home), "outside": str(self.outside)}
        return _PLACEHOLDER.sub(lambda match: roots[match.group(1)], command)

    def exists(self, paths: Iterable[ReplayPath]) -> Mapping[ReplayPath, bool]:
        return {p: os.path.lexists(self.resolve(p)) for p in paths}


def runs_dir(host: Host) -> Path:
    """Where every invocation keeps its replays: `$XDG_CACHE_HOME/constare/runs/`, else under `~/.cache`."""
    cache = host.env.get(CACHE_VARIABLE, "")
    base = Path(cache) if os.path.isabs(cache) else host.home / ".cache"
    return base / "constare" / RUNS_DIR_NAME


class Runs:
    """The invocation's directory under `$XDG_CACHE_HOME/constare/runs/`.

    Owned through an flock on `<invocation>/.lock`. On entry, any sibling
    whose lock can be taken belongs to a process that has exited, and is
    deleted; the kernel releases the lock wherever that process stopped, so
    staleness needs no guessing. On exit the invocation directory is deleted
    unless `keep` is set. A kept directory gives up its lock file, so later
    invocations leave it alone.
    """

    directory: Path

    def __init__(self, host: Host, keep: bool) -> None:
        self._parent = runs_dir(host)
        self._keep = keep
        self._lock: int | None = None

    def __enter__(self) -> Runs:
        self._parent.mkdir(parents=True, exist_ok=True)
        # Entering is serialised across invocations, so a sweep never meets a
        # directory whose owner has created it but not yet locked it.
        entering = os.open(self._parent / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _flock(entering)
            for sibling in self._parent.iterdir():
                if sibling.is_dir():
                    _delete_if_dead(sibling)
            self.directory = Path(tempfile.mkdtemp(prefix="run-", dir=self._parent)).resolve()
            self._lock = os.open(self.directory / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
            _flock(self._lock)
        finally:
            os.close(entering)
        return self

    def __exit__(self, *exc: object) -> None:
        if self._keep:
            (self.directory / LOCK_NAME).unlink(missing_ok=True)
        else:
            shutil.rmtree(self.directory, ignore_errors=True)
        if self._lock is not None:
            os.close(self._lock)
            self._lock = None

    def new(self, slug: str) -> Workspace:
        """Create an empty workspace with a unique, readable directory name."""
        readable = re.sub(r"[^a-z0-9]+", "-", slug.lower()).strip("-")[:MAX_SLUG] or "case"
        root = Path(tempfile.mkdtemp(prefix=f"{readable}-", dir=self.directory))
        ws = Workspace(root, root / "project", root / "home", root / "outside", root / "agent")
        for directory in (ws.project, ws.home, ws.outside, ws.private):
            directory.mkdir()
        return ws


def _delete_if_dead(invocation: Path) -> None:
    try:
        lock = os.open(invocation / LOCK_NAME, os.O_RDWR)
    except OSError:
        return
    try:
        _flock(lock, nonblocking=True)
    except BlockingIOError:
        return
    else:
        shutil.rmtree(invocation, ignore_errors=True)
    finally:
        os.close(lock)


def _flock(fd: int, *, nonblocking: bool = False) -> None:
    """Lock a run directory on POSIX, importing the platform module only when needed."""
    try:
        import fcntl
    except ImportError:
        raise NotImplementedError("constare replay locking requires fcntl and is only available on POSIX") from None
    posix_fcntl = cast(Any, fcntl)
    operation = posix_fcntl.LOCK_EX | (posix_fcntl.LOCK_NB if nonblocking else 0)
    posix_fcntl.flock(fd, operation)


def furnish(ws: Workspace, case: Case, host: Host) -> None:
    """Write what the case needs after the adapter installed the agent's config.

    1. copy each `[replay] include` from the developer's project or home
    2. write each fixture
    3. for read and edit targets that still do not exist, write PLACEHOLDER_CONTENT

    `inspect` refuses a fixture that would replace a file a selected layer
    installs, and `check` returns before this runs. A fixture that reaches
    here is written over the file already in the workspace.
    """
    furnish_all(ws, (case,), host)


def furnish_all(ws: Workspace, cases: Sequence[Case], host: Host) -> None:
    """Furnish one workspace for `cases`, which share `[replay]` includes and fixtures."""
    first = cases[0]
    includes = list(dict.fromkeys(first.replay.include))
    dir_includes = [
        inc
        for inc in includes
        if ((host.home if inc.root is Root.HOME else host.project) / inc.rel).is_dir()
    ]
    for include in includes:
        host_root = host.home if include.root is Root.HOME else host.project
        if _covered_by_dir_include(include, dir_includes, host_root):
            continue
        root = ws.root_for(include.root)
        source = host_root / include.rel
        target = root / include.rel
        _check_no_symlinks(root, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True, symlinks=True, copy_function=_copy_file)
        else:
            _copy_file(str(source), str(target))
    for path, content in first.replay.fixtures.items():
        _write(ws.root_for(path.root), ws.resolve(path), content)
    for case in cases:
        if isinstance(case.action, Read | Edit):
            target = ws.resolve(case.action.path)
            if not target.exists():
                _write(ws.root_for(case.action.path.root), target, PLACEHOLDER_CONTENT)


def _covered_by_dir_include(include: SourcePath, dir_includes: Sequence[SourcePath], host_root: Path) -> bool:
    """True when `include` is strictly inside a directory include without traversing any symlink."""
    for parent in dir_includes:
        if parent == include or parent.root is not include.root or not include.rel.is_relative_to(parent.rel):
            continue
        cur = host_root / parent.rel
        return not any((cur := cur / part).is_symlink() for part in include.rel.relative_to(parent.rel).parts)
    return False


def _copy_file(src: str, dst: str, *, follow_symlinks: bool = True) -> str:
    if os.path.lexists(dst) and not os.path.isdir(dst):
        os.unlink(dst)
    return shutil.copy2(src, dst, follow_symlinks=follow_symlinks)


def _check_no_symlinks(root: Path, target: Path) -> None:
    cur = root
    for part in target.relative_to(root).parts:
        cur = cur / part
        if cur.is_symlink():
            raise OSError(errno.ELOOP, "refusing to write through symlink", str(cur))


def _write(root: Path, path: Path, content: str) -> None:
    _check_no_symlinks(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o666)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(content)

"""Replay directories: where they live, what goes in them, and how they are cleaned up.

Every case gets its own Workspace. Nothing is shared between cases, so
cases run in parallel with no locks and in any order. Agent adapters write
their own config into a Workspace; this module owns everything that is not
agent-specific (fixtures, includes, placeholder targets, effect checks).
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from .model import Case, Edit, Host, Read, ReplayPath, Root

CACHE_VARIABLE = "XDG_CACHE_HOME"
RUNS_DIR_NAME = "runs"
LOCK_NAME = ".lock"
PLACEHOLDER_CONTENT = "constare\n"
MAX_SLUG = 48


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

    def resolve(self, p: ReplayPath) -> Path:
        roots = {Root.PROJECT: self.project, Root.HOME: self.home, Root.OUTSIDE: self.outside}
        return roots[p.root] / p.rel

    def render(self, command: str) -> str:
        """Replace the exact tokens `{project}` and `{outside}` with this replay's absolute paths."""
        return command.replace("{project}", str(self.project)).replace("{outside}", str(self.outside))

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
            fcntl.flock(entering, fcntl.LOCK_EX)
            for sibling in self._parent.iterdir():
                if sibling.is_dir():
                    _delete_if_dead(sibling)
            self.directory = Path(tempfile.mkdtemp(prefix="run-", dir=self._parent)).resolve()
            self._lock = os.open(self.directory / LOCK_NAME, os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(self._lock, fcntl.LOCK_EX)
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
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    else:
        shutil.rmtree(invocation, ignore_errors=True)
    finally:
        os.close(lock)


def furnish(ws: Workspace, case: Case, host: Host) -> None:
    """Write what the case needs after the adapter installed the agent's config.

    1. copy each `[replay] include` from the developer's project or home
    2. write each fixture
    3. for read and edit targets that still do not exist, write PLACEHOLDER_CONTENT

    `inspect` refuses a fixture that would replace a file a selected layer
    installs, and `check` returns before this runs. A fixture that reaches
    here is written over the file already in the workspace.
    """
    for include in case.replay.include:
        source = (host.home if include.root is Root.HOME else host.project) / include.rel
        target = ws.resolve(ReplayPath(include.root, include.rel))
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True, symlinks=True)
        else:
            shutil.copy2(source, target)
    for path, content in case.replay.fixtures.items():
        _write(ws.resolve(path), content)
    if isinstance(case.action, Read | Edit):
        target = ws.resolve(case.action.path)
        if not target.exists():
            _write(target, PLACEHOLDER_CONTENT)


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

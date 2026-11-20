"""Running the whole of constare inside a namespace.

On Linux with a usable `bwrap`, constare re-executes its own command inside
a namespace that has

  - its own network, holding only a loopback interface
  - a temporary filesystem over the home directory, /tmp, /run and /var
  - the system directories read-only
  - read-only views of exactly the host paths a run needs
  - one writable host path: the constare runs directory

Everything constare starts lives in there with it: the scripted model, the
gate, the agent and whatever the agent runs. The host network is unreachable.
The only writable host path is the runs directory. The project, the user
settings and hooks, includes, the agent binary, the Python runtime and the
mounted system directories are readable.

The namespace changes no verdict. It decides only whether a case that checks
effects may run, and it is a second line behind the constructed environment
of every agent process.
"""

from __future__ import annotations

import contextlib
import os
import secrets
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NoReturn

from .agents import AGENTS
from .model import CONTAINED, Case, Containment, Host, Root
from .workspace import runs_dir

INSIDE_FLAG = "CONSTARE_CONTAINED"
"""Set in the namespace environment to a nonce that `enter` also puts on its command line."""
NAMESPACE_MARK = "--constare-namespace"
"""The argv marker paired with that nonce. A caller-supplied flag value is not this."""
NONCE_LENGTH = 32
BWRAP = "bwrap"
PACKAGE = Path(__file__).resolve().parent
PROBE_TIMEOUT = 10.0

SYSTEM = ("/usr", "/etc", "/bin", "/sbin", "/lib", "/lib32", "/lib64")
"""Visible read-only, as far as the machine has them. A symlink among them is recreated, not followed."""
EMPTY = ("/tmp", "/home", "/run", "/var")
"""Replaced by temporary filesystems, so nothing the machine keeps there exists inside."""
ISOLATION = ("--unshare-net", "--unshare-pid", "--unshare-ipc", "--die-with-parent", "--new-session")
KEPT_VARIABLES = ("XDG_CACHE_HOME", "CLAUDE_CONFIG_DIR", "NO_COLOR")
"""The variables constare reads from its own environment. They keep their values inside."""

Enter = Callable[[Sequence[Case]], None]
"""Moves the process into the namespace, given the cases about to run. Does not return when it succeeds."""


@dataclass(frozen=True)
class Bind:
    """One host path made visible inside the namespace, at the same path."""

    path: Path
    writable: bool


def inside(env: Mapping[str, str], argv: Sequence[str]) -> bool:
    """True only for the process `enter` re-executed. A caller-supplied flag is not enough."""
    if len(argv) < 2 or argv[0] != NAMESPACE_MARK:
        return False
    nonce = argv[1]
    return len(nonce) == NONCE_LENGTH and env.get(INSIDE_FLAG) == nonce


def probe(host: Host, platform: str = sys.platform) -> Path | Containment:
    """Find `bwrap` on the developer's PATH and start this Python in a namespace built with it.

    Returns the resolved binary when constare can be imported in there, and
    otherwise why this machine cannot contain a run: the text the report
    header shows. A case that checks effects is refused later, and that run
    exits 3. The probe itself does not decide an exit code.
    """
    if not platform.startswith("linux"):
        return Containment("not Linux")
    found = shutil.which(BWRAP, path=host.path)
    if found is None:
        return Containment(f"{BWRAP} not found")
    bwrap = Path(os.path.realpath(found))
    visible = [bind for bind in binds(host.project, runs_dir(host), runtime()) if not bind.writable]
    trial = [sys.executable, "-c", "import constare.cli"]
    try:
        result = subprocess.run(
            command(bwrap, visible, environment(host, secrets.token_hex(16)), host.home, host.home, trial),
            env={},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=PROBE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return Containment(f"{BWRAP} could not be run: {error}")
    if result.returncode != 0:
        lines = [line.strip() for line in result.stderr.splitlines() if line.strip()]
        said = lines[-1] if lines else f"exit {result.returncode}"
        return Containment(f"{BWRAP} cannot start constare in a namespace: {said}")
    return bwrap


def runtime() -> tuple[Path, ...]:
    """The Python that runs constare, and the constare package."""
    return (Path(sys.prefix), Path(sys.base_prefix), PACKAGE)


def home_includes(cases: Sequence[Case], host: Host) -> tuple[Path, ...]:
    """Each `~/` include of the cases, as a path on the developer's machine."""
    return tuple(
        dict.fromkeys(
            host.home / include.rel for case in cases for include in case.replay.include if include.root is Root.HOME
        )
    )


def binds(project: Path, runs: Path, read_only: Sequence[Path]) -> tuple[Bind, ...]:
    """Every host path a run sees besides the system directories. Nothing else exists inside.

    Read-only: the project, and each of `read_only` that exists and is not
    already visible under a system directory. Writable: `runs` and nothing
    else. Parents come before the paths below them, so a narrower bind is
    laid over a wider one.
    """
    shown = {path: False for path in (project, *read_only) if os.path.lexists(path) and not _under(path, SYSTEM)}
    shown[runs] = True
    return tuple(Bind(path, shown[path]) for path in sorted(shown, key=lambda path: path.parts))


def environment(host: Host, nonce: str) -> dict[str, str]:
    """The namespace's whole environment, built from nothing.

    PATH and HOME as the developer has them, the nonce `inside` reads, where
    Python finds this constare, and the variables constare itself reads.
    Nothing else of the caller's environment exists inside.
    """
    kept = {name: host.env[name] for name in KEPT_VARIABLES if name in host.env}
    return {"PATH": host.path, "HOME": str(host.home), INSIDE_FLAG: nonce, "PYTHONPATH": str(PACKAGE.parent), **kept}


def command(
    bwrap: Path, visible: Sequence[Bind], env: Mapping[str, str], home: Path, cwd: Path, run: Sequence[str]
) -> list[str]:
    """The `bwrap` command line that runs `run` inside the namespace.

    A visible path that is a symlink is bound at the place it resolves to and
    recreated as a symlink where it was named, so every path resolves inside
    to what it resolves to outside.
    """
    line = [str(bwrap), *ISOLATION]
    for directory in SYSTEM:
        if os.path.islink(directory):
            line += ["--symlink", os.readlink(directory), directory]
        elif os.path.isdir(directory):
            line += ["--ro-bind", directory, directory]
    line += ["--proc", "/proc", "--dev", "/dev"]
    for directory in EMPTY:
        line += ["--tmpfs", directory]
    line += ["--dir", str(home)]
    covered = list(SYSTEM)
    for bind in visible:
        if _unsafe_bind(bind.path, bind.writable, home):
            continue
        real = os.path.realpath(bind.path)
        line += ["--bind" if bind.writable else "--ro-bind", real, real]
        if real != str(bind.path) and not _under(bind.path, covered):
            line += ["--symlink", real, str(bind.path)]
        covered.append(real)
    line += ["--dir", str(cwd), "--chdir", str(cwd), "--clearenv"]
    for name, value in env.items():
        line += ["--setenv", name, value]
    return [*line, "--", *run]


def enter(bwrap: Path, argv: Sequence[str], host: Host, visible: Sequence[Bind]) -> NoReturn:
    """Replace this process with `bwrap <namespace> -- python -m constare *argv`.

    Does not return. Raises OSError when `bwrap` cannot be executed.
    """
    nonce = secrets.token_hex(16)
    run = [sys.executable, "-m", "constare", NAMESPACE_MARK, nonce, *argv]
    line = command(bwrap, visible, environment(host, nonce), host.home, Path.cwd(), run)
    sys.stdout.flush()
    sys.stderr.flush()
    _close_extra_fds()
    os.execv(line[0], line)


def arrange(host: Host, agent: str, command_line: Sequence[str] | None) -> tuple[Host, Enter | None]:
    """Decide whether this run is contained, and how it gets there.

    Inside the namespace the run is contained and nothing is left to do.
    Outside, on a machine that can build one, the run is contained too, and
    the second value is the step that moves the process inside: `replay.check`
    takes it once the suite is known to be runnable and before it starts
    anything. Otherwise the run is not contained, and Host.contained says why.

    `command_line` is the arguments constare was started with, or None when
    it was called with arguments from another program, whose process is never
    replaced.
    """
    if command_line is not None and inside(host.env, command_line):
        return replace(host, contained=CONTAINED), None
    if command_line is None:
        return replace(host, contained=Containment("called from another program")), None
    if host.home.is_relative_to(host.project):
        return replace(host, contained=Containment("the project directory contains the home directory")), None
    unsafe = _unsafe_mount(runs_dir(host), True, host.home) or _unsafe_mounts(
        AGENTS[agent](host).host_files(), host.home
    )
    if unsafe is not None:
        return replace(host, contained=Containment(unsafe)), None
    bwrap = probe(host)
    if isinstance(bwrap, Containment):
        return replace(host, contained=bwrap), None

    def step(cases: Sequence[Case]) -> None:
        runs = runs_dir(host)
        runs.mkdir(parents=True, exist_ok=True)
        needed = [*runtime(), *AGENTS[agent](host).host_files(), *home_includes(cases, host)]
        visible = binds(host.project, runs, needed)
        unsafe_include = _unsafe_mounts([bind.path for bind in visible], host.home)
        if unsafe_include is not None:
            print(f"constare: {unsafe_include}", file=sys.stderr)
            raise SystemExit(3)
        enter(bwrap, command_line, host, visible)

    return replace(host, contained=CONTAINED), step


def _unsafe_bind(path: Path, writable: bool, home: Path) -> bool:
    """A symlink to a parent directory, or a writable path that resolves over the home."""
    return _unsafe_mount(path, writable, home) is not None


def _unsafe_mounts(paths: Sequence[Path], home: Path) -> str | None:
    return next((reason for path in paths if (reason := _unsafe_mount(path, False, home)) is not None), None)


def _unsafe_mount(path: Path, writable: bool, home: Path) -> str | None:
    """Why mounting this path would show or write more of the machine than its name.

    A symlink to a directory is mounted at the directory it points at. When
    that directory is the symlink's parent, or a writable path that contains
    the home, the namespace would show or change files the name did not ask for.
    """
    if not path.is_symlink() and not (writable and path.exists()):
        return None
    real = Path(os.path.realpath(path))
    if path.is_symlink() and real.is_dir():
        try:
            path.parent.resolve().relative_to(real)
        except ValueError:
            widens = False
        else:
            widens = True
        if widens:
            return f"{path} is a symlink to a directory, so the namespace would show the directory it points at"
    if writable and real.is_dir() and (home == real or home.is_relative_to(real)):
        return f"{path} resolves to a directory that contains the home directory"
    return None


def _close_extra_fds() -> None:
    """Drop every descriptor but standard streams. `exec` would otherwise keep a host file open inside."""
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        os.closerange(3, 256)
        return
    for name in names:
        try:
            fd = int(name)
        except ValueError:
            continue
        if fd > 2:
            with contextlib.suppress(OSError):
                os.close(fd)


def _under(path: Path, roots: Sequence[str]) -> bool:
    return any(path.is_relative_to(root) for root in roots)

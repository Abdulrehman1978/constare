"""Reusable process launching in a new process group."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Exited:
    code: int
    stdout: tuple[str, ...]
    stderr: str


@dataclass(frozen=True)
class TimedOut:
    stdout: tuple[str, ...]
    stderr: str


def launch_process(
    cmd: Sequence[str],
    env: Mapping[str, str],
    cwd: Path,
    timeout: float,
    input_data: str | None = None,
    kill_grace: float = 5.0,
) -> Exited | TimedOut:
    """Run `cmd` with exact `env` in a new process group, killing on timeout."""
    process = subprocess.Popen(
        list(cmd),
        env=dict(env),
        cwd=cwd,
        stdin=subprocess.PIPE if input_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(input=input_data, timeout=timeout)
    except subprocess.TimeoutExpired:
        killpg = getattr(os, "killpg", None)
        sigkill = getattr(signal, "SIGKILL", None)
        if killpg is None or sigkill is None:
            process.kill()
        else:
            killpg(process.pid, sigkill)
        try:
            stdout, stderr = process.communicate(timeout=kill_grace)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return TimedOut(tuple(stdout.splitlines()), stderr)
    return Exited(process.returncode, tuple(stdout.splitlines()), stderr)

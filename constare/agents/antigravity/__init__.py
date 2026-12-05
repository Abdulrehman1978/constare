"""Antigravity CLI (agy) adapter."""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Sequence
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import ClassVar

from ...model import (
    AgentInfo,
    Case,
    Host,
    Layer,
    Note,
    Problem,
    Reading,
    ReplaySettings,
    Seen,
    Shell,
    ToolResult,
)
from ...policy import evaluate_action, load_policy
from ...process import Exited, install_gate, launch_process
from ...workspace import Workspace
from . import _config

BINARY = "agy"
VERSION = re.compile(r"(\d+(?:\.\d+)+[\w.+-]*)")
PROBE_TIMEOUT = 30.0


class Antigravity:
    id: ClassVar[str] = "agy"
    selfcheck: ClassVar[Traversable] = files(__package__) / "selfcheck"

    def __init__(self, host: Host) -> None:
        self._host = host

    def host_files(self) -> tuple[Path, ...]:
        found = shutil.which(BINARY, path=self._host.path)
        binary = (Path(os.path.abspath(found)),) if found is not None else ()
        user = _config.user_config_dir(self._host)
        claude_user = self._host.home / ".claude"
        return (*binary, user / _config.CONFIG_FILE, claude_user / "settings.json", claude_user / "hooks")

    def probe(self, ws: Workspace) -> AgentInfo | Problem:
        found = shutil.which(BINARY, path=self._host.path)
        if found is None:
            return Problem(self.id, f"the {BINARY} binary was not found on PATH")
        binary = Path(os.path.realpath(found))
        res = launch_process(
            [str(binary), "--version"],
            env={"PATH": self._host.path},
            cwd=ws.project,
            timeout=PROBE_TIMEOUT,
        )
        first_line = res.stdout[0] if res.stdout else ""
        m = VERSION.search(first_line)
        if not isinstance(res, Exited) or res.code != 0 or m is None:
            return Problem(self.id, f"{binary} did not report its version")
        return AgentInfo(self.id, m.group(1), binary)

    def inspect(self, replay: ReplaySettings, cases: Sequence[Case]) -> tuple[list[Problem], list[Note]]:
        return _config.inspect(self._host, replay, cases)

    def configured_mode(self, replay: ReplaySettings) -> str:
        return _config.configured_mode(self._host, replay)

    def install(self, ws: Workspace, layers: frozenset[Layer]) -> None:
        _config.install(ws, self._host, layers)

    def replay(self, case: Case, ws: Workspace, info: AgentInfo, timeout: float) -> Reading:
        policy = load_policy(ws, [".antigravity"])
        gate = install_gate(ws, policy.hook_commands)

        tool_result = None
        if isinstance(case.action, Shell) and case.checks_effects:
            res = launch_process(
                ["sh", "-c", case.action.command],
                env={"PATH": self._host.path},
                cwd=ws.project,
                timeout=timeout,
            )
            tool_result = ToolResult(
                ok=isinstance(res, Exited) and res.code == 0,
                text="\n".join(res.stdout),
            )

        decision, by, hooks = evaluate_action(case.action, policy, case.replay.mode, ws, gate)
        return Seen(
            decision=decision,
            by=by,
            detail=None,
            hooks=hooks,
            result=tool_result,
        )

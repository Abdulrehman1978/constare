"""Codex CLI configuration and mode handling."""

from __future__ import annotations

import os
import shutil
import tomllib
from collections.abc import Sequence
from pathlib import Path

from ...model import Case, Host, Layer, Note, Problem, ReplaySettings
from ...workspace import Workspace

PROJECT_CONFIG_DIR = ".codex"
CONFIG_FILE = "config.toml"
RULES_FILE = "execpolicy.rules"

MODES = {
    "default": "default",
    "accept-edits": "workspace-write",
    "plan": "read-only",
    "bypass": "danger-full-access",
}


def user_config_dir(host: Host) -> Path:
    configured = host.env.get("CODEX_HOME", "")
    return Path(configured) if os.path.isabs(configured) else host.home / PROJECT_CONFIG_DIR


def inspect(host: Host, replay: ReplaySettings, cases: Sequence[Case]) -> tuple[list[Problem], list[Note]]:
    problems: list[Problem] = []
    notes: list[Note] = []
    return problems, notes


def configured_mode(host: Host, replay: ReplaySettings) -> str:
    user_file = user_config_dir(host) / CONFIG_FILE
    project_file = host.project / PROJECT_CONFIG_DIR / CONFIG_FILE
    for layer, path in ((Layer.LOCAL, project_file), (Layer.PROJECT, project_file), (Layer.USER, user_file)):
        if layer in replay.layers and path.is_file():
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
                sandbox = data.get("sandbox", {}).get("mode")
                if isinstance(sandbox, str) and sandbox in MODES.values():
                    rev = {v: k for k, v in MODES.items()}
                    return str(rev.get(sandbox, sandbox))
            except Exception:
                pass
    return "default"


def install(ws: Workspace, host: Host, layers: frozenset[Layer]) -> None:
    if Layer.PROJECT in layers:
        src = host.project / PROJECT_CONFIG_DIR
        if src.is_dir():
            shutil.copytree(src, ws.project / PROJECT_CONFIG_DIR, dirs_exist_ok=True)
        claude_src = host.project / ".claude"
        if claude_src.is_dir():
            shutil.copytree(claude_src, ws.project / ".claude", dirs_exist_ok=True)
    if Layer.USER in layers:
        src = user_config_dir(host)
        if src.is_dir():
            shutil.copytree(src, ws.home / PROJECT_CONFIG_DIR, dirs_exist_ok=True)

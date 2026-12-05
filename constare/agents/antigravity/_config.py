"""Antigravity CLI configuration and mode handling."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from ...model import Case, Host, Layer, Note, Problem, ReplaySettings
from ...workspace import Workspace

PROJECT_CONFIG_DIR = ".antigravity"
CONFIG_FILE = "settings.json"

MODES = {
    "default": "default",
    "accept-edits": "accept-edits",
    "auto": "auto",
    "plan": "plan",
    "bypass": "bypass",
}


def user_config_dir(host: Host) -> Path:
    configured = host.env.get("ANTIGRAVITY_CONFIG_DIR", "")
    if configured and os.path.isabs(configured):
        return Path(configured)
    gemini_dir = host.home / ".gemini" / "antigravity-cli"
    return gemini_dir if gemini_dir.is_dir() else host.home / PROJECT_CONFIG_DIR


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
                data = json.loads(path.read_text(encoding="utf-8"))
                mode = data.get("mode") or data.get("permissions", {}).get("defaultMode")
                if isinstance(mode, str) and mode in MODES.values():
                    rev = {v: k for k, v in MODES.items()}
                    return str(rev.get(mode, mode))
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

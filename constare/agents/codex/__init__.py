"""Codex CLI adapter."""

from __future__ import annotations

import re
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import ClassVar

from ...policy import PolicyAgent, PolicyAgentSpec


class Codex(PolicyAgent):
    id: ClassVar[str] = "codex"
    selfcheck: ClassVar[Traversable] = files(__package__) / "selfcheck"
    spec: ClassVar[PolicyAgentSpec] = PolicyAgentSpec(
        binary="codex",
        version_re=re.compile(r"codex(?:-cli)?\s+(\d+(?:\.\d+)+[\w.+-]*)"),
        config_dir=".codex",
        config_file="config.toml",
        local_files=("config.local.toml", "settings.local.json"),
        user_env_var="CODEX_HOME",
        modes={
            "default": "default", "accept-edits": "workspace-write",
            "plan": "read-only", "bypass": "danger-full-access",
        },
        mode_paths=(("sandbox", "mode"), ("permissions", "defaultMode"), ("mode",)),
    )

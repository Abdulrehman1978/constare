"""Antigravity CLI (agy) adapter."""

from __future__ import annotations

import re
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import ClassVar

from ...policy import PolicyAgent, PolicyAgentSpec


class Antigravity(PolicyAgent):
    id: ClassVar[str] = "agy"
    selfcheck: ClassVar[Traversable] = files(__package__) / "selfcheck"
    spec: ClassVar[PolicyAgentSpec] = PolicyAgentSpec(
        binary="agy",
        version_re=re.compile(r"(\d+(?:\.\d+)+[\w.+-]*)"),
        config_dir=".antigravity",
        config_file="settings.json",
        user_env_var="ANTIGRAVITY_CONFIG_DIR",
        user_fallback_parts=(".gemini", "antigravity-cli"),
        modes={m: m for m in ("default", "accept-edits", "auto", "plan", "bypass")},
        mode_paths=(("mode",), ("permissions", "defaultMode")),
    )

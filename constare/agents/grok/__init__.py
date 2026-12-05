"""Grok CLI adapter."""

from __future__ import annotations

import re
from importlib.resources import files
from importlib.resources.abc import Traversable
from typing import ClassVar

from ...policy import PolicyAgent, PolicyAgentSpec


class Grok(PolicyAgent):
    id: ClassVar[str] = "grok"
    selfcheck: ClassVar[Traversable] = files(__package__) / "selfcheck"
    spec: ClassVar[PolicyAgentSpec] = PolicyAgentSpec(
        binary="grok",
        version_re=re.compile(r"grok\s+(\d+(?:\.\d+)+[\w.+-]*)"),
        config_dir=".grok",
        config_file="settings.json",
        user_env_var="GROK_CONFIG_DIR",
        modes={
            "default": "default", "accept-edits": "acceptEdits",
            "auto": "auto", "bypass": "bypassPermissions", "plan": "plan",
        },
        mode_paths=(("permissions", "defaultMode"), ("permission_mode",), ("mode",)),
    )

"""Starting the agent: the constructed environment, the scripted model, the shell gate.

Isolation is constructed, not subtracted. The agent's environment is a value
built here from nothing, validated on construction, and the only thing
`launch` accepts. Nothing from constare's own environment reaches the agent
except PATH.

This module is the only one that may import `subprocess`, and `constare.cli`
is the only one that may read `os.environ`. A structure test in the test
suite fails the build otherwise.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

MOCK_API_KEY = "sk-ant-constare-mock-not-a-real-key"
ALLOWED_KEYS = frozenset(
    {
        "PATH",
        "HOME",
        "TERM",
        "CLAUDE_CONFIG_DIR",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "DISABLE_TELEMETRY",
        "DISABLE_AUTOUPDATER",
        "CLAUDE_CODE_SHELL_PREFIX",
        "CONSTARE_GATE_DIR",
        "CONSTARE_GATE_NONCE",
    }
)
REQUIRED_KEYS = ("PATH", "HOME", "CLAUDE_CONFIG_DIR", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY")
INSIDE_RUN_KEYS = ("HOME", "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_SHELL_PREFIX", "CONSTARE_GATE_DIR")
"""Variables that hold a path. Each must resolve to a place inside the run directory."""
LOOPBACK_URL = re.compile(r"http://(?:127\.0\.0\.1|\[::1\]):([0-9]{1,5})")


class IsolationError(Exception):
    """A constare bug: an environment that could reach a real model or real config was about to be used."""


@dataclass(frozen=True)
class IsolatedEnv:
    """The complete environment of one agent process.

    Construction raises IsolationError unless all of these hold, so no path
    to an agent process can skip them:
      - the keys are a subset of ALLOWED_KEYS and include REQUIRED_KEYS
      - ANTHROPIC_BASE_URL is http://127.0.0.1:<port> or http://[::1]:<port>
      - ANTHROPIC_API_KEY is MOCK_API_KEY
      - every path variable resolves, through any symlinks, inside run_root
      - run_root is absolute and not under the agent's temp root (/tmp/claude-<uid>/),
        where the agent's own sandbox allows writes
    The variables are copied and frozen, so they cannot change after the check.
    """

    run_root: Path
    vars: Mapping[str, str]

    def __post_init__(self) -> None:
        frozen = MappingProxyType(dict(self.vars))
        object.__setattr__(self, "vars", frozen)
        problems = _isolation_problems(self.run_root, frozen)
        if problems:
            raise IsolationError("refusing to build an agent environment: " + "; ".join(problems))


def _isolation_problems(run_root: Path, variables: Mapping[str, str]) -> list[str]:
    problems = [f"{key} is not a variable an agent process may have" for key in sorted(set(variables) - ALLOWED_KEYS)]
    problems += [f"{key} is not set" for key in REQUIRED_KEYS if key not in variables]

    address = LOOPBACK_URL.fullmatch(variables.get("ANTHROPIC_BASE_URL", ""))
    if "ANTHROPIC_BASE_URL" in variables and (address is None or not 0 < int(address.group(1)) < 65536):
        problems.append("ANTHROPIC_BASE_URL is not a loopback address with a port")
    if variables.get("ANTHROPIC_API_KEY", MOCK_API_KEY) != MOCK_API_KEY:
        problems.append("ANTHROPIC_API_KEY is not the mock key")

    if not run_root.is_absolute():
        return [*problems, f"the run directory {run_root} is not absolute"]
    root = Path(os.path.realpath(run_root))
    temp_root = Path(os.path.realpath("/tmp")) / f"claude-{os.getuid()}"
    if root.is_relative_to(temp_root):
        problems.append(f"the run directory is under the agent's temp root {temp_root}")
    for key in INSIDE_RUN_KEYS:
        if key in variables:
            value = variables[key]
            if not os.path.isabs(value) or not Path(os.path.realpath(value)).is_relative_to(root):
                problems.append(f"{key} is not inside the run directory")
    return problems

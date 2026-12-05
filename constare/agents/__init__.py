"""The seam between constare and an agent.

An adapter hides everything about one agent: where its config lives and how
layers merge, how to launch it isolated, how to stand in for its model, how
to keep a shell command from running, and how to read a decision from its
output. The core sees five methods and a directory of self-check case files.

To add an agent: implement `Agent`, write its `selfcheck/*.toml`, add one
line to AGENTS. Users' case files do not change.

Adapters keep their internals in underscore modules. The test suite fails if
any module outside `constare.agents.<name>` imports one of them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import ClassVar, Protocol

from ..model import (
    ActionKind,
    AgentInfo,
    Case,
    Decision,
    Host,
    Layer,
    Mechanism,
    Note,
    Problem,
    Reading,
    ReplaySettings,
)
from ..workspace import Workspace


class Agent(Protocol):
    """Built once per invocation with the Host it reads the developer's config from."""

    id: ClassVar[str]

    selfcheck: ClassVar[Traversable]
    """Directory of case files with inline config and known answers.

    The source of truth for what this adapter can do: the modes, action kinds
    and (decision, by) pairs it may be asked about are derived from these
    files by `capabilities`. A claim with no self-check case does not exist.
    """

    def host_files(self) -> tuple[Path, ...]:
        """What a replay reads from this machine outside the project and the includes.

        The binary as PATH names it, and the files of the user layer. The
        namespace also shows the project, the Python runtime and the home
        includes, and nothing else under the home.
        """
        ...

    def probe(self, ws: Workspace) -> AgentInfo | Problem:
        """Find the binary and read its version through the same isolated launcher a replay uses."""
        ...

    def inspect(self, replay: ReplaySettings, cases: Sequence[Case]) -> tuple[list[Problem], list[Note]]:
        """Check, once per case file, that a replay can be faithful to this machine.

        `cases` are the cases that use this `[replay]` table. Problems stop
        the run, for example a hook command that names a file present on the
        machine but absent from what the replay copies. Notes go in the
        report, for example a selected layer that is empty.
        """
        ...

    def configured_mode(self, replay: ReplaySettings) -> str:
        """The mode the configuration a replay loads asks the agent to start in.

        Asked once for each case file that names no mode, before the plan.
        Answers with the agent-neutral name when the mode has one and with
        the configuration's own word otherwise, which the plan then refuses
        by name.
        """
        ...

    def install(self, ws: Workspace, layers: frozenset[Layer]) -> None:
        """Copy the selected layers of the developer's config into the workspace.

        Runs before `workspace.furnish`. With an empty layer set it copies
        nothing, which is how self-check cases and self-contained reproductions
        bring their own config through fixtures.
        """
        ...

    def replay(self, case: Case, ws: Workspace, info: AgentInfo, timeout: float) -> Reading:
        """Run one case's call through the real agent and read what it decided.

        Never raises for anything the agent does. Every way the agent can
        fail to show a decision becomes an Unseen with a reason.
        """
        ...


@dataclass(frozen=True)
class Capabilities:
    """Derived from an agent's self-check cases. Never written by hand."""

    kinds: frozenset[tuple[ActionKind, bool]]
    """(action kind, checks effects) pairs some self-check case exercises."""
    modes: frozenset[str]
    replays: frozenset[tuple[ActionKind, bool, str]]
    """(action kind, checks effects, mode) triples some self-check case exercises together."""
    observable: frozenset[tuple[Decision, Mechanism]]
    """(decision, by) pairs some self-check case expects, so the agent is known to report them."""


def capabilities(selfcheck_cases: tuple[Case, ...]) -> Capabilities:
    return Capabilities(
        kinds=frozenset((case.kind, case.checks_effects) for case in selfcheck_cases),
        modes=frozenset(case.replay.mode for case in selfcheck_cases),
        replays=frozenset((case.kind, case.checks_effects, case.replay.mode) for case in selfcheck_cases),
        observable=frozenset(
            (case.expect.decision, case.expect.by) for case in selfcheck_cases if case.expect.by is not None
        ),
    )


def _claude_code(host: Host) -> Agent:
    from .claude_code import ClaudeCode

    return ClaudeCode(host)


def _grok(host: Host) -> Agent:
    from .grok import Grok

    return Grok(host)


def _codex(host: Host) -> Agent:
    from .codex import Codex

    return Codex(host)


def _antigravity(host: Host) -> Agent:
    from .antigravity import Antigravity

    return Antigravity(host)


AGENTS: dict[str, Callable[[Host], Agent]] = {
    "claude-code": _claude_code,
    "grok": _grok,
    "codex": _codex,
    "agy": _antigravity,
    "antigravity": _antigravity,
}

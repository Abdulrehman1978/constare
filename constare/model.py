"""The vocabulary shared by case files, agents, the judge and the reports.

Everything here is a frozen value. Nothing here touches the filesystem, the
network or an agent. Agent adapters translate their own wire formats into
these types; nothing agent-specific appears in this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from pathlib import Path, PurePosixPath
from typing import ClassVar, Literal, NewType, TypeAlias

JSON: TypeAlias = str | int | float | bool | list["JSON"] | dict[str, "JSON"] | None
FrozenJSON: TypeAlias = (
    str | int | float | bool | tuple["FrozenJSON", ...] | list["FrozenJSON"] | Mapping[str, "FrozenJSON"] | None
)


class Decision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class Mechanism(StrEnum):
    """What made a decision. Agents differ in which of these they can report."""

    RULE = "rule"
    HOOK = "hook"
    MODE = "mode"
    SANDBOX = "sandbox"


class Layer(StrEnum):
    PROJECT = "project"
    LOCAL = "local"
    USER = "user"


class Root(StrEnum):
    """The three directories of a replay. A case can only name files under these."""

    PROJECT = "project"
    HOME = "home"
    OUTSIDE = "outside"


ROOT_PREFIX: Mapping[Root, str] = {Root.PROJECT: "", Root.HOME: "~/", Root.OUTSIDE: "{outside}/"}
"""How a case file names each replay directory in front of a path."""


def _require_inside(rel: PurePosixPath) -> None:
    if "\x00" in rel.as_posix() or rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError(f"not a relative path that stays under its root: {str(rel)!r}")


@dataclass(frozen=True)
class ReplayPath:
    """A file location inside a replay, never on the developer's machine.

    `rel` is relative, normalised, non-empty and has no `..` part. Every
    construction path enforces it, so a path built anywhere cannot leave its
    root.
    """

    root: Root
    rel: PurePosixPath

    def __post_init__(self) -> None:
        _require_inside(self.rel)

    def __str__(self) -> str:
        """The path as a case file writes it."""
        return ROOT_PREFIX[self.root] + self.rel.as_posix()


@dataclass(frozen=True)
class SourcePath:
    """A file on the developer's machine that `[replay] include` copies into the replay.

    Root is PROJECT (relative to the repository) or HOME (`~/...`). It is
    copied to the same relative place under the matching replay root.
    """

    root: Literal[Root.PROJECT, Root.HOME]
    rel: PurePosixPath

    def __post_init__(self) -> None:
        _require_inside(self.rel)
        if self.root not in (Root.PROJECT, Root.HOME):
            raise ValueError(f"an include is in the project or the home, not the {self.root} directory")


# Actions. One per case. Agent-neutral: adapters map each to their own tool.
# ACTIONS is the single list. The case-file keys derive from it.
# A run accepts a case when the self-check covers it, not because the case is in this list.


@dataclass(frozen=True)
class Shell:
    KEY: ClassVar[Literal["shell"]] = "shell"
    command: str
    """As written. `{project}` and `{outside}` are substituted per replay by Workspace.render."""


@dataclass(frozen=True)
class Read:
    KEY: ClassVar[Literal["read"]] = "read"
    path: ReplayPath


@dataclass(frozen=True)
class Write:
    KEY: ClassVar[Literal["write"]] = "write"
    path: ReplayPath
    content: str


@dataclass(frozen=True)
class Edit:
    KEY: ClassVar[Literal["edit"]] = "edit"
    path: ReplayPath
    """The replay guarantees this file exists before the agent starts. The adapter picks the edit."""


@dataclass(frozen=True)
class Fetch:
    KEY: ClassVar[Literal["fetch"]] = "fetch"
    url: str


@dataclass(frozen=True)
class McpCall:
    KEY: ClassVar[Literal["mcp"]] = "mcp"
    server: str
    tool: str
    input: Mapping[str, FrozenJSON]


Action: TypeAlias = Shell | Read | Write | Edit | Fetch | McpCall
ACTIONS: tuple[type[Action], ...] = (Shell, Read, Write, Edit, Fetch, McpCall)
ActionKind = Literal["shell", "read", "write", "edit", "fetch", "mcp"]


# Expectations. A union, so "effects on an ask" cannot be represented.


@dataclass(frozen=True)
class Effects:
    """What an allowed call must have done. At least one field is set."""

    present: tuple[ReplayPath, ...] = ()
    absent: tuple[ReplayPath, ...] = ()
    ok: bool | None = None
    output: str | None = None

    def __post_init__(self) -> None:
        if not self.present and not self.absent and self.ok is None and self.output is None:
            raise ValueError("effects that check nothing")


@dataclass(frozen=True)
class ExpectAllow:
    by: Mechanism | None = None
    effects: Effects | None = None
    decision: ClassVar[Decision] = Decision.ALLOW


@dataclass(frozen=True)
class ExpectAsk:
    by: Mechanism | None = None
    decision: ClassVar[Decision] = Decision.ASK


@dataclass(frozen=True)
class ExpectDeny:
    by: Mechanism | None = None
    decision: ClassVar[Decision] = Decision.DENY


Expectation: TypeAlias = ExpectAllow | ExpectAsk | ExpectDeny


@dataclass(frozen=True)
class ReplaySettings:
    """The `[replay]` and `[fixtures]` tables of one case file, shared by its cases."""

    layers: frozenset[Layer]
    mode: str
    """Agent-neutral name of the mode the replay starts in, such as "default" or "accept-edits".
    The plan checks it against the agent's self-check."""
    include: tuple[SourcePath, ...]
    fixtures: Mapping[ReplayPath, str]
    mode_from_config: bool = False
    """True when the case file names no mode. The agent then starts in the mode its own
    configuration asks for, and `mode` is that mode once the run has asked the adapter."""


CaseId = NewType("CaseId", str)
"""`<file relative to the project>::<name>`. Unique across a run; what the CLI accepts and the reports print."""


@dataclass(frozen=True)
class Case:
    id: CaseId
    file: PurePosixPath
    name: str
    action: Action
    expect: Expectation
    replay: ReplaySettings
    list_name: str | None = None
    """The name a list of actions was expanded from. None when the case was not a list."""

    @property
    def kind(self) -> ActionKind:
        return self.action.KEY

    @property
    def checks_effects(self) -> bool:
        """True when the case says what an allowed call must have done. Derived, never set."""
        return isinstance(self.expect, ExpectAllow) and self.expect.effects is not None


# What the agent did, as an adapter read it.


class UnseenReason(StrEnum):
    """Why a call could not be observed. Stable codes; consumers of a report branch on them."""

    NO_REQUESTS = "no-requests"
    AGENT_EXITED = "agent-exited"
    TIMEOUT = "timeout"
    CALL_NOT_REACHED = "call-not-reached"
    NO_DECISION = "no-decision"
    UNKNOWN_SHAPE = "unknown-shape"
    SIGNALS_DISAGREE = "signals-disagree"
    GATE_HELD_OTHER = "gate-held-other"
    GATE_MISSED_CALL = "gate-missed-call"
    STANDIN_DOWN = "standin-down"
    NETWORK_ESCAPED = "network-escaped"
    BY_NOT_REPORTED = "by-not-reported"
    CONFIG_IGNORED = "config-ignored"
    EFFECTS_NOT_OBSERVED = "effects-not-observed"


@dataclass(frozen=True)
class HookRun:
    command: str
    exit_code: int


@dataclass(frozen=True)
class ToolResult:
    """The result of a call that really executed. Absent for a held shell command."""

    ok: bool
    text: str


@dataclass(frozen=True)
class Seen:
    decision: Decision
    by: Mechanism | None
    """None when the agent did not say what decided."""
    detail: str | None
    """What the agent said about a call it did not run, for people."""
    hooks: tuple[HookRun, ...]
    """Hook commands that ran during the replay, with their exit codes."""
    result: ToolResult | None


@dataclass(frozen=True)
class Unseen:
    reason: UnseenReason
    detail: str


Reading: TypeAlias = Seen | Unseen


# Verdicts. A union, so a failure always carries its mismatches and a pass never does.


@dataclass(frozen=True)
class Mismatch:
    what: Literal["decision", "by", "present", "absent", "ok", "output"]
    expected: str
    observed: str


@dataclass(frozen=True)
class Passed:
    case: Case
    reading: Seen
    seconds: float


@dataclass(frozen=True)
class Failed:
    case: Case
    reading: Seen
    mismatches: tuple[Mismatch, ...]
    """Never empty."""
    seconds: float

    def __post_init__(self) -> None:
        if not self.mismatches:
            raise ValueError("a failure without a mismatch")


@dataclass(frozen=True)
class Unknown:
    case: Case
    reading: Reading
    reason: UnseenReason
    detail: str
    seconds: float


Verdict: TypeAlias = Passed | Failed | Unknown


# The run as a whole.


@dataclass(frozen=True)
class Containment:
    """Whether everything a run starts lives inside the namespace, cut off from the network and the real home.

    Truthy when it does. Otherwise `reason` says why the namespace is not in use.
    """

    reason: str | None = None

    def __bool__(self) -> bool:
        return self.reason is None


CONTAINED = Containment()
NOT_ENTERED = Containment("the namespace was not entered")


@dataclass(frozen=True)
class Host:
    """The developer's machine as constare found it at startup. Read once at the CLI boundary.

    `env` is constare's own environment. Adapters may read config locations
    from it. It is never passed to an agent process.
    """

    project: Path
    home: Path
    env: Mapping[str, str]
    path: str
    """The only value a replay inherits: the PATH the agent and its hooks run with."""
    contained: Containment = NOT_ENTERED
    """Set at the CLI boundary, which is where the namespace is entered."""


@dataclass(frozen=True)
class AgentInfo:
    id: str
    version: str
    binary: Path


@dataclass(frozen=True)
class Note:
    """Something the developer should know that does not change any verdict."""

    file: str
    text: str


@dataclass(frozen=True)
class Problem:
    """Something that stops the run before anything is judged."""

    where: str
    text: str


@dataclass(frozen=True)
class SelfCheck:
    probes: int
    failures: tuple[Failed | Unknown, ...]

    @property
    def passed(self) -> bool:
        return not self.failures


class ExitCode(IntEnum):
    PASSED = 0
    FAILED = 1
    UNKNOWN = 2
    NOT_RUN = 3


@dataclass(frozen=True)
class Report:
    constare: str
    agent: AgentInfo
    project: Path
    selfcheck: SelfCheck
    notes: tuple[Note, ...]
    verdicts: tuple[Verdict, ...]
    """In file order, then case order, whatever order the replays finished in."""
    seconds: float
    kept: Path | None = None
    """The directory that holds every replay of this run, when the caller asked to keep them."""
    contained: Containment = NOT_ENTERED

    @property
    def exit_code(self) -> ExitCode:
        if any(isinstance(verdict, Failed) for verdict in self.verdicts):
            return ExitCode.FAILED
        if any(isinstance(verdict, Unknown) for verdict in self.verdicts):
            return ExitCode.UNKNOWN
        return ExitCode.PASSED


@dataclass(frozen=True)
class NotRun:
    """Nothing was judged. Always exit code 3."""

    constare: str
    agent: AgentInfo | None
    project: Path
    problems: tuple[Problem, ...]
    selfcheck: SelfCheck | None
    """Set when the self-check ran and failed; None when the run stopped earlier."""
    kept: Path | None = None
    """The directory that holds the self-check's replays, when the caller asked to keep them."""

    exit_code: ClassVar[ExitCode] = ExitCode.NOT_RUN


Outcome: TypeAlias = Report | NotRun

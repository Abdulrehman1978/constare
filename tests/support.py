"""Builders shared by the tests."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from constare.agents.claude_code._process import Exited, GateRecord, RequestLog, TimedOut, ToolCall
from constare.agents.claude_code._signals import RunFacts
from constare.casefile import parse_file
from constare.model import Case, Host


def host(tmp_path: Path, env: Mapping[str, str] | None = None) -> Host:
    """A developer's machine made of two temporary directories and a cache directory."""
    project, home = tmp_path / "project", tmp_path / "home"
    project.mkdir(exist_ok=True)
    home.mkdir(exist_ok=True)
    return Host(
        project=project,
        home=home,
        env={"XDG_CACHE_HOME": str(tmp_path / "cache")} if env is None else env,
        path="/usr/local/bin:/usr/bin:/bin",
    )


def cases(text: str, file: str = "constare/cases.toml") -> tuple[Case, ...]:
    parsed = parse_file(text, PurePosixPath(file))
    assert isinstance(parsed, tuple), parsed
    return parsed


def case(text: str, file: str = "constare/cases.toml") -> Case:
    (only,) = cases(text, file)
    return only


def write(root: Path, rel: str, text: str, mode: int | None = None) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mode is not None:
        path.chmod(mode)
    return path


RECORDINGS = Path(__file__).parent / "recordings"
"""Output of the real agent, one directory per replay, with run paths and session ids made neutral."""


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def recording(name: str) -> tuple[ToolCall, RunFacts]:
    """One recorded replay as the adapter gathered it: the scripted call and what the run produced."""
    directory = RECORDINGS / name
    replay = json.loads((directory / "replay.json").read_text(encoding="utf-8"))
    stdout = tuple((directory / "stdout.jsonl").read_text(encoding="utf-8").splitlines())
    stderr = (directory / "stderr.txt").read_text(encoding="utf-8")
    process = TimedOut(stdout, stderr) if replay["exit"] is None else Exited(replay["exit"], stdout, stderr)
    return ToolCall(**replay["call"]), RunFacts(
        process=process,
        requests=tuple(RequestLog(**request) for request in replay["requests"]),
        gate=tuple(GateRecord(**record) for record in replay["gate"]),
        held_marker=replay["held_marker"],
    )

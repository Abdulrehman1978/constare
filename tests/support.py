"""Builders shared by the tests."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath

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

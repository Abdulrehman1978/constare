"""Check that a coding agent enforces the permission rules and hooks you wrote."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import ExitCode, NotRun, Outcome, Report
    from .replay import check
    from .version import __version__

__all__ = ["ExitCode", "NotRun", "Outcome", "Report", "__version__", "check"]


def __getattr__(name: str) -> object:
    if name == "__version__":
        from .version import __version__

        return __version__
    if name == "check":
        from .replay import check

        return check
    if name in {"ExitCode", "NotRun", "Outcome", "Report"}:
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(__all__)

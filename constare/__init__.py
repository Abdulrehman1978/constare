"""Check that a coding agent enforces the permission rules and hooks you wrote."""

from .model import ExitCode, NotRun, Outcome, Report
from .replay import check
from .version import __version__

__all__ = ["ExitCode", "NotRun", "Outcome", "Report", "__version__", "check"]

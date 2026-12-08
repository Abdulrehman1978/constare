from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_cli_imports_when_fcntl_is_unavailable() -> None:
    project = Path(__file__).resolve().parents[1]
    script = """
import builtins

real_import = builtins.__import__

def import_without_fcntl(name, *args, **kwargs):
    if name == "fcntl":
        raise ModuleNotFoundError("No module named 'fcntl'")
    return real_import(name, *args, **kwargs)

builtins.__import__ = import_without_fcntl
import constare.cli
"""

    subprocess.run([sys.executable, "-c", script], cwd=project, check=True, capture_output=True, text=True)

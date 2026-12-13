"""black and mypy are clean on the three files listed in `FILES`."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from autonomous_agent import processes

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "autonomous_agent/harness/node_gate.py",
    "tests/harness/test_node_gate_runner.py",
    "tests/harness/test_multirepo_local_first.py",
)


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return processes.run(
        [sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


def test_exit_criteria_lint_clean() -> None:
    for tool in ("black", "mypy"):
        if importlib.util.find_spec(tool) is None:
            pytest.skip(f"{tool} is not installed")
    black = _run("black", "--check", *FILES)
    assert black.returncode == 0, black.stdout + black.stderr
    mypy = _run("mypy", "--cache-dir", str(Path.home() / ".cache" / "aa-mypy"), *FILES)
    assert mypy.returncode == 0, mypy.stdout + mypy.stderr

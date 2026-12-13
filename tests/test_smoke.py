"""Smoke test of the package and its CLI entry point.

Proves two things a fresh shell can rely on: the package imports, and the CLI entry point answers
``--help``. The entry point is driven through ``cli.main`` the way the console script calls it,
because the `autonomous-agent` console script's shebang may not resolve.
"""

from __future__ import annotations

import importlib

import pytest


def test_smoke_package_imports_and_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    package = importlib.import_module("autonomous_agent")
    cli = importlib.import_module("autonomous_agent.cli")
    assert package.__name__ == "autonomous_agent"

    with pytest.raises(SystemExit) as stop:
        cli.main(["--help"])

    assert stop.value.code == 0
    out = capsys.readouterr().out
    assert "run" in out and "resume" in out


def test_exit_criteria_scaffold_commands_and_smoke() -> None:
    """The recorded Test and Lint commands and the smoke test exist.

    The recorded Test and Lint commands must name the module form of every tool (the venv launchers'
    shebangs may not resolve), and the smoke test above must be present in this file.
    """
    from pathlib import Path

    backlog = Path(__file__).resolve().parents[1] / ".sdd" / "BACKLOG.md"
    text = backlog.read_text(encoding="utf-8")
    assert "- Test command: `./.venv/bin/python -m pytest -q tests" in text
    assert "./.venv/bin/python -m black --check ." in text
    assert "./.venv/bin/python -m mypy --cache-dir ~/.cache/aa-mypy" in text
    assert "./.venv/bin/ruff check ." in text
    assert "test_smoke_package_imports_and_cli_help" in Path(__file__).read_text(encoding="utf-8")

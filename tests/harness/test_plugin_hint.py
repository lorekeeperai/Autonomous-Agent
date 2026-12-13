"""A checkout directory that declares a harness plugin which is not installed is named once, with
the command that installs it, by the arm command and by the configuration check."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.harness import PLUGIN_GROUP, adhoc_arm, plugin_hint

pytestmark = pytest.mark.unit

DECLARED = """
[project]
name = "{distribution}"
version = "1"

[project.entry-points."autonomous_agent.plugins"]
{entry} = "{entry}"
"""


def plugin_directory(root: Path, name: str, text: str) -> None:
    (root / name).mkdir()
    (root / name / "pyproject.toml").write_text(text, encoding="utf-8")


def declared(root: Path, name: str, distribution: str, entry: str) -> None:
    plugin_directory(root, name, DECLARED.format(distribution=distribution, entry=entry))


def install(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    """The environment's installed entry points of the plugin group are exactly `names`."""

    def entry_points(**selection: Any) -> list[Any]:
        if selection.get("group") != PLUGIN_GROUP:
            return []
        return [SimpleNamespace(name=name, value=name, group=PLUGIN_GROUP) for name in names]

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)


@pytest.fixture
def checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout root: one installed plugin, one that is not, and directories that declare none."""
    declared(tmp_path, "alpha", "alpha-dist", "alpha_plugin")
    declared(tmp_path, "beta", "beta-dist", "beta_plugin")
    declared(tmp_path, ".hidden", "hidden-dist", "hidden_plugin")
    plugin_directory(tmp_path, "plain", '[project]\nname = "plain"\n')
    plugin_directory(tmp_path, "broken", "[project\nname = ")
    (tmp_path / "bare").mkdir()
    (tmp_path / "deep" / "inner").mkdir(parents=True)
    declared(tmp_path / "deep", "nested", "nested-dist", "nested_plugin")
    (tmp_path / "pyproject.toml").write_text(
        DECLARED.format(distribution="root-dist", entry="root_plugin"), encoding="utf-8"
    )
    install(monkeypatch, "alpha_plugin")
    monkeypatch.setattr(plugin_hint, "checkout_root", lambda: tmp_path)
    monkeypatch.setattr(plugin_hint, "_printed", False)
    return tmp_path


BETA_LINE = (
    "plugin beta-dist (beta/) is not installed in this environment: "
    "./.venv/bin/python -m pip install -e beta"
)


def test_only_the_declared_and_uninstalled_plugin_is_found(checkout: Path) -> None:
    assert plugin_hint.uninstalled_plugins(checkout) == [
        plugin_hint.Uninstalled(
            directory="beta", distribution="beta-dist", entry_point="beta_plugin"
        )
    ]
    assert plugin_hint.hint_lines(checkout) == [BETA_LINE]


def test_nothing_is_said_when_every_declared_plugin_is_installed(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install(monkeypatch, "alpha_plugin", "beta_plugin")
    assert plugin_hint.uninstalled_plugins(checkout) == []
    assert plugin_hint.hint_lines(checkout) == []
    plugin_hint.print_once()
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_a_distribution_without_a_name_is_called_by_its_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin_directory(
        tmp_path, "gamma", '[project.entry-points."autonomous_agent.plugins"]\ng = "g"\n'
    )
    plugin_directory(tmp_path, "odd", '[project]\nentry-points = "text"\n')
    install(monkeypatch)
    assert plugin_hint.uninstalled_plugins(tmp_path) == [
        plugin_hint.Uninstalled(directory="gamma", distribution="gamma", entry_point="g")
    ]


def test_a_root_that_cannot_be_listed_gives_nothing(tmp_path: Path) -> None:
    assert plugin_hint.uninstalled_plugins(tmp_path / "absent") == []


def test_an_unreadable_project_file_is_skipped(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unreadable = checkout / "beta" / "pyproject.toml"
    real = Path.read_bytes

    def read_bytes(self: Path) -> bytes:
        if self == unreadable:
            raise PermissionError(str(self))
        return real(self)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)
    assert plugin_hint.uninstalled_plugins(checkout) == []


def test_the_lines_are_printed_once_per_process_to_stderr(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plugin_hint.print_once()
    plugin_hint.print_once()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [BETA_LINE]


def test_the_arm_command_prints_the_lines_before_it_runs(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []

    def main(argv: Any = None, **clients: Any) -> int:
        seen.append(capsys.readouterr().err)
        return 0

    monkeypatch.setattr(adhoc_arm, "main", main)
    assert adhoc_arm.cli() == 0
    assert adhoc_arm.cli() == 0
    assert seen == [BETA_LINE + "\n", ""]


def test_a_programmatic_arm_call_prints_no_hint(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        adhoc_arm.main(["--no-such-option"])
    assert BETA_LINE not in capsys.readouterr().err


def test_the_configuration_check_names_it_and_keeps_its_exit_code(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = project_config.main(["check"])
    with_hint = capsys.readouterr().out.splitlines()
    install(monkeypatch, "alpha_plugin", "beta_plugin")
    assert project_config.main(["check"]) == code
    without_hint = capsys.readouterr().out.splitlines()
    assert BETA_LINE in with_hint
    assert [line for line in with_hint if line != BETA_LINE] == without_hint

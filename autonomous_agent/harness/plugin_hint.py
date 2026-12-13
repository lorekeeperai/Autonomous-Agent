"""Names the harness plugins a checkout holds but the environment has not installed.

A plugin is an entry point of group `PLUGIN_GROUP`. A directory of the checkout may declare one in
its own `pyproject.toml` without its distribution being installed; the commands then run without
what the plugin registers. The lines here say so, with the command that installs it.
"""

from __future__ import annotations

import sys
import tomllib
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

from autonomous_agent.harness import PLUGIN_GROUP

#: The file of a directory that declares a distribution and its entry points.
PROJECT_FILE = "pyproject.toml"

_printed = False


@dataclass(frozen=True)
class Uninstalled:
    """A plugin entry point a checkout directory declares and the environment does not have."""

    directory: str
    distribution: str
    entry_point: str


def checkout_root() -> Path:
    """The directory that holds this package."""
    return Path(__file__).resolve().parents[2]


def _declared(project_file: Path) -> tuple[str, list[str]]:
    """The distribution name and the plugin entry-point names `project_file` declares.

    A file that cannot be read or parsed declares nothing."""
    try:
        document: Any = tomllib.loads(project_file.read_bytes().decode("utf-8"))
    except OSError, ValueError:
        return "", []
    project = document.get("project")
    if not isinstance(project, dict):
        return "", []
    groups = project.get("entry-points")
    entries = groups.get(PLUGIN_GROUP) if isinstance(groups, dict) else None
    if not isinstance(entries, dict):
        return "", []
    name = project.get("name")
    return (name if isinstance(name, str) else ""), sorted(str(entry) for entry in entries)


def uninstalled_plugins(root: Path) -> list[Uninstalled]:
    """The plugins the top-level directories of `root` declare that are not installed."""
    try:
        directories = sorted(path for path in root.iterdir() if not path.name.startswith("."))
    except OSError:
        return []
    installed = {entry.name for entry in metadata.entry_points(group=PLUGIN_GROUP)}
    found = []
    for directory in directories:
        project_file = directory / PROJECT_FILE
        if not project_file.is_file():
            continue
        distribution, entries = _declared(project_file)
        for entry in entries:
            if entry not in installed:
                found.append(Uninstalled(directory.name, distribution or directory.name, entry))
    return found


def hint_lines(root: Path) -> list[str]:
    """One line per uninstalled plugin of `root`: what is missing and the command that installs it."""
    return [
        f"plugin {plugin.distribution} ({plugin.directory}/) is not installed in this environment: "
        f"./.venv/bin/python -m pip install -e {plugin.directory}"
        for plugin in uninstalled_plugins(root)
    ]


def print_once(out: TextIO | None = None) -> None:
    """Print the checkout's hint lines to `out` (stderr) the first time a process asks."""
    global _printed
    if _printed:
        return
    _printed = True
    for line in hint_lines(checkout_root()):
        print(line, file=sys.stderr if out is None else out)

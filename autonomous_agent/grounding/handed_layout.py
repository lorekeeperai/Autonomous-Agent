"""What the host derived of the workspace, handed to a design role that cannot read it.

The consumers lookup (`grounding/consumers_lookup.py`) reads three things from the workspace:
the names a design introduces (handed as the names index), the **start repository**
of a members root (`scope.multirepo_start_repository`: a write path without a repository prefix
is its) and the **surfaces** a task of the run could touch (`consumers.run_corpus`: the corpus a
hit is kept in). A design role in a container or a hosted session has no workspace, so without
the host's reading it would take a story's `src/...` on a members root for a surface of its own
and keep its hits in the names of the resolved spaces - its
lookup and the gate's could name different parts.

The host writes the two readings into the role's input, `input/workspace_layout.json` - a file
of its own, not a key of the names index: it is a few hundred bytes, it depends on the run's
estate listing as well as on the tree, and a workspace over the index bound still has it. The
role's lookup and its second look read it **only where the workspace cannot be read**; a process
with the workspace reads the workspace. No file, a file of another version or
one that cannot be read hands nothing: the role reads what it can. Nothing here raises.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomous_agent.grounding.consumers import run_corpus
from autonomous_agent.nodes.scope import multirepo_start_repository

#: The file, in the input directory of the one role that reads it, and its version.
LAYOUT_FILE = "workspace_layout.json"
LAYOUT_VERSION = 1
#: The roles whose lookup reads it: the one that looks at its finished design (the names
#: index's `NAMES_ROLES`; spelled here so this module imports nothing of the agent protocol).
LAYOUT_ROLES: tuple[str, ...] = ("architect_design",)
_KIND_ROLE = "role"
_INPUT_DIR = "input"
WHY_NO_WORKSPACE = "the workspace is not a repository nor a members root"


@dataclass(frozen=True)
class Layout:
    """The host's reading: the start repository of a members root (`None` for one repository)
    and the run's surfaces (`None` when the host knows no corpus)."""

    start_repo: str | None
    surfaces: frozenset[str] | None
    mono: bool = False


def readable(workspace: str | None) -> bool:
    """Whether this process can read the workspace as a design is read against it: a repository,
    or a members root with its start repository. Never raises."""
    try:
        root = Path(workspace) if workspace else None
        if root is None or not root.is_dir():
            return False
        return (root / ".git").exists() or multirepo_start_repository(workspace) is not None
    except OSError:
        return False


def derive(
    workspace: str | None, estate_source: str | None, estate_names_file: str | None
) -> dict[str, Any] | None:
    """What the host reads of `workspace`, as the file holds it: `mono`, `start_repo`
    (`scope.multirepo_start_repository`) and `surfaces` (`consumers.run_corpus`, sorted; `None`
    when it knows none). `None` for a workspace that is neither a repository nor a members
    root. Never raises."""
    try:
        if not readable(workspace):
            return None
        root = Path(str(workspace))
        mono = (root / ".git").exists()
        corpus = run_corpus(workspace, estate_source, estate_names_file)
        return {
            "version": LAYOUT_VERSION,
            "mono": mono,
            "start_repo": None if mono else multirepo_start_repository(workspace),
            "surfaces": sorted(corpus) if corpus else None,
        }
    except Exception:  # noqa: BLE001 - a workspace this cannot read hands nothing
        return None


def write_for(
    agent_dir: Path, spec: Any, settings: Any, ledger: Mapping[str, Any]
) -> dict[str, Any] | None:
    """The host's hand-over, where it writes an agent's input: the layout of the run's workspace
    into the input directory of a design role that reads it (`LAYOUT_ROLES`). `None` for any
    other agent (nothing is written or created); else what was done - `written`, with
    `start_repo` and how many `surfaces`, or the reason `why`. Never raises."""
    try:
        if getattr(spec, "kind", None) != _KIND_ROLE or getattr(spec, "role", None) not in (
            LAYOUT_ROLES
        ):
            return None
        layout = derive(
            str(ledger.get("workspace") or ""),
            getattr(settings, "estate_source", None),
            getattr(settings, "estate_names_file", None),
        )
        if layout is None:
            return {"written": False, "why": WHY_NO_WORKSPACE}
        directory = Path(agent_dir) / _INPUT_DIR
        directory.mkdir(parents=True, exist_ok=True)
        temp = directory / f".{LAYOUT_FILE}.tmp"
        temp.write_text(json.dumps(layout), encoding="utf-8")
        os.replace(temp, directory / LAYOUT_FILE)
        held = layout["surfaces"]
        return {
            "written": True,
            "start_repo": layout["start_repo"],
            "surfaces": len(held) if held is not None else None,
        }
    except Exception as exc:  # noqa: BLE001 - a layout that cannot be written is no layout
        return {"written": False, "why": f"{type(exc).__name__}: {exc}"[:200]}


def read(ledger: Mapping[str, Any]) -> Layout | None:
    """The layout the host wrote into this process's input directory, or `None` (none there,
    not readable, another version). Never raises."""
    try:
        path = Path(str(ledger["run_dir"])) / _INPUT_DIR / LAYOUT_FILE
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("version") != LAYOUT_VERSION:
            return None
        start = data.get("start_repo")
        surfaces = data.get("surfaces")
        return Layout(
            start_repo=str(start) if isinstance(start, str) and start else None,
            surfaces=(
                frozenset(str(s) for s in surfaces if s)
                if isinstance(surfaces, list) and surfaces
                else None
            ),
            mono=data.get("mono") is True,
        )
    except Exception:  # noqa: BLE001 - a file this cannot read is no layout
        return None


def handed(ledger: Mapping[str, Any]) -> Layout | None:
    """The host's layout for a process that cannot read its workspace; `None` for one that can
    (it reads the workspace) and for one that was handed none."""
    return None if readable(str(ledger.get("workspace") or "")) else read(ledger)


def start_repository(ledger: Mapping[str, Any]) -> str | None:
    """The start repository of the run's members root as this process knows it: the workspace's
    where it can be read (`scope.multirepo_start_repository`), else the one the host handed.
    `None` for one repository, or when neither says."""
    workspace = str(ledger.get("workspace") or "")
    if readable(workspace):
        return multirepo_start_repository(workspace)
    layout = read(ledger)
    return layout.start_repo if layout is not None else None

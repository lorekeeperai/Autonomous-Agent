"""Parent POMs a many-repository Maven corpus needs and does not hold in its repositories.

A Maven repository may name its parent POM by a path outside itself - a repository split out of
one build tree names `../pom.xml`. Built on its own it resolves that parent only from a Maven
repository, so the corpus carries the file: at registration every such parent is looked for
among the corpus's repositories, beside the local address the repository was cloned from, and
among the files the operator gives; what is found is kept under `PARENTS_DIRNAME` of the corpus
directory with an index, and what is not found is named. The gate installs the kept parents, and
the corpus's repositories another one depends on, before it builds a repository.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomous_agent.maven_reactor import _children, _dependencies, _parse, _text

#: The directory of the corpus that holds the carried parent POMs and their index.
PARENTS_DIRNAME = ".parent-poms"
INDEX_NAME = "index.json"
POM = "pom.xml"
#: Where Maven looks for a parent whose `relativePath` is not written.
DEFAULT_RELATIVE_PATH = "../pom.xml"

Coordinates = tuple[str, str, str]


@dataclass(frozen=True)
class Pom:
    """What one POM says about itself, its parent and what it depends on."""

    group: str
    artifact: str
    version: str
    parent: Coordinates | None
    #: The parent's `relativePath`: `DEFAULT_RELATIVE_PATH` when not written, `""` when written
    #: empty (the parent comes from a Maven repository).
    relative_path: str
    dependencies: frozenset[tuple[str, str]]

    @property
    def coordinates(self) -> Coordinates:
        return (self.group, self.artifact, self.version)


def label(coordinates: Coordinates) -> str:
    return ":".join(coordinates)


def read_pom(path: Path) -> Pom | None:
    """The POM at `path`, or `None` when it is absent, malformed or names no artifact."""
    root = _parse(path)
    if root is None:
        return None
    parent_element = next(iter(_children(root, "parent")), None)
    parent: Coordinates | None = None
    relative_path = ""
    if parent_element is not None:
        parent = (
            _text(parent_element, "groupId") or "",
            _text(parent_element, "artifactId") or "",
            _text(parent_element, "version") or "",
        )
        written = _text(parent_element, "relativePath")
        relative_path = DEFAULT_RELATIVE_PATH if written is None else written
    group = _text(root, "groupId") or (parent[0] if parent else "")
    artifact = _text(root, "artifactId") or ""
    version = _text(root, "version") or (parent[2] if parent else "")
    if not artifact:
        return None
    return Pom(
        group=group,
        artifact=artifact,
        version=version,
        parent=parent,
        relative_path=relative_path,
        dependencies=frozenset(_dependencies(root, group)),
    )


def _pom_at(base: Path, relative_path: str) -> Path:
    """The file a `relativePath` read from `base` names: the path itself, or its `pom.xml` when it
    is a directory."""
    target = Path(os.path.normpath(base / relative_path))
    return target / POM if target.is_dir() else target


def _inside(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
    except ValueError:
        return False
    return True


def _kept_name(coordinates: Coordinates) -> str:
    return "__".join(part or "_" for part in coordinates)


def _maven_members(root: Path, members: Sequence[Mapping[str, Any]]) -> dict[str, Pom]:
    found: dict[str, Pom] = {}
    for row in members:
        name = str(row["name"])
        pom = read_pom(root / name / POM)
        if pom is not None:
            found[name] = pom
    return found


def collect(
    root: Path, members: Sequence[Mapping[str, Any]], given: Iterable[Path] = ()
) -> dict[str, Any]:
    """Keep under `root/PARENTS_DIRNAME` every parent POM a repository of the corpus names by a
    path outside itself, and write and return the index:

    `files` - coordinates -> the kept file, relative to the corpus directory;
    `members` - coordinates -> the repository of the corpus whose own POM is that parent;
    `unresolved` - coordinates -> the repositories that name a parent found nowhere.

    A parent is looked for among the repositories, then beside the local address its repository
    was cloned from, then among `given`; a kept parent's own parent is looked for the same way.
    """
    kept_root = root / PARENTS_DIRNAME
    shutil.rmtree(kept_root, ignore_errors=True)
    poms = _maven_members(root, members)
    by_coordinates = {pom.coordinates: name for name, pom in poms.items()}
    offered = {pom.coordinates: path for path in given if (pom := read_pom(Path(path)))}
    addresses = {
        str(row["name"]): Path(str(row["clone_url"]))
        for row in members
        if row.get("url_source") == "local"
    }
    index: dict[str, Any] = {"files": {}, "members": {}, "unresolved": {}}

    def keep(coordinates: Coordinates, source: Path) -> None:
        target = kept_root / _kept_name(coordinates) / POM
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        index["files"][label(coordinates)] = target.relative_to(root).as_posix()

    def resolve(wanted: Coordinates, relative_path: str, base: Path | None, needed_by: str) -> None:
        key = label(wanted)
        if key in index["files"] or key in index["members"]:
            return
        if wanted in by_coordinates:
            index["members"][key] = by_coordinates[wanted]
            return
        source: Path | None = None
        if base is not None and relative_path:
            beside = _pom_at(base, relative_path)
            pom = read_pom(beside)
            if pom is not None and pom.coordinates == wanted:
                source = beside
        if source is None and wanted in offered:
            source = Path(offered[wanted])
        if source is None:
            index["unresolved"].setdefault(key, [])
            if needed_by not in index["unresolved"][key]:
                index["unresolved"][key].append(needed_by)
            return
        keep(wanted, source)
        above = read_pom(source)
        if above is not None and above.parent is not None and above.relative_path:
            resolve(above.parent, above.relative_path, source.parent, needed_by)

    for name in sorted(poms):
        pom = poms[name]
        if pom.parent is None or not pom.relative_path:
            continue
        clone = root / name
        within = _pom_at(clone, pom.relative_path)
        if _inside(within, clone) and within.is_file():
            continue
        resolve(pom.parent, pom.relative_path, addresses.get(name), name)

    if any(index.values()):
        kept_root.mkdir(parents=True, exist_ok=True)
        (kept_root / INDEX_NAME).write_text(
            json.dumps(index, indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
    return index


def read_index(root: Path) -> dict[str, Any]:
    """The index `collect` wrote for the corpus at `root`; empty tables when there is none."""
    empty: dict[str, Any] = {"files": {}, "members": {}, "unresolved": {}}
    try:
        loaded = json.loads((root / PARENTS_DIRNAME / INDEX_NAME).read_text(encoding="utf-8"))
    except OSError, ValueError:
        return empty
    if not isinstance(loaded, dict):
        return empty
    return {key: loaded.get(key) if isinstance(loaded.get(key), dict) else {} for key in empty}


def unresolved_line(index: Mapping[str, Any]) -> str:
    """One line naming the repositories whose parent POM the corpus does not hold, or `""`."""
    unresolved = index.get("unresolved") or {}
    if not unresolved:
        return ""
    parts = [
        f"{coordinates} ({', '.join(sorted(names))})"
        for coordinates, names in sorted(unresolved.items())
    ]
    count = len({name for names in unresolved.values() for name in names})
    noun = "repository names" if count == 1 else "repositories name"
    return (
        f"gate: {count} {noun} a parent POM by a path outside the repository that the corpus "
        f"does not hold - {'; '.join(parts)}; each builds only where a Maven repository serves "
        "that POM, so the gate may not measure it: give the file with --parent-pom <file>"
    )


def siblings_needed(root: Path, members: Sequence[str], name: str) -> list[str]:
    """The repositories of the corpus that `name` depends on, each before the ones that need it:
    the repository that is its parent, and those whose artifact it lists as a dependency,
    followed through."""
    poms = {member: pom for member in members if (pom := read_pom(root / member / POM))}
    by_artifact = {(pom.group, pom.artifact): member for member, pom in poms.items()}
    by_coordinates = {pom.coordinates: member for member, pom in poms.items()}
    ordered: list[str] = []
    visiting: set[str] = set()

    def visit(member: str) -> None:
        if member in visiting or member in ordered:
            return
        visiting.add(member)
        pom = poms.get(member)
        if pom is not None:
            needs = [by_coordinates.get(pom.parent)] if pom.parent else []
            needs += [by_artifact.get(dependency) for dependency in sorted(pom.dependencies)]
            for needed in needs:
                if needed is not None and needed != member:
                    visit(needed)
        visiting.discard(member)
        if member != name:
            ordered.append(member)

    visit(name)
    return ordered

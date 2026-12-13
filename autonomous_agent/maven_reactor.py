"""What a Maven command line builds, and which reactor modules that touches.

A leaf beside `build_commands` - the standard library plus that module's reader - so the sandbox's build
lock can read it without the guard's module and the guard can read it without the sandbox's. The command
line is read by `build_commands.build_invocations` alone: this module keeps no
command-prefix list and no argument reader of its own, so the lock and the guard's rules see the same
builds on every line - prefixes, shell keywords, loops, nested shells. Three questions, answered from the
command text and the poms on disk:

- `maven_selection(command)`: the `-pl`/`--projects`/`-f` set a line selects, normalised the way
  `guardrails.hooks.maven_modules` normalises it (`a/pom.xml`, `./a/`, `a` are one module; the root pom is the
  empty name), and whether `-am`/`--also-make` is present; `None` when the line runs no build or runs Maven
  only to print its version or help. Read per simple command, so `mvn -v && mvn -pl c test` still builds `c`;
  `maven_selections(command)` is the same per build, in order.
- `reactor_modules(workspace)`: the reactor from `<workspace>/pom.xml`'s `<modules>` and each module's own
  pom - its group id (inherited from the parent when absent), its artifact id, and the sibling directories its
  `<dependencies>` name by `groupId:artifactId`. Cached on the root pom's `mtime_ns`, `{}` without a root pom.
- `lock_keys(command, workspace)`: the keys a build must hold - `None` for no build, `{WHOLE_TREE}` when no
  module is selected (or the selection excludes modules, which is the tree minus them), else the selected
  directories (`:artifactId` resolved through the reactor, an unknown name kept as written) united with
  their transitive upstream siblings when `-am` is present. The root project itself is never a key. Each
  build of a line contributes its own keys: one whole-tree build among them is `{WHOLE_TREE}`.

A reactor's modules usually share one library module: with `common` a dependency of `a` and of `b`,
every `-pl a -am` and `-pl b -am` closes over `common`, and two such builds serialise on it;
two `-pl` builds without `-am` on different modules do not.

A build with no module list that runs in a module's directory (`cd a && mvn test`)
holds that module's key: `build_invocations` gives the directory, and it is a key only when it is a
module of the reactor that holds no other module - anywhere else the build holds the whole tree.

A workspace of several repositories (no root pom) is keyed per repository: a
build inside one holds that repository's key (`_repository_keys`), a build at the workspace root or
one whose repository cannot be told holds the whole tree.
A repository is the topmost directory that holds a
`pom.xml` or a version-control marker, so one whose build files sit in subdirectories, or
that has none, is still one key.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from autonomous_agent.build_commands import (
    MAVEN_WORDS,
    build_invocations,
    indirect_build,
    unreadable_build,
    unrolled_loops,
    without_data_heredocs,
)

#: The key of a build that selects no module: the whole reactor, the whole lock file.
WHOLE_TREE = "*"
#: Maven's module-selection flags and their file form, as `guardrails.hooks` reads them.
_MODULE_FLAGS = ("-pl", "--projects")
_FILE_FLAGS = ("-f", "--file")
_ALSO_MAKE_FLAGS = frozenset({"-am", "--also-make"})
#: Maven invocations that build nothing and need no module: version and help.
_NO_BUILD = frozenset({"-v", "-version", "--version", "-h", "--help"})
#: The normalised names that mean the root project (`-f pom.xml`, `-pl .`), never a key of their own.
_ROOT_SELECTORS = frozenset({"", "."})
#: A `-pl` entry that *excludes* a module: Maven's `!a` and `-a`.
_EXCLUSION_PREFIXES = ("!", "-")
#: A shell expansion in a module list's entry or a `-f` value: `$m`, `${m}`, `$(…)`, a
#: backtick form - the word names nothing the lock can key.
_EXPANSION = re.compile(r"[$`]")
#: The property forms a pom may use for its own group id in a dependency.
_OWN_GROUP_PROPERTIES = ("${project.groupId}", "${pom.groupId}", "${groupId}")


@dataclass(frozen=True)
class MavenSelection:
    """What a build line selects: the normalised module names, in order, whether `-am` is present
    and - for one build (`maven_selections`) - the directory it runs in, `.` at the root."""

    modules: tuple[str, ...]
    also_make: bool
    directory: str = "."


@dataclass(frozen=True)
class ReactorModule:
    """One `<module>` of the root pom: its directory (the key), its coordinates and the sibling directories
    its `<dependencies>` name."""

    directory: str
    group_id: str
    artifact_id: str
    depends_on: frozenset[str]


def _normalise_module(raw: str) -> str:
    """`guardrails.hooks._normalise_module`, with one addition: an absolute path keeps its leading `/` so
    `lock_keys` can resolve it against the workspace instead of mistaking `/workspace` for a module.
    """
    text = raw.strip()
    absolute = text.startswith("/")
    text = text.removesuffix("pom.xml")
    text = text.strip("/")
    while text.startswith("./"):
        text = text[2:].strip("/")
    return f"/{text}" if absolute else text


def _build_selection(arguments: list[str], directory: str = ".") -> MavenSelection:
    """What one Maven build selects, from the words handed to its `mvn`, and where it runs."""
    modules: list[str] = []
    also_make = False
    index = 0
    while index < len(arguments):
        word = arguments[index]
        if word in _MODULE_FLAGS and index + 1 < len(arguments):
            modules += [_normalise_module(m) for m in arguments[index + 1].split(",") if m.strip()]
            index += 2
            continue
        if word.startswith(tuple(f"{flag}=" for flag in _MODULE_FLAGS)):
            modules += [_normalise_module(m) for m in word.split("=", 1)[1].split(",") if m.strip()]
        elif word in _FILE_FLAGS and index + 1 < len(arguments):
            modules.append(_normalise_module(arguments[index + 1]))
            index += 2
            continue
        elif word in _ALSO_MAKE_FLAGS:
            also_make = True
        index += 1
    return MavenSelection(tuple(modules), also_make, directory)


def maven_selections(command: str, workspace: Path | str = ".") -> list[MavenSelection]:
    """What each build of a command line selects, in order, read through
    `build_commands.build_invocations` - the reader the guard's scope rule uses, so the two agree on
    what a line builds. A Maven run that only prints its version or help is no build; a build of
    another toolchain selects nothing (to this lock it is a whole-tree build);
    `[]` when the line runs no build. Each Maven build carries the directory it runs in,
    read from `workspace`: a `cd` to an absolute path under it is relative to it."""
    selections: list[MavenSelection] = []
    for directory, tool, arguments in build_invocations(command, str(workspace)):
        if tool not in MAVEN_WORDS:
            selections.append(MavenSelection((), False))
        elif not any(word in _NO_BUILD for word in arguments):
            selections.append(_build_selection(arguments, directory))
    return selections


def maven_selection(command: str) -> MavenSelection | None:
    """The modules a command line selects and whether it also makes their upstream; `None` when the line
    runs no build (`is_build_command` false: `cat x | grep mvn`, `sed … pom.xml`) or only prints Maven's
    version or help (`mvn -v`). The line's builds taken together (`maven_selections` keeps them apart,
    and is what `lock_keys` reads)."""
    selections = maven_selections(command)
    if not selections:
        return None
    return MavenSelection(
        tuple(module for selection in selections for module in selection.modules),
        any(selection.also_make for selection in selections),
    )


# --- the reactor ---------------------------------------------------------------------------------------


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _local_name(child.tag) == name]


def _text(element: ET.Element | None, name: str) -> str | None:
    if element is None:
        return None
    for child in _children(element, name):
        return (child.text or "").strip()
    return None


def _parse(path: Path) -> ET.Element | None:
    """A pom's root element, or `None` when it is absent or malformed. Through `defusedxml` when it is
    installed (the poms are the Developer's to edit, so entity expansion is reachable - the
    `nodes/test_preflight.py` rule), the standard parser otherwise."""
    try:
        from defusedxml import ElementTree as safe  # type: ignore[import-not-found]
        from defusedxml.common import DefusedXmlException  # type: ignore[import-not-found]
    except ImportError:
        safe, DefusedXmlException = ET, ET.ParseError  # the stdlib stands in
    try:
        root: ET.Element = safe.parse(path).getroot()
    except ET.ParseError, DefusedXmlException, OSError:
        return None
    return root


def _module_directories(root: ET.Element) -> list[str]:
    """The `<module>` entries of the root pom - its own `<modules>` and those of its profiles - as
    normalised directories, in order, each once."""
    found: list[str] = []
    containers = _children(root, "modules")
    for profiles in _children(root, "profiles"):
        for profile in _children(profiles, "profile"):
            containers += _children(profile, "modules")
    for container in containers:
        for module in _children(container, "module"):
            directory = _normalise_module(module.text or "")
            if directory and directory not in _ROOT_SELECTORS and directory not in found:
                found.append(directory)
    return found


def _coordinates(pom: ET.Element | None, directory: str, inherited_group: str) -> tuple[str, str]:
    """A module's `groupId:artifactId`: its own, the parent's group id when its own is absent, the root's
    when neither is written; the directory's last segment when the pom has no artifact id."""
    group = _text(pom, "groupId")
    if group is None:
        parent = next(iter(_children(pom, "parent")), None) if pom is not None else None
        group = _text(parent, "groupId") or inherited_group
    artifact = _text(pom, "artifactId") or os.path.basename(directory)
    return group, artifact


def _dependencies(pom: ET.Element | None, own_group: str) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    if pom is None:
        return found
    for container in _children(pom, "dependencies"):
        for dependency in _children(container, "dependency"):
            group, artifact = _text(dependency, "groupId"), _text(dependency, "artifactId")
            if not artifact:
                continue
            if group is None or group in _OWN_GROUP_PROPERTIES:
                group = own_group
            found.add((group, artifact))
    return found


@lru_cache(maxsize=64)
def _reactor_modules(workspace: str, mtime_ns: int) -> dict[str, ReactorModule]:
    del mtime_ns  # part of the key only: a changed root pom is a new reactor
    base = Path(workspace)
    root = _parse(base / "pom.xml")
    if root is None:
        return {}
    root_group, _ = _coordinates(root, ".", "")
    coordinates: dict[str, tuple[str, str]] = {}
    dependencies: dict[str, set[tuple[str, str]]] = {}
    for directory in _module_directories(root):
        pom = _parse(base / directory / "pom.xml")
        coordinates[directory] = _coordinates(pom, directory, root_group)
        dependencies[directory] = _dependencies(pom, coordinates[directory][0])
    by_coordinates = {pair: directory for directory, pair in coordinates.items()}
    return {
        directory: ReactorModule(
            directory=directory,
            group_id=group,
            artifact_id=artifact,
            depends_on=frozenset(
                sibling
                for pair in dependencies[directory]
                if (sibling := by_coordinates.get(pair)) is not None and sibling != directory
            ),
        )
        for directory, (group, artifact) in coordinates.items()
    }


def reactor_modules(workspace: Path | str) -> dict[str, ReactorModule]:
    """The reactor under `workspace`, by module directory; `{}` when there is no root pom. Cached on
    `(workspace, root pom mtime_ns)`, so a run re-reads its poms only when the root pom changes. The
    returned mapping is shared: read it, do not mutate it."""
    base = Path(workspace)
    try:
        mtime_ns = (base / "pom.xml").stat().st_mtime_ns
    except OSError:
        return {}
    return _reactor_modules(str(base), mtime_ns)


def upstream_closure(reactor: dict[str, ReactorModule], selected: Iterable[str]) -> frozenset[str]:
    """The transitive sibling dependencies of `selected` (directory names), excluding `selected` itself:
    what `-am` adds to a build."""
    start = set(selected)
    reached: set[str] = set()
    frontier = list(start)
    while frontier:
        module = reactor.get(frontier.pop())
        if module is None:
            continue
        for upstream in module.depends_on:
            if upstream not in reached and upstream not in start:
                reached.add(upstream)
                frontier.append(upstream)
    return frozenset(reached)


def _placed(path: str, roots: Iterable[Path | str | None]) -> str | None:
    """An absolute path relative to the first of `roots` it lies under - the container's name for
    the workspace, then the lock file's directory - or `None` when it lies under none."""
    for root in roots:
        if root is None:
            continue
        try:
            relative = os.path.relpath(path, root)
        except ValueError:
            continue
        if not relative.startswith(".."):
            return relative
    return None


def _resolve(
    name: str,
    reactor: dict[str, ReactorModule],
    workspace: Path,
    anchor: str | None = None,
    directory: str = ".",
) -> str | None:
    """One selected name as a key: `:artifactId` / `groupId:artifactId` through the reactor, an absolute path
    relative to the workspace (or to `anchor`, the container's name for it), a relative one taken
    from `directory`, the directory its build runs in, anything unknown as written; `None`
    for the root project and for the build's own directory."""
    if name.startswith("/"):
        relative = _placed(name, (anchor, workspace))
        if relative is None:
            return name
        name = _normalise_module(relative)
    elif ":" not in name and directory != ".":
        name = os.path.normpath(os.path.join(directory, name or "."))
        if name == directory:
            return None
    if name in _ROOT_SELECTORS:
        return None
    if ":" in name:
        group, _, artifact = name.rpartition(":")
        for module in reactor.values():
            if module.artifact_id == artifact and (not group or module.group_id == group):
                return module.directory
    return name


def _repository_of(path: str, workspace: Path) -> str | None:
    """The repository a relative path lies in, in a workspace of several repositories:
    the topmost directory on the way down to it that holds a `pom.xml` - `repo/module` →
    `repo`, `scratch/repo` → `scratch/repo` - or `None` when none does (the root, `scratch` itself,
    a directory with no build file, a path outside the workspace). A directory that holds a
    version-control marker (`.git`, a directory or a linked checkout's file) is a repository too,
    so one whose build files sit in subdirectories is one key and one with no build file is
    still a repository. The workspace root's own marker is not read.
    """
    parts = [part for part in path.split("/") if part and part != "."]
    if not parts or parts[0] in ("..", "~") or os.path.isabs(path):
        return None
    for depth in range(1, len(parts) + 1):
        candidate = workspace.joinpath(*parts[:depth])
        if (candidate / "pom.xml").is_file() or os.path.lexists(candidate / ".git"):
            return "/".join(parts[:depth])
    return None


def _repository_keys(
    selection: MavenSelection, directory: str, placed: bool, workspace: Path, anchor: str | None
) -> frozenset[str] | None:
    """What one build holds in a workspace of several repositories: the key
    of the repository it runs in (`_repository_of`), whatever it selects there - a module list, an
    exclusion, `-am` - so one repository's builds exclude each other and two repositories build side
    by side; `{WHOLE_TREE}` when its selection reaches outside that repository. From the workspace
    root, a module list of paths that each lie in a repository holds those repositories' keys.
    `None` when the build's repository cannot be told: the caller falls back to the reactor reading,
    which is the whole tree for a build that selects nothing."""
    home = _repository_of(directory, workspace) if placed else None
    if home is None and (directory != "." or not selection.modules):
        return None
    keys: set[str] = set() if home is None else {home}
    for name in selection.modules:
        if ":" in name:
            if home is None:
                return None
            continue  # a reactor selector: a module of the repository the build runs in
        if name.startswith("/"):
            relative = _placed(name, (anchor, workspace))
            if relative is None:
                return None if home is None else frozenset({WHOLE_TREE})
            path = os.path.normpath(relative)
        else:
            path = os.path.normpath(os.path.join(directory, name.lstrip("!-") or "."))
        repository = _repository_of(path, workspace)
        if home is None:
            if repository is None:
                return None
            keys.add(repository)
        elif repository != home:
            return frozenset({WHOLE_TREE})
    return frozenset(keys)


def lock_keys(
    command: str, workspace: Path | str, *, anchor: str | None = None
) -> frozenset[str] | None:
    """The keys a build line must hold on the run's lock file: `None` for no build, `{WHOLE_TREE}` when the
    selection names no module (or excludes some - the tree minus them), else the selected directories plus
    their upstream closure under `-am`.

    Each build of the line contributes its own keys: `mvn -pl a test; mvn test`
    holds the whole tree for its second build, and `-am`
    closes over the upstream of the build that names it. A build tool handed to `eval` or `xargs`
    (`build_commands.indirect_build`) holds the whole tree: what it receives is not on the line.

    A build that selects no module is the whole tree at the root; in a module's directory (`cd a &&
    mvn test`) it is that module's and holds its key - when the directory is a
    module of the reactor and holds no other module of it. Any other directory holds the whole tree.

    A line whose build goes through an indirection no reader can follow
    (`build_commands.unreadable_build`: a script file handed a build tool, `find -exec`, a wrapper,
    a variable for the tool or among its arguments, a `cd` into a variable) holds the whole tree,
    whether or not a build word stands at a command position.

    `anchor` is the container's name for the workspace
    (the sandbox's working directory): an absolute `cd`, `-pl` or `-f` under it is read as the
    workspace's, as is a path under `workspace` itself. A module list after `cd <module>` is keyed
    relative to that directory (`cd a && mvn -pl inner test` holds `a/inner`) and is the whole tree
    when it reaches above the root; from a directory the reader cannot place it is kept as written.
    The body of a here-document that is a file's text is not read
    (`build_commands.without_data_heredocs`); a
    script the line writes and then runs is read from the directory the shell starts in - the
    anchor, else the workspace - whichever spelling of its path each side uses.

    In a workspace of several repositories - no `pom.xml` at the root, each repository a build root
    below it - the lock is keyed per repository (`_repository_keys`): a build
    inside a repository holds that repository's key, so two repositories build at the same time and
    one repository's builds, whole or scoped, exclude each other. A build at the workspace root, in
    a directory that lies in no repository, or whose selection reaches outside its repository holds
    the whole tree - every key - and so does every unreadable line.

    A build inside a `for` loop over values written on the line holds the keys of its iterations
    (`build_commands.unrolled_loops`, the reading the scope rule uses):
    `for m in a b; do mvn -o -q -pl $m test; done` holds `a` and `b`. A module list or a
    `-f` that still holds a shell expansion (`-pl $m` in a loop whose values are not on the line,
    `-pl $(…)`) holds the whole tree: a key spelled `$m` is one no build of the real modules shares.
    """
    command = without_data_heredocs(command, cwd=str(anchor or workspace))
    # A loop over values written on the line is keyed per iteration.
    command = unrolled_loops(command)[0]
    if unreadable_build(command) is not None:
        return frozenset({WHOLE_TREE})
    selections = maven_selections(command, anchor or workspace)
    if not selections:
        return None
    if indirect_build(command) is not None:
        return frozenset({WHOLE_TREE})
    if any(_EXPANSION.search(module) for s in selections for module in s.modules):
        # `-pl $m`, `-pl $(…)`: what is built is not on the line.
        return frozenset({WHOLE_TREE})
    base = Path(workspace)
    reactor = reactor_modules(base)
    several = not (
        base / "pom.xml"
    ).is_file()  # no reactor at the root: a workspace of repositories
    keys: set[str] = set()
    for selection in selections:
        if several:
            directory = selection.directory
            if os.path.isabs(directory):
                directory = _placed(directory, (base,)) or directory
            placed = not (os.path.isabs(directory) or directory.split("/")[0] in ("..", "~"))
            held = _repository_keys(selection, directory, placed, base, anchor)
            if held is not None:
                if WHOLE_TREE in held:
                    return frozenset({WHOLE_TREE})
                keys |= held
                continue
        if any(module.startswith(_EXCLUSION_PREFIXES) for module in selection.modules):
            return frozenset({WHOLE_TREE})
        directory = selection.directory
        if os.path.isabs(directory):
            # A host path under the lock file's directory, read against the container's anchor.
            directory = _placed(directory, (base,)) or directory
        # A list read from a directory the reader cannot place is kept as written.
        placed = not (os.path.isabs(directory) or directory.split("/")[0] in ("..", "~"))
        selected = {
            key
            for name in selection.modules
            if (key := _resolve(name, reactor, base, anchor, directory if placed else "."))
            is not None
        }
        if any(key.split("/")[0] == ".." for key in selected):
            return frozenset({WHOLE_TREE})
        if not selected:
            if directory not in reactor or any(
                other.startswith(f"{directory}/") for other in reactor
            ):
                return frozenset({WHOLE_TREE})
            selected = {directory}
        if selection.also_make:
            selected |= upstream_closure(reactor, selected)
        keys |= selected
    return frozenset(keys)


__all__ = [
    "WHOLE_TREE",
    "MavenSelection",
    "ReactorModule",
    "lock_keys",
    "maven_selection",
    "maven_selections",
    "reactor_modules",
    "upstream_closure",
]

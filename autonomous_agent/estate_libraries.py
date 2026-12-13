"""The estate's own libraries, installed from source before a session builds against them.

A Maven repository of a many-repository estate depends on other repositories of the estate: a
shared library, a parent. A session that resolves them from a published dependency snapshot
compiles against whatever that snapshot holds, which need not be the library's source. Here the
libraries a repository needs are found by its POM, their source is found where the session can
read it, and each is installed into the session's local Maven repository before the first build.

`plan` is pure: the POM of a repository and the POMs of the estate's repositories in, the
installs in dependency order and what could not be planned out. `prepare` runs them for every
repository of a workspace and returns one record per repository; it never raises, and a
workspace that is one reactor is left alone.
"""

from __future__ import annotations

import re
import shutil
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autonomous_agent import processes
from autonomous_agent.corpus_registry.parents import POM, Pom, read_pom

#: The trace event of one repository: `{"node": "build", "phase": "estate_libraries",
#: "repository", "installed": [<library>], "skipped": [{"library", "why"}], "at"}`; `at` says
#: when the repository was prepared: at the session's start, when its clone landed, or on a run
#: whose roles share the operator's process.
EVENT_NODE = "build"
EVENT_PHASE = "estate_libraries"
SCRATCH = "scratch"
BARE_SUFFIX = ".git"
INSTALL_TIMEOUT_S = 900
TAIL_CHARS = 400
WHY_NO_SOURCE = "its source is not readable by the session"
WHY_FAILED = "install failed"
WHY_IN_PROCESS = "in-process run: the operator's repository is not written"
AT_START = "start"
AT_CLONE = "clone"
AT_IN_PROCESS = "in-process"
CLONE_WORD = "clone"
BLOCK_HEADING = "## Estate libraries not installed from source"

_NAME = re.compile(r"[A-Za-z0-9_.:-]+")
_VALUE = re.compile(r"[A-Za-z0-9_.:/+=,-]*")
_RESERVED = frozenset({"maven.repo.local", "skipTests", "maven.test.skip"})
_PROPERTY = re.compile(r"`-D([^=`\s]+)=([^`\s]*)`")
_PROPERTIES_LINE = "- Properties:"

#: `run(argv, **options) -> completed process`: `processes.run`'s shape.
Run = Callable[..., Any]


@dataclass(frozen=True)
class Source:
    """Where a repository of the estate is readable: a working directory, or a bare repository."""

    name: str
    directory: Path | None = None
    bare: Path | None = None


@dataclass(frozen=True)
class Install:
    """One library to install: its repository, whether the POM alone, and the argument vector."""

    library: str
    pom_only: bool
    argv: tuple[str, ...]


def well_formed(name: object, value: object) -> bool:
    """Whether `name` and `value` make a property an install may carry."""
    return (
        isinstance(name, str)
        and isinstance(value, str)
        and _NAME.fullmatch(name) is not None
        and _VALUE.fullmatch(value) is not None
        and name not in _RESERVED
    )


def page_properties(page: str) -> dict[str, str]:
    """The `-D` properties a build recipe page records on its `Properties` lines; the first
    value of a name wins."""
    found: dict[str, str] = {}
    for line in page.splitlines():
        if not line.startswith(_PROPERTIES_LINE):
            continue
        for name, value in _PROPERTY.findall(line):
            if well_formed(name, value):
                found.setdefault(name, value)
    return found


def listed_names(names_file: str | Path | None) -> list[str]:
    """The estate's repository names from a listing of one `<name>` or `<name>.git` per line;
    `[]` without a readable file."""
    if not names_file:
        return []
    try:
        lines = Path(names_file).read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    return [line.strip().removesuffix(BARE_SUFFIX) for line in lines if line.strip()]


def install_vector(
    properties: Mapping[str, str] | None = None, pom_only: bool = False
) -> list[str]:
    """`mvn -B -o -q [-D<name>=<value> ...] [-N] -DskipTests install`: offline, into the local
    repository of the process that runs it, under the properties the run recorded."""
    carried = [
        f"-D{name}={value}"
        for name, value in sorted((properties or {}).items())
        if well_formed(name, value)
    ]
    return [
        "mvn",
        "-B",
        "-o",
        "-q",
        *carried,
        *(["-N"] if pom_only else []),
        "-DskipTests",
        "install",
    ]


def plan(
    repository: str,
    pom: Pom,
    estate: Mapping[str, Pom],
    properties: Mapping[str, str] | None = None,
    names: Iterable[str] = (),
) -> tuple[list[Install], list[dict[str, str]]]:
    """What `repository` needs installed before it is built, and what cannot be.

    `estate` holds the POM of each repository of the estate whose source is readable. A
    repository whose artifact `pom` lists as a dependency, or names as its parent, is a library;
    so is what a library needs, each before the one that needs it. A library needed only as a
    parent is installed as its POM alone. A dependency whose artifact is one of `names` - the
    estate's repository names - and has no POM in `estate` is skipped with the reason."""
    others = {name: found for name, found in estate.items() if name != repository}
    by_artifact = {(found.group, found.artifact): name for name, found in others.items()}
    by_coordinates = {found.coordinates: name for name, found in others.items()}
    known = set(names)
    ordered: list[str] = []
    as_dependency: set[str] = set()
    visiting: set[str] = set()
    skipped: dict[str, str] = {}

    def needs(of: Pom) -> None:
        parent = by_coordinates.get(of.parent) if of.parent else None
        if parent is not None:
            visit(parent)
        elif of.parent and of.parent[1] in known and of.parent[1] != repository:
            skipped.setdefault(of.parent[1], WHY_NO_SOURCE)
        for dependency in sorted(of.dependencies):
            library = by_artifact.get(dependency)
            if library is not None:
                as_dependency.add(library)
                visit(library)
            elif dependency[1] in known and dependency[1] != repository:
                skipped.setdefault(dependency[1], WHY_NO_SOURCE)

    def visit(library: str) -> None:
        if library in visiting or library in ordered:
            return
        visiting.add(library)
        needs(others[library])
        visiting.discard(library)
        ordered.append(library)

    needs(pom)
    installs = [
        Install(
            library=library,
            pom_only=library not in as_dependency,
            argv=tuple(install_vector(properties, library not in as_dependency)),
        )
        for library in ordered
    ]
    return installs, [{"library": name, "why": why} for name, why in sorted(skipped.items())]


def _repositories(root: Path) -> dict[str, Path]:
    """`{name: directory}` of the directories directly under `root` that hold a POM."""
    try:
        entries = sorted(root.iterdir())
    except OSError:
        return {}
    return {entry.name: entry for entry in entries if (entry / POM).is_file()}


def workspace_repositories(workspace: Path) -> dict[str, Path]:
    """The Maven repositories of a many-repository workspace: the directories beside each other
    at its root and the clones under `scratch/`. Empty when the workspace itself is a reactor."""
    if (workspace / POM).is_file():
        return {}
    return {**_repositories(workspace / SCRATCH), **_repositories(workspace)}


def sources(workspace: Path, estate_source: Path | None = None) -> dict[str, Source]:
    """Where each repository of the estate is readable by this session, the nearest first: in
    the workspace, as a directory of the corpus (`estate_source` or the directory holding it),
    as a bare repository `<estate_source>/<name>.git`."""
    found: dict[str, Source] = {}
    if estate_source is not None:
        try:
            bare = sorted(estate_source.glob(f"*{BARE_SUFFIX}"))
        except OSError:
            bare = []
        for path in bare:
            if path.is_dir():
                name = path.name[: -len(BARE_SUFFIX)]
                found[name] = Source(name, bare=path)
        for root in (estate_source.parent, estate_source):
            for name, directory in _repositories(root).items():
                found[name] = Source(name, directory=directory)
    for name, directory in workspace_repositories(workspace).items():
        found[name] = Source(name, directory=directory)
    return found


def _pom_of(source: Source, scratch: Path, run: Run) -> Pom | None:
    """The POM of `source`: the file of a directory, or `HEAD:pom.xml` of a bare repository."""
    if source.directory is not None:
        return read_pom(source.directory / POM)
    if source.bare is None:
        return None
    try:
        shown = run(
            ["git", f"--git-dir={source.bare}", "show", f"HEAD:{POM}"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if shown.returncode != 0:
            return None
        path = scratch / f"{source.name}.pom.xml"
        path.write_text(str(shown.stdout), encoding="utf-8")
        return read_pom(path)
    except Exception:  # noqa: BLE001 - an unreadable repository is not a library
        return None


def _tree_of(source: Source, scratch: Path, run: Run) -> tuple[Path | None, str]:
    """A private copy of `source` to build in, so no build output lands in the workspace:
    `(tree, "")`, or `(None, why)`."""
    tree = scratch / source.name
    shutil.rmtree(tree, ignore_errors=True)
    if source.directory is not None:
        shutil.copytree(source.directory, tree, ignore=shutil.ignore_patterns(".git", "target"))
        return tree, ""
    cloned = run(
        ["git", "clone", "-q", str(source.bare), str(tree)],
        capture_output=True,
        text=True,
        timeout=INSTALL_TIMEOUT_S,
        check=False,
    )
    if cloned.returncode != 0:
        return None, f"clone failed: {str(cloned.stderr or cloned.stdout)[-TAIL_CHARS:].strip()}"
    return tree, ""


def _install(install: Install, source: Source, scratch: Path, run: Run, timeout_s: int) -> str:
    """Run one install; `""` when it succeeded, else why it did not."""
    try:
        tree, why = _tree_of(source, scratch, run)
        if tree is None:
            return why
        done = run(
            list(install.argv),
            cwd=tree,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if done.returncode == 0:
            return ""
        tail = (str(done.stdout or "") + str(done.stderr or ""))[-TAIL_CHARS:].strip()
        return f"{WHY_FAILED}: {tail}" if tail else f"{WHY_FAILED}: exit code {done.returncode}"
    except Exception as exc:  # noqa: BLE001 - a failed install is a record, never a failed session
        return f"{WHY_FAILED}: {type(exc).__name__}: {exc}"


def prepare(
    workspace: Path,
    *,
    estate_source: Path | None = None,
    names: Iterable[str] = (),
    properties: Mapping[str, str] | None = None,
    run: Run | None = None,
    timeout_s: int = INSTALL_TIMEOUT_S,
    only: Iterable[str] | None = None,
    outcome: dict[str, str] | None = None,
    skip_why: str | None = None,
) -> list[dict[str, Any]]:
    """Install, for every Maven repository of a many-repository `workspace`, the estate's
    libraries it needs, from the source this session can read, into the local Maven repository
    of this process; each library once.

    One record per repository that needs any: `{"repository", "installed": [<library>],
    "skipped": [{"library", "why"}]}`. A library whose source is not readable, or whose install
    failed, is skipped with the reason. A workspace that is one reactor, or holds no Maven
    repository, gives `[]`. Never raises.

    `only` limits the repositories prepared to those named. `outcome` (`{library: "" or why}`)
    carries what earlier calls of one session installed, so a library is installed once per
    session; it gains this call's. With `skip_why` nothing is installed: every library a
    repository needs is skipped with that reason."""
    scratch: Path | None = None
    try:
        repositories = workspace_repositories(workspace)
        if not repositories:
            return []
        runner = run or processes.run
        scratch = Path(tempfile.mkdtemp(prefix="estate-libraries-"))
        found = sources(workspace, estate_source)
        estate = {
            name: pom
            for name, source in found.items()
            if (pom := _pom_of(source, scratch, runner)) is not None
        }
        known = list(names)
        outcome = {} if outcome is None else outcome
        wanted = None if only is None else set(only)
        records: list[dict[str, Any]] = []
        for repository in sorted(repositories):
            if wanted is not None and repository not in wanted:
                continue
            pom = estate.get(repository)
            if pom is None:
                continue
            installs, skipped = plan(repository, pom, estate, properties, known)
            installed: list[str] = []
            for install in installs:
                if skip_why is not None:
                    skipped.append({"library": install.library, "why": skip_why})
                    continue
                if install.library not in outcome:
                    outcome[install.library] = _install(
                        install, found[install.library], scratch, runner, timeout_s
                    )
                why = outcome[install.library]
                if why:
                    skipped.append({"library": install.library, "why": why})
                else:
                    installed.append(install.library)
            if installed or skipped:
                records.append(
                    {"repository": repository, "installed": installed, "skipped": skipped}
                )
        return records
    except Exception:  # noqa: BLE001 - the preparation never costs the session
        return []
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)


def events(records: Sequence[Mapping[str, Any]], at: str = AT_START) -> list[dict[str, Any]]:
    """The trace events of `records`, one per repository, each saying when (`at`)."""
    return [
        {
            "node": EVENT_NODE,
            "phase": EVENT_PHASE,
            "repository": record.get("repository"),
            "installed": list(record.get("installed") or []),
            "skipped": [dict(entry) for entry in record.get("skipped") or []],
            "at": at,
        }
        for record in records
    ]


class CloneWatch:
    """Prepares a repository cloned into a workspace during a session, once per repository.

    Called with each command the session's shell ran, after it ended: a command that names a
    clone is followed by one look at the workspace, and `prepare_one(<name>)` runs for every
    Maven repository that was not there before. The repositories present when the watch is made
    are the session start's. A call never raises."""

    def __init__(self, workspace: Path, prepare_one: Callable[[str], Any]) -> None:
        self.workspace = workspace
        self.prepare_one = prepare_one
        self.seen: set[str] = set(workspace_repositories(workspace))
        self._lock = threading.Lock()

    def __call__(self, command: str) -> None:
        if CLONE_WORD not in command:
            return
        with self._lock:
            try:
                landed = sorted(set(workspace_repositories(self.workspace)) - self.seen)
                for name in landed:
                    self.seen.add(name)
                    self.prepare_one(name)
            except Exception:  # noqa: BLE001 - the preparation never costs the command
                return


def _failed(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [
        entry
        for entry in record.get("skipped") or []
        if str(entry.get("why") or "").startswith(WHY_FAILED)
    ]


def failure_block(records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """The content block a session is handed when a library could not be installed from the
    estate's source: which repository builds against which library, and what to do about it.
    `None` when every install succeeded."""
    lines: list[str] = []
    for record in records:
        for entry in _failed(record):
            why = " ".join(str(entry.get("why") or "").split())
            lines.append(f"- `{record.get('repository')}` needs `{entry.get('library')}`: {why}")
    if not lines:
        return None
    return {
        "text": "\n".join(
            [
                BLOCK_HEADING,
                "",
                (
                    "Before this session started, the libraries below - repositories of the "
                    "estate - were built from the estate's source and the install failed, so a "
                    "build here resolves them from a cached artifact that may differ from their "
                    "source. Before you rely on a class or a method of such a library, read it in "
                    "the library's source; install the library from its source (`mvn -o -q "
                    "-DskipTests install` in a clone of it) and build again, or report in your "
                    "result that the build was not checked against the library's source."
                ),
                "",
                *lines,
            ]
        )
    }


def page_line(record: Mapping[str, Any]) -> str:
    """One line of the build recipe page for `record`."""
    installed = ", ".join(f"`{name}`" for name in record.get("installed") or []) or "none"
    line = f"- Estate libraries of `{record.get('repository')}` installed from source: {installed}"
    skipped = [
        f"`{entry.get('library')}` ({' '.join(str(entry.get('why') or '').split())[:120]})"
        for entry in record.get("skipped") or []
    ]
    return line + (f"; skipped: {', '.join(skipped)}" if skipped else "")

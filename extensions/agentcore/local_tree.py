"""The tree primitives of the local-first sessions.

A session on AgentCore works on its local disk and writes EFS only at the end: it *materialises* a
tree under a local work root (`choose_work_root`: `AA_LOCAL_WORK_ROOT` when set, else
`~/.cache/aa-work`, else `/tmp/aa-work`, the first writable candidate with `WORK_MIN_FREE_BYTES`
free), from a `TreeOrigin` - a source repository, a pin and the patches to lay on it in order -
exactly as `autonomous_agent.harness.corpus.make_clone` does it (`git init` · `fetch --depth 1` · `checkout
--detach FETCH_HEAD`) plus `git apply --whitespace=nowarn` per patch (one that does not apply is
recorded and skipped) and one local commit whose sha is the session's **base**; it then *publishes*
its own change as one patch (`tree_patch`: `corpus.capture_diff`'s semantics against the base, pinned
byte-equal by `tests/unit/test_local_tree.py`), and removes the tree.

**Members.** A
multirepo trial's tree is a *root* holding the start repository's clone (`<root>/<start>`) and a
`scratch/` of peer clones - `autonomous_agent.harness.multirepo.prepare_workspace`'s layout. A `TreeOrigin` with
`members` names every repository of the estate (`Member`: its bare mirror, pin, destination under the
root, whether it is cloned eagerly); `materialise` clones the eager members and every member a patch
touches, applies each patch split by repository prefix (`split_patch` - the `diff --git a/<repo>/…`
shape `multirepo.collect` publishes) with `git apply -p2` inside the member, and reports `bases` per
repository; `multi_patch` is `multirepo.collect(...)[0]` re-spelled (byte-equal, pinned by
`tests/unit/test_local_tree_members.py`); `land_multi` lands such a patch into a root, cloning a
member the root lacks. `SESSION_FILES` (`.aa-build.lock`, `.mvn/maven.config`) are the session's
environment, never a change: skipped untracked and excluded from the tracked diff.

**Tolerant apply.** Every
patch `materialise` and `land_multi` lay goes through `apply_patch`: plain `git apply` first; when it
fails and the patch adds files the tree already holds, those blocks are taken out (`skipped_identical`
when the bytes are equal, `kept_existing` when they differ) and the rest applied - two parallel
stories that add the same helper file do not cost the second story its whole patch.

Standard library only, Python 3.12 syntax only: the arm image runs `arm_server` on its own
`/usr/bin/python3.12` and holds `extensions/` only, so this module may import nothing from
`autonomous_agent`, the harness included (`autonomous_agent/harness/gate_scratch.py`
keeps its own chooser of the same shape, re-spelled here). `shutil.disk_usage`, `/proc/mounts` and
the `git` runner are injectable so the choices are tested without a disk of the measured size.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from extensions.agentcore import constants
from extensions.agentcore.constants import PUBLISH_DISCARDED, PUBLISH_PATCH

#: The operator's override: the one directory to work under.
WORK_ROOT_ENV = "AA_LOCAL_WORK_ROOT"
#: The defaults, in order, when the override is not set.
DEFAULT_WORK_ROOTS: tuple[str, ...] = constants.WORK_ROOTS
#: Room a session needs: a train-ticket clone with its Maven output is well under 1 GiB; a Node tree
#: with `node_modules` ~1 GB. 2 GiB covers one tree with margin (the gate asks for 4 for two).
WORK_MIN_FREE_BYTES = constants.WORK_MIN_FREE_BYTES
#: Files above this are excluded from a published patch (`corpus._MAX_NEW_FILE_BYTES`): a binary or a
#: vendored bundle tells a scorer nothing and would dominate the artifact.
MAX_NEW_FILE_BYTES = constants.MAX_NEW_FILE_BYTES
#: The Developers' build lock at the tree's root (`corpus.BUILD_LOCK_FILE`): never a change. Only the
#: root one - the same name deeper in the tree is somebody's file.
BUILD_LOCK_FILE = ".aa-build.lock"
#: The forked-compiler switch `agent_server` writes into a materialised tree on a small open-files
#: limit - session environment, never a change.
MAVEN_CONFIG_FILE = ".mvn/maven.config"
#: The files at a repository's root that belong to the session, not to the change: skipped as
#: untracked and excluded (`:(exclude)`) from the tracked diff by `tree_patch` and `multi_patch`.
SESSION_FILES: tuple[str, ...] = (BUILD_LOCK_FILE, MAVEN_CONFIG_FILE)
#: The Node test reports a session writes - `toolchain.NODE.report_globs` and
#: `multirepo.TEST_REPORT_GLOBS`, re-spelled (this module imports neither); `test_diff_excludes_test_reports`
#: pins the three equal. The run's output, not a change: skipped as untracked at any depth and
#: `:(exclude,glob)`d from the tracked diff (e.g. a dependency's `test/results/junit.xml`).
TEST_REPORT_GLOBS: tuple[str, ...] = ("**/test/results/*.xml", "**/junit*.xml", "**/xunit*.xml")
#: The run's own directories, at any depth - `multirepo.RUN_DIRECTORIES`,
#: re-spelled: the pipeline's `.aa/` and a child's `.parity-scratch/` copy of the tree.
RUN_DIRECTORIES: tuple[str, ...] = (".aa", ".parity-scratch")
#: The one diff exclusion list (`multirepo.DIFF_EXCLUSIONS`, re-spelled - this module imports nothing
#: from the harness; the suite pins the two equal).
DIFF_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "root_files": (BUILD_LOCK_FILE,),
    "directories": RUN_DIRECTORIES,
    "globs": TEST_REPORT_GLOBS,
}
#: The pathspecs that keep `SESSION_FILES`, `TEST_REPORT_GLOBS` and `RUN_DIRECTORIES` out of a tracked diff.
_EXCLUDE_SESSION_FILES: tuple[str, ...] = (
    tuple(f":(exclude){name}" for name in SESSION_FILES)
    + tuple(f":(exclude,glob){glob}" for glob in TEST_REPORT_GLOBS)
    + tuple(f":(exclude,glob)**/{name}/**" for name in RUN_DIRECTORIES)
)
#: The scratch directory of a members root - `multirepo.prepare_workspace`'s.
SCRATCH_DIRNAME = "scratch"
#: Directories the repository walk never enters (`multirepo.PRUNED_DIRS`, re-spelled).
_PRUNED_DIRS: frozenset[str] = frozenset({"node_modules", ".git"})
#: git's empty tree - the last-resort diff baseline (`multirepo._EMPTY_TREE`).
_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
#: The identity of the materialisation commit.
_COMMIT_IDENTITY: tuple[str, ...] = ("-c", "user.name=aa", "-c", "user.email=aa@local")
_COMMIT_MESSAGE = "aa: materialised"
#: How much of a failing `git apply`'s stderr a report keeps.
_ERROR_TAIL = 800

_GIB = 1024**3

Git = Callable[..., "subprocess.CompletedProcess[str]"]


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A git `glob` pathspec as a regex (`multirepo._glob_regex`): `**/` = zero or more directories,
    `*` = within one segment."""
    out = []
    i = 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return re.compile("".join(out) + r"\Z")


_TEST_REPORT_RES = tuple(_glob_regex(g) for g in TEST_REPORT_GLOBS)


def is_test_report(rel: str) -> bool:
    """Whether a tree-relative path is a test report (`TEST_REPORT_GLOBS`)."""
    return any(rx.match(rel) for rx in _TEST_REPORT_RES)


def in_run_directory(rel: str) -> bool:
    """Whether a tree-relative path sits under a `RUN_DIRECTORIES` entry, at any depth."""
    return any(part in RUN_DIRECTORIES for part in rel.split("/")[:-1])


def run_git(
    *args: str, cwd: str | os.PathLike[str] | None = None
) -> subprocess.CompletedProcess[str]:
    """The default `git` runner: never raises, the caller reads `returncode`/`stderr`."""
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=False
    )


def _check(proc: subprocess.CompletedProcess[str], what: str) -> None:
    if proc.returncode != 0:
        raise RuntimeError(f"{what} failed (rc {proc.returncode}): {proc.stderr[-_ERROR_TAIL:]}")


# --- origin -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Member:
    """One repository of a multirepo origin: `repo` (the service name - the clone's directory name),
    `dest` (relative to the tree root: `<start>` for the start repository, `scratch/<repo>` for a
    peer), `source` (the estate's bare mirror, `<bare>/<repo>.git`), `pin` (the mirror's HEAD; empty
    = the mirror's HEAD at clone time), `eager` (cloned before any patch names it - the start)."""

    repo: str
    dest: str
    source: str
    pin: str
    eager: bool

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, mapping: Mapping[str, Any]) -> Member:
        """`ValueError` for a non-mapping, an empty or non-string `repo`/`dest`, a non-string
        `source`/`pin` or a non-boolean `eager`."""
        if not hasattr(mapping, "get"):
            raise ValueError(f"member must be a mapping, got {type(mapping).__name__}")
        repo, dest = mapping.get("repo"), mapping.get("dest")
        if not isinstance(repo, str) or not repo:
            raise ValueError("member.repo must be a non-empty string")
        if not isinstance(dest, str) or not dest:
            raise ValueError(f"member {repo}: dest must be a non-empty string")
        source, pin, eager = mapping.get("source"), mapping.get("pin", ""), mapping.get("eager")
        if not isinstance(source, str):
            raise ValueError(  # noqa: TRY004 - a malformed payload, not a wrong argument type
                f"member {repo}: source must be a string"
            )
        if not isinstance(pin, str):
            raise ValueError(  # noqa: TRY004 - a malformed payload, not a wrong argument type
                f"member {repo}: pin must be a string"
            )
        if not isinstance(eager, bool):
            raise ValueError(  # noqa: TRY004 - a malformed payload, not a wrong argument type
                f"member {repo}: eager must be a boolean"
            )
        return cls(repo=repo, dest=dest, source=source, pin=pin, eager=eager)


@dataclass(frozen=True)
class TreeOrigin:
    """Where a session's tree comes from: `source` (a repository `git fetch` reads - the corpus mirror
    on EFS), `pin` (the commit), `patches` (paths of the patches to apply in order - the origin patch,
    then the landed story patches), `members` (the estate's repositories when the tree is a multirepo
    root - empty for a single tree, whose JSON then carries no `members` key)."""

    source: str
    pin: str
    patches: tuple[str, ...] = ()
    members: tuple[Member, ...] = ()

    def to_json(self) -> dict[str, Any]:
        document: dict[str, Any] = {
            "source": self.source,
            "pin": self.pin,
            "patches": list(self.patches),
        }
        if self.members:
            document["members"] = [member.to_json() for member in self.members]
        return document

    @classmethod
    def from_json(cls, mapping: Mapping[str, Any]) -> TreeOrigin:
        """`ValueError` for a missing or non-string `source`/`pin`, a non-list `patches` or a
        non-string entry in it, a non-list `members` or an invalid member; a missing `patches` or
        `members` reads as none."""
        if not hasattr(mapping, "get"):
            raise ValueError(f"origin must be a mapping, got {type(mapping).__name__}")
        source, pin = mapping.get("source"), mapping.get("pin")
        if not isinstance(source, str) or not source:
            raise ValueError("origin.source must be a non-empty string")
        if not isinstance(pin, str) or not pin:
            raise ValueError("origin.pin must be a non-empty string")
        patches = mapping.get("patches", [])
        if not isinstance(patches, (list, tuple)) or not all(isinstance(p, str) for p in patches):
            raise ValueError("origin.patches must be a list of path strings")
        members = mapping.get("members", [])
        if not isinstance(members, (list, tuple)):
            raise ValueError(  # noqa: TRY004 - a malformed payload, not a wrong argument type
                "origin.members must be a list of members"
            )
        return cls(
            source=source,
            pin=pin,
            patches=tuple(patches),
            members=tuple(Member.from_json(member) for member in members),
        )

    def start_member(self) -> Member | None:
        """The start repository: the first eager member, else the first member; `None` without
        members."""
        return start_of(self.members)


def start_of(members: Sequence[Member]) -> Member | None:
    """The first eager member, else the first; `None` for no members."""
    for member in members:
        if member.eager:
            return member
    return members[0] if members else None


# --- work root --------------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkRoot:
    """What was chosen and why: `path` (created, writable), the mount's `fstype`, the measured
    `free_bytes`/`total_bytes`, and `reason` (empty, or why each earlier candidate was skipped)."""

    path: Path
    fstype: str
    free_bytes: int
    total_bytes: int
    reason: str

    def as_dict(self) -> dict[str, Any]:
        document = asdict(self)
        document["path"] = str(self.path)
        return document


def _gib(count: int) -> str:
    return f"{count / _GIB:.1f}"


def default_candidates(env: Mapping[str, str]) -> list[Path]:
    """`AA_LOCAL_WORK_ROOT` alone when set; else `DEFAULT_WORK_ROOTS`, `~` expanded."""
    named = (env.get(WORK_ROOT_ENV) or "").strip()
    if named:
        return [Path(named).expanduser()]
    return [Path(root).expanduser() for root in DEFAULT_WORK_ROOTS]


def fstype_of(path: str | os.PathLike[str], *, mounts_text: str | None = None) -> str:
    """The filesystem type of the mount holding `path` - the longest mount point that prefixes the
    path's real location in `/proc/mounts` (or `mounts_text`); `unknown` when none does or the table
    cannot be read (`gate_scratch.fstype_of`, re-spelled)."""
    if mounts_text is None:
        try:
            mounts_text = Path("/proc/mounts").read_text(encoding="utf-8")
        except OSError:
            return "unknown"
    real = os.path.realpath(str(path))
    best: tuple[int, str] | None = None
    for line in mounts_text.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        point, fstype = parts[1].replace("\\040", " "), parts[2]
        under = real == point or real.startswith(point.rstrip("/") + "/")
        if under and (best is None or len(point) > best[0]):
            best = (len(point), fstype)
    return best[1] if best is not None else "unknown"


def _probe(
    candidate: Path, disk_usage: Callable[[str | os.PathLike[str]], Any]
) -> tuple[Any | None, str]:
    """Create `candidate`, write and remove a marker, measure its disk; `(usage, "")` or
    `(None, <why not>)`."""
    try:
        candidate.mkdir(parents=True, exist_ok=True)
        marker = candidate / ".aa-work-probe"
        marker.write_text("probe\n", encoding="utf-8")
        marker.unlink()
    except OSError as exc:
        return None, f"{candidate}: not writable ({type(exc).__name__}: {exc})"
    try:
        return disk_usage(candidate), ""
    except OSError as exc:
        return None, f"{candidate}: no disk figures ({type(exc).__name__}: {exc})"


def choose_work_root(
    env: Mapping[str, str],
    *,
    candidates: Sequence[str | os.PathLike[str]] | None = None,
    disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
    mounts_text: str | None = None,
    min_free_bytes: int = WORK_MIN_FREE_BYTES,
) -> WorkRoot | None:
    """The first of `candidates` (default `default_candidates(env)`) that can be created, written and
    has `min_free_bytes` free, with every skipped candidate's reason; `None` when nothing fits - the
    caller refuses with `REASON_DISK`."""
    skipped: list[str] = []
    chosen = candidates if candidates is not None else default_candidates(env)
    for candidate in [Path(c) for c in chosen]:
        usage, why = _probe(candidate, disk_usage)
        if usage is None:
            skipped.append(why)
            continue
        free, total = int(usage.free), int(usage.total)
        if free < min_free_bytes:
            skipped.append(
                f"{candidate}: {_gib(free)} GiB free, under the {_gib(min_free_bytes)} GiB a "
                "session needs"
            )
            continue
        return WorkRoot(
            path=candidate,
            fstype=fstype_of(candidate, mounts_text=mounts_text),
            free_bytes=free,
            total_bytes=total,
            reason="; ".join(skipped),
        )
    return None


def local_disk(
    path: str | os.PathLike[str],
    *,
    disk_usage: Callable[[str | os.PathLike[str]], Any] = shutil.disk_usage,
    mounts_text: str | None = None,
) -> dict[str, Any]:
    """`{"path", "fstype", "free_bytes", "total_bytes"}` of the disk holding `path` (zeros when it
    cannot be measured) - the `container/limits` event's `local_disk`."""
    try:
        usage = disk_usage(path)
        free, total = int(usage.free), int(usage.total)
    except OSError:
        free, total = 0, 0
    return {
        "path": str(path),
        "fstype": fstype_of(path, mounts_text=mounts_text),
        "free_bytes": free,
        "total_bytes": total,
    }


# --- materialise ------------------------------------------------------------------------------


@dataclass
class MaterialiseReport:
    """`path` (the tree - the root under members), `base` (the commit the session's change is measured
    against - the start repository's under members), `files` (tracked files, summed over the clones),
    `seconds`, `patches` (one `{"path", "applied", "error"}` per origin patch, in order; under members
    also `"repos": {repo: applied}`), `bases` (`{repo: sha}` per cloned member; empty for a single
    tree), `members` (`{"repo", "dest", "cloned"}` per member; empty for a single tree)."""

    path: Path
    base: str
    files: int
    seconds: float
    patches: list[dict[str, Any]] = field(default_factory=list)
    bases: dict[str, str] = field(default_factory=dict)
    members: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        document = asdict(self)
        document["path"] = str(self.path)
        return document


def materialise(
    origin: TreeOrigin, dest: str | os.PathLike[str], *, git: Git | None = None
) -> MaterialiseReport:
    """`make_clone`'s shape, then the patches in order, then one local commit (see the module
    docstring). A tree already at `dest` is replaced. A patch that does not apply is recorded with
    the tail of `git apply`'s stderr and the rest continue. `base` is `HEAD` after the commit attempt:
    the new commit when a patch changed anything, the pin's sha otherwise. Raises `RuntimeError` when
    the clone itself fails (no source, no such pin). With `origin.members`, `dest` is the root and
    the work is `_materialise_members`'."""
    run = git or run_git
    started = time.monotonic()
    tree = Path(dest)
    if tree.exists():
        remove_tree(tree)
    tree.parent.mkdir(parents=True, exist_ok=True)
    if origin.members:
        return _materialise_members(origin, tree, run, started)
    _check(run("init", "-q", str(tree)), f"git init {tree}")
    _check(
        run("fetch", "-q", "--depth", "1", origin.source, origin.pin, cwd=tree),
        f"git fetch {origin.source} {origin.pin}",
    )
    _check(run("checkout", "-q", "--detach", "FETCH_HEAD", cwd=tree), "git checkout FETCH_HEAD")
    patches: list[dict[str, Any]] = []
    for patch in origin.patches:
        try:
            text = Path(patch).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            patches.append(
                {"path": str(patch), "applied": False, "error": f"can't open patch: {exc}"}
            )
            continue
        # An added file an earlier patch already created never refuses this one whole.
        result = apply_patch(run, text, tree)
        patches.append(
            {
                "path": str(patch),
                "applied": result.applied,
                "error": result.error,
                **landing_lists(result),
            }
        )
    if patches:
        _check(run("add", "-A", cwd=tree), "git add -A")
        # Nothing staged → rc 1 ("nothing to commit"): the base is then the pin itself.
        run(*_COMMIT_IDENTITY, "commit", "-q", "-m", _COMMIT_MESSAGE, cwd=tree)
    head = run("rev-parse", "HEAD", cwd=tree)
    _check(head, "git rev-parse HEAD")
    listed = run("ls-files", "-z", cwd=tree)
    _check(listed, "git ls-files")
    files = sum(1 for entry in listed.stdout.split("\0") if entry)
    return MaterialiseReport(
        path=tree,
        base=head.stdout.strip(),
        files=files,
        seconds=round(time.monotonic() - started, 3),
        patches=patches,
    )


def _tracked_files(run: Git, repo: Path) -> int:
    listed = run("ls-files", "-z", cwd=repo)
    _check(listed, f"git ls-files ({repo})")
    return sum(1 for entry in listed.stdout.split("\0") if entry)


def _head(run: Git, repo: Path) -> str:
    head = run("rev-parse", "HEAD", cwd=repo)
    _check(head, f"git rev-parse HEAD ({repo})")
    return head.stdout.strip()


def _clone_member(run: Git, member: Member, path: Path) -> None:
    """`git clone -q <source> <path>`, then detached at `pin` when one is given; `RuntimeError`
    when either fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _check(run("clone", "-q", member.source, str(path)), f"git clone {member.source}")
    if member.pin:
        _check(
            run("checkout", "-q", "--detach", member.pin, cwd=path),
            f"git checkout {member.pin} ({member.repo})",
        )


def _read_patch(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _materialise_members(
    origin: TreeOrigin, root: Path, run: Git, started: float
) -> MaterialiseReport:
    """`materialise` of a multirepo root: clone every eager member and every member a patch touches
    (`_clone_member`), make `scratch/`, apply each patch's sections inside their members (a section
    for a repository no member names is recorded `{applied: False, error: "no member <repo>"}`), one
    local commit per changed member; `bases` per cloned member, `base` the start's."""
    root.mkdir(parents=True, exist_ok=True)
    texts = [(patch, _read_patch(patch)) for patch in origin.patches]
    sections = [(patch, split_patch(text)) for patch, text in texts]
    touched = {repo for _, split in sections for repo in split}
    cloned: dict[str, Path] = {}
    for member in origin.members:
        if member.eager or member.repo in touched:
            path = root / member.dest
            _clone_member(run, member, path)
            cloned[member.repo] = path
    (root / SCRATCH_DIRNAME).mkdir(parents=True, exist_ok=True)
    patches: list[dict[str, Any]] = []
    for patch, split in sections:
        repos: dict[str, bool] = {}
        errors: list[str] = []
        for repo, section in split.items():
            clone = cloned.get(repo)
            if clone is None:
                repos[repo] = False
                errors.append(f"no member {repo}")
                continue
            applied = apply_patch(run, section, clone, strip=2)
            repos[repo] = applied.applied
            if not applied.applied:
                errors.append(f"{repo}: {applied.error}")
        patches.append(
            {
                "path": str(patch),
                "applied": all(repos.values()),
                "error": "; ".join(errors),
                "repos": repos,
            }
        )
    if patches:
        for path in cloned.values():
            _check(run("add", "-A", cwd=path), f"git add -A ({path})")
            # Nothing staged → rc 1 ("nothing to commit"): the base is then the pin itself.
            run(*_COMMIT_IDENTITY, "commit", "-q", "-m", _COMMIT_MESSAGE, cwd=path)
    bases = {repo: _head(run, path) for repo, path in cloned.items()}
    start = start_of(origin.members)
    base = bases.get(start.repo, "") if start is not None else ""
    return MaterialiseReport(
        path=root,
        base=base,
        files=sum(_tracked_files(run, path) for path in cloned.values()),
        seconds=round(time.monotonic() - started, 3),
        patches=patches,
        bases=bases,
        members=[
            {"repo": member.repo, "dest": member.dest, "cloned": member.repo in cloned}
            for member in origin.members
        ],
    )


def remove_tree(path: str | os.PathLike[str]) -> bool:
    """`shutil.rmtree(ignore_errors=True)`; True when nothing is left at `path`."""
    shutil.rmtree(path, ignore_errors=True)
    return not os.path.lexists(path)


def tree_bytes(path: str | os.PathLike[str]) -> int:
    """The size of every file under `path`, `.git` skipped (what a session's tree costs the disk);
    0 for a path that does not exist."""
    total = 0
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for name in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except OSError:
                continue
    return total


# --- patch ------------------------------------------------------------------------------------


def new_file_section(rel: str, body: str) -> str:
    """One applicable unified-diff section for a file absent at the base - `corpus.new_file_section`,
    copied exactly: `new file mode 100644`, `--- /dev/null`, `+++ b/<p>`, `@@ -0,0 +1,N @@`, the
    no-newline marker; an empty file is the mode line with no hunk."""
    lines = body.splitlines()
    head = f"diff --git a/{rel} b/{rel}\nnew file mode 100644\n--- /dev/null\n+++ b/{rel}\n"
    if not lines:
        return head
    hunk = f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{ln}\n" for ln in lines)
    if not body.endswith("\n"):
        hunk += "\\ No newline at end of file\n"
    return head + hunk


def tree_patch(tree: str | os.PathLike[str], base: str, *, git: Git | None = None) -> str:
    """`corpus.capture_diff(tree, base)`, byte for byte: `git diff <base>` (staged, unstaged and
    committed) plus every `?? ` line of `git status --porcelain -uall` as an applicable new-file
    section, files above `MAX_NEW_FILE_BYTES`, the root `SESSION_FILES` and every `TEST_REPORT_GLOBS`
    match skipped (untracked, and `:(exclude)`d from the tracked diff)."""
    run = git or run_git
    root = Path(tree)
    out = [run("diff", base, "--", ".", *_EXCLUDE_SESSION_FILES, cwd=root).stdout]
    for line in run("status", "--porcelain", "-uall", cwd=root).stdout.splitlines():
        if not line.startswith("?? "):
            continue
        rel = line[3:].strip()
        if rel in SESSION_FILES or is_test_report(rel) or in_run_directory(rel):
            continue
        path = root / rel
        if not path.is_file() or path.stat().st_size > MAX_NEW_FILE_BYTES:
            continue
        try:
            body = path.read_text(errors="replace")
        except OSError:
            continue
        out.append(new_file_section(rel, body))
    return "".join(out)


_HEADER = re.compile(r"^diff --git a/(.*) b/(.*)$", re.MULTILINE)


def touched_paths(patch_text: str) -> list[str]:
    """The `b/` side of every `diff --git a/<p> b/<p>` header, sorted, unique."""
    return sorted({match.group(2) for match in _HEADER.finditer(patch_text)})


def split_patch(patch_text: str) -> dict[str, str]:
    """A repository-prefixed patch (`multirepo.collect`'s shape - every path `<repo>/…`) split into
    one text per repository, keyed by the first path component of each `diff --git` header's `b/`
    side, in order of first appearance; a header whose path has no `/` goes under `""`. Each
    repository's sections are concatenated in order and end with exactly one newline (the blank
    line `collect` joins repositories with is dropped). Text before the first header is dropped."""
    sections: dict[str, list[str]] = {}
    headers = list(_HEADER.finditer(patch_text))
    for index, match in enumerate(headers):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(patch_text)
        path = match.group(2)
        repo = path.split("/", 1)[0] if "/" in path else ""
        sections.setdefault(repo, []).append(patch_text[match.start() : end].rstrip("\n") + "\n")
    return {repo: "".join(parts) for repo, parts in sections.items()}


def repos_of(patch_text: str) -> list[str]:
    """The repository prefixes of a repository-prefixed patch, sorted (the `""` key of a header with
    no prefix included when present)."""
    return sorted(split_patch(patch_text))


# --- tolerant apply ----------------------------------------------------------------------------


@dataclass
class ApplyResult:
    """One `apply_patch`: `applied`, `files` (the `diff --git` paths applied), `skipped_identical`
    (added files the tree already held byte-equal), `kept_existing` (added files the tree held with
    other content - the tree's version stays), `error` (the tail of `git apply`'s stderr)."""

    applied: bool
    files: int = 0
    skipped_identical: list[str] = field(default_factory=list)
    kept_existing: list[str] = field(default_factory=list)
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_NO_NEWLINE = "\\ No newline at end of file"


def _blocks(patch_text: str) -> tuple[str, list[str]]:
    """The text before the first `diff --git` header, then one text per `diff --git` block."""
    headers = list(_HEADER.finditer(patch_text))
    if not headers:
        return patch_text, []
    blocks = [
        patch_text[match.start() : headers[i + 1].start() if i + 1 < len(headers) else None]
        for i, match in enumerate(headers)
    ]
    return patch_text[: headers[0].start()], blocks


def _is_added(block: str) -> bool:
    head = block.split("\n@@", 1)[0]
    return any(line.startswith("new file mode ") for line in head.splitlines())


def _stripped(path: str, strip: int) -> str:
    """A `b/`-side path with the `-p<strip>` components dropped (`b/` counts as one)."""
    parts = f"b/{path}".split("/")
    return "/".join(parts[strip:])


def added_files(patch_text: str) -> list[str]:
    """The `b/` path of every `diff --git` block that carries `new file mode`, in patch order."""
    _, blocks = _blocks(patch_text)
    out = []
    for block in blocks:
        match = _HEADER.match(block)
        if match is not None and _is_added(block):
            out.append(match.group(2))
    return out


def _added_content(block: str) -> bytes | None:
    """The bytes an added-file block creates, from its `+` lines (one hunk; the no-newline marker
    drops the last newline); `None` when it cannot be told (a binary patch, more than one hunk)."""
    if "GIT binary patch" in block or "Binary files " in block:
        return None
    lines = block.splitlines()
    hunks = [i for i, line in enumerate(lines) if line.startswith("@@")]
    if not hunks:
        return b""
    if len(hunks) > 1:
        return None
    body: list[str] = []
    no_newline = False
    for line in lines[hunks[0] + 1 :]:
        if line.startswith("+"):
            body.append(line[1:])
        elif line.startswith(_NO_NEWLINE):
            no_newline = True
    text = "".join(f"{line}\n" for line in body)
    if no_newline and text.endswith("\n"):
        text = text[:-1]
    return text.encode("utf-8")


def _git_apply(
    run: Git, patch_text: str, cwd: Path, strip: int, *extra: str
) -> subprocess.CompletedProcess[str]:
    """`git apply [-p<strip>] --whitespace=nowarn <extra> <tmp>`, the text through a temporary file
    because the runner takes arguments only."""
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", suffix=".patch", prefix="aa-apply-", delete=False
    ) as handle:
        handle.write(patch_text)
        name = handle.name
    strip_args = () if strip == 1 else (f"-p{strip}",)
    try:
        return run("apply", *strip_args, "--whitespace=nowarn", *extra, name, cwd=cwd)
    finally:
        try:
            os.unlink(name)
        except OSError:
            pass


def _tail(proc: subprocess.CompletedProcess[str]) -> str:
    return (proc.stderr or proc.stdout or f"git apply exited {proc.returncode}")[
        -_ERROR_TAIL:
    ].strip()


def apply_patch(
    run: Git, patch_text: str, cwd: str | os.PathLike[str], *, strip: int = 1
) -> ApplyResult:
    """Plain `git apply` first; when it fails and the patch adds files that already exist under
    `cwd`, those blocks are taken out - `skipped_identical` when the tree's bytes equal the block's,
    `kept_existing` otherwise (the tree's version stays) - and the rest is applied (nothing left is a
    landing). Any other failure is refused whole with the tail of `git apply`'s stderr."""
    tree = Path(cwd)
    first = _git_apply(run, patch_text, tree, strip)
    if first.returncode == 0:
        return ApplyResult(applied=True, files=len(touched_paths(patch_text)))
    preamble, blocks = _blocks(patch_text)
    kept: list[str] = []
    skipped: list[str] = []
    kept_existing: list[str] = []
    for block in blocks:
        match = _HEADER.match(block)
        target = tree / _stripped(match.group(2), strip) if match is not None else None
        if match is None or target is None or not _is_added(block) or not target.is_file():
            kept.append(block)
            continue
        rel = _stripped(match.group(2), strip)
        content = _added_content(block)
        try:
            same = content is not None and target.read_bytes() == content
        except OSError:
            same = False
        (skipped if same else kept_existing).append(rel)
    if not skipped and not kept_existing:
        return ApplyResult(applied=False, error=_tail(first))
    if not kept:
        return ApplyResult(applied=True, skipped_identical=skipped, kept_existing=kept_existing)
    rest = preamble + "".join(kept)
    second = _git_apply(run, rest, tree, strip)
    if second.returncode != 0:
        return ApplyResult(
            applied=False,
            skipped_identical=skipped,
            kept_existing=kept_existing,
            error=_tail(second),
        )
    return ApplyResult(
        applied=True,
        files=len(touched_paths(rest)),
        skipped_identical=skipped,
        kept_existing=kept_existing,
    )


def reverse_applies(
    run: Git, patch_text: str, cwd: str | os.PathLike[str], *, strip: int = 1
) -> bool:
    """`git apply --check -R`: every change of the patch is already present under `cwd`."""
    if not patch_text.strip():
        return False
    return _git_apply(run, patch_text, Path(cwd), strip, "--check", "-R").returncode == 0


def sections_of(patch_text: str, paths: Collection[str]) -> str:
    """The `diff --git` blocks of a patch whose `b/` path is one of `paths`, in patch order, each
    ending with one newline; `""` when the patch has no block for any of them.
    """
    wanted = set(paths)
    _, blocks = _blocks(patch_text)
    kept = []
    for block in blocks:
        match = _HEADER.match(block)
        if match is not None and match.group(2) in wanted:
            kept.append(block.rstrip("\n") + "\n")
    return "".join(kept)


def landing_lists(result: ApplyResult) -> dict[str, list[str]]:
    """The non-empty `skipped_identical` / `kept_existing` of a result, for an event or a report."""
    out: dict[str, list[str]] = {}
    if result.skipped_identical:
        out["skipped_identical"] = list(result.skipped_identical)
    if result.kept_existing:
        out["kept_existing"] = list(result.kept_existing)
    return out


# --- members: multi_patch / land_multi ----------------------------------------------------------


def _is_repo(path: Path) -> bool:
    return (path / ".git").exists()


def root_repos(root: str | os.PathLike[str], members: Sequence[Member]) -> dict[str, Path]:
    """Every repository under a members root, keyed by directory name: the start member's clone
    (when present) and every clone under `scratch/` - `multirepo.cloned_repos` re-spelled: `os.walk`
    with `node_modules`/`.git` pruned, stopping at a repository, any repository name counting whether
    a member names it or not."""
    base = Path(root)
    found: dict[str, Path] = {}
    start = start_of(members)
    if start is not None and _is_repo(base / start.dest):
        found[(base / start.dest).name] = base / start.dest
    scratch = base / SCRATCH_DIRNAME
    if not scratch.exists():
        return found
    for dirpath, dirnames, filenames in os.walk(scratch, topdown=True):
        here = Path(dirpath)
        if here != scratch and (".git" in dirnames or ".git" in filenames):
            found.setdefault(here.name, here)
            dirnames[:] = []
            continue
        dirnames[:] = sorted(d for d in dirnames if d not in _PRUNED_DIRS)
    return found


def _diff_baseline(run: Git, repo: Path) -> str:
    """`multirepo._diff_baseline` re-spelled: `@{upstream}`, `refs/remotes/origin/HEAD`, `HEAD`,
    else the empty tree."""
    for ref in ("@{upstream}", "refs/remotes/origin/HEAD", "HEAD"):
        out = run("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", cwd=repo).stdout
        if out.strip():
            return out.strip()
    return _EMPTY_TREE


def _prefix_diff(raw: str, prefix: str) -> str:
    """`multirepo.repo_diff`'s prefixing, byte for byte: `--- a/`/`+++ b/` and the `diff --git`
    header gain `<prefix>/`; an empty diff is `""`."""
    if not raw:
        return ""
    out = []
    for line in raw.splitlines():
        if line.startswith(("--- a/", "+++ b/")):
            head, path = line[:6], line[6:]
            out.append(f"{head}{prefix}/{path}")
        elif line.startswith("diff --git "):
            out.append(line.replace(" a/", f" a/{prefix}/").replace(" b/", f" b/{prefix}/"))
        else:
            out.append(line)
    return "\n".join(out) + "\n"


#: Directories a build or the pipeline writes into a clone: `multirepo.BUILD_OUTPUT_IGNORES`
#: re-spelled - this module imports nothing from the harness - and pinned equal by
#: `tests/unit/test_multi_patch_build_output.py`. A repository split out of a reactor has no copy of its
#: `.gitignore`, so without them every untracked build file would be intent-added into a published patch.
BUILD_OUTPUT_IGNORES: tuple[str, ...] = ("target/", "node_modules/", ".aa/", ".parity-scratch/")


def _ignore_build_output(path: Path) -> None:
    """Append `BUILD_OUTPUT_IGNORES` to the clone's own `.git/info/exclude` (once): an ignore rule applies
    to untracked paths only, so an edited tracked file under any of them still diffs."""
    if not (path / ".git").is_dir():
        return
    exclude = path / ".git" / "info" / "exclude"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    have = exclude.read_text(encoding="utf-8").splitlines() if exclude.exists() else []
    missing = [p for p in BUILD_OUTPUT_IGNORES if p not in have]
    if missing:
        with exclude.open("a", encoding="utf-8") as handle:
            handle.write("".join(f"{p}\n" for p in missing))


def multi_patch(
    root: str | os.PathLike[str],
    members: Sequence[Member],
    bases: Mapping[str, str],
    *,
    git: Git | None = None,
) -> str:
    """`multirepo.collect(cwd, scratch, services)[0]` re-spelled, byte for byte: every repository of
    `root_repos` (sorted by name) `git add -A -N .` then `git diff --no-color <base> -- .` with the
    `SESSION_FILES` excluded, `base` = `bases[repo]` else `_diff_baseline` (the clone-at commit of a
    repository the session cloned itself), paths prefixed `<repo>/`, the non-empty diffs joined
    with a blank line."""
    run = git or run_git
    diffs = []
    for repo, path in sorted(root_repos(root, members).items()):
        _ignore_build_output(path)
        run("add", "-A", "-N", ".", cwd=path)
        base = bases.get(repo) or _diff_baseline(run, path)
        raw = run("diff", "--no-color", base, "--", ".", *_EXCLUDE_SESSION_FILES, cwd=path).stdout
        text = _prefix_diff(raw, repo)
        if text.strip():
            diffs.append(text)
    return "\n".join(diffs)


def land_multi(
    root: str | os.PathLike[str],
    members: Sequence[Member],
    patch_text: str,
    *,
    git: Git | None = None,
) -> list[dict[str, Any]]:
    """Land a repository-prefixed patch into a members root: for every repository of `split_patch`
    (sorted), the member's `<root>/<dest>` (an unknown repository: `scratch/<repo>`, landed into
    when a clone is already there), cloned from the member's source when missing (`cloned: True`;
    no member or no source → `applied: False, error: "no member <repo>"`), then `git apply -p2`.
    Returns `[{repo, applied, files, error, cloned}]` - `files` the section's `diff --git` paths."""
    run = git or run_git
    base = Path(root)
    by_repo = {member.repo: member for member in members}
    results: list[dict[str, Any]] = []
    for repo, section in sorted(split_patch(patch_text).items()):
        member = by_repo.get(repo)
        path = base / (member.dest if member is not None else f"{SCRATCH_DIRNAME}/{repo}")
        result: dict[str, Any] = {
            "repo": repo,
            "applied": False,
            "files": 0,
            "error": "",
            "cloned": False,
        }
        if not _is_repo(path):
            if member is None or not member.source:
                result["error"] = f"no member {repo}"
                results.append(result)
                continue
            try:
                _clone_member(run, member, path)
            except RuntimeError as exc:
                result["error"] = str(exc)[-_ERROR_TAIL:]
                results.append(result)
                continue
            result["cloned"] = True
        # A duplicate added file never refuses the section whole.
        applied = apply_patch(run, section, path, strip=2)
        result["applied"] = applied.applied
        result["files"] = applied.files if applied.applied else 0
        result["error"] = applied.error
        result.update(landing_lists(applied))
        results.append(result)
    return results


# --- publish ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class PublishReport:
    """`how` (`PUBLISH_PATCH` | `PUBLISH_DISCARDED`), `destination` (the file written, or the reason
    nothing was), `files`, `bytes`, `seconds` - the `efs/published` event's fields."""

    how: str
    destination: str
    files: int
    bytes: int
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def publish_patch(
    tree: str | os.PathLike[str],
    base: str,
    destination: str | os.PathLike[str],
    *,
    git: Git | None = None,
) -> PublishReport:
    """Write `tree_patch(tree, base)` - an empty one too, so a reader finds a file - to
    `destination` (parent created)."""
    started = time.monotonic()
    text = tree_patch(tree, base, git=git)
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8")
    target.write_bytes(data)
    return PublishReport(
        how=PUBLISH_PATCH,
        destination=str(target),
        files=1,
        bytes=len(data),
        seconds=round(time.monotonic() - started, 3),
    )


def discarded(reason: str) -> PublishReport:
    """Nothing published, and why (the test preflight's publish)."""
    return PublishReport(how=PUBLISH_DISCARDED, destination=reason, files=0, bytes=0, seconds=0.0)

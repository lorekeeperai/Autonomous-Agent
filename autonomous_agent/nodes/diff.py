"""What the run actually changed in its workspace, rendered from the workspace itself.

An `Implementation` is a *summary* of work — a list of file paths, a test command. A model handed
only that summary may describe work that did not happen or files nothing touched. A path list is a
claim; the workspace is the record. So the change is rendered here, from the filesystem, by code.

Two consumers, and the split in `DiffRendering` exists for them:

- **`status.md`** takes the heading and the complete file list of `rendering.shown` when the run
  was configured to implement code, and points to `diff.patch` for the hunks; it embeds the bounded
  hunks only when no patch file is beside it. The line budgets bound that embedded copy.
- **`diff.patch`** in the run directory gets `rendering.full`, the complete patch with nothing
  withheld, because the human auditing a run must not be bounded by a model's context window.

`write_diff_artifact` never raises, for the reason the whole module is careful: a run must not fail
because it could not describe itself. A failure becomes `DIFF UNAVAILABLE` plus the reason, which is
deliberately not the same text as an empty diff — see `DIFF_UNAVAILABLE`.
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from autonomous_agent.config import BUILD_LOCK_FILE
from autonomous_agent.ledger import RunLedger, append_trace, write_artifact

#: Total diff lines the bounded rendering carries. A diff can run well past a thousand lines, mostly
#: test scaffolding, and the copy `status.md` embeds when no patch file is beside it must stay
#: readable. The number is
#: quoted into the rendering itself, because a reader that does not know hunks can be withheld reads
#: a truncated diff as a complete one, and that reader is a human as often as a model.
DIFF_LINE_BUDGET = 600
#: Per file, so one generated fixture cannot spend the whole budget and hide every other file.
DIFF_FILE_LINE_BUDGET = 150
#: A file larger than this contributes its inventory line and no content: a vendored bundle or a
#: binary is not something anyone reads in a report, and decoding it would cost more than it says.
DIFF_MAX_FILE_BYTES = 256 * 1024
#: Files rendered in the no-git case, where every file in the workspace is new. A backstop against a
#: workspace pointed somewhere unexpected rather than an expected limit.
DIFF_MAX_NEW_FILES = 200
#: Said verbatim when the diff could not be produced. Being blind has to look different from seeing
#: no changes, or a reader concludes that nothing was written because nothing was shown: the human
#: opening `status.md` would act on "no code changed" as a finding.
DIFF_UNAVAILABLE = "DIFF UNAVAILABLE"

_GIT_TIMEOUT_S = 30
#: Path fragments that mark a test file, so production code is rendered before test scaffolding when
#: the budget cannot hold both. Deliberately shallow — this decides *ordering*, not correctness, and
#: a misclassified file is still in the inventory and still rendered if the budget allows.
_TEST_DIR_PARTS = frozenset({"test", "tests", "testing", "__tests__", "spec"})
_TEST_NAME_SUFFIXES = ("_test.py", "_test.go", "Test.java", "Tests.java", "IT.java", ".spec.ts")

_TRACE_NODE = "diff"

#: Path segments that mark build output or the run's own furniture inside an estate's clones: a
#: clone without a `.gitignore` would otherwise list its `target/` classes or its `node_modules/`
#: tree as untracked work. The same names as the harness's build-output ignores, restated here
#: because the pipeline does not import the harness. `.parity-scratch` is a child's copy of
#: the tree.
_ESTATE_IGNORED_SEGMENTS = frozenset({"target", "node_modules", ".aa", ".parity-scratch"})
#: **The one diff exclusion list**, re-spelled from `autonomous_agent.harness.multirepo.DIFF_EXCLUSIONS`
#: - the build lock at a tree's root, the run's directories and the test reports at any depth - which
#: the pipeline does not import; `test_aa668_pipeline_diff_origin.py` pins the two equal.
DIFF_EXCLUSIONS: dict[str, tuple[str, ...]] = {
    "root_files": (BUILD_LOCK_FILE,),
    "directories": (".aa", ".parity-scratch"),
    "globs": ("**/test/results/*.xml", "**/junit*.xml", "**/xunit*.xml"),
}
#: The ledger key naming the patch files the workspace started with beyond its `HEAD`: a
#: harness's build overlay. `{"patches": [<path>, ...]}`; the diff is measured against `HEAD` with
#: them applied, so the overlay's own edits are not reported as the run's.
DIFF_ORIGIN_KEY = "diff_origin"
#: The key a session's origin is recorded under (`workspace_origin`: `source`, `pin`, `patches`) -
#: read for its `patches` when `DIFF_ORIGIN_KEY` is absent.
_SESSION_ORIGIN_KEY = "workspace_origin"
#: The directory whose children are an estate's peer clones (`<root>/scratch/<repo>/`).
_ESTATE_SCRATCH = "scratch"


class DiffRendering(NamedTuple):
    """One rendering of the run workspace, in two sizes.

    `shown` is bounded: `status.md` takes its file list and, without a patch file, its hunks;
    `full` is complete and goes to `diff.patch` in the run directory, so the human auditing the run is
    not bounded by the model's budget. Keeping both means the bounded copy can be aggressive about
    truncation without any information being lost from the run. `files` and `truncated` are what the
    trace event reports.
    """

    shown: str
    full: str
    files: int
    truncated: bool


def _run_git(workspace: Path, *args: str, env: Mapping[str, str] | None = None) -> str | None:
    """`git` in the workspace, or None if it could not answer.

    None rather than an exception for every failure mode — git absent, not a repository, a corrupt
    index, a timeout — because the caller's job is to degrade to a plain rendering, not to fail. No
    shell, a fixed argument list and a timeout: this runs inside a graph node on a path a model chose
    the contents of.
    """
    try:
        completed = subprocess.run(
            ["git", "-C", str(workspace), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
            env=None if env is None else {**os.environ, **env},
        )
    except OSError, subprocess.SubprocessError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A git `glob` pathspec as a regex: `**/` = zero or more directories, `*` = within one segment."""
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


_EXCLUDED_GLOBS = tuple(_glob_regex(glob) for glob in DIFF_EXCLUSIONS["globs"])


def is_run_furniture(relative: str) -> bool:
    """Whether a tree-relative path is the run's furniture (`DIFF_EXCLUSIONS`), never a change."""
    return (
        relative in DIFF_EXCLUSIONS["root_files"]
        or any(part in DIFF_EXCLUSIONS["directories"] for part in relative.split("/")[:-1])
        or any(rx.match(relative) for rx in _EXCLUDED_GLOBS)
    )


def origin_patches(ledger: Mapping[str, Any]) -> list[str]:
    """The patch files the run's workspace started with beyond `HEAD`: `DIFF_ORIGIN_KEY`'s
    `patches`, else the session origin's. `[]` when the ledger names none or holds something else.
    """
    for key in (DIFF_ORIGIN_KEY, _SESSION_ORIGIN_KEY):
        origin = ledger.get(key)
        patches = origin.get("patches") if isinstance(origin, Mapping) else None
        if isinstance(patches, (list, tuple)) and patches:
            return [str(patch) for patch in patches]
    return []


def _origin_baseline(workspace: Path, patches: Sequence[str]) -> tuple[str, dict[str, str]]:
    """What the diff is measured against, and the blobs of that baseline the work tree's index does
    not track.

    `("HEAD", {})` without patches. With them: the tree of `HEAD` with every patch applied, written
    through a throw-away index into the workspace's own object store - nothing in the work tree or
    its index is touched. A patch that is missing or does not apply leaves `HEAD`: the overlay then
    reads as a change.
    """
    if not patches or _run_git(workspace, "rev-parse", "--verify", "HEAD") is None:
        return "HEAD", {}
    try:
        with tempfile.TemporaryDirectory(prefix="aa-diff-origin-") as scratch:
            env = {"GIT_INDEX_FILE": str(Path(scratch) / "index")}
            if _run_git(workspace, "read-tree", "HEAD", env=env) is None:
                return "HEAD", {}
            for patch in patches:
                resolved = str(Path(patch).resolve())
                if _run_git(workspace, "apply", "--cached", resolved, env=env) is None:
                    return "HEAD", {}
            tree = (_run_git(workspace, "write-tree", env=env) or "").strip()
    except OSError:
        return "HEAD", {}
    if not tree:
        return "HEAD", {}
    added: dict[str, str] = {}
    names = _run_git(workspace, "diff", "--name-only", "--diff-filter=A", "HEAD", tree) or ""
    for name in (line.strip() for line in names.splitlines()):
        blob = (_run_git(workspace, "rev-parse", f"{tree}:{name}") or "").strip()
        if name and blob:
            added[name] = blob
    return tree, added


def paths_since_origin(workspace: Path, patches: Sequence[str]) -> list[str] | None:
    """Every path of a work-tree root that differs from `HEAD` with `patches` applied - tracked
    differences and the untracked files git does not ignore, less a file the origin added and the run
    left as it was - or `None` when there is no such origin to measure against: no patches, one that
    is missing or does not apply, or a git that does not answer.

    The integration pass's changed modules read it (`nodes/integration.changed_modules`): unlike
    `changed_paths` nothing is taken off the list (no diff exclusions), so a caller that gets `None`
    and falls back to `git diff HEAD` differs from this by the origin's own paths and nothing else.
    """
    base, origin_added = _origin_baseline(workspace, patches)
    if base == "HEAD":
        return None
    tracked = _run_git(workspace, "diff", "--name-only", base)
    untracked = _run_git(workspace, "ls-files", "--others", "--exclude-standard")
    if tracked is None or untracked is None:
        return None
    paths: list[str] = []
    # A file the origin added is in that tree and not in the index: git names it among the tracked
    # differences (as deleted) and among the untracked files. It is no change while its bytes are
    # the origin's.
    for relative in dict.fromkeys(
        line.strip() for line in (tracked + "\n" + untracked).splitlines() if line.strip()
    ):
        if relative in origin_added and (workspace / relative).is_file():
            now = (_run_git(workspace, "hash-object", "--", relative) or "").strip()
            if now == origin_added[relative]:
                continue
        paths.append(relative)
    return paths


def _is_work_tree_root(workspace: Path) -> bool:
    """True only when `workspace` is itself the top of a git work tree.

    Not merely "is inside a repository": git walks *upwards*, so a run directory that happens to sit
    inside some other checkout would otherwise have that project's uncommitted edits reported as this
    run's work. The A/B harness points `ledger["workspace"]` at a corpus worktree, which is the case
    this exists for; an ordinary run's workspace is a fresh empty directory and takes the plain path
    below.
    """
    top = _run_git(workspace, "rev-parse", "--show-toplevel")
    if not top:
        return False
    try:
        return Path(top.strip()).resolve() == workspace.resolve()
    except OSError:  # pragma: no cover - an unresolvable path is simply not the work tree root
        return False


def _is_test_path(relative: str) -> bool:
    parts = relative.split("/")
    if _TEST_DIR_PARTS.intersection(parts[:-1]):
        return True
    name = parts[-1]
    return name.startswith("test_") or name.endswith(_TEST_NAME_SUFFIXES)


def _sorted_inventory(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Production files first, then tests, each alphabetically — and deduplicated.

    Sorted rather than left in git's order so the rendering is deterministic: the same workspace
    produces the same bytes, which is what makes two runs of the same task comparable.
    """
    unique = {relative: status for status, relative in entries}
    return sorted(
        ((status, relative) for relative, status in unique.items()),
        key=lambda entry: (_is_test_path(entry[1]), entry[1]),
    )


def _git_inventory(workspace: Path, patches: Sequence[str] = ()) -> list[tuple[str, str]]:
    """Every path that differs from the commit the workspace started at, plus every untracked file.

    Taken against `HEAD` rather than with a bare `git diff`, so staged work counts: a developer whose
    edit is in the index differs from neither the index nor the working tree, and a bare diff scores
    it as no change at all. Falls back to the worktree-vs-index form when `HEAD` cannot be resolved,
    which is a repository with no commits yet.
    """
    # Against `HEAD` with the origin patch(es) applied, when the ledger names any.
    base, origin_added = _origin_baseline(workspace, patches)
    name_status = _run_git(workspace, "diff", "--name-status", base)
    if name_status is None:
        name_status = _run_git(workspace, "diff", "--name-status") or ""
    entries = []
    for line in name_status.splitlines():
        fields = [field.strip() for field in line.split("\t") if field.strip()]
        if len(fields) >= 2:
            # A rename is `R100 <old> <new>`; the last field is the path that exists now.
            entries.append((fields[0], fields[-1]))
    untracked = _run_git(workspace, "ls-files", "--others", "--exclude-standard") or ""
    for relative in (line.strip() for line in untracked.splitlines()):
        if not relative:
            continue
        if relative in origin_added:
            # A file the origin added and the run left as it was is no change.
            now = (_run_git(workspace, "hash-object", "--", relative) or "").strip()
            if now == origin_added[relative]:
                continue
        entries.append(("A", relative))
    return _sorted_inventory(_without_furniture(entries))


def _plain_inventory(workspace: Path) -> tuple[list[tuple[str, str]], bool]:
    """Every file in a workspace that is not a checkout — all of which are this run's work.

    Returns whether the walk hit `DIFF_MAX_NEW_FILES`, because the rendering tells its reader the
    inventory is complete and that has to stop being said the moment it stops being true. A capped
    inventory is not a smaller diff, it is a diff that no longer lists every file.
    """
    entries: list[tuple[str, str]] = []
    capped = False
    for path in sorted(workspace.rglob("*")):
        if ".git" in path.parts or not path.is_file():
            continue
        relative = path.relative_to(workspace).as_posix()
        if relative == BUILD_LOCK_FILE:
            continue
        if len(entries) >= DIFF_MAX_NEW_FILES:
            capped = True
            break
        entries.append(("A", relative))
    return _sorted_inventory(entries), capped


def _estate_repositories(workspace: Path) -> list[str]:
    """The workspace-relative directories of an estate's repositories, sorted.

    A multirepo trial root holds `<start_repo>/` and `scratch/<repo>/`, each a clone, and is not a
    repository itself. Candidates are the workspace's direct children and the children of
    `scratch/`, no deeper; each must be the top of its own work tree, so a directory that merely sits
    inside some enclosing checkout is not mistaken for a clone. Only called when the workspace is not
    itself a work-tree root.
    """
    candidates: list[Path] = []
    try:
        children = sorted(workspace.iterdir())
    except OSError:
        return []
    for child in children:
        if child.name == ".git" or not child.is_dir():
            continue
        candidates.append(child)
        if child.name == _ESTATE_SCRATCH and not (child / ".git").exists():
            try:
                candidates += sorted(c for c in child.iterdir() if c.is_dir() and c.name != ".git")
            except OSError:
                pass
    return [
        candidate.relative_to(workspace).as_posix()
        for candidate in candidates
        if (candidate / ".git").exists() and _is_work_tree_root(candidate)
    ]


def _is_estate_noise(relative: str) -> bool:
    return bool(_ESTATE_IGNORED_SEGMENTS.intersection(relative.split("/")))


def _estate_inventory(
    workspace: Path, repositories: list[str]
) -> tuple[list[tuple[str, str]], bool]:
    """Each repository's own inventory against its `HEAD`, prefixed with its directory, plus every
    plain file of the workspace outside all of them.

    Build output and furniture (`target`, `node_modules`, `.aa` segments; the build lock at any
    repository's root or the workspace's) are not changes. The outside-repository walk prunes the
    repositories and `.git`, and is capped at `DIFF_MAX_NEW_FILES` like the plain walk.
    """
    entries: list[tuple[str, str]] = []
    for repo in repositories:
        entries += [
            (status, f"{repo}/{relative}")
            for status, relative in _git_inventory(workspace / repo)
            if not _is_estate_noise(relative)
        ]
    pruned = set(repositories)
    extras: list[tuple[str, str]] = []
    capped = False
    stack = [workspace]
    while stack and not capped:
        directory = stack.pop()
        try:
            children = sorted(directory.iterdir())
        except OSError:
            continue
        for child in children:
            relative = child.relative_to(workspace).as_posix()
            if child.name == ".git" or relative in pruned or _is_estate_noise(relative):
                continue
            if child.is_dir() and not child.is_symlink():
                stack.append(child)
                continue
            if not child.is_file() or relative == BUILD_LOCK_FILE:
                continue
            if len(extras) >= DIFF_MAX_NEW_FILES:
                capped = True
                break
            extras.append(("A", relative))
    return _sorted_inventory(entries + extras), capped


def _estate_tracked_blocks(workspace: Path, repositories: list[str]) -> dict[str, list[str]]:
    """`_tracked_blocks` per repository, keyed by and rewritten to the prefixed path, so a hunk
    header names the file where it lives in the workspace. `/dev/null` sides stay as they are."""
    blocks: dict[str, list[str]] = {}
    for repo in repositories:
        for relative, block in _tracked_blocks(workspace / repo).items():
            blocks[f"{repo}/{relative}"] = [_prefixed_header(line, repo) for line in block]
    return blocks


def _prefixed_header(line: str, repo: str) -> str:
    if line.startswith("diff --git a/") and " b/" in line:
        old, new = line[len("diff --git a/") :].split(" b/", 1)
        return f"diff --git a/{repo}/{old} b/{repo}/{new}"
    for marker in ("--- a/", "+++ b/"):
        if line.startswith(marker):
            return f"{marker}{repo}/{line[len(marker):]}"
    return line


class _Inventory(NamedTuple):
    """One reading of the workspace, shared by `changed_paths` and `render_workspace_diff` so the two
    cannot disagree: the inventory, whether it was capped, the mode text, and the tracked hunks."""

    entries: list[tuple[str, str]]
    capped: bool
    mode: str
    tracked: dict[str, list[str]] | None


def _inventory(workspace: Path, *, hunks: bool, patches: Sequence[str] = ()) -> _Inventory:
    """The workspace's inventory in one of three modes, decided by the workspace itself.

    A git work-tree root is diffed against `HEAD`; a directory holding repositories among its direct
    children or `scratch/<name>` children (an *estate*) is diffed per repository with
    prefixed paths; anything else is a plain directory whose every file is new. `tracked` is filled
    only when `hunks` is asked for, so `changed_paths` does not pay for a patch it never reads.
    """
    if _is_work_tree_root(workspace):
        return _Inventory(
            _git_inventory(workspace, patches),
            False,
            "a git work tree, diffed against HEAD",
            _tracked_blocks(workspace, patches) if hunks else None,
        )
    repositories = _estate_repositories(workspace)
    if repositories:
        entries, capped = _estate_inventory(workspace, repositories)
        return _Inventory(
            entries,
            capped,
            f"an estate of {len(repositories)} repositories, each diffed against its HEAD",
            _estate_tracked_blocks(workspace, repositories) if hunks else None,
        )
    entries, capped = _plain_inventory(workspace)
    return _Inventory(entries, capped, "a plain directory, every file new", None)


def _without_furniture(entries: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The inventory less the run's own furniture: the Developers' build lock,
    `<workspace>/.aa-build.lock`, which the first `mvn` of the run creates and no story wrote - and
    everything else on `DIFF_EXCLUSIONS` (`is_run_furniture`)."""
    return [(status, relative) for status, relative in entries if not is_run_furniture(relative)]


def _new_file_block(workspace: Path, relative: str) -> list[str]:
    """A file with no committed predecessor, rendered as the addition it is.

    Written here rather than asked of `git diff --no-index`, so an ordinary run - whose workspace is
    not a repository at all - and an untracked file inside a worktree render identically.
    """
    header = [
        f"diff --git a/{relative} b/{relative}",
        "new file",
        "--- /dev/null",
        f"+++ b/{relative}",
    ]
    path = workspace / relative
    try:
        size = path.stat().st_size
        if size > DIFF_MAX_FILE_BYTES:
            return [
                *header,
                f"[... omitted: {size} bytes, over the {DIFF_MAX_FILE_BYTES}-byte cap]",
            ]
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [*header, f"[... omitted: not readable as text ({type(exc).__name__})]"]
    lines = text.splitlines()
    return [*header, f"@@ -0,0 +1,{len(lines)} @@", *(f"+{line}" for line in lines)]


def _tracked_blocks(workspace: Path, patches: Sequence[str] = ()) -> dict[str, list[str]]:
    """Every tracked path's hunks, keyed by path, from **one** `git diff`.

    One call rather than one per file: an inventory is not bounded in length, and a per-file loop
    would put an unbounded number of subprocesses - each with its own timeout - inside a graph node.
    Split on git's own `diff --git a/<p> b/<p>` header, which is what `autonomous_agent/harness/multirepo.py` does
    to the same output.

    This is the half a path list can never carry: a removal arrives as `-` lines against the commit
    the workspace started from, so a deletion cannot be mistaken for an addition.
    """
    base, _added = _origin_baseline(workspace, patches)
    patch = _run_git(workspace, "diff", "--no-color", "--unified=3", base)
    if patch is None:
        patch = _run_git(workspace, "diff", "--no-color", "--unified=3") or ""
    blocks: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in patch.splitlines():
        if line.startswith("diff --git ") and " b/" in line:
            # The path after ` b/` is the one that exists now, which is also how the inventory names
            # a rename. A header this loop cannot key is kept under its own text rather than dropped.
            current = blocks.setdefault(line.split(" b/", 1)[1], [])
        if current is None:
            continue
        current.append(line)
    return blocks


def _no_hunks(relative: str) -> list[str]:
    return [
        f"diff --git a/{relative} b/{relative}",
        "[... no hunks available for this path; it is listed in the inventory above ...]",
    ]


def _bounded(blocks: list[tuple[str, list[str]]]) -> tuple[str, bool]:
    """Apply the two line budgets, marking every omission.

    Marked per file *and* in total, because the two omissions mean different things: a file whose
    hunks were cut short is one the reader has partially seen, and a file with no hunks at all is one
    it has only the inventory line for. An unlabelled truncation would be a partial view read as a
    complete one.
    """
    shown: list[str] = []
    withheld_lines = 0
    withheld_files = 0
    for relative, block in blocks:
        room = DIFF_LINE_BUDGET - len(shown)
        if room <= 0:
            withheld_files += 1
            withheld_lines += len(block)
            continue
        kept = block[:DIFF_FILE_LINE_BUDGET]
        dropped = len(block) - len(kept)
        if len(kept) > room:
            dropped += len(kept) - room
            kept = kept[:room]
        shown.extend(kept)
        if dropped:
            withheld_lines += dropped
            shown.append(f"[... truncated: {dropped} further diff lines in {relative} ...]")
    if withheld_lines or withheld_files:
        shown.append(
            f"[... truncated: {withheld_lines} diff lines withheld against a "
            f"{DIFF_LINE_BUDGET}-line budget ({DIFF_FILE_LINE_BUDGET} per file); "
            f"{withheld_files} file(s) have no hunks shown at all. Their inventory lines stand: "
            f"they changed. ...]"
        )
    return "\n".join(shown), bool(withheld_lines or withheld_files)


_DIFF_HEADING = "## Workspace diff — authoritative"


def _preamble(workspace: Path, mode: str, capped: bool) -> str:
    inventory = (
        f"The file inventory itself is TRUNCATED at {DIFF_MAX_NEW_FILES} files, so it is a sample "
        f"rather than the list of what changed."
        if capped
        else "The file inventory is complete."
    )
    return (
        f"{_DIFF_HEADING}\n\n"
        f"This is what the developer round actually changed in `{workspace}` ({mode}). It is "
        f"authoritative: where it disagrees with anything an `Implementation` above claims, the diff "
        f"is right and the claim is wrong.\n\n"
        f"Bounded rendering. {inventory} Hunks are capped at "
        f"{DIFF_LINE_BUDGET} lines in total and {DIFF_FILE_LINE_BUDGET} per file, production files "
        f"before tests, and every omission is marked `[... truncated ...]`. A truncated diff is not a "
        f"complete one: judge only what you can see."
    )


def changed_paths(workspace: Path, patches: Sequence[str] = ()) -> list[str]:
    """Every path this run changed in `workspace`, relative and POSIX - the diff's own inventory as a
    plain list.

    The same three modes as `render_workspace_diff`, taken from the one `_inventory` helper so the two
    can never disagree about what changed: a workspace that is the top of a git work tree lists what
    differs from `HEAD` plus every untracked file git does not ignore (build output under an ignored
    `target/` is not a change); an estate of clones lists each clone's own changes prefixed
    with its directory, plus plain files outside every clone; any other directory lists every file in
    it. A missing directory is an empty list. Read by the Executer node's repair classification, which
    needs the paths and not the rendering.

    `patches` - `origin_patches(ledger)` - are the patch files the work tree
    started with beyond `HEAD`; a work-tree root is then measured against `HEAD` with them applied.
    """
    if not workspace.is_dir():
        return []
    return [
        relative
        for _status, relative in _inventory(workspace, hunks=False, patches=patches).entries
    ]


def render_workspace_diff(workspace: Path, patches: Sequence[str] = ()) -> DiffRendering:
    """Render what this run changed in `workspace`, bounded for the model and whole for the record.

    Three modes, decided by the workspace itself rather than by configuration. A workspace that is
    the top of a git work tree - what the A/B harness points the pipeline at - is diffed against
    `HEAD`, so modifications and deletions arrive with their direction intact. A multirepo trial root
    (`<start_repo>/` + `scratch/<repo>/`, each a clone, the root not one) is an *estate*:
    each clone is diffed against its own `HEAD` and its paths carry the clone's
    directory, so the clones' untouched files are not reported as new. Anything else is an ordinary
    directory whose every file this run wrote, and is rendered as a set of additions.

    The no-git mode has one honest limitation worth stating: it cannot tell an edited file from a new
    one, because there is nothing to compare against. That is exactly true of the run workspace,
    which starts empty.
    """
    if not workspace.is_dir():
        return DiffRendering(
            shown=f"{_DIFF_HEADING}\n\nNo changes: the run workspace `{workspace}` does not exist.",
            full=f"the run workspace {workspace} does not exist",
            files=0,
            truncated=False,
        )
    # git's own inventory is one line per changed path and needs no cap; the plain walk enumerates a
    # whole directory and does, so it reports whether it hit one.
    reading = _inventory(workspace, hunks=True, patches=patches)
    inventory, capped, mode = reading.entries, reading.capped, reading.mode
    if not inventory:
        empty = (
            f"{_DIFF_HEADING}\n\nNo changes: nothing in `{workspace}` differs from what this run "
            f"started with. If a story claims an implementation, that claim is unsupported."
        )
        return DiffRendering(shown=empty, full=empty, files=0, truncated=False)

    listing = "\n".join(f"{status}\t{relative}" for status, relative in inventory)
    tracked = reading.tracked or {}
    # An untracked file has no committed predecessor for git to diff, so it is rendered here; a
    # tracked one keeps git's own hunks, deletions included. A tracked path git produced no hunk for
    # says so rather than disappearing - the inventory has already promised the reader it changed.
    blocks = [
        (
            relative,
            (
                tracked[relative]
                if relative in tracked
                else (
                    _new_file_block(workspace, relative)
                    if (workspace / relative).is_file()
                    else _no_hunks(relative)
                )
            ),
        )
        for _, relative in inventory
    ]
    bounded, truncated = _bounded(blocks)
    completeness = (
        f"TRUNCATED at {DIFF_MAX_NEW_FILES} — more files changed than are listed"
        if capped
        else "complete"
    )
    body = (
        f"{_preamble(workspace, mode, capped)}\n\n"
        f"### Files changed ({len(inventory)}, {completeness})\n\n```\n{listing}\n```\n\n"
        f"### Hunks\n\n```diff\n{bounded}\n```\n"
    )
    whole = "\n".join(line for _, block in blocks for line in block)
    return DiffRendering(
        shown=body,
        full=f"# files changed ({completeness})\n{listing}\n\n{whole}\n",
        files=len(inventory),
        truncated=truncated or capped,
    )


def write_diff_artifact(ledger: RunLedger) -> DiffRendering | None:
    """Render the run workspace, bank the complete patch as `diff.patch`, and return the rendering.

    Called by `nodes.terminal.build_run_report`, which places the file list of `rendering.shown` in
    `status.md` and points the reader at `diff.patch` for the hunks. Both halves are produced here, from one walk of
    the workspace, so the bounded copy in the report and the complete copy on disk can never describe
    two different states of the filesystem.

    **Never raises**, and returns None instead: this is the pipeline *describing* work that has
    already happened, and a
    run must not fail because it could not describe itself. A raising node aborts the Strands graph at
    `Status.FAILED`, which would replace a complete run's `status.md` with nothing at all. So the
    catch is deliberately broad — the point is the failures nobody enumerated, not the ones already
    handled by `_run_git` returning None — and the reason is recorded in the trace instead. The
    caller renders `DIFF_UNAVAILABLE` plus that reason, which is deliberately different text from an
    empty diff.
    """
    try:
        # The origin overlay the ledger names is not the run's change.
        rendering = render_workspace_diff(Path(ledger["workspace"]), origin_patches(ledger))
        write_artifact(ledger, "diff.patch", rendering.full)
    # `noqa` because BLE001 exempts a blind except that re-raises, and re-raising is precisely what
    # must not happen here.
    except Exception as exc:  # noqa: BLE001
        try:
            append_trace(
                ledger,
                {
                    "node": _TRACE_NODE,
                    "phase": "failed",
                    "why": f"{type(exc).__name__}: {exc}",
                },
            )
        # `noqa` for S110 as well as BLE001: a bare `pass` is the whole point here. The trace log is
        # the thing that just failed, so there is nowhere left to record that it failed, and the
        # caller's report says `DIFF UNAVAILABLE` either way.
        except Exception:  # noqa: BLE001, S110
            pass
        return None
    append_trace(
        ledger,
        {
            "node": _TRACE_NODE,
            "phase": "exit",
            "files": rendering.files,
            "truncated": rendering.truncated,
        },
    )
    return rendering

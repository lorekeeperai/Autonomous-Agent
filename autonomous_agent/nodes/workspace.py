"""Checking what the Developer says it did to the filesystem against the filesystem.

An `Implementation` is three lists of paths plus a test command — a model's account of its own work.
The three lists do not assert the same thing, and this module checks each one **in the direction it
actually asserts**: that the path is a file inside the run workspace at all, that an *added* file did
not exist before the run, that a *modified* file really differs from what was there, that a file
claimed as a test was at least touched. Nothing here asks a model whether its report is true; the
whole module exists because that question cannot be asked usefully.

git is the only witness available, and `prior_workspace` interrogates it in three plumbing reads.
Every git failure collapses to "cannot say", never to "the claim is false": a broken subprocess
must make this module check *less*, not refuse honest work.

**What happens to a failed claim is `nodes.task_gate`'s decision, not this module's.** Each role
runs exactly once, so there is no repair round and no correction channel to hand a bad path back to:
a failed claim is a **finding recorded in the run's report**, and when *nothing* an implementation
claims verifies it becomes a **routed halt**. This module therefore only ever returns findings. It
raises nothing and refuses nobody.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from autonomous_agent.contracts import Implementation

#: A `git` call that has to answer before a developer's claim can be checked. Short because it is
#: three plumbing reads against a local checkout, and a hung git must degrade to "cannot say"
#: rather than stall the one gate between the Developer and the end of the run.
GIT_TIMEOUT_S = 30


@dataclass(frozen=True)
class PriorWorkspace:
    """What the workspace held before this run, as far as git can say.

    **HEAD is the anchor, and that is exact for the case this exists for.** Arm X points
    `ledger["workspace"]` at a corpus worktree checked out at a pinned SHA, and no role in the
    pipeline is given a tool that commits - the Guardrail hands the Developer `file_editor` and
    Lorekeeper's read-only tools, nothing else. So everything git reports as changed or untracked
    was produced by this run.
    """

    #: False when nothing can be established: the workspace is not a git checkout, or its git has no
    #: HEAD to compare against. Both history-dependent checks then stand down and only the existence
    #: check runs - a plain `autonomous-agent run` writes into a fresh, empty `runs/<id>/workspace/`
    #: where "did this exist before?" is answered by the directory having been created empty.
    known: bool
    #: Workspace-relative paths HEAD already contained.
    existed: frozenset[str] = frozenset()
    #: Workspace-relative tracked paths whose content now differs from HEAD.
    changed: frozenset[str] = frozenset()


def _git(workspace: Path, *args: str) -> str | None:
    """git's stdout, or None when git could not answer - missing, not a repo, or no HEAD.

    Every failure collapses to None on purpose: the caller's only safe reading of "git cannot say"
    is to check less, never to refuse a developer's work on the strength of a broken subprocess.
    """
    try:
        done = subprocess.run(
            ["git", "-C", str(workspace), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
        )
    except OSError, subprocess.SubprocessError:
        return None
    if done.returncode != 0:
        return None
    return done.stdout


def _workspace_relative(root: Path, top: Path, listing: str) -> frozenset[str]:
    """NUL-separated, repository-root-relative git output as workspace-relative paths.

    git names paths from the repository root while the claims are workspace-relative, and the two
    are only the same directory in the layout arm X happens to use. A path inside the repository but
    outside the run workspace is dropped rather than mapped: the workspace boundary is the
    Guardrail's, and nothing outside it can substantiate a claim.
    """
    names = set()
    for name in listing.split("\0"):
        if not name:
            continue
        try:
            names.add((top / name).relative_to(root).as_posix())
        except ValueError:
            continue
    return frozenset(names)


def prior_workspace(workspace: Path) -> PriorWorkspace:
    """Establish what `workspace` looked like before this run, from git, in three plumbing reads.

    `ls-tree HEAD` answers "did this exist?" and `diff HEAD` answers "does this differ?". They are
    read separately rather than from one `git status` because `status` cannot answer the first one
    for an ignored file: a newly created path that matches a `.gitignore` rule is reported by
    neither `status` nor `status --porcelain -uall`, and would look like a file the developer had not
    added - a false refusal of honest work, paid for with a model call.
    """
    top_out = _git(workspace, "rev-parse", "--show-toplevel")
    if top_out is None or not top_out.strip():
        return PriorWorkspace(known=False)
    # `--full-name` is load-bearing, not decoration. `ls-tree` names paths relative to the **current
    # directory** unless told otherwise, while `diff --name-only` always names them from the
    # repository root - so with `git -C <workspace>` the two calls disagree the moment the workspace
    # is a *subdirectory* of a checkout rather than its top: from `repo/sub`, `ls-tree` prints
    # `inside.py` where `diff` prints `sub/inside.py`. Without the flag `_workspace_relative` maps
    # the `ls-tree` entry to `repo/inside.py`, which is outside the workspace, and drops it - so
    # `existed` comes back **empty** while `changed` is correct, and `path_findings` misses a
    # `files_added` path that was already there and an untouched pre-existing file claimed in
    # `tests_added`.
    tracked = _git(workspace, "ls-tree", "-r", "-z", "--full-name", "--name-only", "HEAD")
    changed = _git(workspace, "diff", "--name-only", "-z", "HEAD")
    if tracked is None or changed is None:
        return PriorWorkspace(known=False)
    root = workspace.resolve()
    top = Path(top_out.strip()).resolve()
    return PriorWorkspace(
        known=True,
        existed=_workspace_relative(root, top, tracked),
        changed=_workspace_relative(root, top, changed),
    )


def path_findings(workspace: Path, implementation: Implementation) -> dict[str, str]:
    """Every path the Implementation claims that does not check out, mapped to why it does not.

    A claim a model makes about the filesystem is checked by code rather than taken on trust, for the
    same reason routing and ordering are structural here: nothing is asked of a model that code can
    establish.

    **The build's own evidence is a different check from this one.** `build_ok` is not evidence about
    this run's files: it is the build command's exit status.
    `contracts.IntegrationReport.workspace_present` says whether there was anything of this run to build,
    which `nodes.terminal._build_state` renders as `not attempted` rather than `failed`; and `.compiled`
    says whether the code compiled, which is what separates a broken tree from a non-zero exit over
    tests that were already failing. Both are a self-report. Those settle "was the code there to build"
    and "did it compile"; the paths a claim names are only established here, so no one of these checks
    substitutes for another.

    Three claims, checked in the direction each one actually asserts:

    - **It is a file here.** Paths are workspace-relative by contract (see
      `contracts.Implementation`), but an absolute path inside the workspace is accepted too —
      `file_editor` requires absolute paths, so a model echoing back what it passed is being honest,
      not evasive. Anything resolving outside the workspace is unverified regardless of whether it
      exists: a Developer must not be able to claim credit for a file it was structurally forbidden
      to write.
    - **`files_added` did not exist before the run.** `is_file()` alone cannot tell: it says yes for
      a file the corpus already shipped.
    - **`files_modified` differs from what was there**, and a path in `tests_added` was at least
      touched — new or changed. A test file is allowed to be an edit: adding cases to an existing
      test class is adding tests, and refusing that would refuse honest work. What is refused is the
      untouched file.

    **What a finding costs.** There is one Developer per run and
    it runs once, so a path that does not check out cannot be handed back for correction. It is
    recorded — in `ledger["unverified"]`, in `task_gate`'s trace event, and in the run's report — and
    the run continues, because the code on disk may be right where only the report is wrong. The one
    exception is an implementation where *no* claimed path verifies: `nodes.task_gate` routes that to
    a halt, because there is then no evidence any code exists to report on.

    **What this cannot catch:** `prior_workspace` anchors on HEAD, so what a
    finding can establish is "this run changed it", never "this task changed it". Task-level
    attribution would need a snapshot taken between tasks and nothing takes one, so a plan whose
    tasks share the one workspace can still credit task 3 with a file task 1 wrote. Existence and
    direction need no snapshot.
    """
    root = workspace.resolve()
    prior = prior_workspace(root)
    claims: list[tuple[str, Literal["added", "modified", "test"]]] = [
        *((claimed, "added") for claimed in implementation.files_added),
        *((claimed, "modified") for claimed in implementation.files_modified),
        *((claimed, "test") for claimed in implementation.tests_added),
    ]
    # Insertion-ordered and only ever written on failure, so a path claimed twice keeps the reason
    # it failed on rather than being cleared by the claim it satisfied.
    findings: dict[str, str] = {}
    for claimed, kind in claims:
        relative = _resolved_within(root, claimed)
        if relative is None:
            findings[claimed] = "not a file inside the run workspace"
            continue
        if not prior.known:
            continue
        if kind == "added" and relative in prior.existed:
            findings[claimed] = "reported in files_added but it already existed before this run"
        elif kind == "modified" and relative not in prior.changed:
            findings[claimed] = (
                "reported in files_modified but its content is unchanged from before this run"
                if relative in prior.existed
                else "reported in files_modified but it did not exist before this run"
            )
        elif kind == "test" and relative in prior.existed and relative not in prior.changed:
            findings[claimed] = "reported in tests_added but this run did not change it"
    return findings


def _resolved_within(root: Path, claimed: str) -> str | None:
    """The workspace-relative form of a claimed path that is a real file under `root`, else None."""
    candidate = Path(claimed)
    target = candidate if candidate.is_absolute() else root / candidate
    try:
        resolved = target.resolve()
    except OSError:  # pragma: no cover - e.g. a path longer than the OS allows
        return None
    if root not in resolved.parents or not resolved.is_file():
        return None
    return resolved.relative_to(root).as_posix()


def unverified_paths(workspace: Path, implementation: Implementation) -> list[str]:
    """Just the paths from `path_findings`, in the order they were claimed.

    Kept beside the mapping for the readers that want the fact rather than the reasons: a summary
    line, a log message, a caller that only needs to know whether *anything* failed. The paths are
    also the stable half — a pytest node id reported as a file path is the same finding whatever
    sentence explains it.

    `nodes.task_gate` records the full mapping rather than this list, and that is deliberate: with no
    repair round to send a correction to, the reason a path failed is all a human ever gets.
    """
    return list(path_findings(workspace, implementation))

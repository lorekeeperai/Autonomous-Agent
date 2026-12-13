"""Diff writers exclude Node test reports.

A test report (a dependency's jest-junit `test/results/junit.xml`, say) is the run's output, not a
change - the same class as the build lock - and would be scored as overreach if it reached a diff.
`toolchain.NODE.report_globs` names the
reports; `multirepo.TEST_REPORT_GLOBS` and `local_tree.TEST_REPORT_GLOBS` re-spell it (neither module
may import the product package) and every diff writer excludes them: `multirepo.repo_diff` (tracked,
via `:(exclude,glob)` pathspecs), `local_tree.tree_patch`/`multi_patch` (tracked and untracked) and
`corpus.capture_diff` (tracked and untracked, via `multirepo`'s). The three spellings are pinned equal
here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from autonomous_agent.harness import multirepo
from autonomous_agent.harness.corpus import capture_diff
from autonomous_agent.harness.multirepo import repo_diff
from extensions.agentcore import local_tree
from extensions.agentcore.local_tree import Member, multi_patch, tree_patch

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}

#: One report per glob, nested and at the root - all must stay out of a diff.
_REPORTS = (
    "test/results/junit.xml",
    "dep/test/results/unit.xml",
    "junit.xml",
    "reports/junit-unit.xml",
    "xunit.xml",
    "pkg/xunit-report.xml",
)
#: Near misses a change may deliberately touch - all must stay in.
_KEPT = ("src/junit.js", "test/results/notes.txt", "test/fixtures/results.xml", "src/handler.js")


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _repo(path: Path) -> str:
    """A repository with one commit (`src/handler.js`), returning the pin."""
    (path / "src").mkdir(parents=True)
    (path / "src" / "handler.js").write_text("module.exports = 1;\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=path)
    _git("add", "src/handler.js", cwd=path)
    _git("commit", "-q", "-m", "pin", cwd=path)
    return _git("rev-parse", "HEAD", cwd=path).strip()


def _write(root: Path, rels: tuple[str, ...]) -> None:
    for rel in rels:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"<x>{rel}</x>\n", encoding="utf-8")


def _assert_reports_skipped(patch: str, prefix: str = "") -> None:
    for rel in _REPORTS:
        assert f"b/{prefix}{rel}" not in patch, f"{rel} is a test report, not a change"
    for rel in _KEPT:
        assert f"b/{prefix}{rel}" in patch, f"{rel} is a change"


def test_repo_diff_skips_a_junit_report(tmp_path: Path) -> None:
    """`repo_diff` (the multirepo arm's per-repository diff): every report glob is excluded, near
    misses and a real edit stay; a report alone is no change at all."""
    repo = tmp_path / "svc"
    repo.mkdir()
    _repo(repo)
    _write(repo, _REPORTS)
    assert repo_diff(repo) == "", "reports alone are no change"
    _write(repo, _KEPT)
    _assert_reports_skipped(repo_diff(repo), "svc/")


def test_local_first_patch_skips_test_results(tmp_path: Path) -> None:
    """`tree_patch` (a single tree, untracked synthesis) and `multi_patch` (a members root, the
    `add -A -N` diff) both skip every report; a tracked report that changes is skipped too."""
    tree = tmp_path / "tree"
    tree.mkdir()
    base = _repo(tree)
    _write(tree, _REPORTS)
    assert tree_patch(tree, base) == ""
    _write(tree, _KEPT)
    _assert_reports_skipped(tree_patch(tree, base))
    # A report the repository tracks (committed by somebody) that the run rewrites.
    _git("add", "-f", "test/results/junit.xml", cwd=tree)
    _git("commit", "-q", "-m", "tracked report", cwd=tree)
    (tree / "test" / "results" / "junit.xml").write_text("<rewritten/>\n", encoding="utf-8")
    assert "test/results/junit.xml" not in tree_patch(tree, base)

    root = tmp_path / "root"
    start = root / "start"
    start.mkdir(parents=True)
    pin = _repo(start)
    _write(start, _REPORTS)
    members = [Member(repo="start", dest="start", source="", pin=pin, eager=True)]
    assert multi_patch(root, members, {"start": pin}) == ""
    _write(start, _KEPT)
    _assert_reports_skipped(multi_patch(root, members, {"start": pin}), "start/")


def test_capture_diff_skips_an_untracked_report(tmp_path: Path) -> None:
    """`capture_diff` (the mono arms' diff): an untracked report gets no synthesised section, at the
    root or nested; near misses and a real edit stay."""
    repo = tmp_path / "wt"
    repo.mkdir()
    pin = _repo(repo)
    _write(repo, _REPORTS)
    assert capture_diff(repo, pin) == "", "reports alone are no change"
    _write(repo, _KEPT)
    (repo / "src" / "handler.js").write_text("module.exports = 2;\n", encoding="utf-8")
    patch = capture_diff(repo, pin)
    _assert_reports_skipped(patch)
    assert "+module.exports = 2;" in patch


def test_exit_criteria_diff_excludes_test_reports(tmp_path: Path) -> None:
    """Checks that (1) the three spellings equal `toolchain.NODE.report_globs`; (2) the shared
    matcher agrees with git's `:(exclude,glob)` on every fixture path; (3) a dependency clone's
    `test/results/junit.xml` under `scratch/` is out of every writer's diff."""
    from autonomous_agent.toolchain import NODE

    assert multirepo.TEST_REPORT_GLOBS == local_tree.TEST_REPORT_GLOBS == NODE.report_globs
    for rel in _REPORTS:
        assert multirepo.is_test_report(rel) and local_tree.is_test_report(rel), rel
    for rel in _KEPT:
        assert not multirepo.is_test_report(rel) and not local_tree.is_test_report(rel), rel

    dep = tmp_path / "scratch" / "central-services-error-handling"
    dep.mkdir(parents=True)
    pin = _repo(dep)
    t0707 = ("test/results/junit.xml",)
    _write(dep, t0707)
    assert repo_diff(dep) == ""
    assert tree_patch(dep, pin) == ""
    assert capture_diff(dep, pin) == ""

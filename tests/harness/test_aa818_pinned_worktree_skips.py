"""A test that pins a recorded run skips when the arm worktree it reads is absent.

Build output inside a recorded run's arm worktree is not part of the run's small record: the cleanup
procedure removes arm worktrees of completed runs, and a rebuilt worktree holds no reports. A pinned
read of such a tree goes through `RunDir.tree`, which skips with the path and the reason.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.harness.recorded_runs import RunDir

REPORTS = "*/target/surefire-reports/TEST-*.xml"


def _run(tmp_path: Path) -> RunDir:
    path = tmp_path / "benchmark-demo-01012026T0000"
    path.mkdir()
    return RunDir(path.name, path)


def test_an_absent_worktree_skips_with_its_path(tmp_path: Path) -> None:
    run = _run(tmp_path)
    with pytest.raises(pytest.skip.Exception) as caught:
        run.tree("wt-x-1")
    assert str(run.path / "wt-x-1") in str(caught.value)
    assert "removed" in str(caught.value)


def test_a_worktree_without_the_files_the_test_reads_skips(tmp_path: Path) -> None:
    """A worktree rebuilt from the record is a source tree: it holds no build output."""
    run = _run(tmp_path)
    (run.path / "wt-x-1" / "svc-a" / "src").mkdir(parents=True)
    assert run.tree("wt-x-1") == run.path / "wt-x-1", "present, nothing asked of its content"
    with pytest.raises(pytest.skip.Exception) as caught:
        run.tree("wt-x-1", holding=REPORTS)
    assert REPORTS in str(caught.value) and str(run.path / "wt-x-1") in str(caught.value)


def test_a_worktree_holding_the_files_is_returned(tmp_path: Path) -> None:
    run = _run(tmp_path)
    reports = run.path / "wt-x-1" / "svc-a" / "target" / "surefire-reports"
    reports.mkdir(parents=True)
    (reports / "TEST-demo.xml").write_text("<testsuite/>", encoding="utf-8")
    assert run.tree("wt-x-1", holding=REPORTS) == run.path / "wt-x-1"

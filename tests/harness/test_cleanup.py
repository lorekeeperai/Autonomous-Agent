"""The sweep helper: one operator command that lists what killed runs left behind, removing nothing.

Warn-only by design: a sweeper that deletes a worktree or container it did not create this run
is destruction with no undo. Detection prints; the removal command is printed beside each finding
for the operator to run.

Everything here runs against a fabricated runs tree and an injected runner — no docker daemon, no
real worktree, nothing of the configured runs directory itself.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness.cleanup import (
    claimed_worktrees,
    kept_worktrees,
    leftover_worktrees,
    main,
    prune_command,
    render_report,
)

TRIAL = "aa-local-validation-v1-x-2-00c0ffee"


class PsRunner:
    """Answers `ps` with staged names, records every call, succeeds at everything else."""

    def __init__(self, ps_stdout: str = "") -> None:
        self.ps_stdout = ps_stdout
        self.calls: list[list[str]] = []

    def __call__(self, cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        verb = cmd[1] if len(cmd) > 1 else ""
        return processes.completed(
            list(cmd), 0, stdout=self.ps_stdout if verb == "ps" else "", stderr=""
        )


def _tree(tmp_path: Path) -> Path:
    """A runs tree with two `wt-*` dirs - one claimed by a journalled trial (kept by design),
    one unclaimed (a leftover) - one non-worktree dir, and one `wt-`-named file."""
    runs = tmp_path / "runs"
    (runs / "task-one-111" / "wt-b-1").mkdir(parents=True)
    (runs / "task-one-111" / "trials.jsonl").write_text(
        json.dumps({"arm": "b", "trial": 1, "artifacts": {"worktree": "wt-b-1"}}) + "\n"
    )
    (runs / "task-two-222" / "wt-a-1").mkdir(parents=True)
    (runs / "task-two-222" / "aa-runs").mkdir()
    (runs / "task-two-222" / "wt-note.txt").write_text("not a worktree")
    return runs


def test_a_claimed_worktree_is_kept_and_an_unclaimed_one_is_a_leftover(tmp_path: Path) -> None:
    """Worktrees are kept after a trial as its deliverable, so presence alone does not mean a
    leak. A `wt-*` a journalled trial claims (`artifacts.worktree` or `trial_root`) is kept; one
    no row claims belongs to a run that did not get to journal it."""
    runs = _tree(tmp_path)
    assert leftover_worktrees(runs) == [runs / "task-two-222" / "wt-a-1"]
    assert kept_worktrees(runs) == [runs / "task-one-111" / "wt-b-1"]
    assert claimed_worktrees(runs / "task-one-111") == {"wt-b-1"}
    assert claimed_worktrees(runs / "task-two-222") == set()
    # A multirepo row claims its `trial_root`; an unparseable line claims nothing and breaks nothing.
    (runs / "task-two-222" / "trials.jsonl").write_text(
        "not json\n" + json.dumps({"arm": "a", "artifacts": {"trial_root": "wt-a-1"}}) + "\n"
    )
    assert leftover_worktrees(runs) == [] and len(kept_worktrees(runs)) == 2


def test_a_missing_runs_tree_is_empty_rather_than_an_error(tmp_path: Path) -> None:
    assert leftover_worktrees(tmp_path / "absent") == []


def test_prune_command_names_the_parent_repo_from_the_worktrees_git_file(tmp_path: Path) -> None:
    """A worktree's `.git` is a file pointing into the parent clone's `.git/worktrees/<name>`;
    that pointer is what makes `git worktree prune` runnable without guessing the corpus path."""
    wt = tmp_path / "wt-b-1"
    wt.mkdir()
    (wt / ".git").write_text("gitdir: /corpora/train-ticket/.git/worktrees/wt-b-1\n")
    assert prune_command(wt) == "git -C /corpora/train-ticket worktree prune"


def test_prune_command_is_absent_when_the_pointer_is_missing_or_odd(tmp_path: Path) -> None:
    bare = tmp_path / "wt-bare"
    bare.mkdir()
    odd = tmp_path / "wt-odd"
    odd.mkdir()
    (odd / ".git").write_text("gitdir: /no/worktrees/marker/here\n")
    assert prune_command(bare) is None
    assert prune_command(odd) is None


def test_the_report_prints_removal_commands_beside_each_finding(tmp_path: Path) -> None:
    """The kept worktree is listed too, with the command to reclaim it, under its own heading -
    not as a leak."""
    runs = _tree(tmp_path)
    report = render_report(
        worktrees=leftover_worktrees(runs),
        kept=kept_worktrees(runs),
        containers=[TRIAL],
        runtime="docker",
    )
    assert f"rm -rf {runs / 'task-two-222' / 'wt-a-1'}" in report
    assert "1 leftover trial worktree(s)" in report and "1 kept trial worktree(s)" in report
    assert f"to reclaim: rm -rf {runs / 'task-one-111' / 'wt-b-1'}" in report
    # No `.git` in the fixture's claimed dir: it reads as residue, not as a kept worktree.
    assert "residue of a pre-18/09/2026 teardown" in report
    (runs / "task-one-111" / "wt-b-1" / ".git").write_text("gitdir: /x/.git/worktrees/wt-b-1")
    again = render_report(worktrees=[], kept=kept_worktrees(runs), containers=[], runtime=None)
    assert "residue" not in again and "kept trial worktree(s)" in again
    assert report.index("leftover") < report.index("kept trial worktree")
    assert f"docker rm --force {TRIAL}" in report


def test_main_folds_containers_and_worktrees_into_one_listing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One command, both leak kinds, operator-pattern names excluded."""
    runs = _tree(tmp_path)
    runner = PsRunner(ps_stdout=f"aa-sandbox\naa-executer\n{TRIAL}\n")
    exit_code = main(
        ["--runs-dir", str(runs), "--runtime", "docker"],
        runner=runner,
    )
    out = capsys.readouterr().out
    assert exit_code == 0
    assert str(runs / "task-one-111" / "wt-b-1") in out
    assert str(runs / "task-two-222" / "wt-a-1") in out
    assert TRIAL in out
    assert "aa-executer" not in out


def test_main_removes_nothing(tmp_path: Path) -> None:
    """After a sweep every finding is still on disk and no runtime verb other than `ps` was
    executed."""
    runs = _tree(tmp_path)
    runner = PsRunner(ps_stdout=f"{TRIAL}\n")
    main(["--runs-dir", str(runs), "--runtime", "docker"], runner=runner)
    assert (runs / "task-one-111" / "wt-b-1").is_dir()
    assert (runs / "task-two-222" / "wt-a-1").is_dir()
    assert [c[1] for c in runner.calls if len(c) > 1] == ["ps"]


def test_main_reports_cleanly_when_there_is_nothing_to_sweep(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "runs").mkdir()
    exit_code = main(
        ["--runs-dir", str(tmp_path / "runs"), "--runtime", "docker"], runner=PsRunner()
    )
    assert exit_code == 0
    assert "nothing" in capsys.readouterr().out.lower()

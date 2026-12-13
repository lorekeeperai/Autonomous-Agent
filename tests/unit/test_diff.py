"""`nodes/diff.py`: what the run actually changed in its workspace, rendered from the workspace.

The reader of every rendered string is `status.md`, and through it a human and a model. The bounds and
the labelling matter because a partial view must never be read as a complete one.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.ledger import RunLedger, new_run, read_trace
from autonomous_agent.nodes import diff as diff_module
from autonomous_agent.nodes.diff import (
    DIFF_FILE_LINE_BUDGET,
    DIFF_LINE_BUDGET,
    DIFF_MAX_FILE_BYTES,
    DIFF_MAX_NEW_FILES,
    DIFF_UNAVAILABLE,
    render_workspace_diff,
    write_diff_artifact,
)

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.email=t@e", "-c", "user.name=t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _commit(repo: Path) -> None:
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "baseline")


def _ledger(tmp_path: Path) -> RunLedger:
    return new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )


#
# The two modes, decided by the workspace itself rather than by configuration.
#


@requires_git
def test_a_removal_is_rendered_as_a_removal(tmp_path: Path) -> None:
    """The direction of a change is kept: a deletion arrives as a deletion.

    When the workspace is a checkout — which is what the A/B harness points it at — the diff is taken
    against the commit it started from.
    """
    workspace = tmp_path / "corpus"
    (workspace / "src").mkdir(parents=True)
    target = workspace / "src" / "Station.java"
    target.write_text("class Station {\n  @Valid @NotNull private String name;\n}\n")
    _commit(workspace)
    target.write_text("class Station {\n  private String name;\n}\n")

    rendering = render_workspace_diff(workspace)

    assert "src/Station.java" in rendering.shown
    assert "-  @Valid @NotNull private String name;" in rendering.shown
    assert "+  private String name;" in rendering.shown
    assert rendering.truncated is False
    assert "a git work tree, diffed against HEAD" in rendering.shown


@requires_git
def test_a_staged_edit_still_counts_as_a_change(tmp_path: Path) -> None:
    """Taken against `HEAD` rather than with a bare `git diff`: a developer whose edit is in the index
    differs from neither the index nor the working tree, and a bare diff scores it as no change."""
    workspace = tmp_path / "corpus"
    workspace.mkdir()
    (workspace / "a.py").write_text("x = 1\n")
    _commit(workspace)
    (workspace / "a.py").write_text("x = 2\n")
    _git(workspace, "add", "-A")

    rendering = render_workspace_diff(workspace)

    assert rendering.files == 1
    assert "-x = 1" in rendering.shown
    assert "+x = 2" in rendering.shown


@requires_git
def test_a_workspace_inside_a_repository_is_not_diffed_as_that_repository(tmp_path: Path) -> None:
    """The run workspace is an ordinary directory, and on some machines it sits inside a checkout.

    `git` walks *upwards* to find a repository, so a diff taken naively there would report the
    enclosing project's uncommitted edits as this run's work. Only a workspace that is itself the top
    of a work tree is diffed with git; anything else is rendered as what it is — a directory of new
    files.
    """
    repo = tmp_path / "enclosing"
    repo.mkdir()
    (repo / "unrelated.txt").write_text("not this run's work\n")
    _commit(repo)
    (repo / "unrelated.txt").write_text("edited by a human, not by this run\n")
    workspace = repo / "runs" / "r1" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "new.py").write_text("# generated\n")

    rendering = render_workspace_diff(workspace)

    assert "new.py" in rendering.shown
    assert "+# generated" in rendering.shown
    assert "unrelated.txt" not in rendering.shown
    assert "edited by a human" not in rendering.shown
    assert "a plain directory, every file new" in rendering.shown


def test_a_plain_directory_renders_every_file_as_an_addition(tmp_path: Path) -> None:
    """The no-git mode's one honest limitation: it cannot tell an edited file from a new one, because
    there is nothing to compare against. That is exactly true of the run workspace, which starts
    empty."""
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "a.py").write_text("x = 1\ny = 2\n")

    rendering = render_workspace_diff(workspace)

    assert rendering.files == 1
    assert "A\tsrc/a.py" in rendering.shown
    assert "new file" in rendering.shown
    assert "--- /dev/null" in rendering.shown
    assert "@@ -0,0 +1,2 @@" in rendering.shown
    assert "+x = 1" in rendering.shown


def test_production_files_are_rendered_before_test_scaffolding(tmp_path: Path) -> None:
    """Ordering, not correctness: when the budget cannot hold both, the reader should have seen the
    code before the fixtures. A misclassified file is still in the inventory."""
    workspace = tmp_path / "workspace"
    (workspace / "tests").mkdir(parents=True)
    (workspace / "tests" / "test_a.py").write_text("# test\n")
    (workspace / "zzz.py").write_text("# production\n")

    listing = render_workspace_diff(workspace).shown
    assert listing.index("zzz.py") < listing.index("tests/test_a.py")


#
# The two empty cases, which must not read as each other.
#


def test_an_empty_workspace_is_reported_as_no_changes(tmp_path: Path) -> None:
    """The signal that matters most to a reader whose developer landed nothing at all."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    rendering = render_workspace_diff(workspace)

    assert rendering.files == 0
    assert "no changes" in rendering.shown.lower()
    assert "claim is unsupported" in rendering.shown
    assert rendering.shown == rendering.full
    assert rendering.truncated is False


def test_a_missing_workspace_says_it_does_not_exist(tmp_path: Path) -> None:
    """Distinct wording from an empty workspace: "the directory is not there" is a defect in the run,
    and "nothing changed" is a finding about the work."""
    workspace = tmp_path / "never-created"

    rendering = render_workspace_diff(workspace)

    assert rendering.files == 0
    assert "does not exist" in rendering.shown
    assert str(workspace) in rendering.shown
    assert rendering.full == f"the run workspace {workspace} does not exist"
    assert rendering.truncated is False


#
# The two line budgets, and the split between what is shown and what is kept.
#


def test_the_total_line_budget_truncates_and_says_so(tmp_path: Path) -> None:
    """An unlabelled truncation is a diff that lies — the same defect this module exists to prevent, one
    level down: a partial view read as a complete one."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    oversized = DIFF_LINE_BUDGET * 4
    for index in range(8):
        (workspace / f"f{index}.py").write_text(
            "".join(f"# line {n}\n" for n in range(oversized // 8))
        )

    rendering = render_workspace_diff(workspace)

    assert rendering.truncated is True
    assert "[... truncated:" in rendering.shown
    assert f"{DIFF_LINE_BUDGET}-line budget" in rendering.shown
    assert f"({DIFF_FILE_LINE_BUDGET} per file)" in rendering.shown
    assert "have no hunks shown at all" in rendering.shown
    assert "Their inventory lines stand: they changed." in rendering.shown
    # Every file is still named in the inventory even where its hunks were withheld entirely.
    for index in range(8):
        assert f"f{index}.py" in rendering.shown


def test_the_per_file_budget_truncates_one_bulky_file_and_names_it(tmp_path: Path) -> None:
    """Per file, so one generated fixture cannot spend the whole budget and hide every other file."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "bulky.py").write_text(
        "".join(f"# line {n}\n" for n in range(DIFF_FILE_LINE_BUDGET * 2))
    )
    (workspace / "small.py").write_text("# small\n")

    rendering = render_workspace_diff(workspace)

    assert rendering.truncated is True
    assert "further diff lines in bulky.py ...]" in rendering.shown
    assert "# line 0" in rendering.shown
    assert f"# line {DIFF_FILE_LINE_BUDGET * 2 - 1}" not in rendering.shown
    # The small file is still rendered: the point of the per-file cap is that it cannot be crowded out.
    assert "+# small" in rendering.shown


def test_the_whole_rendering_is_kept_even_when_the_shown_one_is_bounded(tmp_path: Path) -> None:
    """`shown` is bounded and goes into `status.md`; `full` is complete and goes to `diff.patch`, so
    the human auditing the run is not bounded by the model's budget."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    last = DIFF_FILE_LINE_BUDGET * 3
    (workspace / "bulky.py").write_text("".join(f"# line {n}\n" for n in range(last)))

    rendering = render_workspace_diff(workspace)

    assert f"# line {last - 1}" not in rendering.shown
    assert f"# line {last - 1}" in rendering.full
    assert "[... truncated" not in rendering.full, "the complete patch withholds nothing"


#
# Inventory completeness, which the rendering states in words and must stop stating when untrue.
#


def test_a_complete_inventory_says_so(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "a.py").write_text("# a\n")

    rendering = render_workspace_diff(workspace)

    assert "The file inventory is complete." in rendering.shown
    assert "### Files changed (1, complete)" in rendering.shown
    assert rendering.shown.startswith("## Workspace diff — authoritative")


def test_an_inventory_that_hits_its_own_cap_stops_claiming_to_be_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rendering tells its reader the file list is complete, so it must stop when it is not.

    A capped inventory is not a smaller diff: it is a diff that no longer lists every file, while the
    reader is told to treat "not in the inventory" as "did not change". Only the no-git walk can hit
    this — git's inventory is one line per changed path — and only for a workspace pointed somewhere
    far larger than a run's own.
    """
    monkeypatch.setattr(diff_module, "DIFF_MAX_NEW_FILES", 2)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for index in range(5):
        (workspace / f"file{index}.py").write_text("# generated\n")

    rendering = render_workspace_diff(workspace)

    heading = next(
        line for line in rendering.shown.splitlines() if line.startswith("### Files changed")
    )
    assert "TRUNCATED" in heading and "complete" not in heading
    assert "sample rather than the list" in rendering.shown
    assert rendering.truncated is True


def test_the_new_file_cap_is_a_backstop_not_an_expected_limit() -> None:
    """One Developer writes the workspace, so 200 is a guard against a workspace pointed
    somewhere unexpected rather than a bound anyone should reach."""
    assert DIFF_MAX_NEW_FILES == 200


#
# Files the renderer deliberately does not read.
#


def test_a_file_over_the_byte_cap_contributes_its_inventory_line_and_no_content(
    tmp_path: Path,
) -> None:
    """A vendored bundle or a binary is not something anyone reads in a report, and decoding it would
    cost more than it says."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    oversized = workspace / "bundle.min.js"
    oversized.write_text("x" * (DIFF_MAX_FILE_BYTES + 1))

    rendering = render_workspace_diff(workspace)

    assert "A\tbundle.min.js" in rendering.shown
    assert f"over the {DIFF_MAX_FILE_BYTES}-byte cap" in rendering.shown
    assert f"[... omitted: {DIFF_MAX_FILE_BYTES + 1} bytes" in rendering.shown
    assert "xxxx" not in rendering.shown


def test_a_file_that_is_not_readable_as_text_says_so(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n\xff\xfe\x00binary")

    rendering = render_workspace_diff(workspace)

    assert "A\timage.png" in rendering.shown
    assert "[... omitted: not readable as text (UnicodeDecodeError)]" in rendering.shown


#
# `write_diff_artifact`: the caller-facing half, which must never raise.
#


def test_write_diff_artifact_banks_the_complete_patch_and_traces_its_exit(tmp_path: Path) -> None:
    """Both halves come from one walk of the workspace, so the bounded copy in the report and the
    complete copy on disk can never describe two different states of the filesystem."""
    led = _ledger(tmp_path)
    workspace = Path(led["workspace"])
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "a.py").write_text("x = 1\n")

    rendering = write_diff_artifact(led)

    assert rendering is not None
    patch = (Path(led["run_dir"]) / "diff.patch").read_text()
    assert patch == rendering.full
    assert "+x = 1" in patch
    event = next(e for e in read_trace(led) if e["node"] == "diff")
    assert event["phase"] == "exit"
    assert event["files"] == 1
    assert event["truncated"] is False


def test_write_diff_artifact_returns_none_and_traces_a_failure_instead_of_raising(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run must not fail because it could not describe itself.

    A raising node aborts the Strands graph at `Status.FAILED`, which would replace a complete run's
    `status.md` with nothing at all — at the moment the only thing that had gone wrong was the
    rendering. The reason goes to the trace, and the caller says `DIFF UNAVAILABLE` plus that reason,
    which is deliberately different text from an empty diff.
    """
    led = _ledger(tmp_path)

    # The writer hands the ledger's origin patches on as a second argument.
    def explode(_workspace: Path, _patches: object = ()) -> object:
        raise OSError("git is not installed")

    monkeypatch.setattr(diff_module, "render_workspace_diff", explode)

    assert write_diff_artifact(led) is None

    assert not (Path(led["run_dir"]) / "diff.patch").exists()
    event = next(e for e in read_trace(led) if e["node"] == "diff")
    assert event["phase"] == "failed"
    assert "OSError" in event["why"]
    assert "git is not installed" in event["why"]


def test_write_diff_artifact_survives_a_ledger_it_cannot_read(tmp_path: Path) -> None:
    """The blind catch covers the failures nobody enumerated, not only the ones `_run_git` handles: a
    ledger with no workspace key at all still leaves the run able to finish."""
    led = _ledger(tmp_path)
    del led["workspace"]
    assert write_diff_artifact(led) is None
    assert any(
        e["node"] == "diff" and e["phase"] == "failed" and "KeyError" in e["why"]
        for e in read_trace(led)
    )


def test_being_blind_is_said_verbatim_and_cannot_read_as_an_empty_diff() -> None:
    """`DIFF_UNAVAILABLE` exists so the failure cannot invite the mirror image of the defect this
    module prevents: a reader concluding nothing was written because nothing was shown."""
    assert DIFF_UNAVAILABLE == "DIFF UNAVAILABLE"
    assert DIFF_UNAVAILABLE not in render_workspace_diff(Path("/nonexistent-workspace")).shown


@requires_git
def test_the_build_lock_file_is_not_part_of_the_diff(tmp_path: Path) -> None:
    """`/workspace/.aa-build.lock` is the Developers' build lock, created by the first
    `mvn` of the run; it is the run's furniture, not its work, so neither the rendered diff nor the change
    set the repair classification reads lists it - in a checkout and in a plain directory alike."""
    from autonomous_agent.config import BUILD_LOCK_FILE
    from autonomous_agent.nodes.diff import changed_paths

    workspace = tmp_path / "corpus"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "A.java").write_text("class A {}\n")
    _commit(workspace)
    (workspace / "src" / "B.java").write_text("class B {}\n")
    (workspace / BUILD_LOCK_FILE).write_text("")
    assert changed_paths(workspace) == ["src/B.java"]
    rendering = render_workspace_diff(workspace)
    assert "src/B.java" in rendering.shown and BUILD_LOCK_FILE not in rendering.shown
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "f.py").write_text("x")
    (plain / BUILD_LOCK_FILE).write_text("")
    assert changed_paths(plain) == ["f.py"]
    assert BUILD_LOCK_FILE not in render_workspace_diff(plain).shown

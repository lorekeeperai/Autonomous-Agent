from autonomous_agent import processes

"""`nodes/workspace.py`: checking what the Developer says it did against what the filesystem says.

These tests pin claims a Developer's report can get wrong. A failed claim has no correction channel,
so `nodes.task_gate` records a finding instead of re-asking, and only an implementation where nothing
at all verifies halts the run. This module just returns findings; it raises nothing and refuses nobody.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.contracts import Implementation
from autonomous_agent.nodes.workspace import (
    GIT_TIMEOUT_S,
    PriorWorkspace,
    path_findings,
    prior_workspace,
    unverified_paths,
)

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git_workspace(root: Path, tracked: dict[str, str]) -> None:
    """Turn `root` into a git checkout holding `tracked`, like the benchmark's corpus worktree.

    `ledger["workspace"]` in arm X is a worktree pinned at the corpus SHA and nothing in the pipeline
    commits, so HEAD *is* "before this run" — which is what makes an added-vs-modified claim checkable
    at all rather than a second thing a reader has to take on trust.
    """
    root.mkdir(parents=True, exist_ok=True)
    for relative, body in tracked.items():
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body)
    # A committer identity the machine's own git config cannot break, and no global config at all:
    # `git commit` fails outright without user.email, and the suite must not depend on who runs it.
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull}
    git = ["git", "-C", str(root), "-c", "user.email=t@example.com", "-c", "user.name=t"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "corpus"]):
        processes.run([*git, *args], check=True, env=env, capture_output=True)


def _implementation(**overrides: object) -> Implementation:
    """An `Implementation` with the fields these tests do not care about filled in.

    The contract carries no `story_id`: the implementation is the run's and `requirement_ids` is what
    it traces through.
    """
    fields: dict[str, object] = {
        "requirement_ids": ["R-1"],
        "tests_added": ["t.py"],
        "test_command": "pytest -q",
    }
    fields.update(overrides)
    return Implementation.model_validate(fields)


#
# The workspace boundary. A Developer must not be able to claim credit for a file it was structurally
# forbidden to write, whether or not that file exists.
#


def test_a_file_outside_the_workspace_is_unverified_even_when_it_exists(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outsider = tmp_path / "elsewhere.py"
    outsider.write_text("x = 1\n")
    (workspace / "real.py").write_text("y = 2\n")
    impl = _implementation(files_added=["real.py", str(outsider)], tests_added=["missing.py"])
    assert unverified_paths(workspace, impl) == [str(outsider), "missing.py"]
    assert path_findings(workspace, impl)[str(outsider)] == "not a file inside the run workspace"


def test_an_absolute_path_inside_the_workspace_is_accepted(tmp_path: Path) -> None:
    """`file_editor` requires absolute paths, so a model echoing one back is being honest."""
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src" / "a.py").write_text("x = 1\n")
    (workspace / "t.py").write_text("x = 1\n")
    impl = _implementation(files_added=[str(workspace / "src" / "a.py")], tests_added=["t.py"])
    assert unverified_paths(workspace, impl) == []


def test_a_directory_is_not_a_file(tmp_path: Path) -> None:
    """`is_file()`, not `exists()`: a claim naming the directory it wrote into has not named a file."""
    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "t.py").write_text("x = 1\n")
    impl = _implementation(files_added=["src"], tests_added=["t.py"])
    assert unverified_paths(workspace, impl) == ["src"]


def test_a_pytest_node_id_is_not_a_path(tmp_path: Path) -> None:
    """A developer that wrote correct code and passing tests may report pytest node ids in
    `tests_added`. The report is wrong about the file; the file is right."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "test_a.py").write_text("def test_case(): pass\n")
    impl = _implementation(tests_added=["test_a.py::test_case"])
    assert unverified_paths(workspace, impl) == ["test_a.py::test_case"]


#
# Direction. `files_added`, `files_modified` and `tests_added` are three different claims, and each is
# checked in the direction it actually asserts.
#


@requires_git
def test_a_file_claimed_as_added_that_existed_before_the_run_is_unverified(tmp_path: Path) -> None:
    """A file listed as a changed main-source file that appears nowhere in the diff: `is_file()`
    says yes, because the corpus ships it."""
    workspace = tmp_path / "workspace"
    _git_workspace(
        workspace,
        {"entity/Station.java": "class Station {}\n", "t/StationTest.java": "// cases\n"},
    )
    (workspace / "NewThing.java").write_text("class NewThing {}\n")
    (workspace / "t" / "StationTest.java").write_text("// cases\n// one more\n")
    impl = _implementation(
        files_added=["NewThing.java", "entity/Station.java"],
        tests_added=["t/StationTest.java"],
        test_command="mvn test",
    )
    assert unverified_paths(workspace, impl) == ["entity/Station.java"]
    assert (
        "already existed before this run" in path_findings(workspace, impl)["entity/Station.java"]
    )


@requires_git
def test_a_file_claimed_as_modified_that_is_unchanged_is_unverified(tmp_path: Path) -> None:
    """The other half of the same claim: `files_modified` is a statement about the diff, so a file
    identical to its pre-run state is as false a claim as a file that is not there."""
    workspace = tmp_path / "workspace"
    _git_workspace(workspace, {"Untouched.java": "class Untouched {}\n", "t/Test.java": "// c\n"})
    (workspace / "t" / "Test.java").write_text("// c\n// one more\n")
    impl = _implementation(
        files_modified=["Untouched.java"], tests_added=["t/Test.java"], test_command="mvn test"
    )
    assert unverified_paths(workspace, impl) == ["Untouched.java"]
    assert "content is unchanged" in path_findings(workspace, impl)["Untouched.java"]


@requires_git
def test_a_file_claimed_as_modified_that_the_run_created_is_unverified(tmp_path: Path) -> None:
    """A new file reported under `files_modified` misleads a reader in the opposite direction: it
    invites a review of an edit to code that has no prior version to compare against."""
    workspace = tmp_path / "workspace"
    _git_workspace(workspace, {"t/Test.java": "// cases\n"})
    (workspace / "Fresh.java").write_text("class Fresh {}\n")
    (workspace / "t" / "Test.java").write_text("// cases\n// one more\n")
    impl = _implementation(
        files_modified=["Fresh.java"], tests_added=["t/Test.java"], test_command="mvn test"
    )
    assert unverified_paths(workspace, impl) == ["Fresh.java"]
    assert "did not exist before this run" in path_findings(workspace, impl)["Fresh.java"]


@requires_git
def test_an_honest_added_and_modified_report_verifies(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _git_workspace(
        workspace,
        {"service/StationServiceImpl.java": "class S {}\n", "t/Test.java": "// cases\n"},
    )
    (workspace / "service" / "StationServiceImpl.java").write_text("class S { void v() {} }\n")
    (workspace / "Validator.java").write_text("class Validator {}\n")
    (workspace / "t" / "Test.java").write_text("// cases\n// one more\n")
    impl = _implementation(
        files_added=["Validator.java"],
        files_modified=["service/StationServiceImpl.java"],
        tests_added=["t/Test.java"],
        test_command="mvn test",
    )
    assert path_findings(workspace, impl) == {}


@requires_git
def test_a_test_file_edited_rather_than_created_is_accepted(tmp_path: Path) -> None:
    """Adding cases to an existing test class is adding tests. The check is that the file was
    *touched*, not that it is new — the alternative would refuse honest work."""
    workspace = tmp_path / "workspace"
    _git_workspace(workspace, {"t/StationServiceImplTest.java": "// two cases\n"})
    (workspace / "t" / "StationServiceImplTest.java").write_text("// two cases\n// a third\n")
    impl = _implementation(
        files_modified=["t/StationServiceImplTest.java"],
        tests_added=["t/StationServiceImplTest.java"],
        test_command="mvn test",
    )
    assert unverified_paths(workspace, impl) == []


@requires_git
def test_a_pre_existing_test_file_nobody_touched_is_unverified(tmp_path: Path) -> None:
    """A pre-existing test file listed as added by a story that never edited it is a false
    claim: `tests_added` requires the file to have been touched."""
    workspace = tmp_path / "workspace"
    _git_workspace(workspace, {"t/StationServiceImplTest.java": "// two cases\n"})
    impl = _implementation(tests_added=["t/StationServiceImplTest.java"], test_command="mvn test")
    assert unverified_paths(workspace, impl) == ["t/StationServiceImplTest.java"]
    assert (
        "this run did not change it"
        in path_findings(workspace, impl)["t/StationServiceImplTest.java"]
    )


@requires_git
def test_a_path_claimed_twice_keeps_the_reason_it_failed_on(tmp_path: Path) -> None:
    """A path in both `files_added` and `files_modified` is a contradiction — exactly one of the two
    claims must be false — and the finding must survive the claim that happened to pass."""
    workspace = tmp_path / "workspace"
    _git_workspace(workspace, {"S.java": "class S {}\n", "t/Test.java": "// c\n"})
    (workspace / "S.java").write_text("class S { void v() {} }\n")
    (workspace / "t" / "Test.java").write_text("// c\n// more\n")
    impl = _implementation(
        files_added=["S.java"],
        files_modified=["S.java"],
        tests_added=["t/Test.java"],
        test_command="mvn test",
    )
    findings = path_findings(workspace, impl)
    assert "already existed before this run" in findings["S.java"]


#
# When git cannot answer, this module must check *less* — never refuse honest work.
#


def test_a_workspace_that_is_not_a_git_repo_is_still_checked_for_existence(tmp_path: Path) -> None:
    """A plain `autonomous-agent run` writes into a fresh, empty `runs/<id>/workspace/` with no git
    anywhere. Nothing can be said about "before" there, and asking must not crash the gate: the
    existence check that was already there still runs, and the history-dependent ones stand down.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "pre_existing.py").write_text("x = 1\n")
    (workspace / "t.py").write_text("y = 2\n")
    impl = _implementation(
        files_added=["pre_existing.py"], files_modified=["never_written.py"], tests_added=["t.py"]
    )
    assert unverified_paths(workspace, impl) == ["never_written.py"]


def test_prior_workspace_degrades_to_unknown_when_git_cannot_answer(tmp_path: Path) -> None:
    """`known=False` is the only safe reading of "git cannot say": a broken subprocess must make this
    module check less, not refuse a developer's work."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    prior = prior_workspace(workspace)
    assert prior == PriorWorkspace(known=False)
    assert prior.existed == frozenset()
    assert prior.changed == frozenset()


def test_prior_workspace_of_a_missing_directory_is_unknown(tmp_path: Path) -> None:
    assert prior_workspace(tmp_path / "nope").known is False


def test_prior_workspace_degrades_when_git_itself_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """git absent, git hung, git broken: every failure collapses to "cannot say" rather than to "the
    claim is false"."""

    def explode(*_args: object, **_kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", explode)
    assert prior_workspace(tmp_path).known is False


@requires_git
def test_prior_workspace_reports_what_head_held_and_what_differs(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    _git_workspace(workspace, {"a.py": "x = 1\n", "b.py": "y = 1\n"})
    (workspace / "a.py").write_text("x = 2\n")
    (workspace / "new.py").write_text("z = 1\n")

    prior = prior_workspace(workspace)

    assert prior.known is True
    assert prior.existed == frozenset({"a.py", "b.py"})
    assert prior.changed == frozenset({"a.py"})
    assert "new.py" not in prior.existed, "an untracked file is this run's work"


@requires_git
def test_a_path_inside_the_repository_but_outside_the_workspace_is_dropped(tmp_path: Path) -> None:
    """git names changed paths from the repository root while the claims are workspace-relative, and
    the two are only the same directory in the layout arm X happens to use. A path inside the
    repository but outside the run workspace is dropped rather than mapped: the workspace boundary is
    the Guardrail's, and nothing outside it can substantiate a claim.

    Both halves are asserted. `existed` comes from `git ls-tree`, which names paths relative to the
    *current directory* rather than to the repository root; see
    `test_a_nested_workspace_still_knows_what_existed_before_the_run`.
    """
    repo = tmp_path / "repo"
    _git_workspace(repo, {"outside.py": "x = 1\n", "sub/inside.py": "y = 1\n"})
    (repo / "outside.py").write_text("x = 2\n")
    (repo / "sub" / "inside.py").write_text("y = 2\n")

    prior = prior_workspace(repo / "sub")

    assert prior.known is True
    assert prior.changed == frozenset({"inside.py"})
    assert prior.existed == frozenset({"inside.py"})
    assert not any(name.startswith("..") for name in prior.changed | prior.existed)


@requires_git
def test_a_nested_workspace_still_knows_what_existed_before_the_run(tmp_path: Path) -> None:
    """A workspace *inside* a checkout must catch a pre-existing file claimed as new.

    `ls-tree` names paths relative to the current directory unless given `--full-name`, while
    `diff --name-only` always names them from the repository root. With `git -C <workspace>` the two
    therefore disagree the moment the workspace is a subdirectory rather than the top of a work tree —
    from `repo/sub`, `ls-tree` prints `inside.py` where `diff` prints `sub/inside.py`. Mapping an
    `ls-tree` entry through the repository root would put it at `repo/inside.py`, outside the workspace,
    and leave `PriorWorkspace.existed` **empty while reporting `known=True`**.

    An empty `existed` is not a smaller check, it is a silently absent one: both history-dependent
    rules read it, so a `files_added` path already in the tree would pass, and so would an untouched
    pre-existing file claimed in `tests_added`. This is the layout an ordinary run uses —
    `Settings.runs_dir` defaults to a working-directory-relative `runs/`, which sits inside the
    operator's checkout.
    """
    repo = tmp_path / "repo"
    _git_workspace(repo, {"sub/shipped_years_ago.py": "y = 1\n"})
    workspace = repo / "sub"

    prior = prior_workspace(workspace)
    assert prior.known is True
    assert prior.existed == frozenset({"shipped_years_ago.py"})

    claimed_as_new = _implementation(
        files_added=["shipped_years_ago.py"], tests_added=["shipped_years_ago.py"]
    )
    assert path_findings(workspace, claimed_as_new)


def test_the_git_timeout_is_short_because_a_hung_git_must_not_stall_the_gate() -> None:
    """Three plumbing reads against a local checkout, on the only gate between the Developer and the
    end of the run."""
    assert GIT_TIMEOUT_S == 30


def test_unverified_paths_preserves_the_order_the_claims_were_made_in(tmp_path: Path) -> None:
    """The paths are the stable half of a finding — a pytest node id reported as a file path is the
    same finding whatever sentence explains it — so callers that want the fact rather than the
    reasons get a list in the order a reader of the report will see."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "t.py").write_text("x = 1\n")
    impl = _implementation(
        files_added=["a.py"], files_modified=["b.py"], tests_added=["t.py", "c.py"]
    )
    assert unverified_paths(workspace, impl) == ["a.py", "b.py", "c.py"]
    assert list(path_findings(workspace, impl)) == unverified_paths(workspace, impl)

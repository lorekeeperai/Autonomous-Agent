"""Tests for the mono scoring path in ``autonomous_agent/harness/corpus.py``.

Hermetic by construction: every test builds a tiny synthetic monorepo in ``tmp_path``
with ``git init`` and takes a real detached worktree of it through ``make_worktree``, so
nothing here fetches the corpus or touches the network. The fixture style is the one
``test_multirepo.py`` uses, for the same reason - the functions under test are thin
wrappers over git, and stubbing git out would test the wrapper against a fiction.

The bulk of the file covers one rule: ``capture_diff`` and ``touched_services`` score
against the pin, not the moving ``HEAD``, so an arm that *commits* its work is scored for
it. There are four ways an arm can leave work behind - unstaged, staged, untracked and
committed - and every one of them has a test here in both functions.
"""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path

import pytest

from autonomous_agent import processes
from autonomous_agent.harness.corpus import (
    _MAX_NEW_FILE_BYTES,
    MANIFEST_NAME,
    SCRATCH_DIR,
    _diff_baseline,
    capture_diff,
    export_developer_tree,
    make_worktree,
    touched_services,
)

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, env=_GIT_ENV)


def _git_out(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


@pytest.fixture
def pinned(tmp_path: Path) -> tuple[Path, str]:
    """A two-service monorepo committed once: the stand-in for the pinned corpus."""
    root = tmp_path / "corpus"
    for svc, body in [
        ("ts-alpha", "ALPHA = 1\n"),
        ("ts-beta", "BETA = 1\n"),
        ("not-a-service", "ignored\n"),
    ]:
        d = root / svc
        d.mkdir(parents=True)
        (d / "main.py").write_text(body)
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    return root, _git_out("rev-parse", "HEAD", cwd=root).strip()


@pytest.fixture
def trial(pinned: tuple[Path, str], tmp_path: Path) -> tuple[Path, Path, str]:
    """``(corpus_root, worktree, pinned_sha)`` - one trial's tree, as ``abx_harness`` makes it."""
    root, sha = pinned
    wt = make_worktree(root, tmp_path / "wt-b-0", sha)
    return root, wt, sha


# --- committed work is visible -------------------------------------------------


def test_capture_diff_sees_committed_work(trial: tuple[Path, Path, str]) -> None:
    """An arm that commits moves HEAD, so `git diff HEAD` is empty; the diff against the pin is not."""
    _, wt, _ = trial
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 2\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "arm work", cwd=wt)
    diff = capture_diff(wt)
    assert "ts-alpha/main.py" in diff
    assert "+ALPHA = 2" in diff


def test_touched_services_sees_committed_work(trial: tuple[Path, Path, str]) -> None:
    """The same in the recall metric: `git status` is silent after a commit."""
    _, wt, _ = trial
    (wt / "ts-beta" / "main.py").write_text("BETA = 2\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "arm work", cwd=wt)
    assert touched_services(wt) == ["ts-beta"]


def test_committed_new_file_is_seen_by_both(trial: tuple[Path, Path, str]) -> None:
    """A committed *addition* is the common shape of an arm adding a class."""
    _, wt, _ = trial
    (wt / "ts-alpha" / "added.py").write_text("class Added:\n    pass\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "add class", cwd=wt)
    diff = capture_diff(wt)
    assert "ts-alpha/added.py" in diff
    assert "+class Added:" in diff
    assert touched_services(wt) == ["ts-alpha"]


def test_committed_deletion_is_seen_by_both(trial: tuple[Path, Path, str]) -> None:
    _, wt, _ = trial
    (wt / "ts-beta" / "main.py").unlink()
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "drop it", cwd=wt)
    diff = capture_diff(wt)
    assert "ts-beta/main.py" in diff
    assert "-BETA = 1" in diff
    assert touched_services(wt) == ["ts-beta"]


def test_several_commits_are_all_seen(trial: tuple[Path, Path, str]) -> None:
    """The baseline is the pin, not the previous commit: a series is one diff."""
    _, wt, _ = trial
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 2\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "one", cwd=wt)
    (wt / "ts-beta" / "main.py").write_text("BETA = 2\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "two", cwd=wt)
    diff = capture_diff(wt)
    assert "+ALPHA = 2" in diff and "+BETA = 2" in diff
    assert touched_services(wt) == ["ts-alpha", "ts-beta"]


def test_committed_on_a_new_branch_is_seen(trial: tuple[Path, Path, str]) -> None:
    """An agent told to make a change may well branch first; that must not hide it."""
    _, wt, _ = trial
    _git("checkout", "-q", "-b", "feature", cwd=wt)
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 3\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "on a branch", cwd=wt)
    assert "+ALPHA = 3" in capture_diff(wt)
    assert touched_services(wt) == ["ts-alpha"]


# --- the three uncommitted kinds -----------------------------------------------


def test_unstaged_work_is_still_seen(trial: tuple[Path, Path, str]) -> None:
    _, wt, _ = trial
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 9\n")
    assert "+ALPHA = 9" in capture_diff(wt)
    assert touched_services(wt) == ["ts-alpha"]


def test_staged_work_is_still_seen(trial: tuple[Path, Path, str]) -> None:
    _, wt, _ = trial
    (wt / "ts-beta" / "main.py").write_text("BETA = 9\n")
    _git("add", "-A", ".", cwd=wt)
    assert "+BETA = 9" in capture_diff(wt)
    assert touched_services(wt) == ["ts-beta"]


def test_untracked_files_are_still_synthesised_into_the_diff(
    trial: tuple[Path, Path, str],
) -> None:
    """The behaviour the docstring defends: a new class is a change to the system."""
    _, wt, _ = trial
    (wt / "ts-beta" / "extra.py").write_text("class Extra:\n    pass\n")
    diff = capture_diff(wt)
    assert "diff --git a/ts-beta/extra.py b/ts-beta/extra.py" in diff
    assert "--- /dev/null" in diff
    assert "+class Extra:" in diff
    assert touched_services(wt) == ["ts-beta"]


def test_oversized_untracked_files_are_still_skipped(trial: tuple[Path, Path, str]) -> None:
    """The size cap is why untracked bodies are synthesised rather than git-diffed."""
    _, wt, _ = trial
    (wt / "ts-alpha" / "huge.txt").write_text("x" * (_MAX_NEW_FILE_BYTES + 1))
    assert "ts-alpha/huge.txt" not in capture_diff(wt)


def test_untracked_and_committed_work_appear_once_each(trial: tuple[Path, Path, str]) -> None:
    """Guards double counting: the two sources must not overlap."""
    _, wt, _ = trial
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 4\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "committed", cwd=wt)
    (wt / "ts-beta" / "loose.py").write_text("LOOSE = 1\n")
    diff = capture_diff(wt)
    assert diff.count("diff --git a/ts-alpha/main.py") == 1
    assert diff.count("diff --git a/ts-beta/loose.py") == 1
    assert touched_services(wt) == ["ts-alpha", "ts-beta"]


def test_an_untouched_worktree_scores_empty(trial: tuple[Path, Path, str]) -> None:
    _, wt, _ = trial
    assert capture_diff(wt) == ""
    assert touched_services(wt) == []


# --- return shapes the invariants and test_accounting depend on ---------------


def test_return_shapes_are_unchanged(trial: tuple[Path, Path, str]) -> None:
    _, wt, _ = trial
    (wt / "ts-beta" / "main.py").write_text("BETA = 5\n")
    (wt / "not-a-service" / "main.py").write_text("also changed\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "mixed", cwd=wt)
    assert isinstance(capture_diff(wt), str)
    touched = touched_services(wt)
    assert touched == sorted(touched)
    # Non-prefixed top-level directories are not services, committed or not.
    assert touched == ["ts-beta"]
    assert touched_services(wt, "not-") == ["not-a-service"]


# --- the baseline itself ------------------------------------------------------


def test_baseline_resolves_to_the_pin_after_a_commit(trial: tuple[Path, Path, str]) -> None:
    _, wt, sha = trial
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 6\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "moved HEAD", cwd=wt)
    assert _git_out("rev-parse", "HEAD", cwd=wt).strip() != sha
    assert _diff_baseline(wt) == sha


def test_an_explicit_baseline_is_used_verbatim(trial: tuple[Path, Path, str]) -> None:
    """``abx_harness`` holds ``corpus.pinned_sha``; passing it must be honoured, not re-derived."""
    _, wt, sha = trial
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 7\n")
    _git("add", "-A", ".", cwd=wt)
    _git("commit", "-q", "-m", "arm work", cwd=wt)
    assert _diff_baseline(wt, sha) == sha
    assert "+ALPHA = 7" in capture_diff(wt, sha)
    assert touched_services(wt, "ts-", baseline=sha) == ["ts-alpha"]


def test_baseline_falls_back_when_the_reflog_is_gone(trial: tuple[Path, Path, str]) -> None:
    """No record of where the tree started: score uncommitted work, never crash.

    The floor of the fallback chain. A worktree's HEAD reflog is the local record of the
    commit ``worktree add`` landed on; with it deleted the baseline is HEAD - so committed
    work is invisible, but nothing raises and the other three kinds still score.
    """
    root, wt, sha = trial
    (root / ".git" / "worktrees" / wt.name / "logs" / "HEAD").unlink()
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 8\n")
    assert _diff_baseline(wt) == sha  # nothing committed yet, so HEAD is still the pin
    assert "+ALPHA = 8" in capture_diff(wt)
    assert touched_services(wt) == ["ts-alpha"]


def test_baseline_survives_an_unborn_head(tmp_path: Path) -> None:
    """A tree with no commit at all: `git diff HEAD` errors there, the empty tree does not."""
    repo = tmp_path / "fresh"
    (repo / "ts-alpha").mkdir(parents=True)
    (repo / "ts-alpha" / "main.py").write_text("ALPHA = 0\n")
    _git("init", "-q", "-b", "master", ".", cwd=repo)
    _git("add", "-A", ".", cwd=repo)  # staged, never committed
    assert _diff_baseline(repo) == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    assert "+ALPHA = 0" in capture_diff(repo)
    assert touched_services(repo) == ["ts-alpha"]


# ================================================================================================
# the developer-tree export
# ================================================================================================
# These build real tiny git repositories with ``subprocess`` rather than mocking git, following
# ``tests/harness/test_multirepo.py``. That is not thoroughness for its own sake: the whole point of the
# export is that a file the agent *created* survives it, and a created file is untracked, which is the
# one case a ``git diff`` alone does not report. Only a real repository with a real commit behind it can
# prove the ``ls-files --others`` half is wired up. Hermetic and offline throughout - no corpus, no
# ``~/.cache/lorekeeper-corpora``, no daemon.


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _repo(root: Path, files: dict[str, str]) -> Path:
    """A repository with one commit holding ``files`` - the state the trial "started at"."""
    root.mkdir(parents=True, exist_ok=True)
    for relative, text in files.items():
        _write(root / relative, text)
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "pin", cwd=root)
    return root


def _manifest(dest: Path) -> dict:
    return json.loads((dest / MANIFEST_NAME).read_text())


def test_mono_workspace_exports_the_modified_and_the_created_file(tmp_path: Path) -> None:
    """The mono layout: one worktree, so one repository named after the corpus.

    Its ``ts-*`` directories are Maven modules and must stay *inside* the repository's tree rather
    than becoming repository names of their own, which is the assertion on the path below.
    """
    workspace = _repo(tmp_path / "wt", {"ts-food/src/main/java/Food.java": "class Food {}\n"})
    _write(workspace / "ts-food/src/main/java/Food.java", "class Food { int calories; }\n")
    _write(workspace / "ts-food/src/main/java/Menu.java", "class Menu {}\n")
    dest = tmp_path / "artifacts" / "exec-1" / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="train-ticket")

    assert copied == {
        "train-ticket": ["ts-food/src/main/java/Food.java", "ts-food/src/main/java/Menu.java"]
    }
    food = dest / "train-ticket/ts-food/src/main/java/Food.java"
    menu = dest / "train-ticket/ts-food/src/main/java/Menu.java"
    assert food.read_text() == "class Food { int calories; }\n"
    # The created file is the one a `capture_diff` patch cannot restore, so its bytes are asserted.
    assert menu.read_text() == "class Menu {}\n"


def test_multirepo_exports_each_service_under_its_own_name_with_scratch_stripped(
    tmp_path: Path,
) -> None:
    """The multirepo layout: the start repo at the root, the agent's clone under ``scratch/``.

    ``scratch/`` is the harness's holding pen, not a path component of any repository, so
    ``scratch/ts-food-service/x`` must land at ``dest/ts-food-service/x``. The trial root itself is
    not a work-tree root, which is why each repository is enumerated separately.
    """
    root = tmp_path / "trial"
    start = _repo(root / "ts-order-service", {"Order.java": "class Order {}\n"})
    clone = _repo(root / SCRATCH_DIR / "ts-food-service", {"Food.java": "class Food {}\n"})
    root_is_a_work_tree = (root / ".git").exists()
    assert not root_is_a_work_tree, "the trial root must not be a work tree - see the docstring"
    _write(start / "Order.java", "class Order { int seat; }\n")
    _write(start / "OrderTest.java", "class OrderTest {}\n")
    _write(clone / "Food.java", "class Food { int calories; }\n")
    dest = tmp_path / "developer"

    copied = export_developer_tree(
        root, dest, repo_names=("ts-order-service", "ts-food-service", "ts-station")
    )

    assert copied == {
        "ts-food-service": ["Food.java"],
        "ts-order-service": ["Order.java", "OrderTest.java"],
    }
    assert (dest / "ts-food-service/Food.java").read_text() == "class Food { int calories; }\n"
    assert (dest / "ts-order-service/OrderTest.java").exists()
    assert not (dest / SCRATCH_DIR).exists(), "the scratch component must not appear in the export"
    # A service in the list that was never cloned is absent rather than an empty directory.
    assert not (dest / "ts-station").exists()


def test_gitignored_build_output_is_not_exported(tmp_path: Path) -> None:
    """``target/`` and ``__pycache__`` are excluded because git excludes them, not by name-matching.

    ``ls-files --others --exclude-standard`` honours ``.gitignore``, which is the whole reason the
    inventory comes from git rather than from a walk: a Maven build leaves tens of thousands of files
    under ``target/`` and none of them are the deliverable.
    """
    workspace = _repo(tmp_path / "wt", {".gitignore": "target/\n__pycache__/\n*.pyc\n"})
    _write(workspace / "src/main/java/Food.java", "class Food {}\n")
    _write(workspace / "target/classes/Food.class", "binary-ish\n")
    _write(workspace / "src/__pycache__/helper.cpython-314.pyc", "cached\n")
    dest = tmp_path / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="train-ticket")

    assert copied == {"train-ticket": ["src/main/java/Food.java"]}
    assert not (dest / "train-ticket/target").exists()
    assert not (dest / "train-ticket/src/__pycache__").exists()


def test_a_deleted_file_is_not_exported_and_does_not_raise(tmp_path: Path) -> None:
    """git reports a deletion as a changed path; copying it would raise, so status ``D`` is dropped."""
    workspace = _repo(
        tmp_path / "wt", {"a.py": "old = 1\n", "b.py": "keep = 1\n", "c.py": "staged = 1\n"}
    )
    (workspace / "a.py").unlink()  # deleted in the working tree only
    _git("rm", "-q", "c.py", cwd=workspace)  # deleted and staged
    _write(workspace / "b.py", "keep = 2\n")
    dest = tmp_path / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="mono")

    assert copied == {"mono": ["b.py"]}
    assert not (dest / "mono/a.py").exists()
    assert not (dest / "mono/c.py").exists()


def test_a_non_git_workspace_falls_back_to_a_walk(tmp_path: Path) -> None:
    """A greenfield ``runs/<id>/workspace/``: no checkout, so every file in it is this run's work.

    There is no ``.gitignore`` to honour here, so the exclusions are applied by name - and
    ``__pycache__`` is the one that actually appears, because the Executer runs the tests.
    """
    workspace = tmp_path / "workspace"
    _write(workspace / "pkg/service.py", "def serve() -> None: ...\n")
    _write(workspace / "tests/test_service.py", "def test_serve() -> None: ...\n")
    _write(workspace / "pkg/__pycache__/service.cpython-314.pyc", "cached\n")
    _write(workspace / "pkg/service.pyc", "cached beside its source\n")
    dest = tmp_path / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="greenfield")

    assert copied == {"greenfield": ["pkg/service.py", "tests/test_service.py"]}
    assert not (dest / "greenfield/pkg/__pycache__").exists()
    assert not (dest / "greenfield/pkg/service.pyc").exists()
    assert _manifest(dest)["repositories"]["greenfield"]["mode"] == "walk"


@pytest.mark.parametrize("shape", ["missing", "empty"])
def test_a_missing_or_empty_workspace_exports_nothing_without_raising(
    tmp_path: Path, shape: str
) -> None:
    """Called from the harness's teardown path, so returning ``{}`` is the only allowed outcome.

    Both shapes still leave a manifest: "the export ran and found nothing" and "the export never
    ran" have to be distinguishable afterwards, which is the same reason ``nodes.diff`` says
    ``DIFF UNAVAILABLE`` instead of showing an empty diff.
    """
    workspace = tmp_path / "workspace"
    if shape == "empty":
        workspace.mkdir()
    dest = tmp_path / "developer"

    assert export_developer_tree(workspace, dest, default_repo="train-ticket") == {}
    assert _manifest(dest)["workspace_present"] is (shape == "empty")


def test_the_manifest_records_the_copies_and_the_totals(tmp_path: Path) -> None:
    workspace = _repo(tmp_path / "wt", {"Order.java": "class Order {}\n"})
    _write(workspace / "Order.java", "class Order { int seat; }\n")
    _write(workspace / "Seat.java", "class Seat {}\n")
    dest = tmp_path / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="train-ticket")

    manifest = _manifest(dest)
    entry = manifest["repositories"]["train-ticket"]
    assert entry["mode"] == "git"
    assert entry["copied"] == copied["train-ticket"] == ["Order.java", "Seat.java"]
    assert entry["skipped"] == []
    assert entry["root"] == str(workspace)
    assert manifest["totals"] == {"repositories": 1, "copied": 2, "skipped": 0}
    assert manifest["workspace"] == str(workspace)
    assert manifest["generated_at"].endswith("+00:00"), "timestamps are tz-aware UTC"


def test_an_oversized_file_is_skipped_and_the_skip_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cap is real, so it has to be audible: a silent drop is the failure mode being avoided."""
    monkeypatch.setattr("autonomous_agent.harness.corpus.MAX_FILE_BYTES", 32)
    workspace = _repo(tmp_path / "wt", {"small.java": "class S {}\n"})
    _write(workspace / "small.java", "class S { int x; }\n")
    _write(workspace / "vendored.js", "x" * 64)
    dest = tmp_path / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="train-ticket")

    assert copied == {"train-ticket": ["small.java"]}
    assert not (dest / "train-ticket/vendored.js").exists()
    skipped = _manifest(dest)["repositories"]["train-ticket"]["skipped"]
    assert [item["path"] for item in skipped] == ["vendored.js"]
    assert "over the 32-byte cap" in skipped[0]["reason"]
    assert _manifest(dest)["totals"]["skipped"] == 1


def test_a_symlink_is_skipped_rather_than_followed(tmp_path: Path) -> None:
    """Its target is either already in the inventory or outside the workspace; neither is ours."""
    outside = tmp_path / "outside.txt"
    outside.write_text("not part of the trial\n")
    workspace = _repo(tmp_path / "wt", {"Order.java": "class Order {}\n"})
    _write(workspace / "Seat.java", "class Seat {}\n")
    (workspace / "link.txt").symlink_to(outside)
    dest = tmp_path / "developer"

    copied = export_developer_tree(workspace, dest, default_repo="train-ticket")

    assert copied == {"train-ticket": ["Seat.java"]}
    assert not (dest / "train-ticket/link.txt").exists()
    skipped = _manifest(dest)["repositories"]["train-ticket"]["skipped"]
    assert [(item["path"], item["reason"]) for item in skipped] == [("link.txt", "symlink")]


def test_corpus_imports_without_the_product_package() -> None:
    """``autonomous_agent.harness.corpus`` loads no product module outside the harness: the
    pipeline import is function-local. What an installed plugin imports is not the module's own
    import, so the check runs with the plugins' package unimportable."""
    import importlib
    import sys

    rule = importlib.import_module(
        "tests.unit.test_exit_criteria_" + "bench" + "marks" + "_decoupled"
    )
    code = rule.BLOCKER + (
        "import sys, autonomous_agent.harness.corpus; "
        "loaded = sorted(m for m in sys.modules if m.startswith('autonomous_agent.') "
        "and not m.startswith('autonomous_agent.harness')); "
        "assert not loaded, loaded"
    )
    result = processes.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def _held_by_another_thread(lock: object) -> bool:
    """True when `lock` cannot be acquired from a fresh thread - i.e. the caller's thread holds it.

    Cross-thread rather than `_is_owned()`: an `RLock` is re-entrant for its owner, so the check
    has to come from a thread that is not the owner, and the public API is enough for that.
    """
    result: list[bool] = []

    def probe() -> None:
        got = lock.acquire(timeout=0.05)  # type: ignore[attr-defined]
        result.append(not got)
        if got:
            lock.release()  # type: ignore[attr-defined]

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return result[0]


def test_worktree_operations_hold_the_worktree_lock(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Concurrent arms share one corpus checkout, so `git worktree add/remove`
    are serialised under `corpus.WORKTREE_LOCK` - checked while the git call is in flight."""
    from autonomous_agent.harness import corpus

    held: list[bool] = []

    def fake_git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
        held.append(_held_by_another_thread(corpus.WORKTREE_LOCK))
        return ""

    monkeypatch.setattr(corpus, "_git", fake_git)
    corpus.make_worktree(tmp_path, tmp_path / "wt-b-1", "deadbeef")
    corpus.remove_worktree(tmp_path, tmp_path / "wt-b-1")
    assert held == [True, True]
    assert not _held_by_another_thread(corpus.WORKTREE_LOCK), "released afterwards"


def test_a_captured_new_file_applies_with_git_apply(
    trial: tuple[Path, Path, str], tmp_path: Path
) -> None:
    """A synthesised new-file section is an applicable hunk (`new file mode`,
    `@@ -0,0 +1,N @@`, the no-newline marker), so `git apply` accepts every captured patch and a
    kept worktree can be rebuilt from the pin plus its patch.
    """
    root, wt, sha = trial
    (wt / "ts-beta" / "extra.py").write_text("class Extra:\n    pass\n", encoding="utf-8")
    (wt / "ts-beta" / "no_newline.txt").write_text("last line without newline", encoding="utf-8")
    (wt / "ts-beta" / "empty.txt").write_text("", encoding="utf-8")
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 2\n", encoding="utf-8")
    diff = capture_diff(wt)
    assert "new file mode 100644" in diff and "@@ -0,0 +1,2 @@" in diff
    assert "\\ No newline at end of file" in diff
    patch = tmp_path / "captured.patch"
    patch.write_text(diff, encoding="utf-8")
    fresh = make_worktree(root, tmp_path / "fresh", sha)
    _git("apply", "--check", str(patch), cwd=fresh)
    _git("apply", str(patch), cwd=fresh)
    assert (fresh / "ts-beta" / "extra.py").read_text(
        encoding="utf-8"
    ) == "class Extra:\n    pass\n"
    assert (fresh / "ts-beta" / "no_newline.txt").read_text(
        encoding="utf-8"
    ) == "last line without newline"
    assert (fresh / "ts-beta" / "empty.txt").exists()
    assert (fresh / "ts-alpha" / "main.py").read_text(encoding="utf-8") == "ALPHA = 2\n"
    assert touched_services(wt) == ["ts-alpha", "ts-beta"]

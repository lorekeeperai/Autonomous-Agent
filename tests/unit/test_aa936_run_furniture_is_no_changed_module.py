"""The run's own furniture is never a module the run changed.

The changed-modules reading counts the untracked files git does not ignore, and the Developers'
build lock sits untracked at the root of every run's tree from its first build on. What
`diff.is_run_furniture` names (the build lock, the run's directories, test reports) is left out
of the list on both readings; a story that changes a root-owned path still lists the root.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.config import BUILD_LOCK_FILE
from autonomous_agent.nodes.integration import (
    STARTED_WITH_SENTENCE,
    changed_modules,
    changed_modules_block,
)
from tests.unit.test_aa928_overlay_is_not_a_story_change import OVERLAID, _git, _overlaid_tree


def _story_and_lock(tree: Path) -> None:
    (tree / "alpha" / "src" / "A.java").write_text("class A { int n; }", encoding="utf-8")
    (tree / BUILD_LOCK_FILE).write_text("", encoding="utf-8")


def test_the_build_lock_at_the_root_does_not_list_the_root(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    _story_and_lock(tree)
    assert changed_modules(tree, patches) == ["alpha"]


def test_the_lock_alone_changes_no_module(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    (tree / BUILD_LOCK_FILE).write_text("", encoding="utf-8")
    assert changed_modules(tree, patches) == []


def test_the_reading_against_the_pin_leaves_the_lock_out_too(tmp_path: Path) -> None:
    tree, _ = _overlaid_tree(tmp_path)
    _git(tree, "checkout", "-q", "--", "pom.xml")
    (tree / "overlay.properties").unlink()
    _story_and_lock(tree)
    assert changed_modules(tree) == ["alpha"]


def test_the_runs_directories_and_test_reports_are_no_module(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    (tree / ".aa").mkdir()
    (tree / ".aa" / "notes.json").write_text("{}", encoding="utf-8")
    (tree / "beta" / "test" / "results").mkdir(parents=True)
    (tree / "beta" / "test" / "results" / "junit.xml").write_text("<x/>", encoding="utf-8")
    assert changed_modules(tree, patches) == []


def test_a_story_that_changes_a_root_owned_path_still_lists_the_root(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    _story_and_lock(tree)
    (tree / "pom.xml").write_text(OVERLAID.replace("<build/>", "<build>x</build>"), "utf-8")
    assert changed_modules(tree, patches) == [".", "alpha"]


def test_the_block_says_the_roots_difference_is_the_trees_starting_state() -> None:
    told = changed_modules_block(["alpha"], ["."])["text"]
    assert STARTED_WITH_SENTENCE in told
    assert "-pl alpha -amd" in told
    assert STARTED_WITH_SENTENCE not in changed_modules_block(["alpha"])["text"]
    assert STARTED_WITH_SENTENCE not in changed_modules_block([".", "alpha"], ["."])["text"]
    assert STARTED_WITH_SENTENCE not in changed_modules_block([], ["."])["text"]

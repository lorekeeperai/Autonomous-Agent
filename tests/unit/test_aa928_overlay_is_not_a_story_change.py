"""A build file the tree started with is not a module this run changed.

The harness starts a trial's tree from the pin plus its build overlay - a patch of the root build
file - and records that patch on the ledger. The integration pass's `## Changed modules` block is
measured against the pin with the origin patches applied, as the run's own diff is, so the
overlay does not list the root. A story that changes the root build file itself puts the root on
the list.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.diff import DIFF_ORIGIN_KEY
from autonomous_agent.nodes.integration import IntegrationNode, changed_modules
from autonomous_agent.toolchain import MAVEN

ROOT_POM = "<project>\n  <modules/>\n  <build/>\n</project>\n"
OVERLAID = "<project>\n  <properties/>\n  <modules/>\n  <build/>\n</project>\n"


def _git(tree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@x", *args],
        cwd=tree,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def _overlaid_tree(tmp_path: Path) -> tuple[Path, list[str]]:
    """A committed two-module reactor, then the harness's overlay: the root build file edited and a
    new untracked settings file, both left uncommitted and cut as one patch outside the tree."""
    tree = tmp_path / "ws"
    for module in ("alpha", "beta"):
        (tree / module / "src").mkdir(parents=True)
        (tree / module / "pom.xml").write_text("<project/>", encoding="utf-8")
        (tree / module / "src" / "A.java").write_text("class A {}", encoding="utf-8")
    (tree / "pom.xml").write_text(ROOT_POM, encoding="utf-8")
    _git(tree, "init", "-q")
    _git(tree, "add", ".")
    _git(tree, "commit", "-q", "-m", "pin")
    (tree / "pom.xml").write_text(OVERLAID, encoding="utf-8")
    (tree / "overlay.properties").write_text("jdk=17\n", encoding="utf-8")
    _git(tree, "add", "-N", "overlay.properties")
    patch = tmp_path / "origin.patch"
    patch.write_text(_git(tree, "diff", "HEAD"), encoding="utf-8")
    _git(tree, "reset", "-q")
    return tree, [str(patch)]


def test_the_overlay_alone_changes_no_module(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    assert changed_modules(tree) == ["."], "without the origin the overlay reads as a change"
    assert changed_modules(tree, patches) == []


def test_a_story_edit_lists_its_module_and_not_the_root(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    (tree / "alpha" / "src" / "A.java").write_text("class A { int n; }", encoding="utf-8")
    (tree / "beta" / "src" / "New.java").write_text("class New {}", encoding="utf-8")
    assert changed_modules(tree, patches) == ["alpha", "beta"]


def test_a_story_that_changes_the_root_build_file_still_lists_the_root(tmp_path: Path) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    (tree / "alpha" / "src" / "A.java").write_text("class A { int n; }", encoding="utf-8")
    (tree / "pom.xml").write_text(OVERLAID.replace("<build/>", "<build>x</build>"), "utf-8")
    assert changed_modules(tree, patches) == [".", "alpha"]
    # ... and so does one that edits a file the overlay added, or reverts the overlay.
    tree2, patches2 = _overlaid_tree(tmp_path / "second")
    (tree2 / "overlay.properties").write_text("jdk=21\n", encoding="utf-8")
    assert changed_modules(tree2, patches2) == ["."]
    (tree2 / "overlay.properties").write_text("jdk=17\n", encoding="utf-8")
    (tree2 / "pom.xml").write_text(ROOT_POM, encoding="utf-8")
    assert changed_modules(tree2, patches2) == ["."]


def test_a_patch_that_cannot_be_read_leaves_the_root_listed(tmp_path: Path) -> None:
    """The safe side: no origin to measure against, so the overlay reads as a change."""
    tree, _ = _overlaid_tree(tmp_path)
    assert changed_modules(tree, [str(tmp_path / "missing.patch")]) == ["."]
    bad = tmp_path / "bad.patch"
    bad.write_text("not a patch\n", encoding="utf-8")
    assert changed_modules(tree, [str(bad)]) == ["."]


class _Role:
    def __init__(self) -> None:
        self.tasks: list[Any] = []

    async def invoke_async(self, task: Any, **_: Any) -> Any:
        self.tasks.append(task)
        return IntegrationReport(
            build_ok=True, tests_passed=1, tests_failed=0, status_markdown="ok"
        )


def test_the_pass_is_handed_the_story_modules_and_the_trace_says_what_was_left_out(
    tmp_path: Path,
) -> None:
    tree, patches = _overlaid_tree(tmp_path)
    (tree / "alpha" / "src" / "A.java").write_text("class A { int n; }", encoding="utf-8")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: dict[str, Any] = {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(tree),
        DIFF_ORIGIN_KEY: {"patches": patches},
    }
    role = _Role()
    node = IntegrationNode(role, ledger=ledger, toolchain=MAVEN)  # type: ignore[arg-type]
    asyncio.run(node.invoke_async("Build it."))
    text = str(role.tasks[0])
    assert "## Changed modules" in text and "- `alpha`" in text
    assert "- `.`" not in text and "-pl alpha -amd test" in text
    events = [e for e in read_trace(ledger) if e.get("phase") == "changed_modules"]  # type: ignore[arg-type]
    assert len(events) == 1
    assert events[0]["modules"] == ["alpha"]
    assert events[0]["origin_patches"] == 1
    assert events[0]["modules_from_origin_only"] == ["."]

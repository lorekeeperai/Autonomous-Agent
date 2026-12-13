"""The pipeline's own diff leaves out the origin overlay and the run's furniture.

The root build file, which only the harness's origin overlay edits, must not be in the pipeline's
`diff.patch` nor counted in the classification's `changed_files` / `build_files`. The product's
diff writer measures against `HEAD` with the origin patch(es) the ledger names applied, and honours
the one exclusion list - re-spelled in the product, which imports nothing from the harness, and
pinned equal here.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.harness import multirepo
from autonomous_agent.harness.corpus import capture_diff
from autonomous_agent.nodes import diff as product_diff
from autonomous_agent.nodes.diff import (
    DIFF_ORIGIN_KEY,
    changed_paths,
    origin_patches,
    render_workspace_diff,
)
from autonomous_agent.nodes.test_preflight import TEST_REPAIRS_KEY, Baseline, classify_after_build

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}
_BUILD = "<project>\n  <version>1</version>\n  <name>root</name>\n</project>\n"
_FURNITURE = (
    ".aa-build.lock",
    ".aa/notes.md",
    "mod-a/.parity-scratch/pom.xml",
    "mod-a/test/results/junit.xml",
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _tree(tmp_path: Path) -> tuple[Path, str, Path]:
    """A pinned tree whose root build file an origin overlay edited before the run started, and the
    overlay as the patch file a harness cuts."""
    tree = tmp_path / "wt"
    (tree / "mod-a" / "src").mkdir(parents=True)
    (tree / "pom.xml").write_text(_BUILD, encoding="utf-8")
    (tree / "mod-a" / "src" / "Main.java").write_text("class Main {}\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=tree)
    _git("add", "-A", cwd=tree)
    _git("commit", "-q", "-m", "pin", cwd=tree)
    pin = _git("rev-parse", "HEAD", cwd=tree).strip()
    (tree / "pom.xml").write_text(_BUILD.replace("<version>1<", "<version>2<"), encoding="utf-8")
    patch = tmp_path / "origin-x-1.patch"
    patch.write_text(capture_diff(tree, pin), encoding="utf-8")
    assert "pom.xml" in patch.read_text(encoding="utf-8")
    return tree, pin, patch


def _run_edits(tree: Path) -> None:
    (tree / "mod-a" / "src" / "Main.java").write_text("class Main { int x; }\n", encoding="utf-8")
    (tree / "mod-a" / "src" / "New.java").write_text("class New {}\n", encoding="utf-8")
    for rel in _FURNITURE:
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text("x\n", encoding="utf-8")


def _patch_files(patch: str) -> list[str]:
    return sorted(set(re.findall(r"^diff --git a/\S+ b/(\S+)$", patch, flags=re.MULTILINE)))


def test_the_exclusion_list_is_the_shared_one() -> None:
    assert product_diff.DIFF_EXCLUSIONS == multirepo.DIFF_EXCLUSIONS


def test_the_pipelines_diff_equals_the_harnesss(tmp_path: Path) -> None:
    tree, _pin, patch = _tree(tmp_path)
    _run_edits(tree)
    # What the harness reports: a twin whose baseline commit holds the overlay.
    twin = tmp_path / "twin"
    shutil.copytree(tree, twin)
    for rel in ("mod-a/src/Main.java",):
        _git("checkout", "-q", "--", rel, cwd=twin)
    (twin / "mod-a" / "src" / "New.java").unlink()
    _git("commit", "-q", "-am", "overlay", cwd=twin)
    overlaid = _git("rev-parse", "HEAD", cwd=twin).strip()
    _run_edits(twin)
    harness = _patch_files(capture_diff(twin, overlaid))
    assert harness == ["mod-a/src/Main.java", "mod-a/src/New.java"]

    assert "pom.xml" in changed_paths(tree), "without the origin the overlay reads as a change"
    assert sorted(changed_paths(tree, [str(patch)])) == harness
    rendering = render_workspace_diff(tree, [str(patch)])
    assert rendering.files == len(harness)
    assert _patch_files(rendering.full) == harness


def test_a_run_edit_of_the_overlaid_file_shows_the_runs_hunk_only(tmp_path: Path) -> None:
    tree, _pin, patch = _tree(tmp_path)
    text = (tree / "pom.xml").read_text(encoding="utf-8")
    (tree / "pom.xml").write_text(text.replace("root", "renamed"), encoding="utf-8")
    assert changed_paths(tree, [str(patch)]) == ["pom.xml"]
    full = render_workspace_diff(tree, [str(patch)]).full
    assert "+  <name>renamed</name>" in full
    assert "<version>1</version>" not in full, "the overlay's own edit is not the run's"


def test_an_origin_that_does_not_apply_falls_back_to_head(tmp_path: Path) -> None:
    tree, _pin, _patch = _tree(tmp_path)
    broken = tmp_path / "broken.patch"
    broken.write_text("not a patch\n", encoding="utf-8")
    assert changed_paths(tree, [str(broken)]) == ["pom.xml"]
    assert changed_paths(tree, [str(tmp_path / "absent.patch")]) == ["pom.xml"]


def test_the_ledger_names_the_origin(tmp_path: Path) -> None:
    assert origin_patches({}) == []
    assert origin_patches({DIFF_ORIGIN_KEY: {"patches": ["a.patch"]}}) == ["a.patch"]
    # The origin a session materialises its tree from carries the same patches.
    assert origin_patches({"workspace_origin": {"patches": ["b.patch"]}}) == ["b.patch"]
    assert origin_patches({DIFF_ORIGIN_KEY: "x", "workspace_origin": None}) == []


def test_the_classifications_counts_leave_the_overlay_out(tmp_path: Path) -> None:
    tree, _pin, patch = _tree(tmp_path)
    _run_edits(tree)
    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    ledger: dict[str, Any] = {
        "run_id": "r1",
        "run_dir": str(run_dir),
        "workspace": str(tree),
        DIFF_ORIGIN_KEY: {"patches": [str(patch)]},
    }
    report = IntegrationReport(build_ok=True, tests_passed=1, tests_failed=0, status_markdown="x")
    classify_after_build(
        ledger,
        Baseline(failed=["pkg.AlphaTest#one"], source="report"),
        SimpleNamespace(structured_output=report),
        newer_than=None,
        parse=lambda *_a, **_k: {},
    )
    record = ledger[TEST_REPAIRS_KEY]
    assert record["changed_files"] == 2 and record["build_files"] == []

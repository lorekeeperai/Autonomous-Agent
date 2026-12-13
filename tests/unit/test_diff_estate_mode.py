"""`nodes/diff.py` estate mode: a multirepo trial root diffed per repository, not walked as new files.

A multirepo trial root is `<root>/<start_repo>/` plus `<root>/scratch/<repo>/`, each a git clone,
and the root itself is not a repository. The plain mode would list every file of every clone as new;
the estate mode inventories each clone against its own `HEAD` and prefixes each path with the clone's
workspace-relative directory. The fixtures are real `git init`/commit repositories under `tmp_path`;
the mono and plain modes are pinned too.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.nodes.diff import changed_paths, render_workspace_diff

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git(*args: str, cwd: Path) -> str:
    proc = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {' '.join(args)}: {proc.stderr}"
    return proc.stdout


def _clone(path: Path, files: dict[str, str]) -> Path:
    """A repository at `path` with `files` committed once."""
    path.mkdir(parents=True)
    _git("init", "-q", "-b", "main", cwd=path)
    for relative, text in files.items():
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _git("add", "-A", cwd=path)
    _git("commit", "-q", "-m", "first", cwd=path)
    return path


def _estate(tmp_path: Path) -> Path:
    """`<root>/start/` and `<root>/scratch/peer/`, one edit in the first, one new file in the
    second; the root is not a repository."""
    root = tmp_path / "trial"
    start = _clone(
        root / "start",
        {"src/A.java": "class A {}\n", "src/Keep.java": "class Keep {}\n", "README.md": "# s\n"},
    )
    peer = _clone(root / "scratch" / "peer", {"src/Old.java": "class Old {}\n"})
    (start / "src" / "A.java").write_text("class A { int x; }\n", encoding="utf-8")
    (peer / "src" / "B.java").write_text("class B {}\n", encoding="utf-8")
    return root


def test_estate_lists_only_each_clones_real_changes_prefixed(tmp_path: Path) -> None:
    root = _estate(tmp_path)

    assert changed_paths(root) == ["scratch/peer/src/B.java", "start/src/A.java"]


def test_estate_skips_build_output_and_aa_furniture_inside_clones(tmp_path: Path) -> None:
    root = _estate(tmp_path)
    (root / "start" / "target").mkdir()
    (root / "start" / "target" / "x.class").write_bytes(b"\xca\xfe")
    (root / "scratch" / "peer" / ".aa").mkdir()
    (root / "scratch" / "peer" / ".aa" / "note").write_text("n\n", encoding="utf-8")
    (root / "scratch" / "peer" / "node_modules" / "m").mkdir(parents=True)
    (root / "scratch" / "peer" / "node_modules" / "m" / "i.js").write_text("x\n", encoding="utf-8")
    (root / "start" / ".aa-build.lock").write_text("", encoding="utf-8")

    paths = changed_paths(root)

    assert paths == ["scratch/peer/src/B.java", "start/src/A.java"]


def test_estate_lists_a_root_file_outside_every_clone(tmp_path: Path) -> None:
    root = _estate(tmp_path)
    (root / "NOTES.md").write_text("notes\n", encoding="utf-8")
    (root / ".aa-build.lock").write_text("", encoding="utf-8")

    assert changed_paths(root) == ["NOTES.md", "scratch/peer/src/B.java", "start/src/A.java"]


def test_estate_rendering_has_prefixed_headers_and_counts(tmp_path: Path) -> None:
    root = _estate(tmp_path)

    rendering = render_workspace_diff(root)

    assert rendering.files == 2
    assert "an estate of 2 repositories, each diffed against its HEAD" in rendering.shown
    full = rendering.full
    assert "diff --git a/start/src/A.java b/start/src/A.java" in full
    assert "--- a/start/src/A.java" in full
    assert "+++ b/start/src/A.java" in full
    assert "-class A {}" in full
    assert "+class A { int x; }" in full
    assert "diff --git a/scratch/peer/src/B.java b/scratch/peer/src/B.java" in full
    assert "--- /dev/null" in full
    assert "+++ b/scratch/peer/src/B.java" in full
    assert "+class B {}" in full
    assert "Keep.java" not in full
    assert "Old.java" not in full
    assert "no hunks available" not in full


def test_a_workspace_that_is_itself_a_git_root_is_unchanged(tmp_path: Path) -> None:
    repo = _clone(tmp_path / "mono", {"a.py": "a = 1\n"})
    (repo / "a.py").write_text("a = 2\n", encoding="utf-8")
    nested = _clone(repo / "inner", {"b.py": "b = 1\n"})
    (nested / "b.py").write_text("b = 2\n", encoding="utf-8")

    rendering = render_workspace_diff(repo)

    assert "a git work tree, diffed against HEAD" in rendering.shown
    assert "inner/b.py" not in changed_paths(repo)
    assert "a.py" in changed_paths(repo)


def test_a_plain_directory_with_no_repositories_is_unchanged(tmp_path: Path) -> None:
    root = tmp_path / "plain"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "m.py").write_text("x = 1\n", encoding="utf-8")
    (root / "target").mkdir()
    (root / "target" / "out.class").write_bytes(b"\x00")

    rendering = render_workspace_diff(root)

    assert "a plain directory, every file new" in rendering.shown
    # The plain mode lists every file, build output included.
    assert changed_paths(root) == ["pkg/m.py", "target/out.class"]
    assert rendering.files == 2

"""Build output is not a change in a multirepo clone's diff."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from autonomous_agent.harness import multirepo

_IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, **_IDENTITY},
    ).stdout


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "svc-a"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "A.java").write_text("class A {}\n", encoding="utf-8")
    (repo / "target" / "keep").mkdir(parents=True)
    (repo / "target" / "keep" / "Tracked.txt").write_text("tracked\n", encoding="utf-8")
    _git("init", "-q", "-b", "main", ".", cwd=repo)
    _git("add", "-A", ".", cwd=repo)
    _git("commit", "-q", "-m", "one", cwd=repo)
    return repo


def test_untracked_build_output_and_pipeline_files_are_not_in_the_diff(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "src" / "A.java").write_text("class A { int x; }\n", encoding="utf-8")
    (repo / "target" / "classes").mkdir(parents=True)
    (repo / "target" / "classes" / "A.class").write_bytes(b"\xca\xfe")
    (repo / "sub" / "target").mkdir(parents=True)
    (repo / "sub" / "target" / "x.jar").write_bytes(b"jar")
    (repo / ".aa").mkdir()
    (repo / ".aa" / "integration-status.md").write_text("ok\n", encoding="utf-8")
    (repo / "node_modules" / "p").mkdir(parents=True)
    (repo / "node_modules" / "p" / "i.js").write_text("x\n", encoding="utf-8")

    diff = multirepo.repo_diff(repo)

    assert "svc-a/src/A.java" in diff
    for noise in ("A.class", "x.jar", ".aa/", "node_modules"):
        assert noise not in diff, noise


def test_a_tracked_file_under_target_still_shows(tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    (repo / "target" / "keep" / "Tracked.txt").write_text("changed\n", encoding="utf-8")
    assert "svc-a/target/keep/Tracked.txt" in multirepo.repo_diff(repo)

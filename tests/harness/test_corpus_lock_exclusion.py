"""The Developers' build lock stays out of the mono diff.

`capture_diff` synthesises every untracked file into the patch, and the first `mvn` of an arm-X trial
creates `.aa-build.lock` at the worktree's root - the run's own furniture, not a change.
`autonomous_agent/harness/corpus.py` spells the constant - as `multirepo.py` does, because neither harness module may
import the product package - and skips it; the three spellings are pinned equal here.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from autonomous_agent.harness import corpus, multirepo
from autonomous_agent.harness.corpus import capture_diff

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def test_capture_diff_skips_the_build_lock_and_the_constant_matches_the_product(
    tmp_path: Path,
) -> None:
    """A repository with one commit, an untracked `.aa-build.lock` and an untracked `new.txt`: the patch
    has a section for `new.txt` and none for the lock; the lock alone is no change at all."""
    from autonomous_agent.config import BUILD_LOCK_FILE

    assert (
        corpus.BUILD_LOCK_FILE == multirepo.BUILD_LOCK_FILE == BUILD_LOCK_FILE == ".aa-build.lock"
    )
    repo = tmp_path / "wt"
    repo.mkdir()
    (repo / "a.py").write_text("print(1)\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=repo)
    _git("add", "a.py", cwd=repo)
    _git("commit", "-q", "-m", "pin", cwd=repo)
    pin = _git("rev-parse", "HEAD", cwd=repo).strip()
    (repo / "new.txt").write_text("hello\n", encoding="utf-8")
    (repo / corpus.BUILD_LOCK_FILE).write_text("", encoding="utf-8")
    assert "?? .aa-build.lock" in _git("status", "--porcelain", cwd=repo)
    patch = capture_diff(repo, pin)
    assert "diff --git a/new.txt b/new.txt" in patch and "+hello" in patch
    assert BUILD_LOCK_FILE not in patch
    (repo / "new.txt").unlink()
    assert capture_diff(repo, pin) == "", "the lock alone is no change"
    # The lock in a subdirectory is somebody's file, not the run's furniture: only the root one is skipped.
    (repo / "sub").mkdir()
    (repo / "sub" / BUILD_LOCK_FILE).write_text("x\n", encoding="utf-8")
    assert f"+++ b/sub/{BUILD_LOCK_FILE}" in capture_diff(repo, pin)

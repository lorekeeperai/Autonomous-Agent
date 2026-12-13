"""`autonomous_agent.harness.corpus.make_clone` / `remove_clone`: an independent, history-free tree per trial.

A tree made by `git worktree add --detach` on the one cached corpus checkout shares that
checkout's `.git`: its `worktrees/` list names every sibling and every prior trial, its reflog and
its object store are common property, and an arm reading `.git` from inside its tree can see what
other trials have done. A clone is `git init` + `git fetch --depth 1 <corpus> <pin>` +
`git checkout --detach FETCH_HEAD`: its own `.git` directory, one commit, nothing written into the
corpus checkout.

Hermetic in the style of `test_corpus.py`: a stand-in corpus is built in `tmp_path` with `git init`
and **two** commits, the pin being the tip, so a `rev-list --count` of 1 is a real statement about
depth and not a property of a one-commit repository. `make_worktree` is exercised beside the clone
only to show the two shapes differ.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import pytest

from autonomous_agent.harness import corpus
from autonomous_agent.harness.corpus import (
    _diff_baseline,
    capture_diff,
    make_clone,
    make_worktree,
    remove_clone,
    touched_services,
)
from autonomous_agent.harness.corpus_overlay import JAVA21_OVERLAY, BuildOverlay, OverlayReport

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    "HOME": "/tmp",
}

#: The corpus root pom in miniature: a parent, no `<properties>`, the jacoco plugin at 0.8.2 - the
#: three things `JAVA21_OVERLAY` edits, and nothing it should not.
ROOT_POM = """\
<project xmlns="http://maven.apache.org/POM/4.0.0">
    <modelVersion>4.0.0</modelVersion>
    <artifactId>ts-service</artifactId>
    <packaging>pom</packaging>

    <parent>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-parent</artifactId>
        <version>2.3.12.RELEASE</version>
    </parent>

    <build>
        <plugins>
            <plugin>
                <groupId>org.jacoco</groupId>
                <artifactId>jacoco-maven-plugin</artifactId>
                <version>0.8.2</version>
            </plugin>
        </plugins>
    </build>
</project>
"""


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _git_fails(*args: str, cwd: Path) -> bool:
    proc = subprocess.run(
        ["git", *args], cwd=cwd, check=False, capture_output=True, text=True, env=_GIT_ENV
    )
    return proc.returncode != 0


def _worktree_paths(repo: Path) -> list[Path]:
    """Every tree `git worktree list` reports for `repo`, resolved."""
    return [
        Path(line.split(" ", 1)[1]).resolve()
        for line in _git("worktree", "list", "--porcelain", cwd=repo).splitlines()
        if line.startswith("worktree ")
    ]


@pytest.fixture
def pinned(tmp_path: Path) -> tuple[Path, str, str]:
    """`(corpus_root, pinned_sha, parent_sha)`: a two-service monorepo with two commits, the pin at
    the tip - so history-freedom is checkable (the parent must be absent from a clone)."""
    root = tmp_path / "corpus"
    for svc, body in [("ts-alpha", "ALPHA = 1\n"), ("ts-beta", "BETA = 1\n")]:
        d = root / svc
        d.mkdir(parents=True)
        (d / "main.py").write_text(body, encoding="utf-8")
    (root / "pom.xml").write_text(ROOT_POM, encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "one", cwd=root)
    parent = _git("rev-parse", "HEAD", cwd=root).strip()
    (root / "ts-alpha" / "main.py").write_text("ALPHA = 1\nALPHA_TWO = 2\n", encoding="utf-8")
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "two", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip(), parent


# --- the clone ------------------------------------------------------------------


def test_a_clone_is_the_pin_with_depth_one_and_no_worktree_list(
    pinned: tuple[Path, str, str], tmp_path: Path
) -> None:
    """History-free and independent: HEAD is the pin, the history is one commit deep, the clone's
    `.git` is its own directory and its worktree list names nobody but itself - even when the
    corpus checkout carries a sibling worktree."""
    root, sha, parent = pinned
    sibling = make_worktree(root, tmp_path / "wt-b-1", sha)
    assert (root / ".git" / "worktrees").is_dir(), "the old shape: a worktree entry in the corpus"

    dest = tmp_path / "wt-a-1"
    clone = make_clone(root, dest, sha)
    assert clone == dest

    # The pin, exactly.
    assert _git("rev-parse", "HEAD", cwd=clone).strip() == sha
    assert _git("status", "--porcelain", cwd=clone) == ""
    assert _git("diff", sha, cwd=clone) == ""
    alpha = (clone / "ts-alpha" / "main.py").read_text(encoding="utf-8")
    assert alpha == "ALPHA = 1\nALPHA_TWO = 2\n", "the tip's content, not the parent's"
    assert (clone / "pom.xml").read_text(encoding="utf-8") == ROOT_POM, "no overlay asked for"

    # History-free: depth 1, and the parent commit is not even an object here.
    assert _git("rev-list", "--count", "HEAD", cwd=clone).strip() == "1"
    assert (clone / ".git" / "shallow").is_file()
    assert _git_fails("cat-file", "-e", f"{parent}^{{commit}}", cwd=clone)

    # Independent: a real `.git` directory (a worktree's is a file pointing into the corpus), no
    # worktree list of its own, and `git worktree list` sees only this tree - not the corpus, not
    # the sibling.
    assert (clone / ".git").is_dir()
    assert not (clone / ".git" / "worktrees").exists()
    assert _worktree_paths(clone) == [clone.resolve()]
    assert _worktree_paths(root) == [root.resolve(), sibling.resolve()], "the clone is not listed"


def test_the_corpus_checkout_gains_no_worktree_entry(
    pinned: tuple[Path, str, str], tmp_path: Path
) -> None:
    """Nothing is written into the shared `.git`: no `worktrees/` entry, HEAD and the tree untouched,
    the worktree list still the corpus alone - after a clone, after a second clone over the first,
    and after removal (which has no bookkeeping to undo)."""
    root, sha, _ = pinned
    assert not (root / ".git" / "worktrees").exists()
    before = sorted(p.relative_to(root / ".git") for p in (root / ".git").rglob("*"))

    dest = tmp_path / "wt-a-1"
    make_clone(root, dest, sha)
    (dest / "ts-beta" / "main.py").write_text("BETA = 2\n", encoding="utf-8")
    make_clone(root, dest, sha)  # replaces the tree in place, like `make_worktree`
    assert (dest / "ts-beta" / "main.py").read_text(encoding="utf-8") == "BETA = 1\n"

    assert not (root / ".git" / "worktrees").exists()
    assert _worktree_paths(root) == [root.resolve()]
    assert _git("rev-parse", "HEAD", cwd=root).strip() == sha
    assert _git("status", "--porcelain", cwd=root) == ""
    after = sorted(p.relative_to(root / ".git") for p in (root / ".git").rglob("*"))
    assert after == before, "the corpus's .git is byte-for-byte the same set of files"

    remove_clone(dest)
    assert not dest.exists()
    assert not (root / ".git" / "worktrees").exists()
    assert _git("worktree", "prune", "--dry-run", "--verbose", cwd=root) == "", "nothing to prune"
    remove_clone(dest)  # already gone: a no-op, not an error


def test_capture_diff_measures_a_clone_against_the_pin(
    pinned: tuple[Path, str, str], tmp_path: Path
) -> None:
    """Scoring: the baseline is the pin (== HEAD at the start), an edit shows in the diff
    and keeps showing after the arm commits it, an untracked file is synthesised, and an untouched
    clone scores empty."""
    root, sha, _ = pinned
    clone = make_clone(root, tmp_path / "wt-x-1", sha)

    assert _diff_baseline(clone) == sha == _git("rev-parse", "HEAD", cwd=clone).strip()
    assert _diff_baseline(clone, sha) == sha
    assert capture_diff(clone) == "" and touched_services(clone) == []

    (clone / "ts-alpha" / "main.py").write_text("ALPHA = 3\n", encoding="utf-8")
    (clone / "ts-beta" / "added.py").write_text("class Added:\n    pass\n", encoding="utf-8")
    diff = capture_diff(clone)
    assert "ts-alpha/main.py" in diff and "+ALPHA = 3" in diff
    assert "ts-beta/added.py" in diff and "+class Added:" in diff
    assert touched_services(clone) == ["ts-alpha", "ts-beta"]

    _git("add", "-A", ".", cwd=clone)
    _git("commit", "-q", "-m", "arm work", cwd=clone)
    assert _diff_baseline(clone) == sha, "the baseline does not move with the arm's commit"
    committed = capture_diff(clone)
    assert "+ALPHA = 3" in committed and "+class Added:" in committed
    assert capture_diff(clone, sha) == committed, "the explicit pin and the derived one agree"
    assert touched_services(clone) == ["ts-alpha", "ts-beta"]


# --- the overlay ------------------------------------------------------------------


def _held_by_another_thread(lock: threading.RLock) -> bool:
    """True when `lock` cannot be acquired from a fresh thread, i.e. the caller's thread holds it."""
    result: list[bool] = []

    def probe() -> None:
        got = lock.acquire(timeout=0.05)
        result.append(not got)
        if got:
            lock.release()

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return result[0]


def test_the_overlay_is_applied_before_the_lock_is_released(
    pinned: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two halves. With real git: the Java 21 overlay's pom change is present in the clone, is the
    clone's only departure from the pin, and never reaches the corpus. With git and the overlay
    faked: every git call and the overlay run under `WORKTREE_LOCK`, in order, and the lock is
    released afterwards; no overlay asked for, none applied."""
    root, sha, _ = pinned
    clone = make_clone(root, tmp_path / "wt-x-1", sha, overlay=JAVA21_OVERLAY)
    pom = (clone / "pom.xml").read_text(encoding="utf-8")
    assert "<lombok.version>1.18.34</lombok.version>" in pom
    assert "<byte-buddy.version>1.15.10</byte-buddy.version>" in pom
    assert "<version>0.8.12</version>" in pom and "<version>0.8.2</version>" not in pom
    assert _git("status", "--porcelain", cwd=clone).splitlines() == [" M pom.xml"]
    assert (root / "pom.xml").read_text(encoding="utf-8") == ROOT_POM
    assert _git("status", "--porcelain", cwd=root) == ""

    order: list[str] = []

    def fake_git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
        locked = _held_by_another_thread(corpus.WORKTREE_LOCK)
        order.append(f"git:{args[0]}:{'locked' if locked else 'free'}")
        return ""

    def fake_apply(worktree: Path, overlay: BuildOverlay = JAVA21_OVERLAY) -> OverlayReport:
        locked = _held_by_another_thread(corpus.WORKTREE_LOCK)
        order.append(f"overlay:{overlay.id}:{worktree.name}:{'locked' if locked else 'free'}")
        return OverlayReport(changed=True, properties={}, jacoco_version=None)

    monkeypatch.setattr(corpus, "_git", fake_git)
    monkeypatch.setattr(corpus, "apply_build_overlay", fake_apply)
    corpus.make_clone(root, tmp_path / "wt-a-2", sha, overlay=JAVA21_OVERLAY)
    assert order == [
        "git:init:locked",
        "git:fetch:locked",
        "git:checkout:locked",
        "overlay:java21:wt-a-2:locked",
    ]
    assert not _held_by_another_thread(corpus.WORKTREE_LOCK), "released afterwards"

    order.clear()
    corpus.make_clone(root, tmp_path / "wt-a-3", sha)
    assert order == ["git:init:locked", "git:fetch:locked", "git:checkout:locked"]


def test_remove_clone_is_a_plain_delete_with_nothing_to_prune(
    pinned: tuple[Path, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`remove_clone` runs no git at all - there is no worktree entry to remove - and tolerates a
    tree that is already gone."""
    root, sha, _ = pinned
    clone = make_clone(root, tmp_path / "wt-a-1", sha)
    calls: list[tuple[str, ...]] = []

    def fake_git(*args: str, cwd: Path | None = None, check: bool = True) -> str:
        calls.append(args)
        return ""

    monkeypatch.setattr(corpus, "_git", fake_git)
    remove_clone(clone)
    remove_clone(clone)
    assert calls == [] and not clone.exists()

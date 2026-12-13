"""`autonomous_agent.harness.restore_worktree`: rebuild a trial's worktree from the pin plus its patch.

A run that removed its worktrees at teardown leaves only patches, and a patch can
carry legacy synthesised new-file sections `git apply` refuses. This command normalises those
sections into applicable hunks (`corpus.new_file_section`, the same form `capture_diff` emits),
adds a registered worktree at the pin, applies the patch, moves a residue
directory's contents back in (the gate's and the Executer's root-owned output), and writes
`RESTORED.md` saying the tree is a reconstruction.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from autonomous_agent.harness import restore_worktree
from autonomous_agent.harness.restore_worktree import (
    RESIDUE_SUFFIX,
    RESTORED_NOTE,
    main,
    normalise_legacy_patch,
    restore,
)
from tests.harness.launch_support import SAMPLE_CORPUS, register_sample_task

_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin",
    "HOME": "/tmp",
}


@pytest.fixture(autouse=True)
def _sample_corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """The corpus the run records name is registered for every test here."""
    register_sample_task(monkeypatch)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "corpus"
    (root / "ts-alpha").mkdir(parents=True)
    (root / "ts-alpha" / "main.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (root / "ts-beta").mkdir()
    (root / "ts-beta" / "main.py").write_text("BETA = 1\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


LEGACY_NEW_FILE = (
    "diff --git a/ts-beta/extra.py b/ts-beta/extra.py\n"
    "--- /dev/null\n"
    "+++ b/ts-beta/extra.py\n"
    "+class Extra:\n"
    "+    pass\n"
)


def _tracked_hunk(root: Path, sha: str) -> str:
    """A real git hunk for `ts-alpha/main.py`, made the way `capture_diff` makes tracked hunks."""
    wt = root.parent / "scratch-wt"
    _git("worktree", "add", "--detach", "--quiet", str(wt), sha, cwd=root)
    (wt / "ts-alpha" / "main.py").write_text("ALPHA = 2\n", encoding="utf-8")
    hunk = _git("diff", sha, cwd=wt)
    _git("worktree", "remove", "--force", str(wt), cwd=root)
    return hunk


def _run_dir(tmp_path: Path, patch_text: str, trial: str = "b-1", meta: bool = True) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    (run_dir / f"diff-{trial}.patch").write_text(patch_text, encoding="utf-8")
    if meta:
        (run_dir / "run-meta.json").write_text(
            json.dumps({"corpus": SAMPLE_CORPUS.name}), encoding="utf-8"
        )
    return run_dir


def test_a_legacy_new_file_section_becomes_an_applicable_hunk(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    legacy = _tracked_hunk(root, sha) + LEGACY_NEW_FILE
    normalised = normalise_legacy_patch(legacy)
    assert "new file mode 100644" in normalised and "@@ -0,0 +1,2 @@" in normalised
    assert normalised.count("diff --git") == 2, "the tracked hunk passes through untouched"
    assert _tracked_hunk(root, sha) in normalised
    assert normalise_legacy_patch(normalised) == normalised, "idempotent"
    fresh = tmp_path / "fresh"
    _git("worktree", "add", "--detach", "--quiet", str(fresh), sha, cwd=root)
    patch = tmp_path / "n.patch"
    patch.write_text(normalised, encoding="utf-8")
    _git("apply", "--check", str(patch), cwd=fresh)
    _git("apply", str(patch), cwd=fresh)
    assert (fresh / "ts-beta" / "extra.py").read_text(
        encoding="utf-8"
    ) == "class Extra:\n    pass\n"
    assert (fresh / "ts-alpha" / "main.py").read_text(encoding="utf-8") == "ALPHA = 2\n"
    # The legacy form refuses as-is - the reason this function exists.
    raw = tmp_path / "raw.patch"
    raw.write_text(legacy, encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):
        _git("apply", "--check", str(raw), cwd=fresh)


def test_restore_rebuilds_a_missing_worktree_from_pin_and_patch(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    run_dir = _run_dir(tmp_path, _tracked_hunk(root, sha) + LEGACY_NEW_FILE)

    dest = restore(run_dir, "b-1", corpus_root=root, sha=sha)

    assert dest == run_dir / "wt-b-1" and (dest / ".git").is_file()
    assert str(dest.resolve()) in _git("worktree", "list", cwd=root) or "wt-b-1" in _git(
        "worktree", "list", cwd=root
    )
    assert (dest / "ts-beta" / "extra.py").read_text(encoding="utf-8") == "class Extra:\n    pass\n"
    assert (dest / "ts-alpha" / "main.py").read_text(encoding="utf-8") == "ALPHA = 2\n"
    assert _git("rev-parse", "HEAD", cwd=dest).strip() == sha
    note = (dest / RESTORED_NOTE).read_text(encoding="utf-8")
    assert "diff-b-1.patch" in note and sha in note and "reconstruct" in note.lower()
    assert "removed" in note and "18/09/2026" in note
    # `git diff` against the pin shows exactly the patch's tracked change; the new file is untracked.
    assert "ALPHA = 2" in _git("diff", sha, cwd=dest)
    assert "?? ts-beta/extra.py" in _git("status", "--porcelain", cwd=dest)


def test_a_residue_is_moved_aside_and_its_contents_return(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    run_dir = _run_dir(tmp_path, LEGACY_NEW_FILE)
    residue_src = run_dir / "wt-b-1"
    (residue_src / "ts-alpha" / "target" / "surefire-reports").mkdir(parents=True)
    (residue_src / "ts-alpha" / "target" / "surefire-reports" / "TEST-x.xml").write_text("<t/>")
    (residue_src / ".parity-scratch" / "executer").mkdir(parents=True)
    (residue_src / ".parity-scratch" / "executer" / "tests.log").write_text("log")
    # A file the restored tree also has: the restored source wins, the residue copy is dropped.
    (residue_src / "ts-alpha").mkdir(exist_ok=True)
    (residue_src / "ts-alpha" / "main.py").write_text("STALE\n", encoding="utf-8")

    dest = restore(run_dir, "b-1", corpus_root=root, sha=sha)

    assert (dest / "ts-alpha" / "target" / "surefire-reports" / "TEST-x.xml").exists()
    assert (dest / ".parity-scratch" / "executer" / "tests.log").exists()
    assert (dest / "ts-alpha" / "main.py").read_text(encoding="utf-8") == "ALPHA = 1\n"
    assert (dest / "ts-beta" / "extra.py").exists()
    assert not (run_dir / f"wt-b-1{RESIDUE_SUFFIX}").exists(), "the emptied residue is gone"
    note = (dest / RESTORED_NOTE).read_text(encoding="utf-8")
    assert "residue" in note and "target" in note


def test_an_existing_worktree_is_refused_without_force(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    run_dir = _run_dir(tmp_path, LEGACY_NEW_FILE)
    restore(run_dir, "b-1", corpus_root=root, sha=sha)
    with pytest.raises(FileExistsError):
        restore(run_dir, "b-1", corpus_root=root, sha=sha)
    code = main(
        ["--run-dir", str(run_dir), "--trial", "b-1", "--corpus-root", str(root), "--sha", sha]
    )
    assert code == 1
    dest = restore(run_dir, "b-1", corpus_root=root, sha=sha, force=True)
    assert (dest / "ts-beta" / "extra.py").exists()


def test_main_all_restores_every_patch_and_exits_by_outcome(tmp_path: Path) -> None:
    root, sha = _repo(tmp_path)
    run_dir = _run_dir(tmp_path, LEGACY_NEW_FILE, trial="a-1")
    (run_dir / "diff-x-1.patch").write_text(_tracked_hunk(root, sha), encoding="utf-8")
    code = main(["--run-dir", str(run_dir), "--all", "--corpus-root", str(root), "--sha", sha])
    assert code == 0
    assert (run_dir / "wt-a-1" / "ts-beta" / "extra.py").exists()
    assert (run_dir / "wt-x-1" / "ts-alpha" / "main.py").read_text(
        encoding="utf-8"
    ) == "ALPHA = 2\n"
    # Preflight failures: no run-meta, no such patch.
    bare = tmp_path / "bare"
    bare.mkdir()
    assert main(["--run-dir", str(bare), "--all"]) == 2
    assert (
        main(
            ["--run-dir", str(run_dir), "--trial", "q-9", "--corpus-root", str(root), "--sha", sha]
        )
        == 2
    )


def test_chown_runs_through_the_container_on_the_restored_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sha = _repo(tmp_path)
    run_dir = _run_dir(tmp_path, LEGACY_NEW_FILE)
    (run_dir / "wt-b-1" / "ts-alpha" / "target").mkdir(parents=True)
    seen: list[tuple[Path, str]] = []

    def fake_restore(path: Path, runtime: str, **kw: object) -> str:
        seen.append((path, runtime))
        return "restored"

    monkeypatch.setattr(restore_worktree, "restore_ownership", fake_restore)
    dest = restore(run_dir, "b-1", corpus_root=root, sha=sha, chown="/usr/bin/docker")
    # Once on the residue before it is moved (so the move can touch root-owned dirs' parents) and
    # once on the finished tree, so what the operator keeps is theirs.
    assert seen[0] == (run_dir / "wt-b-1", "/usr/bin/docker")
    assert seen[-1] == (dest, "/usr/bin/docker")
    assert "ownership" in (dest / RESTORED_NOTE).read_text(encoding="utf-8")

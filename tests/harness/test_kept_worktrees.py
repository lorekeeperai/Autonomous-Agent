"""Kept, user-owned worktrees.

The tree is the arm's deliverable and a patch is not browsable, so a trial's worktree is kept
by default (`--remove-worktrees` removes it after the trial: `corpus.remove_worktree`,
`git worktree remove --force`, then `shutil.rmtree(ignore_errors=True)`). The gate's containers
run as root inside the tree, so host ownership is restored after the
gate through a throwaway container `chown`, warn-only and recorded.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import processes
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.task import Task
from tests.harness.launch_support import SAMPLE_CORPUS

PROJECT = Path(__file__).resolve().parent.parent.parent
_GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@localhost",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@localhost",
    "PATH": "/usr/bin:/bin:/usr/local/bin",
    "HOME": "/tmp",
}


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "corpus"
    (root / "ts-alpha").mkdir(parents=True)
    (root / "ts-alpha" / "main.py").write_text("ALPHA = 1\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "init", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


def _stub_arms(monkeypatch: pytest.MonkeyPatch, ownership: list[Path]) -> None:
    def fake_agent(task: Any, worktree: Path, stream: Path, *args: Any, **kw: Any) -> Any:
        stream.write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_mcp_config", lambda path: path)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])

    def fake_restore(path: Path, runtime: Any, **kw: Any) -> str:
        ownership.append(path)
        return "restored" if runtime else "skipped: no runtime"

    monkeypatch.setattr(abx_harness, "restore_ownership", fake_restore)


def _trial(tmp_path: Path, root: Path, sha: str, **kw: Any) -> tuple[abx_harness.Trial, Path]:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    corpus = SAMPLE_CORPUS
    pinned = type(corpus)(**{**corpus.__dict__, "pinned_sha": sha})
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    gate = abx_harness.Gate(enabled=False, runtime=kw.pop("runtime", None))
    trial = abx_harness.run_trial(
        task, "a", 1, run_dir, pinned, root, gate, None, 1, artifacts_dir=tmp_path / "art", **kw
    )
    return trial, run_dir / "wt-a-1"


def test_run_trial_keeps_the_worktree_by_default_and_removes_it_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sha = _repo(tmp_path)
    _stub_arms(monkeypatch, [])

    trial, wt = _trial(tmp_path, root, sha)

    # The kept tree is an independent,
    # history-free **clone** of the pin - its own `.git` directory, one commit, and **no** entry in
    # the corpus checkout's worktree list. Kept by default and at the pin.
    assert wt.is_dir() and (wt / ".git").is_dir(), "an independent clone, not a registered worktree"
    assert _git("rev-parse", "HEAD", cwd=wt).strip() == sha
    assert _git("rev-list", "--count", "HEAD", cwd=wt).strip() == "1", "history-free"
    listed = _git("worktree", "list", cwd=root)
    assert str(wt.resolve()) not in listed and wt.name not in listed, "unknown to the corpus"
    assert trial.artifacts["worktree"] == "wt-a-1"
    assert trial.artifacts["worktree_kept"] == "yes"

    trial2, wt2 = _trial(tmp_path / "second", root, sha, keep_worktree=False)
    assert not wt2.exists()
    assert trial2.artifacts["worktree_kept"] == "removed"


def test_ownership_is_restored_after_the_gate_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, sha = _repo(tmp_path)
    seen: list[Path] = []
    _stub_arms(monkeypatch, seen)
    trial, wt = _trial(tmp_path, root, sha, runtime="/usr/bin/docker")
    assert seen == [wt], "once, on the trial's own tree"
    assert trial.artifacts["ownership"] == "restored"
    trial2, _ = _trial(tmp_path / "second", root, sha)
    assert trial2.artifacts["ownership"] == "skipped: no runtime"


def _help(module: str) -> str:
    out = processes.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        check=True,
        cwd=PROJECT,
    )
    return re.sub(r"\s+", " ", out.stdout)


@pytest.mark.parametrize(
    "module", ("autonomous_agent.harness.abx_harness", "autonomous_agent.harness.arm_run")
)
def test_every_entry_point_accepts_remove_worktrees(module: str) -> None:
    assert "--remove-worktrees" in _help(module)


def test_the_smoke_test_parser_defaults_to_keeping() -> None:
    parser = abx_benchmark.build_parser()
    assert parser.parse_args([]).remove_worktrees is False
    assert parser.parse_args(["--remove-worktrees"]).remove_worktrees is True


def test_run_meta_records_root_sha_and_kept() -> None:
    import inspect

    for module, writer in (
        (abx_harness, "main"),
        (abx_benchmark, "_write_run_meta"),
    ):
        source = inspect.getsource(getattr(module, writer))
        for key in ('"corpus_root"', '"pinned_sha"', '"worktrees_kept"'):
            assert key in source, (module.__name__, key)
    # The smoke test's writer takes them as arguments and the per-task function (`_run_task`)
    # passes them - `main` loops over the selected tasks.
    main_src = inspect.getsource(abx_benchmark._run_task)
    assert "worktrees_kept=not args.remove_worktrees" in main_src
    # Real values: a call of the smoke test's writer lands the three keys in the file.
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        corpus = SAMPLE_CORPUS
        abx_benchmark._write_run_meta(
            run_dir,
            started_at=1.0,
            task=Task(id="t", title="t", prompt="p", hypothesis="h"),
            corpus=corpus,
            gate=abx_harness.Gate(enabled=False),
            model="m",
            layout="mono",
            arms=("a",),
            timeouts={"a": 1},
            deviations=[],
            corpus_root="/tmp/corpus",
            worktrees_kept=True,
        )
        meta = json.loads((run_dir / abx_benchmark.RUN_META_NAME).read_text(encoding="utf-8"))
        assert meta["corpus_root"] == "/tmp/corpus"
        assert meta["pinned_sha"] == corpus.pinned_sha
        assert meta["worktrees_kept"] is True

"""Arms A and B local-first on the mono layout - the harness side.

`corpus.touched_services_from_patch(diff, prefix)` answers what `touched_services(tree, baseline=)`
answers for the tree the diff was cut from; `run_trial` for an agentcore mono agent arm makes no clone
at `run_dir/wt-<arm>-<trial>`, hands the launcher the origin, the placeholder and `diff_path`, and
scores from the published diff.

Hermetic: a fixture corpus under `tmp_path`, a fake launcher that writes the stream and `diff_path`,
an injected work-root chooser; no model, no container, no session.
"""

from __future__ import annotations

import os
import subprocess
from collections import namedtuple
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import BACKEND_AGENTCORE
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import Gate, run_trial
from autonomous_agent.harness.corpus import (
    Corpus,
    capture_diff,
    make_clone,
    touched_services,
    touched_services_from_patch,
)
from autonomous_agent.harness.task import Task
from extensions.agentcore import local_tree

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}
_Usage = namedtuple("_Usage", "total used free")
_GIB = 1024**3
_ROOMY = _Usage(total=40 * _GIB, used=20 * _GIB, free=20 * _GIB)

TASK = Task(
    id="t",
    title="t",
    prompt="p",
    hypothesis="h",
    modules=("ts-alpha",),
    expect_touched=("ts-alpha",),
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _repo(tmp_path: Path) -> tuple[Path, Corpus]:
    """A fixture corpus: three services, a root README; no root pom, so the Java 21 overlay changes
    nothing and the origin carries no patch."""
    root = tmp_path / "corpus"
    for service in ("ts-alpha", "ts-beta", "ts-gamma"):
        (root / service).mkdir(parents=True)
        (root / service / "A.java").write_text(f"class {service} {{}}\n", encoding="utf-8")
    (root / "README.md").write_text("readme\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "pin", cwd=root)
    sha = _git("rev-parse", "HEAD", cwd=root).strip()
    return root, Corpus(name="c", clone_url="u", branch="master", pinned_sha=sha)


# --- touched_services_from_patch ---------------------------------------------------------------------


def test_touched_services_from_patch_equals_the_tree_answer(tmp_path: Path) -> None:
    """A modified tracked file, a new untracked file, a deleted file and a change outside the
    prefix - the patch and the tree name the same services, in the same order."""
    root, corpus = _repo(tmp_path)
    tree = make_clone(root, tmp_path / "wt", corpus.pinned_sha)
    (tree / "ts-alpha" / "A.java").write_text("class A2 {}\n", encoding="utf-8")
    (tree / "ts-beta" / "B.java").write_text("class B {}\n", encoding="utf-8")
    (tree / "ts-gamma" / "A.java").unlink()
    (tree / "README.md").write_text("changed\n", encoding="utf-8")
    (tree / "notes.txt").write_text("outside every service\n", encoding="utf-8")
    diff = capture_diff(tree, corpus.pinned_sha)
    expected = touched_services(tree, baseline=corpus.pinned_sha)
    assert expected == ["ts-alpha", "ts-beta", "ts-gamma"]
    assert touched_services_from_patch(diff) == expected
    assert touched_services_from_patch(diff, "ts-") == expected
    assert touched_services_from_patch(diff, "central-") == []
    assert touched_services_from_patch("") == []


# --- run_trial: an agentcore mono agent arm ----------------------------------------------------------


class _Exit:
    """What `ArmLauncher.launch` returns, as the harness reads it."""

    def __init__(self, exit: dict[str, Any]) -> None:
        self.status = "exited"
        self.returncode = 0
        self.stderr_tail = ""
        self.exit = exit
        self.exit_lag_s = 0.0


class _Launcher:
    """A stand-in for `ArmLauncher`: records the launch, plays the arm server's end - the stream and
    the published diff at `diff_path`."""

    def __init__(self, diff: str, *, publish: bool = True) -> None:
        self.diff = diff
        self.publish = publish
        self.calls: list[dict[str, Any]] = []

    def launch(self, **kw: Any) -> _Exit:
        self.calls.append(kw)
        Path(kw["stream_path"]).write_text(
            '{"type":"system","subtype":"init","mcp_servers":[],"cwd":"/x"}\n'
            '{"type":"result","subtype":"success","is_error":false,"duration_ms":1,'
            '"num_turns":1,"total_cost_usd":0.0,"usage":{"input_tokens":1,"output_tokens":1}}\n',
            encoding="utf-8",
        )
        if self.publish:
            Path(kw["diff_path"]).write_text(self.diff, encoding="utf-8")
            published = {"how": "patch", "destination": str(kw["diff_path"]), "files": 1}
        else:
            published = {"how": "discarded", "destination": "no work root with room: disk"}
        return _Exit({"status": "exited", "returncode": 0, "published": published})


def _stub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "skipped: no runtime")


def _chooser(env: Any) -> local_tree.WorkRoot | None:
    return local_tree.choose_work_root(env, disk_usage=lambda p: _ROOMY)


def _trial(
    tmp_path: Path, launcher: Any, root: Path, corpus: Corpus
) -> tuple[abx_harness.Trial, Path]:
    run_dir = tmp_path / "run-20261105"
    run_dir.mkdir()
    trial = run_trial(
        TASK,
        "a",
        1,
        run_dir,
        corpus,
        root,
        Gate(enabled=False),
        None,
        60,
        artifacts_dir=tmp_path / "art",
        backend=BACKEND_AGENTCORE,
        launcher=launcher,
        env={local_tree.WORK_ROOT_ENV: str(tmp_path / "work")},
        work_root_chooser=_chooser,
    )
    return trial, run_dir


def test_an_agentcore_mono_arm_is_scored_from_the_published_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No `wt-a-1` under the run directory before or after the launch; the launcher gets the
    origin (the corpus root, the pin, no overlay patch for this corpus), the placeholder path and
    `diff_path`; the argv and the environment are built against the placeholder; the score reads
    the published diff."""
    _stub(monkeypatch)
    root, corpus = _repo(tmp_path)
    patch = (
        "diff --git a/ts-alpha/New.java b/ts-alpha/New.java\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/ts-alpha/New.java\n"
        "@@ -0,0 +1,1 @@\n"
        "+class New {}\n"
    )
    launcher = _Launcher(patch)
    trial, run_dir = _trial(tmp_path, launcher, root, corpus)
    placeholder = run_dir / "wt-a-1"
    assert not placeholder.exists(), "no clone is made at the placeholder"
    (call,) = launcher.calls
    assert call["origin"] == {"source": str(root), "pin": corpus.pinned_sha, "patches": []}
    assert call["tree_placeholder"] == str(placeholder)
    assert call["diff_path"] == run_dir / "diff-a-1.patch"
    assert call["cwd"] == placeholder
    assert str(placeholder) in call["argv"], "argv built against the placeholder, as before"
    assert call["env"]["CLAUDE_CONFIG_DIR"] == str(run_dir / "claude-config-a-1")
    assert (run_dir / "claude-config-a-1").is_dir()
    # A local-first launch seeds no cache on EFS; the launch names the placeholder.
    assert not (run_dir / "cache-a-1").exists()
    assert call["cache"] == {"placeholder": str(run_dir / "cache-a-1"), "snapshot": None}
    assert trial.status == "ok", trial.reason
    assert trial.score.touched == ["ts-alpha"]
    assert trial.score.expected == ["ts-alpha"]
    assert (run_dir / "diff-a-1.patch").read_text(encoding="utf-8") == patch
    assert trial.artifacts["worktree"] == "wt-a-1"
    assert trial.artifacts["storage_policy"] == abx_harness.STORAGE_LOCAL_FIRST
    # The tree the post-launch readers (the gate, the kept worktree) see is rebuilt from the diff
    # on the orchestrator's local disk, never under the run directory.
    rebuilt = Path(trial.artifacts["worktree_path"])
    assert rebuilt == tmp_path / "work" / run_dir.name / "wt-a-1"
    assert (rebuilt / "ts-alpha" / "New.java").read_text(encoding="utf-8") == "class New {}\n"
    assert trial.artifacts["tree_rebuilt"] == "applied"


def test_a_discarded_publish_scores_an_empty_diff_with_a_deviation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`published.how != "patch"` → the diff is empty and the trial says so."""
    _stub(monkeypatch)
    root, corpus = _repo(tmp_path)
    trial, run_dir = _trial(tmp_path, _Launcher("", publish=False), root, corpus)
    assert trial.score.touched == []
    assert (run_dir / "diff-a-1.patch").read_text(encoding="utf-8") == ""
    assert "discarded" in trial.artifacts["diff_source"]
    assert not (run_dir / "wt-a-1").exists()

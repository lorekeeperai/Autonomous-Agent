"""Arm X's tree on the orchestrator's local disk.

`run_arm_x(..., workspace_origin=)` records the origin on the ledger beside `workspace`; `run_trial`
(mono, `backend == "agentcore"`, arm X) makes the worktree under `choose_work_root(env).path /
<run_dir name> / wt-x-<trial>`, writes the overlay's origin patch beside the run's records and hands
the origin to `run_arm_x`; `choose_storage` says `mounted` and why under docker or when no root has
room; run-meta carries `storage_policy`, `storage_reason`, `local_work` and `worktrees`.

Hermetic: a fixture repository under `tmp_path`, an injected chooser / environment, a `run_arm_x`
stand-in that captures its arguments and edits the tree it is handed, no model, no container.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections import namedtuple
from pathlib import Path
from typing import Any, ClassVar

import pytest

from autonomous_agent.config import BACKEND_AGENTCORE
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    LEDGER_ORIGIN_KEY,
    STORAGE_LOCAL_FIRST,
    STORAGE_MOUNTED,
    Gate,
    Metrics,
    Storage,
    choose_storage,
    run_arm_x,
    run_trial,
)
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.task import Task
from extensions.agentcore import local_tree
from tests.harness.arm_x_pipeline_support import _lifecycle, stub_pipeline

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}

_Usage = namedtuple("_Usage", "total used free")
_GIB = 1024**3
#: A fake `shutil.disk_usage` with 20 GiB free (the chooser needs 2 GiB) and one with 1 GiB free.
_ROOMY = _Usage(total=40 * _GIB, used=20 * _GIB, free=20 * _GIB)
_FULL = _Usage(total=40 * _GIB, used=39 * _GIB, free=1 * _GIB)

POM = """<?xml version="1.0"?>
<project>
  <parent>
    <groupId>g</groupId>
    <artifactId>p</artifactId>
    <version>1</version>
  </parent>
  <artifactId>ts</artifactId>
  <modules>
    <module>ts-alpha</module>
  </modules>
</project>
"""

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
    """A fixture corpus with a root pom the Java 21 overlay edits - so the origin patch is non-empty."""
    root = tmp_path / "corpus"
    (root / "ts-alpha").mkdir(parents=True)
    (root / "pom.xml").write_text(POM, encoding="utf-8")
    (root / "ts-alpha" / "A.java").write_text("class A {}\n", encoding="utf-8")
    _git("init", "-q", "-b", "master", ".", cwd=root)
    _git("add", "-A", ".", cwd=root)
    _git("commit", "-q", "-m", "pin", cwd=root)
    sha = _git("rev-parse", "HEAD", cwd=root).strip()
    return root, Corpus(name="c", clone_url="u", branch="master", pinned_sha=sha)


def _stub_harness(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """`run_arm_x` replaced by a stand-in that records its arguments and edits the tree it is handed;
    the MCP surface and the ownership restore stubbed as the sibling tests do. `capture_diff` and
    `touched_services` stay real: the point is what is cut from which tree."""
    seen: dict[str, Any] = {}

    def fake_arm_x(
        task: Task, run_id: str, runs_root: Path, worktree: Path, timeout_s: int, **kw: Any
    ) -> Any:
        seen["worktree"] = worktree
        seen.update(kw)
        aa_run = runs_root / run_id
        aa_run.mkdir(parents=True)
        (aa_run / "trace.jsonl").write_text("", encoding="utf-8")
        (worktree / "ts-alpha" / "B.java").write_text("class B {}\n", encoding="utf-8")
        return Metrics(), {"workspace": str(worktree)}, "ok", "", "none", {}

    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "skipped: no runtime")
    return seen


def _trial(
    tmp_path: Path,
    root: Path,
    corpus: Corpus,
    *,
    env: dict[str, str],
    backend: str | None = BACKEND_AGENTCORE,
    disk_usage: Any = None,
    **kw: Any,
) -> tuple[abx_harness.Trial, Path]:
    run_dir = tmp_path / "run-20261105"
    run_dir.mkdir(parents=True, exist_ok=True)

    def chooser(e: Any) -> local_tree.WorkRoot | None:
        return local_tree.choose_work_root(e, disk_usage=disk_usage or (lambda p: _ROOMY))

    trial = run_trial(
        TASK,
        "x",
        1,
        run_dir,
        corpus,
        root,
        Gate(enabled=False),
        None,
        60,
        artifacts_dir=tmp_path / "art",
        backend=backend,
        env=env,
        work_root_chooser=chooser,
        **kw,
    )
    return trial, run_dir


# --- the origin on the ledger -------------------------------------------------------------------


def test_run_arm_x_records_the_workspace_origin_on_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The dispatcher reads the same literal (`dispatcher.LEDGER_ORIGIN_KEY`); the harness
    # spells it once and the two are pinned equal here.
    from extensions.agentcore import dispatcher

    assert LEDGER_ORIGIN_KEY == "workspace_origin"
    assert LEDGER_ORIGIN_KEY == dispatcher.LEDGER_ORIGIN_KEY
    rec = stub_pipeline(monkeypatch)
    worktree = tmp_path / "wt"
    worktree.mkdir()
    origin = {"source": str(tmp_path / "corpus"), "pin": "0" * 40, "patches": ["/r/origin.patch"]}
    _, ledger, status, *_rest = run_arm_x(
        TASK,
        "t-x-1",
        tmp_path / "aa-runs",
        worktree,
        60,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=False,
        sandbox_lifecycle=_lifecycle(rec),
        workspace_origin=origin,
    )
    assert status == "ok"
    assert ledger["workspace"] == str(worktree.resolve())
    assert ledger[LEDGER_ORIGIN_KEY] == origin
    assert ledger[LEDGER_ORIGIN_KEY] is not origin, "a copy, never the caller's mapping"

    # Without one, the ledger has no key at all, never `None`.
    rec2 = stub_pipeline(monkeypatch)
    _, plain, *_rest = run_arm_x(
        TASK,
        "t-x-2",
        tmp_path / "aa-runs-2",
        worktree,
        60,
        artifacts_dir=tmp_path / "artifacts-2",
        require_sandbox=False,
        sandbox_lifecycle=_lifecycle(rec2),
    )
    assert LEDGER_ORIGIN_KEY not in plain


# --- the tree under the work root ---------------------------------------------------------------


def test_agentcore_mono_arm_x_tree_is_made_under_the_work_root_and_the_origin_names_the_overlay_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, corpus = _repo(tmp_path)
    seen = _stub_harness(monkeypatch)
    work = tmp_path / "local-work"
    trial, run_dir = _trial(tmp_path, root, corpus, env={local_tree.WORK_ROOT_ENV: str(work)})

    assert trial.status == "ok"
    # The tree: under the root, named after the run and the trial, not under the run directory.
    local = work / run_dir.name / "wt-x-1"
    assert seen["worktree"] == local
    assert (local / ".git").is_dir() and (local / "ts-alpha" / "B.java").is_file()
    assert not (run_dir / "wt-x-1").exists(), "nothing of the tree on the run directory"
    assert trial.artifacts["worktree"] == "wt-x-1", "the name, as every reader expects"
    assert trial.artifacts["worktree_path"] == str(local)
    assert trial.artifacts["worktree_kept"] == "yes"
    assert trial.artifacts["storage_policy"] == STORAGE_LOCAL_FIRST

    # The origin patch: the overlay's edit of the root pom, beside the run's records, non-empty.
    origin_patch = run_dir / "origin-x-1.patch"
    assert origin_patch.is_file()
    text = origin_patch.read_text(encoding="utf-8")
    assert "pom.xml" in text and "<properties>" in text
    assert "B.java" not in text, "cut before the arm ran"
    assert seen["workspace_origin"] == {
        "source": str(root),
        "pin": corpus.pinned_sha,
        "patches": [str(origin_patch)],
    }
    assert seen["backend"] == BACKEND_AGENTCORE

    # The scored diff is cut from the local tree: the arm's file is in it; the overlay is not
    # (it stays in the origin patch above).
    diff = (run_dir / "diff-x-1.patch").read_text(encoding="utf-8")
    assert "ts-alpha/B.java" in diff and "pom.xml" not in diff
    assert trial.score.touched == ["ts-alpha"]


def test_removed_worktrees_tear_the_local_tree_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, corpus = _repo(tmp_path)
    _stub_harness(monkeypatch)
    work = tmp_path / "local-work"
    trial, run_dir = _trial(
        tmp_path, root, corpus, env={local_tree.WORK_ROOT_ENV: str(work)}, keep_worktree=False
    )
    assert trial.artifacts["worktree_kept"] == "removed"
    assert not (work / run_dir.name / "wt-x-1").exists()
    assert (run_dir / "diff-x-1.patch").is_file(), "cut before the teardown"


def test_a_tree_without_overlay_changes_has_no_origin_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, corpus = _repo(tmp_path)
    (root / "pom.xml").unlink()
    _git("commit", "-q", "-am", "no pom", cwd=root)
    corpus = Corpus(
        name="c",
        clone_url="u",
        branch="master",
        pinned_sha=_git("rev-parse", "HEAD", cwd=root).strip(),
    )
    seen = _stub_harness(monkeypatch)
    _, run_dir = _trial(tmp_path, root, corpus, env={local_tree.WORK_ROOT_ENV: str(tmp_path / "w")})
    assert not (run_dir / "origin-x-1.patch").exists(), "written only when non-empty"
    assert seen["workspace_origin"]["patches"] == []


# --- mounted, and why ---------------------------------------------------------------------------


def test_docker_and_a_root_without_room_keep_the_run_directory_and_say_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, corpus = _repo(tmp_path)
    work = tmp_path / "local-work"
    env = {local_tree.WORK_ROOT_ENV: str(work)}

    # Docker: nothing probed, nothing created, the run directory as always.
    docker = choose_storage("docker", "mono", env, chooser=lambda e: pytest.fail("probed"))
    assert docker == Storage(policy=STORAGE_MOUNTED, reason="docker backend", local_work=None)
    assert docker.line() == "local work: run directory — docker backend"
    assert docker.as_meta() == {
        "storage_policy": STORAGE_MOUNTED,
        "storage_reason": "docker backend",
        "local_work": None,
    }

    # The multirepo layout probes like the mono one: a root without room is `mounted` with the
    # chooser's reason.
    multi = choose_storage(BACKEND_AGENTCORE, "multirepo", env, chooser=lambda e: None)
    assert multi.policy == STORAGE_MOUNTED and multi.reason != "multirepo layout"
    assert "GiB free" in multi.reason

    # No root with room: the chooser's reason travels.
    full = choose_storage(
        BACKEND_AGENTCORE,
        "mono",
        env,
        chooser=lambda e: local_tree.choose_work_root(e, disk_usage=lambda p: _FULL),
    )
    assert full.policy == STORAGE_MOUNTED and full.local_work is None
    assert "2.0 GiB" in full.reason and str(work) in full.reason
    assert full.line() == f"local work: run directory — {full.reason}"

    # And with room: local-first, the root's record, the pre-spend line.
    roomy = choose_storage(
        BACKEND_AGENTCORE,
        "mono",
        env,
        chooser=lambda e: local_tree.choose_work_root(
            e, disk_usage=lambda p: _ROOMY, mounts_text="overlay / overlay rw 0 0\n"
        ),
    )
    assert roomy.policy == STORAGE_LOCAL_FIRST and roomy.reason == ""
    assert roomy.local_work is not None and roomy.local_work.path == work
    assert roomy.line() == f"local work: {work} (overlay, 20.0 GiB free)"
    assert roomy.as_meta()["local_work"] == roomy.local_work.as_dict()

    # Through `run_trial`: a docker arm X and a full-disk agentcore arm X both clone under the run
    # directory, record `mounted` with the reason, and hand `run_arm_x` no origin under docker.
    seen = _stub_harness(monkeypatch)
    # (`runtime`: a containerised docker arm X is refused without one; `run_arm_x` is the stand-in.)
    untouched = tmp_path / "docker-work"
    trial, run_dir = _trial(
        tmp_path,
        root,
        corpus,
        env={local_tree.WORK_ROOT_ENV: str(untouched)},
        backend="docker",
        runtime="docker",
    )
    assert seen["worktree"] == run_dir / "wt-x-1" and (run_dir / "wt-x-1" / ".git").is_dir()
    assert trial.artifacts["storage_policy"] == STORAGE_MOUNTED
    assert trial.artifacts["storage_reason"] == "docker backend"
    assert seen["workspace_origin"] is None
    # The overlay is cut under docker too and named to the pipeline as the
    # diff's origin alone - no session materialises from it.
    origin = run_dir / "origin-x-1.patch"
    assert origin.is_file() and seen["diff_origin"] == {"patches": [str(origin)]}
    assert not untouched.exists(), "docker probes no root"

    seen = _stub_harness(monkeypatch)
    trial, run_dir = _trial(tmp_path / "second", root, corpus, env=env, disk_usage=lambda p: _FULL)
    assert seen["worktree"] == run_dir / "wt-x-1"
    assert trial.artifacts["storage_policy"] == STORAGE_MOUNTED
    assert str(work) in trial.artifacts["storage_reason"]
    # On AgentCore the origin travels even when the orchestrator's own tree stayed on EFS: the
    # children still materialise locally from it.
    assert seen["workspace_origin"]["pin"] == corpus.pinned_sha


# --- run-meta -----------------------------------------------------------------------------------

#: `_write_run_meta`'s required run-level facts, the shape `test_abx_benchmark.py` passes.
_META_REQUIRED: dict[str, Any] = {
    "started_at": 0.0,
    "task": TASK,
    "corpus": Corpus(name="c", clone_url="u", branch="master", pinned_sha="0" * 40),
    "gate": Gate(enabled=False),
    "model": None,
    "layout": "mono",
    "arms": ("x",),
    "timeouts": {},
    "deviations": [],
}


def test_run_meta_carries_the_storage_keys(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    work = local_tree.WorkRoot(
        path=tmp_path / "w",
        fstype="overlay",
        free_bytes=20 * _GIB,
        total_bytes=40 * _GIB,
        reason="",
    )
    storage = Storage(policy=STORAGE_LOCAL_FIRST, reason="", local_work=work)
    abx_benchmark._write_run_meta(
        run_dir,
        **_META_REQUIRED,
        storage=storage,
        worktrees={"x": str(tmp_path / "w" / "run" / "wt-x-1")},
    )
    meta = json.loads((run_dir / "run-meta.json").read_text(encoding="utf-8"))
    assert meta["storage_policy"] == STORAGE_LOCAL_FIRST
    assert meta["storage_reason"] == ""
    assert meta["local_work"] == work.as_dict()
    assert meta["worktrees"] == {"x": str(tmp_path / "w" / "run" / "wt-x-1")}

    # Unset (a docker run, or a meta written before the first trial): `mounted`, no root, no trees.
    abx_benchmark._write_run_meta(
        tmp_path / "run",
        **_META_REQUIRED,
        storage=Storage(policy=STORAGE_MOUNTED, reason="docker backend", local_work=None),
    )
    meta = json.loads((run_dir / "run-meta.json").read_text(encoding="utf-8"))
    assert meta["storage_policy"] == STORAGE_MOUNTED
    assert meta["storage_reason"] == "docker backend"
    assert meta["local_work"] is None
    assert meta["worktrees"] == {}


def test_planned_worktrees_name_every_arm_the_run_will_make(tmp_path: Path) -> None:
    """Pre-spend, run-meta names where each arm's trial-1 tree will be: arm X under the work root
    when local-first, every other arm (and every arm when mounted) under the run directory."""
    run_dir = tmp_path / "run-x"
    work = local_tree.WorkRoot(
        path=tmp_path / "w",
        fstype="overlay",
        free_bytes=20 * _GIB,
        total_bytes=40 * _GIB,
        reason="",
    )
    local = Storage(policy=STORAGE_LOCAL_FIRST, reason="", local_work=work)
    assert abx_harness.planned_worktrees(run_dir, ["a", "b", "x"], local) == {
        "a": str(run_dir / "wt-a-1"),
        "b": str(run_dir / "wt-b-1"),
        "x": str(tmp_path / "w" / "run-x" / "wt-x-1"),
    }
    mounted = Storage(policy=STORAGE_MOUNTED, reason="docker backend", local_work=None)
    assert abx_harness.planned_worktrees(run_dir, ["x"], mounted) == {"x": str(run_dir / "wt-x-1")}


# --- the agent arm's cache is local to the session, never seeded on EFS -------------------------


class _ArmExit:
    """What `ArmLauncher.launch` returns, as `_agent_arm_session` reads it."""

    status = "exited"
    returncode = 0
    stderr_tail = ""
    exit: ClassVar[dict[str, Any]] = {"status": "exited", "returncode": 0}


class _ArmLauncher:
    """A stand-in for `ArmLauncher`: records every launch keyword and writes a minimal stream."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def launch(self, **kw: Any) -> _ArmExit:
        self.calls.append(kw)
        Path(kw["stream_path"]).write_text(
            '{"type":"system","subtype":"init","mcp_servers":[]}\n'
            '{"type":"result","subtype":"success","is_error":false,"duration_ms":1,'
            '"num_turns":1,"total_cost_usd":0.0,"usage":{"input_tokens":1,"output_tokens":1}}\n',
            encoding="utf-8",
        )
        return _ArmExit()


def _agent_arm(run_dir: Path, **kw: Any) -> tuple[Metrics, str, str]:
    """`run_agent_arm` for arm A at `run_dir / wt-a-1` (the placeholder under a launcher)."""
    return abx_harness.run_agent_arm(
        TASK,
        run_dir / "wt-a-1",
        run_dir / "stream-a-1.jsonl",
        None,
        "us.anthropic.claude-fable-5-1",
        60,
        **kw,
    )


def _baseline(tmp_path: Path, *, settings: bool) -> Path:
    baseline = tmp_path / "baseline"
    (baseline / "m2" / "repository").mkdir(parents=True)
    if settings:
        (baseline / "m2" / "settings.xml").write_text("<settings/>\n", encoding="utf-8")
    return baseline


def test_agentcore_local_first_arm_seeds_no_cache_on_efs_and_hands_the_launch_a_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a launcher with an `origin` no `cache-a-1` is made beside the worktree; the launch
    document carries `cache={placeholder, snapshot}`; `MAVEN_ARGS`/`NPM_CONFIG_CACHE`/`GOMODCACHE`
    name the placeholder's `m2`/`npm`/`go` (and `-s <placeholder>/m2/settings.xml` when the baseline
    holds one); a snapshot lookup that finds nothing or raises is `None`, never a failed trial; the
    launcher path without an origin seeds the cache beside the worktree."""
    from extensions.agentcore import efs

    run_dir = tmp_path / "run-20261105"
    run_dir.mkdir()
    snapshot = tmp_path / "mnt-aa" / "m2" / "snapshot-abc"
    monkeypatch.setattr(efs, "current_snapshot", lambda root=efs.EFS_ROOT: snapshot)
    baseline = _baseline(tmp_path, settings=True)
    origin = {"source": str(tmp_path / "corpus"), "pin": "0" * 40, "patches": []}
    env = {"AWS_REGION": "eu-west-1", "AA_ARM_CACHE_BASELINE": str(baseline)}
    launcher = _ArmLauncher()

    metrics, status, reason = _agent_arm(
        run_dir,
        env=env,
        launcher=launcher,
        invocation_id="aa-inv-0000000000000000000000000000",
        origin=origin,
        diff_path=run_dir / "diff-a-1.patch",
    )
    assert (status, reason) == ("ok", "") and metrics.turns == 1
    placeholder = run_dir / "cache-a-1"
    assert not placeholder.exists(), "no cache-<arm>-<trial> on the run directory (EFS)"
    assert sorted(p.name for p in run_dir.iterdir()) == ["claude-config-a-1", "stream-a-1.jsonl"]
    (call,) = launcher.calls
    assert call["origin"] == origin and call["tree_placeholder"] == str(run_dir / "wt-a-1")
    assert call["cache"] == {"placeholder": str(placeholder), "snapshot": str(snapshot)}
    assert call["env"]["MAVEN_ARGS"] == (
        f"-Dmaven.repo.local={placeholder / 'm2' / 'repository'} "
        f"-s {placeholder / 'm2' / 'settings.xml'}"
    )
    assert call["env"]["NPM_CONFIG_CACHE"] == str(placeholder / "npm")
    assert call["env"]["GOMODCACHE"] == str(placeholder / "go")

    # No snapshot (the operator box has no /mnt/aa) and a baseline without settings.xml: `snapshot`
    # is None and `-s` is not appended; a lookup that raises is the same None.
    for lookup in (lambda root=efs.EFS_ROOT: None, None):
        if lookup is None:

            def lookup(root: Any = efs.EFS_ROOT) -> Any:
                raise OSError("no /mnt/aa")

        monkeypatch.setattr(efs, "current_snapshot", lookup)
        plain_dir = tmp_path / f"run-{id(lookup)}"
        plain_dir.mkdir()
        bare = _baseline(plain_dir, settings=False)
        launcher = _ArmLauncher()
        _m, status, _r = _agent_arm(
            plain_dir,
            env={"AWS_REGION": "eu-west-1", "AA_ARM_CACHE_BASELINE": str(bare)},
            launcher=launcher,
            invocation_id="aa-inv-0000000000000000000000000000",
            origin=origin,
            diff_path=plain_dir / "diff-a-1.patch",
        )
        assert status == "ok"
        (call,) = launcher.calls
        assert call["cache"] == {"placeholder": str(plain_dir / "cache-a-1"), "snapshot": None}
        assert call["env"]["MAVEN_ARGS"] == (
            f"-Dmaven.repo.local={plain_dir / 'cache-a-1' / 'm2' / 'repository'}"
        )
        assert not (plain_dir / "cache-a-1").exists()

    # Without an origin the cache is seeded beside the worktree, the
    # launch carries no `cache` key, and the environment names the seeded directories.
    before = tmp_path / "run-no-origin"
    (before / "wt-a-1").mkdir(parents=True)
    launcher = _ArmLauncher()
    _agent_arm(
        before,
        env=env,
        launcher=launcher,
        invocation_id="aa-inv-0000000000000000000000000000",
    )
    (call,) = launcher.calls
    assert "cache" not in call and "origin" not in call
    assert (before / "cache-a-1" / "m2" / "settings.xml").is_file()
    assert (before / "cache-a-1" / "npm").is_dir() and (before / "cache-a-1" / "go").is_dir()
    assert call["env"]["MAVEN_ARGS"] == (
        f"-Dmaven.repo.local={before / 'cache-a-1' / 'm2' / 'repository'} "
        f"-s {before / 'cache-a-1' / 'm2' / 'settings.xml'}"
    )
    assert set(call) == {
        "run_dir",
        "arm",
        "trial",
        "argv",
        "cwd",
        "env",
        "stream_path",
        "timeout_s",
        "invocation_id",
    }


def test_docker_arm_still_seeds_the_trial_cache(tmp_path: Path) -> None:
    """Under docker `cache-a-1/{m2,npm,go}` is seeded from the baseline beside
    the worktree and bind-mounted, exactly as `test_contained_arms` pins it."""
    from autonomous_agent.harness.arm_cache import CONTAINER_GO_MOD, CONTAINER_M2, CONTAINER_NPM
    from tests.harness.contained_arms_support import CREDS, IMAGE, RUNTIME, _Runner

    run_dir = tmp_path / "run-20261105"
    (run_dir / "wt-a-1").mkdir(parents=True)
    baseline = _baseline(tmp_path, settings=True)
    runner = _Runner("")
    _m, status, _r = _agent_arm(
        run_dir,
        runtime=RUNTIME,
        image=IMAGE,
        runner=runner,
        credentials=CREDS,
        env={"AWS_REGION": "eu-west-1", "AA_ARM_CACHE_BASELINE": str(baseline)},
    )
    assert status == "ok"
    cache = run_dir / "cache-a-1"
    assert (cache / "m2" / "repository").is_dir()
    assert (cache / "m2" / "settings.xml").read_text(encoding="utf-8") == "<settings/>\n"
    assert (cache / "npm").is_dir() and (cache / "go").is_dir()
    ((argv, _kwargs),) = runner.calls
    binds = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert f"{cache / 'm2'}:{CONTAINER_M2}" in binds
    assert f"{cache / 'npm'}:{CONTAINER_NPM}" in binds
    assert f"{cache / 'go'}:{CONTAINER_GO_MOD}" in binds
    assert not any("MAVEN_ARGS" in tok for tok in argv), "docker mounts the cache; no MAVEN_ARGS"

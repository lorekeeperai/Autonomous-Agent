"""The multirepo trial local-first on AgentCore.

`choose_storage` reads `local-first` for the multirepo layout on AgentCore; `run_multirepo_trial`
places every arm's trial root with `worktree_for` (the work root under local-first), hands arm X a
`workspace_origin` with `members`, writes arm X's preamble with `/workspace/scratch` on AgentCore (the arms' keeps the trial root's\npath, substituted by the arm server), and
runs an agent arm without a clone: the launch carries the members origin, the harness scores the
published diff, counts `materialised.repos` and rebuilds the touched repositories once under the
orchestrator's root for the gate and the kept tree. Docker is byte-identical.

Hermetic: two bare mirrors under `tmp_path` served by `BareRemote`, stand-ins for `run_arm_x` /
`run_agent_arm` that record their calls, no model, no container, no session.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import BACKEND_AGENTCORE
from autonomous_agent.containers import CONTAINER_WORKSPACE
from autonomous_agent.harness import abx_harness, multirepo
from autonomous_agent.harness.abx_harness import (
    DIFF_SOURCE_PUBLISHED,
    STORAGE_LOCAL_FIRST,
    STORAGE_MOUNTED,
    Estate,
    Gate,
    Metrics,
    Storage,
    choose_storage,
    run_multirepo_trial,
    worktree_for,
)
from autonomous_agent.harness.corpus import Corpus
from autonomous_agent.harness.task import Task
from extensions.agentcore import local_tree

_GIT_ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@t",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@t",
}
SERVICES = ["alpha", "beta"]
#: A many-repository Node estate; the trials below are handed their repositories through `Estate`.
CORPUS = Corpus(
    name="sample-node-estate",
    clone_url="",
    branch="",
    pinned_sha="",
    kind="polyrepo",
    toolchain="node",
)
TASK = Task(
    id="t",
    title="t",
    prompt="do the thing",
    hypothesis="h",
    start_repo="alpha",
    expect_touched=("alpha",),
    corpus=CORPUS.name,
)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True, env=_GIT_ENV
    ).stdout


def _estate(tmp_path: Path) -> tuple[Estate, dict[str, str]]:
    """Two bare mirrors (`alpha` the start, `beta` a peer), each one commit; the pins by name."""
    bare = tmp_path / "bare"
    bare.mkdir(parents=True)
    pins: dict[str, str] = {}
    for name in SERVICES:
        src = tmp_path / "src" / name
        src.mkdir(parents=True)
        _git("init", "-q", "-b", "main", ".", cwd=src)
        (src / f"{name.upper()}.txt").write_text(f"{name}\n", encoding="utf-8")
        _git("add", "-A", ".", cwd=src)
        _git("commit", "-q", "-m", "one", cwd=src)
        _git("clone", "-q", "--bare", str(src), str(bare / f"{name}.git"), cwd=tmp_path)
        pins[name] = _git("rev-parse", "HEAD", cwd=bare / f"{name}.git").strip()
    return Estate(bare=bare, services=list(SERVICES), daemon=multirepo.BareRemote(bare)), pins


def _local_first(tmp_path: Path) -> Storage:
    work = tmp_path / "local-work"
    work.mkdir()
    return Storage(
        policy=STORAGE_LOCAL_FIRST,
        reason="",
        local_work=local_tree.WorkRoot(
            path=work, fstype="xfs", free_bytes=20 * 1024**3, total_bytes=40 * 1024**3, reason=""
        ),
    )


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "benchmark-t-05112026T1900"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _stub_common(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")


def _trial(
    task_arm: str,
    run_dir: Path,
    estate: Estate,
    tmp_path: Path,
    *,
    gate: Gate | None = None,
    **kw: Any,
) -> abx_harness.Trial:
    return run_multirepo_trial(
        TASK,
        task_arm,
        1,
        run_dir,
        CORPUS,
        tmp_path / "root",
        estate,
        gate or Gate(enabled=False, toolchain="node"),
        None,
        5,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=False,
        **kw,
    )


def _prefixed_patch() -> str:
    """A repository-prefixed diff (`multirepo.collect`'s shape) touching both repositories: a new
    file in `alpha` and a new file in `beta`."""
    return (
        "diff --git a/alpha/new.txt b/alpha/new.txt\n"
        "new file mode 100644\n"
        "index 0000000..3b18e51\n"
        "--- /dev/null\n"
        "+++ b/alpha/new.txt\n"
        "@@ -0,0 +1 @@\n"
        "+hello world\n"
        "\n"
        "diff --git a/beta/peer.txt b/beta/peer.txt\n"
        "new file mode 100644\n"
        "index 0000000..3b18e51\n"
        "--- /dev/null\n"
        "+++ b/beta/peer.txt\n"
        "@@ -0,0 +1 @@\n"
        "+hello world\n"
    )


# --- the policy -------------------------------------------------------------------------------------


def test_choose_storage_is_local_first_for_multirepo_on_agentcore(tmp_path: Path) -> None:
    work = local_tree.WorkRoot(
        path=tmp_path / "w",
        fstype="xfs",
        free_bytes=20 * 1024**3,
        total_bytes=40 * 1024**3,
        reason="",
    )
    probed: list[Any] = []

    def chooser(env: Any) -> local_tree.WorkRoot:
        probed.append(env)
        return work

    multi = choose_storage(BACKEND_AGENTCORE, "multirepo", {}, chooser=chooser)
    assert multi.policy == STORAGE_LOCAL_FIRST and multi.local_work == work
    assert probed == [{}], "the disk is probed for the multirepo layout too"
    assert multi.reason != "multirepo layout", "the layout reason is retired"
    # Docker: no probe.
    docker = choose_storage("docker", "multirepo", {}, chooser=lambda e: pytest.fail("probed"))
    assert docker == Storage(policy=STORAGE_MOUNTED, reason="docker backend", local_work=None)
    # `worktree_for` on the multirepo layout: every arm under the work root; mono keeps arm X alone.
    run_dir = tmp_path / "run"
    for arm in ("a", "b", "x"):
        assert (
            worktree_for(run_dir, arm, 1, multi, layout="multirepo")
            == work.path / "run" / f"wt-{arm}-1"
        )
    assert worktree_for(run_dir, "a", 1, multi) == run_dir / "wt-a-1"
    assert worktree_for(run_dir, "x", 1, multi) == work.path / "run" / "wt-x-1"
    assert worktree_for(run_dir, "a", 1, docker, layout="multirepo") == run_dir / "wt-a-1"


# --- arm X ------------------------------------------------------------------------------------------


def test_run_multirepo_trial_x_places_root_under_work_root_and_hands_members_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    estate, pins = _estate(tmp_path)
    run_dir = _run_dir(tmp_path)
    storage = _local_first(tmp_path)
    seen: dict[str, Any] = {}

    def fake_arm_x(
        task: Task, run_id: str, runs_root: Path, worktree: Path, timeout_s: int, **kw: Any
    ) -> Any:
        seen["worktree"] = worktree
        seen.update(kw)
        aa_run = runs_root / run_id
        aa_run.mkdir(parents=True)
        (aa_run / "trace.jsonl").write_text("", encoding="utf-8")
        (worktree / "alpha" / "new.txt").write_text("x\n", encoding="utf-8")
        return Metrics(), {"workspace": str(worktree)}, "ok", "", "none", {}

    _stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    trial = _trial("x", run_dir, estate, tmp_path, backend=BACKEND_AGENTCORE, storage=storage)

    assert trial.status == "ok", trial.reason
    local = storage.local_work.path / run_dir.name / "wt-x-1"  # type: ignore[union-attr]
    assert seen["worktree"] == local
    assert (local / "alpha" / ".git").is_dir() and (local / "scratch").is_dir()
    assert not (run_dir / "wt-x-1").exists(), "nothing of the tree on the run directory"
    members = multirepo.members_of(estate.bare, estate.services, "alpha")
    assert seen["workspace_origin"] == {
        "source": str(estate.bare / "alpha.git"),
        "pin": pins["alpha"],
        "patches": [],
        "members": members,
    }
    assert members[0]["eager"] is True and members[1]["dest"] == "scratch/beta"
    # The preambles: arm X's roles read the session's view of the scratch (`/workspace` is their
    # local root); the agent arms' text keeps the trial root's real path, which the arm server
    # substitutes with its local root (it links no `/workspace`); the estate is the real bare path.
    text = (run_dir / "environment-preamble.txt").read_text(encoding="utf-8")
    assert f"`{CONTAINER_WORKSPACE}/scratch`" in text
    assert str(local) not in text
    arms_text = (run_dir / "environment-preamble-arms.txt").read_text(encoding="utf-8")
    assert f"`{local / 'scratch'}`" in arms_text
    assert f"{CONTAINER_WORKSPACE}/scratch" not in arms_text
    for rendered in (text, arms_text):
        assert f"`git clone {estate.bare}/<name>.git`" in rendered
    assert seen["prompt_suffix"] == (run_dir / "environment-preamble.txt").read_text(
        encoding="utf-8"
    )
    # The diff is collected over the orchestrator's local root.
    diff = (run_dir / "diff-x-1.patch").read_text(encoding="utf-8")
    assert "alpha/new.txt" in diff and trial.score.touched == ["alpha"]
    assert trial.artifacts["storage_policy"] == STORAGE_LOCAL_FIRST
    assert trial.artifacts["worktree_path"] == str(local)
    assert trial.artifacts["trial_root"] == "wt-x-1"


# --- the agent arms ----------------------------------------------------------------------------------


def test_agentcore_agent_arm_scores_from_published_diff_and_rebuilds_touched_repos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    estate, pins = _estate(tmp_path)
    run_dir = _run_dir(tmp_path)
    storage = _local_first(tmp_path)
    placeholder = storage.local_work.path / run_dir.name / "wt-a-1"  # type: ignore[union-attr]
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_agent(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        calls.append((args, kwargs))
        assert not Path(args[1]).exists(), "no clone before the launch: the placeholder is a name"
        assert not (run_dir / "wt-a-1").exists()
        Path(args[2]).write_text("", encoding="utf-8")
        kwargs["diff_path"].write_text(_prefixed_patch(), encoding="utf-8")
        kwargs["exit_record"].update(
            {
                "published": {"how": "patch", "destination": str(kwargs["diff_path"])},
                "materialised": {"repos": ["alpha", "beta"], "bases": {}},
            }
        )
        return Metrics(), "ok", ""

    gate_seen: dict[str, Any] = {}

    def fake_node_gate(trial: Any, repos: Any, *a: Any, **k: Any) -> None:
        gate_seen["repos"] = dict(repos)

    _stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "_apply_node_gate", fake_node_gate)
    trial = _trial(
        "a",
        run_dir,
        estate,
        tmp_path,
        gate=Gate(enabled=True, toolchain="node"),
        backend=BACKEND_AGENTCORE,
        launcher=object(),
        storage=storage,
    )

    assert trial.status == "ok", trial.reason
    ((args, kwargs),) = calls
    assert args[1] == placeholder
    assert kwargs["workdir"] == "alpha"
    assert kwargs["extra_dirs"] == (placeholder / "scratch",)
    assert kwargs["estate"] == estate.bare
    members = multirepo.members_of(estate.bare, estate.services, "alpha")
    assert kwargs["origin"] == {
        "source": str(estate.bare / "alpha.git"),
        "pin": pins["alpha"],
        "patches": [],
        "members": members,
    }
    assert kwargs["diff_path"] == run_dir / "diff-a-1.patch"
    # The arm's text names the placeholder root's scratch: the arm server substitutes the
    # placeholder with its local root in every argv element and links no `/workspace`.
    assert f"`{placeholder / 'scratch'}`" in kwargs["prompt_suffix"]
    assert f"{CONTAINER_WORKSPACE}/scratch" not in kwargs["prompt_suffix"]
    assert f"`git clone {estate.bare}/<name>.git`" in kwargs["prompt_suffix"]

    # Scored from the published diff: both repositories touched.
    assert trial.artifacts["diff_source"] == DIFF_SOURCE_PUBLISHED
    assert (run_dir / "diff-a-1.patch").read_text(encoding="utf-8") == _prefixed_patch()
    assert trial.score.touched == ["alpha", "beta"]
    # The clones counted from the exit record, the start excluded.
    assert trial.metrics.repos_cloned == 1 and trial.metrics.cloned_repo_names == ["beta"]
    # Rebuilt once under the orchestrator's root: the start clone, the scratch, the touched peer.
    assert trial.artifacts["tree_rebuilt"] == "applied"
    assert (placeholder / "alpha" / "new.txt").read_text(encoding="utf-8") == "hello world\n"
    assert (placeholder / "scratch" / "beta" / "peer.txt").is_file()
    assert _git("rev-parse", "HEAD", cwd=placeholder / "alpha").strip() == pins["alpha"]
    # The Node gate's map comes from the rebuilt root.
    assert gate_seen["repos"] == {
        "alpha": placeholder / "alpha",
        "beta": placeholder / "scratch" / "beta",
    }
    assert trial.artifacts["storage_policy"] == STORAGE_LOCAL_FIRST
    assert trial.artifacts["worktree_path"] == str(placeholder)
    assert trial.artifacts["trial_root"] == "wt-a-1"
    assert not (run_dir / "wt-a-1").exists()


def test_agentcore_agent_arm_without_a_publish_scores_an_empty_diff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dead or refused session: no `published`, an empty diff, the reason on the row, the rebuilt
    root holding the start clone alone, and `repos_cloned` 0."""
    estate, _pins = _estate(tmp_path)
    run_dir = _run_dir(tmp_path)
    storage = _local_first(tmp_path)

    def fake_agent(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "error", "session died"

    _stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    trial = _trial(
        "b",
        run_dir,
        estate,
        tmp_path,
        backend=BACKEND_AGENTCORE,
        launcher=object(),
        storage=storage,
    )
    assert trial.artifacts["diff_source"].startswith("no publish record")
    assert trial.artifacts["tree_rebuilt"] == "empty diff"
    assert trial.metrics.repos_cloned == 0 and trial.metrics.cloned_repo_names == []
    assert trial.score.touched == []
    root = storage.local_work.path / run_dir.name / "wt-b-1"  # type: ignore[union-attr]
    assert (root / "alpha" / ".git").is_dir() and (root / "scratch").is_dir()
    assert (run_dir / "diff-b-1.patch").read_text(encoding="utf-8") == ""


# --- docker byte-identical ----------------------------------------------------------------------------


def test_agentcore_agent_arm_launch_files_are_the_run_directorys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under agentcore local-first the trial root is under the work root,
    but the launch document, the exit file and the MCP config files are the run
    directory's - `run_agent_arm` is handed `run_dir=<run dir>` beside the origin, never left to
    derive it from the placeholder's parent (a launch file under the work root is refused
    `reason: path`)."""
    estate, _pins = _estate(tmp_path)
    run_dir = _run_dir(tmp_path)
    storage = _local_first(tmp_path)
    placeholder = storage.local_work.path / run_dir.name / "wt-b-1"  # type: ignore[union-attr]
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def fake_agent(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        calls.append((args, kwargs))
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    _stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    _trial(
        "b",
        run_dir,
        estate,
        tmp_path,
        backend=BACKEND_AGENTCORE,
        launcher=object(),
        storage=storage,
    )

    ((args, kwargs),) = calls
    assert args[1] == placeholder and placeholder.parent != run_dir
    assert (
        kwargs["run_dir"] == run_dir
    ), "the launch file and the MCP configs are the run directory's"
    assert kwargs["origin"] is not None and kwargs["diff_path"] == run_dir / "diff-b-1.patch"
    assert args[2] == run_dir / "stream-b-1.jsonl"


#: The keyword set `run_agent_arm` / `run_arm_x` receive from the multirepo trial under docker.
_AGENT_ARM_KEYWORDS = {
    "prompt_suffix",
    "extra_dirs",
    "workdir",
    "estate",
    "other_mcp_config",
    "launcher",
    "invocation_id",
    "toolchain",
    "inner_sandbox",
}
_ARM_X_KEYWORDS = {
    "artifacts_dir",
    "manifest_extra",
    "prompt_suffix",
    "require_sandbox",
    "extra_developer_tools",
    "backend",
    "invocation_id",
    "toolchain",
    "estate_source",
    "runtime",
    "estate",
    "contained_roles",
}


def _docker_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, storage: Storage | None
) -> tuple[Path, list[tuple[tuple[Any, ...], dict[str, Any]]], dict[str, Any]]:
    estate, _pins = _estate(tmp_path)
    run_dir = _run_dir(tmp_path)
    agent_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    x_seen: dict[str, Any] = {}

    def fake_agent(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        agent_calls.append((args, kwargs))
        assert (Path(args[1]) / "alpha" / ".git").is_dir(), "the clone is made before the launch"
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    def fake_arm_x(
        task: Task, run_id: str, runs_root: Path, worktree: Path, timeout_s: int, **kw: Any
    ) -> Any:
        x_seen["worktree"] = worktree
        x_seen["kwargs"] = kw
        aa_run = runs_root / run_id
        aa_run.mkdir(parents=True)
        (aa_run / "trace.jsonl").write_text("", encoding="utf-8")
        return Metrics(), {"workspace": str(worktree)}, "ok", "", "none", {}

    _stub_common(monkeypatch)
    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    monkeypatch.setattr(abx_harness, "run_arm_x", fake_arm_x)
    kw: dict[str, Any] = {"storage": storage} if storage is not None else {}
    _trial("a", run_dir, estate, tmp_path, **kw)
    _trial("x", run_dir, estate, tmp_path, **kw)
    return run_dir, agent_calls, x_seen


def test_docker_multirepo_trial_is_byte_identical(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under docker (`storage` mounted, or none at all) the trial clones before the launch, the stand-ins
    receive exactly the docker keywords - no `origin`, `diff_path`,
    `exit_record`, `workspace_origin` - the roots are under the run directory, and a mounted
    `storage` changes nothing of the calls a `None` one makes."""
    mounted = Storage(policy=STORAGE_MOUNTED, reason="docker backend", local_work=None)
    run_a, calls_none, x_none = _docker_calls(tmp_path / "none", monkeypatch, storage=None)
    run_b, calls_mounted, x_mounted = _docker_calls(
        tmp_path / "mounted", monkeypatch, storage=mounted
    )

    ((args, kwargs),) = calls_none
    assert args[1] == run_a / "wt-a-1" and set(kwargs) == _AGENT_ARM_KEYWORDS
    assert kwargs["extra_dirs"] == (run_a / "wt-a-1" / "scratch",)
    assert x_none["worktree"] == run_a / "wt-x-1" and set(x_none["kwargs"]) == _ARM_X_KEYWORDS
    assert str(run_a / "wt-x-1" / "scratch") in x_none["kwargs"]["prompt_suffix"]
    assert (run_a / "wt-x-1" / "alpha" / ".git").is_dir()

    def relocate(value: Any) -> Any:
        return repr(value).replace(str(run_b.parent), str(run_a.parent))

    ((args_m, kwargs_m),) = calls_mounted
    assert relocate(args_m) == repr(args) and relocate(kwargs_m) == repr(kwargs)
    assert relocate(x_mounted["worktree"]) == repr(x_none["worktree"])
    # The clone tool is an object (its repr carries an id): one on both sides, compared apart.
    tools_none = x_none["kwargs"].pop("extra_developer_tools")
    tools_mounted = x_mounted["kwargs"].pop("extra_developer_tools")
    assert len(list(tools_none)) == 1 == len(list(tools_mounted))
    assert relocate(x_mounted["kwargs"]) == repr(x_none["kwargs"])


def test_planned_worktrees_follow_the_layout(tmp_path: Path) -> None:
    """Run-meta's pre-trial `worktrees` map places every arm as the trial will: under the
    work root on the multirepo layout under local-first, arm X alone on the mono layout."""
    from autonomous_agent.harness.abx_harness import planned_worktrees

    run_dir = _run_dir(tmp_path)
    storage = _local_first(tmp_path)
    root = storage.local_work.path / run_dir.name  # type: ignore[union-attr]
    multi = planned_worktrees(run_dir, ["a", "x"], storage, layout="multirepo")
    assert multi == {"a": str(root / "wt-a-1"), "x": str(root / "wt-x-1")}
    mono = planned_worktrees(run_dir, ["a", "x"], storage)
    assert mono == {"a": str(run_dir / "wt-a-1"), "x": str(root / "wt-x-1")}

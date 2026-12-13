"""Local-first sessions on AgentCore: `agent_server`
materialises the payload's `origin` on the local disk, hands `run_agent` that tree as `workspace`
(the session's `/workspace` re-pointed at it), publishes `story.patch` after `run_agent` and removes
the tree; without `origin` none of that happens.

Fixture repositories are built with `git` under `tmp_path`; the work root is injected through
`work_root_chooser`; `run_agent` is a fake that writes into the workspace it was handed.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import context_hook
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_CHILD,
    KIND_PREFLIGHT,
    SETTINGS_FILE,
    SPEC_FILE,
    AgentOutput,
    settings_to_json,
)
from autonomous_agent.config import RoleModel, Settings
from extensions.agentcore import agent_server, constants, local_tree
from extensions.agentcore.runtime_app import FakeApp

RUN_ID = "benchmark-train-ticket-2-card-shortfall-05112026T1400"
CHILD_IDENTITY = {"kind": KIND_CHILD, "role": "developer", "label": "developer[S-1]"}
PREFLIGHT_IDENTITY = {
    "kind": KIND_PREFLIGHT,
    "role": "developer",
    "label": "developer[test_preflight]",
}
ARCHITECT_IDENTITY = {"kind": "role", "role": "architect_design", "label": "architect_design"}


@pytest.fixture(autouse=True)
def _no_memory_sink_leaks(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.delenv(constants.MEMORY_ID_ENV, raising=False)
    previous = context_hook.set_memory_sink(None)
    yield
    context_hook.set_memory_sink(previous)


# -- fixtures -----------------------------------------------------------------------------------------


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


def _corpus_repo(root: Path) -> tuple[Path, str]:
    """A source repository with one commit; `(path, pin)`."""
    root.mkdir(parents=True)
    _git("init", "-q", cwd=root)
    (root / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("print('a')\n", encoding="utf-8")
    _git("add", "-A", cwd=root)
    _git("commit", "-q", "-m", "first", cwd=root)
    return root, _git("rev-parse", "HEAD", cwd=root).strip()


def _layout(tmp_path: Path, identity: dict[str, str]) -> tuple[Path, Path, Path, Path]:
    """`<root>/runs/<run>/agents/<agent>/input/{settings.json, agent.json}` plus the EFS
    `workspace/` and `shared/` the payload still names."""
    root = tmp_path / "aa"
    run_dir = root / "runs" / RUN_ID
    agent_dir = run_dir / "agents" / "developer-S-1"
    (agent_dir / INPUT_DIR).mkdir(parents=True)
    settings = Settings(
        lorekeeper_python=Path("/opt/lk/bin/python"),
        models={"developer": RoleModel(id="d")},
    )
    (agent_dir / INPUT_DIR / SETTINGS_FILE).write_text(
        json.dumps(settings_to_json(settings)), encoding="utf-8"
    )
    (agent_dir / INPUT_DIR / SPEC_FILE).write_text(json.dumps(identity), encoding="utf-8")
    workspace, shared = run_dir / "workspace", run_dir / "shared"
    workspace.mkdir()
    (workspace / "efs-marker.txt").write_text("efs\n", encoding="utf-8")
    shared.mkdir()
    return root, agent_dir, workspace, shared


def _image_shaped_link(base: Path) -> tuple[Path, Path]:
    target = base / "home" / "agent" / "workspace"
    target.mkdir(parents=True)
    link = base / "workspace"
    link.symlink_to(target)
    return link, target


class WritingRunAgent:
    """Writes `story.txt` into the workspace it was handed and checks `/workspace` is that tree."""

    def __init__(self, container_workspace: Path) -> None:
        self.container_workspace = container_workspace
        self.calls: list[dict[str, Any]] = []
        self.samefile: bool | None = None

    def __call__(self, agent_dir: Path, **kwargs: Any) -> AgentOutput:
        self.calls.append({"agent_dir": agent_dir, **kwargs})
        workspace = kwargs["workspace"]
        self.samefile = os.path.samefile(self.container_workspace, workspace)
        (Path(workspace) / "story.txt").write_text("the story's change\n", encoding="utf-8")
        (Path(workspace) / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")
        return AgentOutput(ok=True, model="done", failure="")


def _work_root(path: Path) -> local_tree.WorkRoot:
    return local_tree.WorkRoot(
        path=path, fstype="overlay", free_bytes=10 * 1024**3, total_bytes=20 * 1024**3, reason=""
    )


def _trace(agent_dir: Path) -> list[dict[str, Any]]:
    trace = agent_dir / "trace.jsonl"
    if not trace.is_file():
        return []
    return [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line]


def _events(agent_dir: Path, node: str, phase: str) -> list[dict[str, Any]]:
    return [r for r in _trace(agent_dir) if r.get("node") == node and r.get("phase") == phase]


def _join(state: agent_server.ServerState) -> None:
    launch = state.launch
    assert launch is not None and launch.thread is not None
    launch.thread.join(30)
    assert not launch.thread.is_alive(), "the worker did not end"


def _launch(
    tmp_path: Path,
    identity: dict[str, str],
    *,
    with_origin: bool = True,
    origin: Any = None,
    chooser: Any = None,
    with_workspace: bool = True,
) -> tuple[dict[str, Any], Path, Path, Path, WritingRunAgent, agent_server.ServerState]:
    """Run one launch; returns `(answer, agent_dir, efs_workspace, work_root, fake, state)`."""
    root, agent_dir, workspace, shared = _layout(tmp_path / "run", identity)
    link, _ = _image_shaped_link(tmp_path / "image")
    source, pin = _corpus_repo(tmp_path / "corpus" / "ts")
    work_root = tmp_path / "work"
    payload: dict[str, Any] = {
        "action": "run",
        "agent_dir": str(agent_dir),
        "workspace": str(workspace),
        "shared": str(shared),
        "run_id": RUN_ID,
        "invocation_id": "inv-1",
        "launch_id": "launch-1",
        **identity,
    }
    if with_origin:
        payload["origin"] = origin if origin is not None else {"source": str(source), "pin": pin}
    if not with_workspace:
        del payload["workspace"]
    fake = WritingRunAgent(link)
    state = agent_server.ServerState(app=FakeApp())
    kwargs: dict[str, Any] = {}
    kwargs["work_root_chooser"] = (
        chooser if chooser is not None else (lambda _env: _work_root(work_root))
    )
    answer = agent_server.handle_invocation(
        payload,
        None,
        state=state,
        run_agent=fake,
        root=root,
        clock=lambda: 100.0,
        container_workspace=link,
        **kwargs,
    )
    if answer.get("accepted"):
        _join(state)
    return answer, agent_dir, workspace, work_root, fake, state


# -- the tests ----------------------------------------------------------------------------------------


def test_a_child_with_an_origin_builds_in_a_local_tree_and_publishes_its_patch(
    tmp_path: Path,
) -> None:
    answer, agent_dir, efs_workspace, work_root, fake, _ = _launch(tmp_path, CHILD_IDENTITY)
    assert answer["accepted"] is True, answer
    tree = work_root / RUN_ID / agent_dir.name
    # `run_agent` got the local tree, not the EFS workspace, and `/workspace` was that tree.
    (call,) = fake.calls
    assert Path(call["workspace"]) == tree
    assert fake.samefile is True
    assert not (efs_workspace / "story.txt").exists(), "nothing was written on EFS"
    # The patch is in the agent directory and the tree is gone.
    patch = (agent_dir / constants.STORY_PATCH).read_text(encoding="utf-8")
    assert "+++ b/story.txt" in patch and "+the story's change" in patch
    assert "+++ b/src/a.py" in patch and "+print('changed')" in patch
    assert not tree.exists()
    # The events.
    (materialised,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED)
    assert materialised["role"] == CHILD_IDENTITY["label"]
    assert materialised["origin"] == {
        "source": str(tmp_path / "corpus" / "ts"),
        "pin": materialised["base"],
    }
    assert materialised["path"] == str(tree) and materialised["files"] == 2
    assert materialised["patches"] == []
    assert materialised["work_root"]["path"] == str(work_root)
    assert materialised["work_root"]["fstype"] == "overlay"
    (published,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED)
    assert published["how"] == constants.PUBLISH_PATCH
    assert published["destination"] == str(agent_dir / constants.STORY_PATCH)
    assert published["removed"] is True and published["bytes"] > 0
    assert "error" not in published
    (limits,) = _events(agent_dir, "container", "limits")
    assert limits["local_disk"]["path"] == str(work_root)
    assert set(limits["local_disk"]) == {"path", "fstype", "free_bytes", "total_bytes"}
    phases = [
        (r["node"], r["phase"]) for r in _trace(agent_dir) if r["node"] in ("container", "efs")
    ]
    assert phases == [
        ("container", "workspace_linked"),
        ("container", "limits"),
        ("efs", "materialised"),
        ("efs", "published"),
    ]
    (linked,) = _events(agent_dir, "container", "workspace_linked")
    assert linked["how"] == "linked" and linked["workspace"] == str(tree)
    # launch.json
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["exit_code"] == 0
    assert document["materialised"]["path"] == str(tree)
    assert document["materialised"]["base"] == materialised["base"]
    assert document["published"]["how"] == constants.PUBLISH_PATCH
    assert document["published"]["removed"] is True


def test_the_test_preflight_publishes_nothing(tmp_path: Path) -> None:
    answer, agent_dir, _, work_root, fake, _ = _launch(tmp_path, PREFLIGHT_IDENTITY)
    assert answer["accepted"] is True, answer
    assert fake.samefile is True
    assert not (agent_dir / constants.STORY_PATCH).exists()
    (published,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED)
    assert published["how"] == constants.PUBLISH_DISCARDED
    assert published["files"] == 0 and published["bytes"] == 0
    assert published["removed"] is True
    assert not (work_root / RUN_ID / agent_dir.name).exists()
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["published"]["how"] == constants.PUBLISH_DISCARDED


def test_no_work_root_is_a_disk_refusal_before_anything_is_written(tmp_path: Path) -> None:
    seen: list[dict[str, str]] = []

    def none(env: dict[str, str]) -> None:
        seen.append(env)

    answer, agent_dir, _, work_root, fake, state = _launch(tmp_path, CHILD_IDENTITY, chooser=none)
    assert answer["accepted"] is False and answer["reason"] == constants.REASON_DISK
    assert "aa-work" in answer["detail"], answer
    assert len(seen) == 1
    assert fake.calls == []
    assert state.launch is None
    assert not (agent_dir / constants.LAUNCH_FILE).exists()
    assert _trace(agent_dir) == []
    assert not work_root.exists()


def test_a_bad_origin_is_a_payload_refusal(tmp_path: Path) -> None:
    for bad in ({"pin": "p"}, {"source": "", "pin": "p"}, "not-a-mapping", ["list"]):
        answer, agent_dir, _, _, fake, state = _launch(
            tmp_path / str(len(str(bad))), CHILD_IDENTITY, origin=bad
        )
        assert answer["accepted"] is False and answer["reason"] == agent_server.REASON_PAYLOAD
        assert "origin" in answer["detail"]
        assert fake.calls == [] and state.launch is None
        assert not (agent_dir / constants.LAUNCH_FILE).exists()
        assert _trace(agent_dir) == []


def test_a_failing_materialisation_is_a_path_refusal_and_launches_nothing(tmp_path: Path) -> None:
    source, _ = _corpus_repo(tmp_path / "other")
    answer, agent_dir, _, work_root, fake, state = _launch(
        tmp_path, CHILD_IDENTITY, origin={"source": str(source), "pin": "0" * 40}
    )
    assert answer["accepted"] is False and answer["reason"] == agent_server.REASON_PATH
    assert "fetch" in answer["detail"]
    assert fake.calls == [] and state.launch is None
    assert not (agent_dir / constants.LAUNCH_FILE).exists()
    assert not (work_root / RUN_ID / agent_dir.name).exists(), "the half-built tree is removed"


def test_without_an_origin_the_launch_is_unchanged(tmp_path: Path) -> None:
    def never(_env: dict[str, str]) -> None:
        raise AssertionError("the chooser is not consulted without an origin")

    answer, agent_dir, efs_workspace, work_root, fake, _ = _launch(
        tmp_path, CHILD_IDENTITY, with_origin=False, chooser=never
    )
    assert answer["accepted"] is True, answer
    (call,) = fake.calls
    assert Path(call["workspace"]) == efs_workspace.resolve()
    assert fake.samefile is True
    assert (efs_workspace / "story.txt").is_file()
    assert not work_root.exists()
    assert not (agent_dir / constants.STORY_PATCH).exists()
    phases = [(r["node"], r["phase"]) for r in _trace(agent_dir)]
    assert phases == [("container", "workspace_linked"), ("container", "limits")]
    (limits,) = _events(agent_dir, "container", "limits")
    assert "local_disk" not in limits
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["materialised"] is None and document["published"] is None


def test_a_non_building_kind_ignores_the_origin(tmp_path: Path) -> None:
    def never(_env: dict[str, str]) -> None:
        raise AssertionError("the chooser is not consulted for a non-building kind")

    root = tmp_path / "run" / "aa"
    answer, agent_dir, efs_workspace, work_root, fake, _ = _launch(
        tmp_path, ARCHITECT_IDENTITY, chooser=never
    )
    assert root.is_dir()
    assert answer["accepted"] is True, answer
    (call,) = fake.calls
    assert Path(call["workspace"]) == efs_workspace.resolve()
    assert not work_root.exists()
    (linked,) = _events(agent_dir, "container", "workspace_linked")
    assert linked["how"] == agent_server.HOW_NOT_NEEDED
    assert _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED) == []
    assert _events(agent_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED) == []
    assert not (agent_dir / constants.STORY_PATCH).exists()
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["materialised"] is None and document["published"] is None


def test_a_publish_failure_is_recorded_and_never_changes_the_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("EFS is read-only")

    monkeypatch.setattr(agent_server.local_tree, "publish_patch", refuse)
    answer, agent_dir, _, work_root, _, _ = _launch(tmp_path, CHILD_IDENTITY)
    assert answer["accepted"] is True, answer
    (published,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED)
    assert "OSError" in published["error"] and "read-only" in published["error"]
    assert published["removed"] is True
    assert not (work_root / RUN_ID / agent_dir.name).exists()
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["exit_code"] == 0
    assert "OSError" in document["published"]["error"]


def test_a_launch_without_a_workspace_key_is_accepted_under_an_origin(tmp_path: Path) -> None:
    """The dispatcher sends no `workspace` under an origin; a building
    kind links the materialised tree, a non-building kind records no workspace event at all."""
    answer, agent_dir, _, work_root, fake, _ = _launch(
        tmp_path, CHILD_IDENTITY, with_workspace=False
    )
    assert answer["accepted"] is True, answer
    (call,) = fake.calls
    assert (
        Path(call["workspace"]) == (work_root / RUN_ID / agent_dir.name).resolve()
        or not (work_root / RUN_ID / agent_dir.name).exists()
    )
    (materialised,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED)
    assert Path(materialised["path"]) == work_root / RUN_ID / agent_dir.name
    assert (agent_dir / constants.STORY_PATCH).exists()

    def never(_env: dict[str, str]) -> None:
        raise AssertionError("the chooser is not consulted for a non-building kind")

    answer, agent_dir, _, _, fake, _ = _launch(
        tmp_path / "arch", ARCHITECT_IDENTITY, chooser=never, with_workspace=False
    )
    assert answer["accepted"] is True, answer
    (call,) = fake.calls
    assert call["workspace"] is None
    assert _events(agent_dir, "container", "workspace_linked") == []


# -- a members origin ---------------------------------------------------------------------------------


def _estate(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Two bare mirrors under `<tmp>/bare` (`alpha.git`, `beta.git`), one commit each."""
    bare = tmp_path / "bare"
    bare.mkdir(parents=True)
    pins: dict[str, str] = {}
    for repo in ("alpha", "beta"):
        work = tmp_path / "origin" / repo
        work.mkdir(parents=True)
        _git("init", "-q", "-b", "main", cwd=work)
        (work / "src").mkdir()
        (work / "src" / "a.py").write_text(f"print('{repo}')\n", encoding="utf-8")
        _git("add", "-A", cwd=work)
        _git("commit", "-q", "-m", "first", cwd=work)
        pins[repo] = _git("rev-parse", "HEAD", cwd=work).strip()
        _git("clone", "-q", "--bare", str(work), str(bare / f"{repo}.git"), cwd=tmp_path)
    return bare, pins


def _members_json(bare: Path, pins: dict[str, str]) -> list[dict[str, Any]]:
    return [
        {
            "repo": "alpha",
            "dest": "alpha",
            "source": str(bare / "alpha.git"),
            "pin": pins["alpha"],
            "eager": True,
        },
        {
            "repo": "beta",
            "dest": "scratch/beta",
            "source": str(bare / "beta.git"),
            "pin": pins["beta"],
            "eager": False,
        },
    ]


class MultirepoRunAgent(WritingRunAgent):
    """Changes the start clone, clones a peer into `scratch/` and changes it too - what a Developer
    child does on a multirepo root."""

    def __init__(self, container_workspace: Path, beta_source: Path) -> None:
        super().__init__(container_workspace)
        self.beta_source = beta_source

    def __call__(self, agent_dir: Path, **kwargs: Any) -> AgentOutput:
        self.calls.append({"agent_dir": agent_dir, **kwargs})
        root = Path(kwargs["workspace"])
        self.samefile = os.path.samefile(self.container_workspace, root)
        (root / "alpha" / "src" / "a.py").write_text("print('alpha2')\n", encoding="utf-8")
        (root / "alpha" / "new.txt").write_text("new in alpha\n", encoding="utf-8")
        _git("clone", "-q", str(self.beta_source), str(root / "scratch" / "beta"), cwd=root)
        (root / "scratch" / "beta" / "b.txt").write_text("new in beta\n", encoding="utf-8")
        return AgentOutput(ok=True, model="done", failure="")


def test_members_origin_links_workspace_to_the_root_and_publishes_multi_patch(
    tmp_path: Path,
) -> None:
    """With members the tree is the root (`<work root>/<run>/<agent>`), `/workspace` and
    `run_agent`'s `workspace` are the root, the start clone sits at `<root>/alpha` and `scratch/`
    beside it, `story.patch` is `multi_patch` (repository-prefixed, the peer the child cloned
    included), `launch.json` carries `members` and `bases`, the `efs/materialised` event their
    counts and the cloned names."""
    bare, pins = _estate(tmp_path / "estate")
    members = _members_json(bare, pins)
    origin = {"source": str(bare / "alpha.git"), "pin": pins["alpha"], "members": members}
    root_dir, agent_dir, efs_workspace, shared = _layout(tmp_path / "run", CHILD_IDENTITY)
    link, _ = _image_shaped_link(tmp_path / "image")
    work_root = tmp_path / "work"
    payload: dict[str, Any] = {
        "action": "run",
        "agent_dir": str(agent_dir),
        "shared": str(shared),
        "run_id": RUN_ID,
        "invocation_id": "inv-1",
        "launch_id": "launch-1",
        "origin": origin,
        **CHILD_IDENTITY,
    }
    fake = MultirepoRunAgent(link, bare / "beta.git")
    state = agent_server.ServerState(app=FakeApp())
    answer = agent_server.handle_invocation(
        payload,
        None,
        state=state,
        run_agent=fake,
        root=root_dir,
        clock=lambda: 100.0,
        container_workspace=link,
        work_root_chooser=lambda _env: _work_root(work_root),
    )
    assert answer["accepted"] is True, answer
    _join(state)
    root = work_root / RUN_ID / agent_dir.name
    (call,) = fake.calls
    assert Path(call["workspace"]) == root, "run_agent is handed the root, not the start clone"
    assert fake.samefile is True, "/workspace is the root"
    assert not (efs_workspace / "new.txt").exists()
    # The patch is repository-prefixed: the start clone's change and the peer the child cloned.
    patch = (agent_dir / constants.STORY_PATCH).read_text(encoding="utf-8")
    assert local_tree.touched_paths(patch) == ["alpha/new.txt", "alpha/src/a.py", "beta/b.txt"]
    assert "+print('alpha2')" in patch and "+new in beta" in patch
    assert local_tree.repos_of(patch) == ["alpha", "beta"]
    assert not root.exists(), "the root is removed after the publish"
    # The events.
    (materialised,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED)
    assert materialised["path"] == str(root)
    assert materialised["base"] == pins["alpha"]
    # The event carries counts and the cloned names; launch.json the lists.
    assert materialised["bases"] == 1
    assert materialised["members"] == 2
    assert materialised["cloned"] == ["alpha"]
    assert materialised["files"] == 1
    (linked,) = _events(agent_dir, "container", "workspace_linked")
    assert linked["how"] == "linked" and linked["workspace"] == str(root)
    (published,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_PUBLISHED)
    assert published["how"] == constants.PUBLISH_PATCH
    assert published["destination"] == str(agent_dir / constants.STORY_PATCH)
    assert published["removed"] is True and published["bytes"] == len(patch.encode())
    assert "error" not in published
    # launch.json
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["exit_code"] == 0
    assert document["materialised"]["members"] == [
        {"repo": "alpha", "dest": "alpha", "cloned": True},
        {"repo": "beta", "dest": "scratch/beta", "cloned": False},
    ]
    assert document["materialised"]["bases"] == {"alpha": pins["alpha"]}
    assert document["published"]["how"] == constants.PUBLISH_PATCH

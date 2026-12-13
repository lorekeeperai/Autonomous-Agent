"""Under a hard open-files limit at or below `FORK_COMPILER_FD_LIMIT` (4,096) the agent server writes
`.mvn/maven.config` (`-Dmaven.compiler.fork=true`) into the materialised tree - the start clone under a
members origin - when it holds a root `pom.xml`; the `efs/materialised` event and `launch.json`'s
`materialised` record `maven_config` (`"forked compiler, fd limit 1024"` or `None`) and `bytes` (the
tree's size); the file is session environment and never reaches the published patch
(`SESSION_FILES`). Under docker's 65,536 nothing is written.

The in-process compiler runs out of file descriptors (`Too many open files`) under a low limit; a
forked compiler does not.

Fixtures are `tests/unit/test_agent_server_origin.py`'s: a git corpus under `tmp_path`, an injected
work root, a fake `run_agent`; `raise_nofile_limit` is monkeypatched on `agent_server` for the limit.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.agent_protocol import AgentOutput
from extensions.agentcore import agent_server, constants, local_tree
from extensions.agentcore.runtime_app import FakeApp
from tests.unit import test_agent_server_origin as origin_tests
from tests.unit.test_agent_server_origin import (
    CHILD_IDENTITY,
    RUN_ID,
    WritingRunAgent,
    _corpus_repo,
    _estate,
    _events,
    _git,
    _image_shaped_link,
    _join,
    _launch,
    _layout,
    _members_json,
    _work_root,
)

FORK_LINE = "-Dmaven.compiler.fork=true\n"
#: The corpus repository's two files (`pom.xml`, `src/a.py`), 11 bytes each, `.git` skipped.
CORPUS_BYTES = len("<project/>\n") + len("print('a')\n")


def _limits(hard: int) -> dict[str, Any]:
    return {"before": hard, "after": hard, "hard": hard}


class PeekingRunAgent(WritingRunAgent):
    """Reads `.mvn/maven.config` from the workspace it was handed before the tree is removed."""

    def __init__(self, container_workspace: Path, *, member: str = "") -> None:
        super().__init__(container_workspace)
        self.member = member
        self.maven_config: str | None = None

    def __call__(self, agent_dir: Path, **kwargs: Any) -> AgentOutput:
        self.calls.append({"agent_dir": agent_dir, **kwargs})
        workspace = Path(kwargs["workspace"])
        self.samefile = os.path.samefile(self.container_workspace, workspace)
        tree = workspace / self.member if self.member else workspace
        config = tree / local_tree.MAVEN_CONFIG_FILE
        self.maven_config = config.read_text(encoding="utf-8") if config.is_file() else None
        (tree / "story.txt").write_text("the story's change\n", encoding="utf-8")
        (tree / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")
        return AgentOutput(ok=True, model="done", failure="")


def _launch_under(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hard: int
) -> tuple[dict[str, Any], Path, PeekingRunAgent]:
    """One child launch with a single-tree origin under a hard limit of `hard`; `(materialised event,
    agent_dir, fake)`."""
    monkeypatch.setattr(agent_server, "raise_nofile_limit", lambda: _limits(hard))
    # `_launch` builds its fake from the module's `WritingRunAgent` name: the peeking one here.
    monkeypatch.setattr(origin_tests, "WritingRunAgent", PeekingRunAgent)
    answer, agent_dir, _efs, _work_root, fake, _state = _launch(tmp_path, CHILD_IDENTITY)
    assert answer["accepted"] is True, answer
    assert isinstance(fake, PeekingRunAgent) and fake.samefile is True
    (materialised,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED)
    return materialised, agent_dir, fake


# -- write_maven_config -------------------------------------------------------------------------------


def test_write_maven_config_creates_appends_and_leaves(tmp_path: Path) -> None:
    assert agent_server.FORK_COMPILER_FD_LIMIT == 4096
    tree = tmp_path / "tree"
    tree.mkdir()
    # No root pom.xml: not a Maven tree, nothing written.
    assert agent_server.write_maven_config(tree, 1024) is None
    assert not (tree / ".mvn").exists()
    (tree / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    # Above the threshold: nothing written.
    assert agent_server.write_maven_config(tree, 4097) is None
    assert agent_server.write_maven_config(tree, 65536) is None
    assert not (tree / ".mvn").exists()
    # At and below it: the file, the sentence.
    assert agent_server.write_maven_config(tree, 4096) == "forked compiler, fd limit 4096"
    config = tree / local_tree.MAVEN_CONFIG_FILE
    assert config.read_text(encoding="utf-8") == FORK_LINE
    # Present already: left alone (no second line).
    assert agent_server.write_maven_config(tree, 1024) == "forked compiler, fd limit 1024"
    assert config.read_text(encoding="utf-8") == FORK_LINE
    # Exists without the line (a repository shipping its own maven.config): the line is appended.
    config.write_text("-T 1\n", encoding="utf-8")
    assert agent_server.write_maven_config(tree, 1024) == "forked compiler, fd limit 1024"
    assert config.read_text(encoding="utf-8") == "-T 1\n" + FORK_LINE
    # Exists without a trailing newline: the line still starts on its own line.
    config.write_text("-T 1", encoding="utf-8")
    agent_server.write_maven_config(tree, 1024)
    assert config.read_text(encoding="utf-8") == "-T 1\n" + FORK_LINE


# -- the server ---------------------------------------------------------------------------------------


def test_maven_config_written_under_1024_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under the AgentCore session's 1024/1024 the tree `run_agent` is handed holds
    `.mvn/maven.config` with the fork flag, and the `efs/materialised` event and `launch.json`'s
    `materialised` say so."""
    materialised, agent_dir, fake = _launch_under(tmp_path, monkeypatch, 1024)
    assert fake.maven_config == FORK_LINE
    assert materialised["maven_config"] == "forked compiler, fd limit 1024"
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["materialised"]["maven_config"] == "forked compiler, fd limit 1024"
    # The limits event is unchanged beside it.
    (limits,) = _events(agent_dir, "container", "limits")
    assert limits["hard"] == 1024


def test_maven_config_absent_under_65536(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Docker's 32768/65536: nothing is written and `maven_config` is None (recorded, not absent)."""
    materialised, agent_dir, fake = _launch_under(tmp_path, monkeypatch, 65536)
    assert fake.maven_config is None
    assert "maven_config" in materialised and materialised["maven_config"] is None
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["materialised"]["maven_config"] is None
    assert materialised["bytes"] == CORPUS_BYTES


def test_maven_config_is_not_in_the_published_patch(tmp_path: Path) -> None:
    """The file is session environment: `publish_tree` on a tree where it was written publishes a
    patch without it (the `SESSION_FILES` exclusion, untracked here), the tree's own change in.
    """
    source, pin = _corpus_repo(tmp_path / "corpus" / "ts")
    dest = tmp_path / "work" / RUN_ID / "developer-S-1"
    report = local_tree.materialise(local_tree.TreeOrigin(source=str(source), pin=pin), dest)
    tree = agent_server.LocalTree(path=dest, report=report, work_root=_work_root(tmp_path / "work"))
    assert agent_server.write_maven_config(dest, 1024) == "forked compiler, fd limit 1024"
    assert (dest / local_tree.MAVEN_CONFIG_FILE).is_file()
    (dest / "src" / "a.py").write_text("print('changed')\n", encoding="utf-8")
    agent_dir = tmp_path / "agents" / "developer-S-1"
    agent_dir.mkdir(parents=True)
    record = agent_server.publish_tree(tree, kind="child", agent_dir=agent_dir)
    assert record["how"] == constants.PUBLISH_PATCH and record["removed"] is True
    patch = (agent_dir / constants.STORY_PATCH).read_text(encoding="utf-8")
    assert "maven.config" not in patch and "maven.compiler.fork" not in patch
    assert local_tree.touched_paths(patch) == ["src/a.py"]


def test_the_published_patch_of_a_1024_launch_holds_no_maven_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end: the launch under 1024 publishes the fake's change and not the flag file."""
    _materialised, agent_dir, fake = _launch_under(tmp_path, monkeypatch, 1024)
    assert fake.maven_config == FORK_LINE
    patch = (agent_dir / constants.STORY_PATCH).read_text(encoding="utf-8")
    assert "maven.config" not in patch
    assert local_tree.touched_paths(patch) == ["src/a.py", "story.txt"]


def test_materialised_event_carries_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`bytes` is `local_tree.tree_bytes` of the tree as the session gets it (`.git` skipped, the
    flag file counted when written) and `launch.json` carries the same figure."""
    materialised, agent_dir, _fake = _launch_under(tmp_path, monkeypatch, 1024)
    assert materialised["bytes"] == CORPUS_BYTES + len(FORK_LINE)
    document = json.loads((agent_dir / constants.LAUNCH_FILE).read_text(encoding="utf-8"))
    assert document["materialised"]["bytes"] == materialised["bytes"]
    # The event's shape: the tree's keys plus `maven_config` and `bytes`.
    assert {
        "path",
        "base",
        "files",
        "patches",
        "work_root",
        "origin",
        "bytes",
        "maven_config",
    } <= set(materialised)


def test_members_origin_writes_the_flag_into_the_start_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a members origin the tree is the root; the flag goes to the start member's clone (the
    one with a root `pom.xml`), not the root, and stays out of `multi_patch`."""
    monkeypatch.setattr(agent_server, "raise_nofile_limit", lambda: _limits(1024))
    bare, pins = _estate(tmp_path / "estate")
    # Give alpha a root pom.xml so it is a Maven tree.
    work = tmp_path / "estate" / "origin" / "alpha"
    (work / "pom.xml").write_text("<project/>\n", encoding="utf-8")
    _git("add", "-A", cwd=work)
    _git("commit", "-q", "-m", "pom", cwd=work)
    _git("push", "-q", str(bare / "alpha.git"), "main", cwd=work)
    pins["alpha"] = _git("rev-parse", "HEAD", cwd=work).strip()
    members = _members_json(bare, pins)
    origin = {"source": str(bare / "alpha.git"), "pin": pins["alpha"], "members": members}
    root_dir, agent_dir, _efs_workspace, shared = _layout(tmp_path / "run", CHILD_IDENTITY)
    link, _ = _image_shaped_link(tmp_path / "image")
    work_root = tmp_path / "work"
    fake = PeekingRunAgent(link, member="alpha")
    state = agent_server.ServerState(app=FakeApp())
    answer = agent_server.handle_invocation(
        {
            "action": "run",
            "agent_dir": str(agent_dir),
            "shared": str(shared),
            "run_id": RUN_ID,
            "invocation_id": "inv-1",
            "launch_id": "launch-1",
            "origin": origin,
            **CHILD_IDENTITY,
        },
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
    assert fake.maven_config == FORK_LINE, "the start clone holds the flag"
    (materialised,) = _events(agent_dir, constants.EFS_NODE, constants.PHASE_MATERIALISED)
    assert materialised["maven_config"] == "forked compiler, fd limit 1024"
    assert materialised["bytes"] > 0
    patch = (agent_dir / constants.STORY_PATCH).read_text(encoding="utf-8")
    assert "maven.config" not in patch
    assert local_tree.touched_paths(patch) == ["alpha/src/a.py", "alpha/story.txt"]

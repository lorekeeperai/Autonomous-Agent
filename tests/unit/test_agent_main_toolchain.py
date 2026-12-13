"""The session and the dispatcher under
`Settings.toolchain == "node"`. `run_agent` skips `prepare_maven_snapshot` for a building kind, records
one `container`/`maven_snapshot` event `{"skipped": "toolchain node"}` in its place and puts
`toolchain.NODE.path_prefix` (`/opt/node24/bin`) first on the process `PATH` the sandbox's `sh -c`
inherits, before the sandbox is built; `ContainerDispatcher._cache_mounts` mounts `npm_cache_dir` at
`CONTAINER_NPM` for the building kinds. Under `maven` every event, variable and mount is the one
`test_maven_snapshot_tail.py` and `test_dispatcher.py` pin. Hermetic: fakes, a temporary home, `PATH`
and `MAVEN_ARGS` restored by `monkeypatch`.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.agent_main import MAVEN_ARGS_ENV, MAVEN_SNAPSHOT_PHASE, run_agent
from autonomous_agent.agent_protocol import KIND_CHILD, KIND_RESEARCHER, AgentSpec
from autonomous_agent.config import Settings
from autonomous_agent.containers import CONTAINER_M2, CONTAINER_NPM
from autonomous_agent.contracts import TaskPlan
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from autonomous_agent.toolchain import NODE
from tests.unit.test_agent_main import FakeAgent, FakeClient, _launch, _settings
from tests.unit.test_dispatcher import FakeRunner, _dispatcher
from tests.unit.test_maven_snapshot_tail import _cache, _snapshot_events, _tail_arg
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task

HOST_PATH = "/usr/local/bin:/usr/bin:/bin"


def _plan() -> TaskPlan:
    return TaskPlan(
        markdown="# Tasks",
        tasks=[task("T-1")],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        unfinished=[],
        deviations=[],
    )


def _child_spec(story: str = "S-1") -> AgentSpec:
    return AgentSpec(kind=KIND_CHILD, role="developer", label=f"developer[{story}]", story=story)


def _child_roles(child: FakeAgent) -> Any:
    """A `roles_builder` whose `developer_factory` hands back `child` for any story."""
    return lambda s, **kwargs: SimpleNamespace(developer_factory=lambda story, **_: child)


def test_a_node_building_launch_skips_the_snapshot_records_it_and_prepends_node24(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A child under `toolchain == "node"` with a `maven_cache_dir` holding `repository/` (the shape
    that makes the Maven path set the tail): `MAVEN_ARGS` stays unset, no `settings.xml` is written,
    the trace holds exactly one `container`/`maven_snapshot` event with `"skipped": "toolchain node"`
    and the role, and the sandbox factory - the first thing built after the check - already sees
    `os.environ["PATH"]` starting with `/opt/node24/bin:`. A second launch in the same process does
    not stack the prefix."""
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    monkeypatch.setenv("PATH", HOST_PATH)
    home = tmp_path / "home"
    home.mkdir()
    cache = _cache(tmp_path)
    settings = _settings(
        tmp_path, AA_IMPLEMENT_CODE="true", AA_TOOLCHAIN="node", AA_MAVEN_CACHE_DIR=str(cache)
    )
    assert settings.toolchain == "node"
    child = FakeAgent(_plan(), tool_names=sorted(SANDBOX_TOOLS))
    factory_saw: list[str] = []

    def sandbox_factory(s: Settings) -> Any:
        factory_saw.append(os.environ["PATH"])
        return object()

    agent_dir = _launch(tmp_path / "a", _child_spec(), settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=_child_roles(child),
        client_factory=lambda s, e: FakeClient(),
        sandbox_factory=sandbox_factory,
        home=home,
    )
    assert output.ok and output.model == "TaskPlan", output.failure
    assert MAVEN_ARGS_ENV not in os.environ, "the Maven tail is never set under node"
    assert not (home / ".m2").exists(), "no offline settings.xml under node"
    events = _snapshot_events(agent_dir)
    assert len(events) == 1, events
    event = events[0]
    assert event["node"] == "container" and event["phase"] == MAVEN_SNAPSHOT_PHASE
    assert event["role"] == "developer[S-1]" and event["skipped"] == "toolchain node"
    assert not {"tail", "head", "offline", "settings_written", "maven_args"} & set(event)
    assert NODE.path_prefix == "/opt/node24/bin"
    assert factory_saw == [f"{NODE.path_prefix}:{HOST_PATH}"], "Node 24 first, before the sandbox"
    assert os.environ["PATH"] == f"{NODE.path_prefix}:{HOST_PATH}"
    # A second building launch in the same process (the AgentCore server is long-lived): once.
    agent_dir2 = _launch(tmp_path / "b", _child_spec("S-2"), settings)
    output2 = run_agent(
        agent_dir2,
        env={},
        roles_builder=_child_roles(child),
        client_factory=lambda s, e: FakeClient(),
        sandbox_factory=sandbox_factory,
        home=home,
    )
    assert output2.ok, output2.failure
    assert os.environ["PATH"] == f"{NODE.path_prefix}:{HOST_PATH}"
    assert factory_saw[-1] == f"{NODE.path_prefix}:{HOST_PATH}"
    assert len(_snapshot_events(agent_dir2)) == 1


def test_a_maven_launch_and_a_non_building_node_launch_change_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Maven child records the tail event `test_run_agent_prepares_the_snapshot_for_building_kinds_only`
    expects (`tail`, `head`, `offline`, `settings_written`, no `skipped`) and leaves `PATH` alone; a
    Node researcher (`_builds` false) records no event, sets nothing and never builds a sandbox."""
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    monkeypatch.setenv("PATH", HOST_PATH)
    home = tmp_path / "home"
    home.mkdir()
    cache = _cache(tmp_path)
    maven = _settings(tmp_path, AA_IMPLEMENT_CODE="true", AA_MAVEN_CACHE_DIR=str(cache))
    assert maven.toolchain == "maven"
    child = FakeAgent(_plan(), tool_names=sorted(SANDBOX_TOOLS))
    agent_dir = _launch(tmp_path / "m", _child_spec(), maven)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=_child_roles(child),
        client_factory=lambda s, e: FakeClient(),
        sandbox_factory=lambda s: object(),
        home=home,
    )
    assert output.ok and output.model == "TaskPlan", output.failure
    assert os.environ[MAVEN_ARGS_ENV] == _tail_arg(cache)
    assert (home / ".m2" / "settings.xml").exists()
    events = _snapshot_events(agent_dir)
    assert len(events) == 1, events
    assert events[0]["role"] == "developer[S-1]" and "skipped" not in events[0]
    assert events[0]["tail"] == str(cache / "repository")
    assert events[0]["head"] == str(home / ".m2" / "repository")
    assert events[0]["offline"] is True and events[0]["settings_written"] is True
    assert os.environ["PATH"] == HOST_PATH, "Maven leaves the PATH untouched"

    # A Node researcher: no snapshot, no event, no PATH change, no sandbox.
    monkeypatch.delenv(MAVEN_ARGS_ENV, raising=False)
    node = _settings(
        tmp_path, AA_IMPLEMENT_CODE="true", AA_TOOLCHAIN="node", AA_MAVEN_CACHE_DIR=str(cache)
    )
    home2 = tmp_path / "home2"
    home2.mkdir()
    digest = FakeAgent(ResearchDigest(query="where is the ledger?", notes="in central-ledger"))

    def researcher_builder(family: str, s: Settings, tools: list[Any], **kwargs: Any) -> Any:
        return lambda job, attempt: digest

    researcher = AgentSpec(
        kind=KIND_RESEARCHER,
        role="architect_design",
        label="architect_design[research-1.1]",
        job=1,
    )
    agent_dir2 = _launch(tmp_path / "r", researcher, node)
    output2 = run_agent(
        agent_dir2,
        env={},
        roles_builder=lambda s, **kw: pytest.fail("a researcher is built by its own factory"),
        researcher_builder=researcher_builder,
        client_factory=lambda s, e: FakeClient(),
        sandbox_factory=lambda s: pytest.fail("a researcher builds nothing"),
        home=home2,
    )
    assert output2.ok and output2.model == "ResearchDigest", output2.failure
    assert _snapshot_events(agent_dir2) == []
    assert MAVEN_ARGS_ENV not in os.environ and not (home2 / ".m2").exists()
    assert os.environ["PATH"] == HOST_PATH


def _targets(binds: list[str]) -> list[str]:
    return [b.rsplit(":", 1)[1] for b in binds]


def _binds_by_name(runner: FakeRunner) -> dict[str, list[str]]:
    by_name: dict[str, list[str]] = {}
    for argv in runner.started:
        name = argv[argv.index("--name") + 1]
        by_name[name] = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    return by_name


def test_the_dispatcher_mounts_the_npm_cache_for_building_kinds_under_node(tmp_path: Path) -> None:
    """`_dispatcher` with `AA_TOOLCHAIN=node` and `AA_NPM_CACHE_DIR=<tmp>/npm`: the integration pass, the
    preflight and a story child mount `<tmp>/npm` at `/home/agent/.npm` as their last bind and nothing
    at `/home/agent/.m2` (a `maven_cache_dir` set beside it is neither mounted nor created); the
    authority roles and the researchers mount neither; the host directory exists afterwards. Under
    `maven` the mount of `test_every_building_kind_mounts_the_maven_cache` is unchanged and the npm
    cache is left alone."""
    npm = tmp_path / "cache-x-1" / "npm"
    unused_m2 = tmp_path / "cache-x-1" / "m2"
    runner = FakeRunner()
    settings = _settings(
        tmp_path,
        AA_IMPLEMENT_CODE="true",
        AA_TOOLCHAIN="node",
        AA_NPM_CACHE_DIR=str(npm),
        AA_MAVEN_CACHE_DIR=str(unused_m2),
    )
    d, _ledger = _dispatcher(tmp_path, runner, settings)

    async def go() -> None:
        await d.integration_agent().invoke_async("build")
        await d.preflight_agent().invoke_async("measure")
        await d.role_agent("business").invoke_async("requirements")
        await d.build_child("S-1").invoke_async("plan")
        await d.build_researcher("architect_design")(1, 1).invoke_async("trace")

    asyncio.run(go())
    by_name = _binds_by_name(runner)
    assert len(by_name) == 5, sorted(by_name)
    for name in (
        "aa-run-1-role-integration-1",
        "aa-run-1-preflight-developer-preflight-1",
        "aa-run-1-child-S-1-1",
    ):
        assert by_name[name][-1] == f"{npm}:{CONTAINER_NPM}", name
        assert _targets(by_name[name]) == ["/agent", "/shared", "/workspace", "/home/agent/.npm"]
        assert CONTAINER_M2 not in _targets(by_name[name]), name
    assert npm.is_dir(), "created before docker could create it as root"
    assert not unused_m2.exists(), "the Maven cache is neither mounted nor created under node"
    for name in (n for n in by_name if "business" in n or "researcher" in n):
        assert not {CONTAINER_NPM, CONTAINER_M2} & set(_targets(by_name[name])), name

    # Maven: the Maven cache mount, the npm cache left alone.
    maven_root = tmp_path / "maven"
    m2 = maven_root / "cache-x-1" / "m2"
    unused_npm = maven_root / "cache-x-1" / "npm"
    runner2 = FakeRunner()
    maven = _settings(
        maven_root,
        AA_IMPLEMENT_CODE="true",
        AA_MAVEN_CACHE_DIR=str(m2),
        AA_NPM_CACHE_DIR=str(unused_npm),
    )
    d2, _ = _dispatcher(maven_root, runner2, maven)

    async def go_maven() -> None:
        await d2.integration_agent().invoke_async("build")
        await d2.build_child("S-1").invoke_async("plan")

    asyncio.run(go_maven())
    by_name2 = _binds_by_name(runner2)
    for name in ("aa-run-1-role-integration-1", "aa-run-1-child-S-1-1"):
        assert by_name2[name][-1] == f"{m2}:{CONTAINER_M2}", name
        assert _targets(by_name2[name]) == ["/agent", "/shared", "/workspace", "/home/agent/.m2"]
    assert m2.is_dir() and not unused_npm.exists()

"""End-to-end checks of the contained roles: eight groups, each against the code, on fakes - no docker
anywhere but the one `live` test at the bottom, which `pytest.ini` deselects.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from autonomous_agent import cli, containers, processes
from autonomous_agent.agent_main import run_agent
from autonomous_agent.agent_protocol import (
    KIND_ROLE,
    AgentSpec,
    read_agent_input,
    read_agent_output,
    write_agent_input,
)
from autonomous_agent.config import DEFAULT_CONTAINED_ROLES, DEFAULT_ROLE_IMAGES, Settings
from autonomous_agent.containers import AgentMounts, ImagesMissing, agent_env, agent_run_argv
from autonomous_agent.contracts import RequirementSet, TaskPlan
from autonomous_agent.dispatcher import (
    CONTAINERS_FILE,
    PHASE_EXITED,
    PHASE_LAUNCHED,
    ContainedAgent,
    ContainerDispatcher,
    ContainerFailed,
)
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.harness.arm_isolation import CHANNEL_CONTAINED_ROLE, CHANNELS
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.base import FunctionNode
from autonomous_agent.nodes.contained import CONTAINER_NODE, PHASE_IN_PROCESS, ContainedRole
from autonomous_agent.nodes.dev_pool import DevPool
from autonomous_agent.nodes.terminal import CONTAINERS_HEADING, _containers_section
from tests.unit.test_dispatcher import CREDS, SECRET, FakeProcess, FakeRunner, _requirement_set

ROOT = Path(__file__).resolve().parents[2]
IMAGES = ROOT / "autonomous_agent" / "images"
DOCUMENTS = (
    "docs/architecture.md",
    "docs/gotchas.md",
    "README.md",
)


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **env,
        }
    )


def _stub(name: str) -> FunctionNode:
    return FunctionNode(lambda task, state: {"node": name}, name=name)


def _roles(dispatcher: Any) -> RoleNodes:
    return RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=_stub("executer"),
        developer_factory=lambda s, **_: _stub(s),
        dispatcher=dispatcher,
    )


def _dispatcher(
    tmp_path: Path, runner: FakeRunner, settings: Settings
) -> tuple[ContainerDispatcher, dict[str, Any]]:
    ledger = new_run(settings, "ec")
    d = ContainerDispatcher(
        settings,
        ledger,
        runtime="docker",
        runner=runner,
        credentials=lambda label, remaining: dict(CREDS),
        lorekeeper_env=lambda: {"LOREKEEPER_S3_KB_BUCKET": "kb"},
        poll_s=0.01,
    )
    return d, ledger


def test_exit_criteria_contained_roles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (1) The switch defaults on; off builds a byte-identical graph, on substitutes at the add_node lines.
    assert DEFAULT_CONTAINED_ROLES is True
    on = _settings(tmp_path / "1", AA_IMPLEMENT_CODE="1", AA_FAN_OUT_DEVELOPERS="0")
    off = dataclasses.replace(on, contained_roles=False)
    fake = SimpleNamespace(
        role_agent=lambda role: SimpleNamespace(contained=True, role=role),
        build_child=lambda s, **_: None,
        # The integration pass is asked for by name, not as `role_agent("executer")`.
        integration_agent=lambda: SimpleNamespace(contained=True, role="developer[integration]"),
    )
    g_on = build_graph(_roles(fake), new_run(on, "on"), on)
    g_off = build_graph(_roles(fake), new_run(off, "off"), off)
    shape = lambda g: (
        set(g.nodes),
        {(e.from_node.node_id, e.to_node.node_id) for e in g.edges},
    )
    assert shape(g_on) == shape(g_off)
    assert isinstance(g_on.nodes["business"].executor, ContainedRole)
    assert not isinstance(g_off.nodes["business"].executor, ContainedRole)
    fallback_ledger = new_run(on, "fb")
    build_graph(_roles(None), fallback_ledger, on)
    assert [e["phase"] for e in read_trace(fallback_ledger) if e.get("node") == CONTAINER_NODE] == [
        PHASE_IN_PROCESS
    ]

    # (2) Four Dockerfiles parse, build.sh names them, a missing
    #     image is refused with exit 2 before spend.
    files = [
        "base.Dockerfile",
        "business.Dockerfile",
        "architect.Dockerfile",
        "developer.Dockerfile",
    ]
    for name in files:
        text = (IMAGES / name).read_text()
        assert re.search(r"(?m)^FROM\s+\S+", text), name
        assert not re.search(r"(?m)^ENV\s+.*AWS_(ACCESS|SECRET|SESSION)", text), name
    # The developer image carries the Corretto 21 / Maven 3.9.9
    # toolchain whose agreement with the gate image `build.sh`'s smoke pins; the integration pass and the
    # test preflight run in it.
    assert re.search(
        r"(?m)^ENV\s+.*MAVEN_CONFIG=/home/agent/\.m2", (IMAGES / "developer.Dockerfile").read_text()
    )
    assert not (IMAGES / "executer.Dockerfile").exists()
    build = (IMAGES / "build.sh").read_text()
    assert all(tag in build for tag in (containers.BASE_IMAGE, *DEFAULT_ROLE_IMAGES.values()))
    runs_before = set((tmp_path / "1" / "runs").iterdir())
    monkeypatch.setattr(cli, "_settings_for", lambda mode: on)
    monkeypatch.setattr(cli, "find_container_runtime", lambda: "docker")
    monkeypatch.setattr(cli, "_inspect", lambda argv: 1)
    monkeypatch.setattr(
        cli, "_grounded", lambda *a, **k: pytest.fail("spend after a refused preflight")
    )
    assert cli.main(["run", "--prompt", "count bookings"]) == 2
    assert (
        set((tmp_path / "1" / "runs").iterdir()) == runs_before
    ), "no run directory: refused before anything"
    with pytest.raises(ImagesMissing):
        cli.images_preflight(on, runtime="docker", runner=lambda argv: 1)

    # (3) The argv per kind: hardening, exactly the declared mounts, no credential value in the record.
    agent_dir = tmp_path / "agents" / "x"
    mounts = AgentMounts(agent_dir, shared=tmp_path / "shared", workspace=tmp_path / "ws")
    argv = agent_run_argv(
        runtime="docker",
        image="aa-developer:2026-09",
        name="aa-r-child-S-1-1",
        run_id="r",
        mounts=mounts,
        env=agent_env(
            region="us-east-1", credentials={k: v for k, v in CREDS.items() if k != "AWS_REGION"}
        ),
    )
    assert "--read-only" in argv and "--cap-drop" in argv and "--rm" in argv
    assert [argv[i + 1].rsplit(":", 1)[1] for i, t in enumerate(argv) if t == "-v"] == [
        "/agent",
        "/shared",
        "/workspace",
    ]
    assert containers.foreign_host_paths(argv, mounts) == []
    with pytest.raises(ValueError):
        agent_env(region="r", extra={"HOME": "/root"})

    # (4) The protocol round-trips and agent_main runs a fake agent to output.json.
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    ledger4 = new_run(on, "p")
    write_agent_input(
        agent_dir, spec=spec, task="Write the requirements.", settings=on, ledger=ledger4
    )
    back = read_agent_input(agent_dir)
    assert back.spec == spec and back.settings.contained_roles is False

    class Client:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def list_tools_sync(self) -> list[Any]:
            return []

    class Agent:
        event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
        )

        async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
            return SimpleNamespace(structured_output=_requirement_set(), message={})

    out = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=Agent()),
        client_factory=lambda s, e: Client(),
    )
    assert out.ok and read_agent_output(agent_dir) == out and out.model == "RequirementSet"

    # (5) The dispatcher caps, times out, cancels and sweeps by label, records, merges, folds.
    runner = FakeRunner(
        lambda r, a: FakeProcess(
            r,
            a,
            delay=0.02,
            trace=[
                {
                    "node": "tool",
                    "phase": "attempt",
                    "role": "developer[S-1]",
                    "seq": 1,
                    "tool": "file_editor",
                    "args": {},
                }
            ],
            usage={
                "usage_by_role": {"developer[S-1]": {"inputTokens": 7}},
                "agent_usage": {"inputTokens": 7},
            },
        )
    )
    d, ledger5 = _dispatcher(
        tmp_path / "5", runner, _settings(tmp_path / "5", AA_MAX_CONCURRENT_DEVELOPERS="2")
    )

    async def three() -> None:
        await asyncio.gather(*(d.build_child(s).invoke_async("x") for s in ("S-1", "S-2", "S-3")))

    asyncio.run(three())
    assert runner.max_live == 2
    rows = [
        json.loads(l) for l in (Path(ledger5["run_dir"]) / CONTAINERS_FILE).read_text().splitlines()
    ]
    assert [r["status"] for r in rows].count(PHASE_LAUNCHED) == 3 and [
        r["status"] for r in rows
    ].count(PHASE_EXITED) == 3
    merged = [e for e in read_trace(ledger5) if e.get("container")]
    assert (
        len(merged) == 3
        and [e["run_seq"] for e in merged] == [1, 2, 3]
        and all(e["seq"] == 1 for e in merged)
    )
    # The fake labels every child's usage `developer[S-1]`, so the three launches sum under it.
    assert ledger5["usage_by_role"]["developer[S-1]"] == {"inputTokens": 21}
    runner.ps_ids = ["abc"]
    assert d.sweep() == ["abc"] and runner.commands[-1][:3] == ["docker", "rm", "-f"]
    assert ["docker", "ps", "-aq", "--filter", "label=aa.run_id=ec"] in runner.commands
    hang = FakeRunner(lambda r, a: FakeProcess(r, a, hang=True))
    d2, _ = _dispatcher(tmp_path / "5b", hang, _settings(tmp_path / "5b", AA_AGENT_TIMEOUT_S="1"))
    with pytest.raises(ContainerFailed, match="timeout"):
        asyncio.run(d2.role_agent("business").invoke_async("x"))
    recorded = (Path(ledger5["run_dir"]) / CONTAINERS_FILE).read_text() + (
        Path(ledger5["run_dir"]) / "trace.jsonl"
    ).read_text()
    assert SECRET not in recorded

    # (6) DevPool runs children through the dispatcher; the broker answers a request file.
    d6, ledger6 = _dispatcher(
        tmp_path / "6", FakeRunner(), _settings(tmp_path / "6", AA_FAN_OUT_DEVELOPERS="1")
    )
    pool = DevPool(d6.build_child, ledger6, None, d6.settings)
    child = d6.build_child("S-7")
    assert isinstance(child, ContainedAgent)
    plan = asyncio.run(pool._authored(child, "build S-7", {}))
    assert isinstance(plan, TaskPlan)
    request_dir = tmp_path / "6" / "research"
    request_dir.mkdir(parents=True)
    (request_dir / "request-1.json").write_text(json.dumps({"queries": ["q?"], "dispatch": 1}))
    digest = asyncio.run(d6.broker.answer(request_dir / "request-1.json", "architect_design"))
    assert json.loads(digest.read_text())["jobs"][0]["status"] == "done"

    # (7) The audit's channel and status.md's `## Containers`.
    assert CHANNELS[CHANNEL_CONTAINED_ROLE].contaminating is False
    section = _containers_section(ledger5)
    assert section.startswith(CONTAINERS_HEADING) and "| child | 3 |" in section
    assert _containers_section(new_run(on, "empty")) == ""

    # (8) The documents name the feature.
    for document in DOCUMENTS:
        text = (ROOT / document).read_text()
        assert "Contained roles" in text or "contained roles" in text, document
    assert isinstance(RequirementSet, type)


@pytest.mark.live
def test_live_a_business_container_runs_end_to_end(tmp_path: Path) -> None:
    """One real `aa-business:2026-09` container through the real dispatcher: needs docker, the image
    (`autonomous_agent/images/build.sh`), Bedrock credentials and a Lorekeeper store. Deselected by
    `pytest.ini`; run with `-m live`."""
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("no docker on this box")
    if processes.run(
        [docker, "image", "inspect", "aa-business:2026-09"], capture_output=True, check=False
    ).returncode:
        pytest.skip("aa-business:2026-09 is not built")
    settings = Settings.from_env()
    ledger = new_run(dataclasses.replace(settings, runs_dir=tmp_path), "live")
    dispatcher = ContainerDispatcher(settings, ledger, runtime=docker)
    result = asyncio.run(
        dispatcher.role_agent("business").invoke_async("Count bookings per company.")
    )
    assert isinstance(result.structured_output, RequirementSet)
    assert dispatcher.sweep() == []

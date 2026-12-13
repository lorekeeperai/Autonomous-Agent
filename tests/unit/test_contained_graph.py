"""Contained roles in the graph, the factory and the CLI.

Both directions, as `test_graph_shape.py` proves the fan-out and the segmentation: with the switch off
- or on without a dispatcher - the graph is the in-process one *by identity*, not merely equivalent;
with it on and a dispatcher present, every role node is substituted at its own `add_node` line and the
node ids and edges are the same set. Nothing here starts docker: the dispatcher is a fake with the two
methods the graph calls, and the CLI helpers take injected runners.
"""

from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import cli
from autonomous_agent.cli import (
    CONTAINED_SANDBOX_IGNORED,
    images_preflight,
    sweep_containers,
)
from autonomous_agent.config import INTEGRATION_LABEL, Settings
from autonomous_agent.containers import ImagesMissing
from autonomous_agent.contracts import Requirement, RequirementSet
from autonomous_agent.dispatcher import ContainedAgent, ContainerDispatcher, ContainerFailed
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.handoffs import ARCHITECT_PROMPT_FILE, BUSINESS_TO_SA, SA_TO_DEV
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.base import FunctionNode, payload_of
from autonomous_agent.nodes.contained import (
    CONTAINER_NODE,
    PHASE_IN_PROCESS,
    ContainedRole,
    build_contained_role,
)
from autonomous_agent.nodes.dev_pool import DevPool
from autonomous_agent.nodes.integration import IntegrationNode
from autonomous_agent.nodes.segments import SegmentedAuthor
from autonomous_agent.roles.factory import build_roles
from tests.unit.test_task_gate import GUIDANCE


def _settings(
    tmp_path: Path, *, contained: bool, implement: bool = False, fan_out: bool = False
) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            "AA_IMPLEMENT_CODE": "1" if implement else "0",
            "AA_FAN_OUT_DEVELOPERS": "1" if fan_out else "0",
            "AA_SEGMENT_AUTHORING": "1",
            "AA_CONTAINED_ROLES": "1" if contained else "0",
        }
    )


def _stub(name: str) -> FunctionNode:
    return FunctionNode(lambda task, state: {"node": name}, name=name)


class FakeStandIn:
    contained = True

    def __init__(self, role: str) -> None:
        self.role = role
        self.event_loop_metrics = SimpleNamespace(accumulated_usage={})


class FakeDispatcher:
    """The two methods `build_graph` calls, and `sweep` for the CLI."""

    def __init__(self) -> None:
        self.agents: dict[str, FakeStandIn] = {}
        self.swept = 0

    def role_agent(self, role: str) -> FakeStandIn:
        return self.agents.setdefault(role, FakeStandIn(role))

    def build_child(self, story: str, writes_under: Any = None) -> FakeStandIn:
        return FakeStandIn(f"developer[{story}]")

    def integration_agent(self) -> FakeStandIn:
        """`build_graph` asks for the integration pass this way."""
        return self.agents.setdefault(INTEGRATION_LABEL, FakeStandIn(INTEGRATION_LABEL))

    def sweep(self) -> list[str]:
        self.swept += 1
        return ["abc"]


def _roles(*, executer: bool, dispatcher: Any | None) -> RoleNodes:
    return RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=_stub("executer") if executer else None,
        developer_factory=lambda story, **_: _stub(f"developer[{story}]"),
        dispatcher=dispatcher,
    )


def _shape(graph: Any) -> tuple[set[str], set[tuple[str, str]]]:
    return set(graph.nodes), {(e.from_node.node_id, e.to_node.node_id) for e in graph.edges}


def test_the_switch_off_builds_the_same_graph_byte_for_byte(tmp_path: Path) -> None:
    for implement, fan_out in ((False, False), (True, True), (True, False)):
        settings = _settings(
            tmp_path / f"{implement}{fan_out}",
            contained=False,
            implement=implement,
            fan_out=fan_out,
        )
        ledger = new_run(settings, "off")
        dispatcher = FakeDispatcher()
        roles = _roles(executer=implement, dispatcher=dispatcher)
        graph = build_graph(roles, ledger, settings)
        # Identity, not equivalence: the executors are the objects the RoleNodes carried (or the
        # in-process wrappers around them), and the dispatcher was never asked for anything.
        assert graph.nodes["business"].executor is roles.business
        architect = graph.nodes["architect_design"].executor
        assert isinstance(architect, SegmentedAuthor) and architect.role is roles.architect_design
        developer = graph.nodes["developer"].executor
        if fan_out:
            assert isinstance(developer, DevPool)
            assert developer.build_child is roles.developer_factory
        else:
            assert isinstance(developer, SegmentedAuthor) and developer.role is roles.developer
        if implement:
            assert graph.nodes["integration"].executor.role is roles.integration
        assert dispatcher.agents == {}
        assert not any(e.get("node") == CONTAINER_NODE for e in read_trace(ledger))


def test_the_switch_on_substitutes_each_role_node_at_its_add_node_line(tmp_path: Path) -> None:
    for fan_out in (True, False):
        settings = _settings(
            tmp_path / str(fan_out), contained=True, implement=True, fan_out=fan_out
        )
        ledger = new_run(settings, "on")
        dispatcher = FakeDispatcher()
        roles = _roles(executer=True, dispatcher=dispatcher)
        graph = build_graph(roles, ledger, settings)
        reference = build_graph(
            _roles(executer=True, dispatcher=None),
            new_run(settings, "ref"),
            dataclasses.replace(settings, contained_roles=False),
        )
        assert _shape(graph) == _shape(reference), "same node ids, same edges"
        business = graph.nodes["business"].executor
        assert (
            isinstance(business, ContainedRole) and business.agent is dispatcher.agents["business"]
        )
        assert business.filename is None
        architect = graph.nodes["architect_design"].executor
        assert isinstance(architect, ContainedRole)
        assert architect.agent is dispatcher.agents["architect_design"]
        assert (architect.filename, architect.prompt_file) == (
            BUSINESS_TO_SA,
            ARCHITECT_PROMPT_FILE,
        )
        assert not isinstance(architect, SegmentedAuthor), "the container segments inside"
        developer = graph.nodes["developer"].executor
        if fan_out:
            assert isinstance(developer, DevPool)
            assert developer.build_child == dispatcher.build_child
            assert developer.fallback is roles.developer
        else:
            assert isinstance(developer, ContainedRole) and developer.filename == SA_TO_DEV
            assert developer.agent is dispatcher.agents["developer"]
        executer = graph.nodes["integration"].executor
        assert (
            isinstance(executer, IntegrationNode)
            and executer.role is dispatcher.agents[INTEGRATION_LABEL]
        )
        assert not any(e.get("node") == CONTAINER_NODE for e in read_trace(ledger))


def test_a_role_nodes_without_a_dispatcher_runs_in_process_and_records_it(tmp_path: Path) -> None:
    settings = _settings(tmp_path, contained=True, implement=True)
    ledger = new_run(settings, "fallback")
    roles = _roles(executer=True, dispatcher=None)
    graph = build_graph(roles, ledger, settings)
    assert graph.nodes["business"].executor is roles.business
    assert isinstance(graph.nodes["architect_design"].executor, SegmentedAuthor)
    assert graph.nodes["integration"].executor.role is roles.integration
    events = [e for e in read_trace(ledger) if e.get("node") == CONTAINER_NODE]
    assert len(events) == 1 and events[0]["phase"] == PHASE_IN_PROCESS
    assert "no dispatcher" in events[0]["why"]


def _requirement_set() -> RequirementSet:
    return RequirementSet(
        status="validated",
        blocked_reason=None,
        requirements=[
            Requirement(
                id="R1",
                statement="WHEN a booking is made THE system SHALL count it.",
                input="a booking",
                logic="the rule",
                measurable_output="a count",
                acceptance_criteria=["R1.1 the count grows"],
                existing_surfaces=[],
                assumption=None,
            )
        ],
        markdown="Planners need one count.",
        guidance=GUIDANCE,
    )


class FakeContained:
    contained = True

    def __init__(self, result: Any = None, *, raises: Exception | None = None) -> None:
        self.result = result
        self.raises = raises
        self.calls: list[Any] = []
        self.event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 5, "outputTokens": 3, "totalTokens": 8}
        )

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        self.calls.append(task)
        if self.raises:
            raise self.raises
        return self.result


def test_a_contained_role_returns_the_artifact_as_the_nodes_payload_and_raises_on_failure(
    tmp_path: Path,
) -> None:
    from autonomous_agent.dispatcher import _result_with

    settings = _settings(tmp_path, contained=True)
    ledger = new_run(settings, "node")
    artifact = _requirement_set()
    agent = FakeContained(_result_with(artifact))
    node = build_contained_role(agent, "business", ledger)
    result = asyncio.run(node.invoke_async("Write the requirements."))
    assert payload_of(result.results["business"]) == artifact.model_dump_json()
    assert (
        result.accumulated_usage["inputTokens"] == 5
        and result.accumulated_usage["outputTokens"] == 3
    )
    assert agent.calls == ["Write the requirements."]
    # The hand-off document is written on the host when the node names one.
    architect = build_contained_role(
        FakeContained(_result_with(artifact)),
        "architect_design",
        ledger,
        filename=BUSINESS_TO_SA,
        prompt_file=ARCHITECT_PROMPT_FILE,
    )
    asyncio.run(architect.invoke_async("Design it."))
    roots = (Path(ledger["run_dir"]), Path(ledger["artifacts_dir"]))
    written = [p for root in roots for p in root.rglob("*") if p.name == BUSINESS_TO_SA]
    assert (
        written
    ), f"{BUSINESS_TO_SA} written by record_node_input where the in-process recorder does"
    # A failed container is the node's existing failure: the exception propagates (pipeline_error).
    failing = build_contained_role(
        FakeContained(raises=ContainerFailed("business (aa-x): the container exited 1")),
        "business",
        ledger,
    )
    with pytest.raises(ContainerFailed, match="exited 1"):
        asyncio.run(failing.invoke_async("x"))
    # Prose instead of an artifact is handed on as the message text, the gate's parser's second chance.
    from autonomous_agent.nodes.base import _agent_result

    prose = build_contained_role(
        FakeContained(_agent_result('{"status": "blocked"}')), "business", ledger
    )
    result = asyncio.run(prose.invoke_async("x"))
    assert payload_of(result.results["business"]) == '{"status": "blocked"}'


def test_build_roles_attaches_a_dispatcher_only_when_contained_and_rooted(tmp_path: Path) -> None:
    settings = _settings(tmp_path, contained=True, implement=True)
    ledger = new_run(settings, "roles")
    # Implementing, no host sandbox, nothing waived: the in-process build refuses (SandboxRequired);
    # the contained build does not, because the Executer's shell runs inside its own image.
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger)
    assert isinstance(roles.dispatcher, ContainerDispatcher)
    assert roles.dispatcher.run_id == "roles" and roles.integration is not None
    assert isinstance(roles.dispatcher.role_agent("business"), ContainedAgent)
    # Off: no dispatcher. On without a ledger (the dry run): no dispatcher either.
    off = build_roles(
        dataclasses.replace(settings, contained_roles=False, implement_code=False),
        lorekeeper_tools=[],
        ledger=ledger,
    )
    assert off.dispatcher is None
    dry = build_roles(
        dataclasses.replace(settings, implement_code=False),
        lorekeeper_tools=[],
        ledger=None,
        require_sandbox=False,
    )
    assert dry.dispatcher is None
    # An injected dispatcher is kept.
    given = FakeDispatcher()
    kept = build_roles(settings, lorekeeper_tools=[], ledger=ledger, dispatcher=given)
    assert kept.dispatcher is given


def test_the_cli_refuses_missing_images_before_spend_and_sweeps_at_the_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    on = _settings(tmp_path, contained=True, implement=True)
    asked: list[list[str]] = []

    def missing(argv: list[str]) -> int:
        asked.append(argv)
        return 0 if argv[-1].startswith("aa-business") else 1

    with pytest.raises(ImagesMissing) as info:
        images_preflight(on, runtime="docker", runner=missing)
    assert info.value.missing == (
        "aa-architect:2026-09",
        "aa-developer:2026-09",
    )
    assert isinstance(info.value, ValueError), "exit 2 through main's existing row"
    # Three images on every contained run - the integration pass and the preflight run in the
    # developer image, so an implementing run asks for nothing more than a plan-only one.
    assert len(asked) == 3
    assert images_preflight(
        dataclasses.replace(on, implement_code=False), runtime="docker", runner=lambda a: 0
    ) == [
        "aa-business:2026-09",
        "aa-architect:2026-09",
        "aa-developer:2026-09",
    ]
    assert (
        images_preflight(
            dataclasses.replace(on, contained_roles=False), runtime="docker", runner=lambda a: 1
        )
        == []
    )
    monkeypatch.setattr(cli, "find_container_runtime", lambda: None)
    with pytest.raises(ValueError, match="AA_CONTAINED_ROLES=false"):
        images_preflight(on, runner=lambda a: 0)
    # The sweep is the run's last act and never raises.
    dispatcher = FakeDispatcher()
    assert (
        sweep_containers(SimpleNamespace(dispatcher=dispatcher)) == ["abc"]
        and dispatcher.swept == 1
    )
    assert sweep_containers(SimpleNamespace(dispatcher=None)) == []
    assert "swept 1 agent container" in capsys.readouterr().err
    # Contained: the host creates no run container and says once that the sandbox settings are ignored.
    ledger = new_run(on, "cli")
    with_image = dataclasses.replace(on, sandbox_image="maven:3.9.9-amazoncorretto-21")
    with cli._run_sandbox(with_image, ledger) as sandbox:
        assert sandbox is None
    assert CONTAINED_SANDBOX_IGNORED in capsys.readouterr().err
    with cli._run_sandbox(dataclasses.replace(on, implement_code=False), ledger) as sandbox:
        assert sandbox is None
    assert (
        capsys.readouterr().err == ""
    ), "a plan-only run says nothing: there was never a container"

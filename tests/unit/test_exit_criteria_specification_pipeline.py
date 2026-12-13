"""Summary test of the specification pipeline (graph and gates).

One test, one claim: the plan-only
graph's node ids are exactly the eight expected, the graph is acyclic, the implementing graph
adds exactly `executer`, and for a validated, a blocked and an unreadable payload exactly one
`req_gate` predicate answers true. The detailed mechanics live in `tests/unit/test_graph_shape.py`
and `tests/unit/test_edge_conditions.py`; this file holds only the summary claim.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.multiagent.base import NodeResult, Status

from autonomous_agent.config import Settings
from autonomous_agent.contracts import GuidanceRecord, Requirement, RequirementSet
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.base import FunctionNode, node_result
from autonomous_agent.nodes.req_gate import (
    requirements_blocked,
    requirements_unreadable,
    requirements_validated,
)

PLAN_ONLY_NODES = {
    "business",
    "req_gate",
    "architect_design",
    "design_gate",
    "developer",
    "task_gate",
    "run_report",
    "escalate",
}


def _settings(tmp_path: Path, *, implement_code: bool) -> Settings:
    """Both configuration sources pinned: `implement_code` is the subject of the shape check."""
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "1" if implement_code else "0",
            "AA_FAN_OUT_DEVELOPERS": "0",
        }
    )


def _stub(name: str) -> FunctionNode:
    return FunctionNode(lambda task, state: {"node": name}, name=name)


def _graph(tmp_path: Path, *, implement_code: bool) -> Any:
    settings = _settings(tmp_path, implement_code=implement_code)
    roles = RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=_stub("executer") if implement_code else None,
        developer_factory=None,
    )
    return build_graph(roles, new_run(settings, f"exit-criteria-{int(implement_code)}"), settings)


def _is_acyclic(graph: Any) -> bool:
    successors: dict[str, list[str]] = {node_id: [] for node_id in graph.nodes}
    for edge in graph.edges:
        successors[edge.from_node.node_id].append(edge.to_node.node_id)
    state: dict[str, int] = {}  # 1 = on the current path, 2 = finished

    def walk(node_id: str) -> bool:
        if state.get(node_id) == 2:
            return True
        if state.get(node_id) == 1:
            return False
        state[node_id] = 1
        if not all(walk(target) for target in successors[node_id]):
            return False
        state[node_id] = 2
        return True

    return all(walk(node_id) for node_id in graph.nodes)


def _req_gate_state(payload: Any) -> SimpleNamespace:
    """The exact result shape the Graph stores for the `req_gate` node."""
    inner = node_result("req_gate", payload)
    return SimpleNamespace(results={"req_gate": NodeResult(result=inner, status=Status.COMPLETED)})


def _validated_payload() -> dict[str, Any]:
    return RequirementSet(
        status="validated",
        requirements=[
            Requirement(
                id="R1",
                statement="surface cross-company reach",
                input="campaign id",
                logic="join the three reach tables",
                measurable_output="deduplicated reach count",
                acceptance_criteria=["a known campaign returns a non-zero count"],
            )
        ],
        markdown="# Requirements\n\n1. Reach\n",
        guidance=GuidanceRecord(
            queries=["requirement templates"],
            fallback_used=True,
            fallback_file="autonomous_agent/guidance/steering/product-requirements-guidelines.md",
            summary="no organisational guidance was indexed; followed the checked-in guidelines",
        ),
    ).model_dump()


def _blocked_payload() -> dict[str, Any]:
    return RequirementSet(
        status="blocked", blocked_reason="the prompt asks for two incompatible outputs"
    ).model_dump()


def test_exit_criteria_specification_pipeline_shape_and_gates(tmp_path: Path) -> None:
    """Node set, acyclicity, the Executer delta, and `req_gate` exclusivity."""
    plan_only = _graph(tmp_path, implement_code=False)
    implementing = _graph(tmp_path, implement_code=True)

    # 1. The plan-only graph has exactly one node per role plus the two terminals and three gates.
    assert set(plan_only.nodes) == PLAN_ONLY_NODES, sorted(plan_only.nodes)

    # 2. Both shapes are acyclic — the structural guarantee that each stage runs at most once.
    assert _is_acyclic(plan_only), "the plan-only graph has a cycle"
    assert _is_acyclic(implementing), "the implementing graph has a cycle"

    # 3. Implementing adds exactly the Executer and nothing else.
    assert set(implementing.nodes) - set(plan_only.nodes) == {"integration"}
    assert set(plan_only.nodes) - set(implementing.nodes) == set()

    # 4. For each of the three payload kinds exactly one `req_gate` predicate is true.
    kwargs: dict[str, Any] = {"invocation_state": {}}
    for label, payload in (
        ("validated", _validated_payload()),
        ("blocked", _blocked_payload()),
        ("unreadable", "I wrote the requirements, trust me."),
    ):
        state = _req_gate_state(payload)
        answers = [
            requirements_validated(state, **kwargs),
            requirements_blocked(state, **kwargs),
            requirements_unreadable(state, **kwargs),
        ]
        assert sum(answers) == 1, (label, answers)
    assert requirements_validated(_req_gate_state(_validated_payload()), **kwargs)
    assert requirements_blocked(_req_gate_state(_blocked_payload()), **kwargs)
    assert requirements_unreadable(_req_gate_state("prose"), **kwargs)

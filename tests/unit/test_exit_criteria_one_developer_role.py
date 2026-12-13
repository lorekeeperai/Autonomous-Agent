"""One Developer role — stories, then integration — end to end.

`build_roles` on
an implementing run yields no `executer` and an `integration` Agent labelled `developer[integration]` holding
both sandbox tools with `IntegrationReport` as its output; a story child's allowed tools include `sandbox_shell`,
its guard refuses `mvn test` and an out-of-scope `-pl` softly and admits the in-scope form; the locked sandbox
serialises two fake builds and records `waited_s`; the preflight label is `developer[test_preflight]`;
`verification` round-trips through `assemble_plan` and renders in `tasks.md`; the graph's node set is the
plan-only set plus `integration`; four Dockerfiles and a `build.sh` that names no executer image;
`usage_by_role` yields the three keys; the three docs and `.sdd/DESIGN.md` carry the dated bracket.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent import graph as graph_module
from autonomous_agent.config import DEFAULT_ROLE_IMAGES, INTEGRATION_LABEL, ROLE_TIERS
from autonomous_agent.contracts import IntegrationReport
from autonomous_agent.nodes.integration import INTEGRATION_NODE, IntegrationNode
from autonomous_agent.nodes.test_preflight import TEST_PREFLIGHT_LABEL
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import ROLE_OUTPUT_MODELS, SANDBOX_TOOLS, build_roles
from tests.unit import test_build_lock, test_maven_scope_guard, test_verification_record
from tests.unit.test_roles import _docker_sandbox, _guardrail_of, _refuse_to_build_a_container, _run

ROOT = Path(__file__).resolve().parents[2]
DOCS = ("README.md", "docs/architecture.md", "docs/gotchas.md")


def test_exit_criteria_one_developer_role(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # (1) no Executer role; the integration pass is the Developer construction.
    assert "executer" not in ROLE_TIERS and "executer" not in ROLE_OUTPUT_MODELS
    assert "executer" not in DEFAULT_ROLE_IMAGES
    settings, ledger = _run(tmp_path, implement_code=True)
    monkeypatch.setattr(factory, "build_sandbox", _refuse_to_build_a_container)
    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, sandbox=_docker_sandbox())
    assert not hasattr(roles, "executer")
    integration = roles.integration
    assert integration is not None and integration.name == INTEGRATION_LABEL
    assert set(SANDBOX_TOOLS) <= set(integration.tool_names)
    assert integration._default_structured_output_model is IntegrationReport
    # (2) a story child holds the shell; its guard refuses `mvn test` and an out-of-scope `-pl` softly.
    child = roles.developer_factory("S-1", writes_under=["ts-contacts-service/src"])
    guard = _guardrail_of(child)
    assert "sandbox_shell" in guard.allowed_tools and guard.soft is True
    for refused in ("mvn test", "mvn -o -q -pl ts-other-service test"):
        with pytest.raises(Exception, match="role developer"):
            guard.check_call("sandbox_shell", {"command": refused})
    allowed = "mvn -o -q -pl ts-contacts-service -am test"
    assert guard.check_call("sandbox_shell", {"command": allowed}) == {"command": allowed}
    # (3) the build lock serialises two fake builds and records the wait.
    (tmp_path / "lock").mkdir()
    (tmp_path / "verification").mkdir()
    test_build_lock.test_two_concurrent_builds_are_serialised_and_the_wait_is_recorded(
        tmp_path / "lock"
    )
    test_maven_scope_guard.test_an_unrestricted_scope_allows_the_whole_tree_and_an_undeclared_one_requires_pl()
    # (4) the preflight is a Developer instance.
    assert TEST_PREFLIGHT_LABEL == "developer[test_preflight]"
    assert (
        roles.test_preflight is not None and roles.test_preflight.agent.name == TEST_PREFLIGHT_LABEL
    )
    # (5) verification round-trips and renders.
    test_verification_record.test_the_sketchs_verification_is_copied_into_the_assembled_plan()
    test_verification_record.test_tasks_md_and_status_md_render_the_verification(
        tmp_path / "verification"
    )
    # (6) the graph: the plan-only node set plus `integration`, one pass, the same edges.
    graph = graph_module.build_graph(roles, ledger, settings)
    plan_settings, plan_ledger = _run(tmp_path / "plan", implement_code=False)
    plan_roles = build_roles(
        plan_settings, lorekeeper_tools=[], ledger=plan_ledger, require_sandbox=False
    )
    plan_graph = graph_module.build_graph(plan_roles, plan_ledger, plan_settings)
    assert set(graph.nodes) - set(plan_graph.nodes) == {INTEGRATION_NODE}
    assert isinstance(graph.nodes[INTEGRATION_NODE].executor, IntegrationNode)
    edges = {(e.from_node.node_id, e.to_node.node_id) for e in graph.edges}
    assert ("task_gate", INTEGRATION_NODE) in edges and (INTEGRATION_NODE, "run_report") in edges
    assert "executer" not in graph.nodes
    # (7) four Dockerfiles; build.sh names no executer image.
    images = ROOT / "autonomous_agent" / "images"
    assert sorted(p.name for p in images.glob("*.Dockerfile")) == [
        "architect.Dockerfile",
        "base.Dockerfile",
        "business.Dockerfile",
        "developer.Dockerfile",
    ]
    build = "\n".join(
        line
        for line in (images / "build.sh").read_text(encoding="utf-8").splitlines()
        if not line.lstrip().startswith("#")
    )
    assert "executer" not in build
    # (8) the harness's by_role names the three keys.
    from types import SimpleNamespace

    from autonomous_agent.harness.accounting import usage_by_role

    result = SimpleNamespace(
        results={
            "developer": SimpleNamespace(accumulated_usage={"inputTokens": 10}),
            INTEGRATION_NODE: SimpleNamespace(accumulated_usage={"inputTokens": 30}),
        }
    )
    by_role = usage_by_role(result, harvest={TEST_PREFLIGHT_LABEL: {"inputTokens": 5}})
    assert set(by_role) == {"developer", INTEGRATION_LABEL, TEST_PREFLIGHT_LABEL}
    # (9) the three docs and `.sdd/DESIGN.md` name the feature.
    for rel in DOCS:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "One Developer role" in text, rel
    design = (ROOT / ".sdd" / "DESIGN.md").read_text(encoding="utf-8")
    assert "## Feature: One Developer role — stories, then integration" in design

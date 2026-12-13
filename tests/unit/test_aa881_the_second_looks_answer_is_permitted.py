"""The second look's answer is the Architect's own output.

The one call to the design role after the detail calls (`nodes/reach_reask.py`) is answered with
its own model. A structured output arrives as an injected tool named after its model, and the
role's `Guardrail` admits tools by name, so the model must be registered for the role. These meet
the `Guardrail` the product installs - through `build_roles` (in process) and through
`agent_main` (what a role container and a hosted session run) - and sweep every model a
`nodes/*.py` module forces on a call.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from autonomous_agent import agent_main
from autonomous_agent.agent_protocol import KIND_ROLE, AgentSpec
from autonomous_agent.nodes import reach_reask, segments
from autonomous_agent.nodes.reach_reask import ReachAnswer
from autonomous_agent.nodes.segments import DESIGN_SEGMENTS, PLAN_SEGMENTS, segment_output_models
from autonomous_agent.roles.factory import ROLE_OUTPUT_MODELS
from tests.unit.test_roles import Built, _build, _guardrail_of

NODES = Path(segments.__file__).parent

#: An answer that quotes a path: a role's artifact is not a filesystem access.
ANSWER_NAMING_A_PATH: dict[str, Any] = {
    "stories": [],
    "decisions": [
        {"part": "part-a", "answer": "not_needed", "reason": "reads /etc/passwd, never writes"}
    ],
}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """The implementing shape, built once: these tests only read the guardrails it installed."""
    return _build(tmp_path_factory.mktemp("aa881"), implement_code=True)


def _forced_models() -> dict[str, set[type[BaseModel]]]:
    """Every output model a `nodes/*.py` module passes to a forcing call (`_call`'s third
    argument), by role key. A class named in place, or assigned to the local that is passed, is
    the design role's; `<spec>.sketch_model` / `.details_model` are both specs' models."""
    found: dict[str, set[type[BaseModel]]] = {
        DESIGN_SEGMENTS.role: set(),
        PLAN_SEGMENTS.role: set(),
    }
    for path in sorted(NODES.glob("*.py")):
        module = importlib.import_module(f"autonomous_agent.nodes.{path.stem}")
        tree = ast.parse(path.read_text())
        for scope in ast.walk(tree):
            if not isinstance(scope, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            calls = [
                n
                for n in ast.walk(scope)
                if isinstance(n, ast.Call)
                and getattr(n.func, "attr", getattr(n.func, "id", "")) == "_call"
                and len(n.args) >= 3
            ]
            for call in calls:
                arg = call.args[2]
                if isinstance(arg, ast.Attribute) and arg.attr in ("sketch_model", "details_model"):
                    for spec in (DESIGN_SEGMENTS, PLAN_SEGMENTS):
                        found[spec.role].add(getattr(spec, arg.attr))
                    continue
                if not isinstance(arg, ast.Name):
                    continue
                names = {arg.id}
                for node in ast.walk(scope):  # the local's assignments: `model = A if x else B`
                    if not isinstance(node, ast.Assign | ast.AnnAssign) or node.value is None:
                        continue
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    if any(isinstance(t, ast.Name) and t.id == arg.id for t in targets):
                        names |= {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
                for name in names:
                    value = getattr(module, name, None)
                    if isinstance(value, type) and issubclass(value, BaseModel):
                        found[DESIGN_SEGMENTS.role].add(value)
    return found


def test_the_answer_is_registered_among_the_design_roles_output_models() -> None:
    assert ReachAnswer in segment_output_models("architect_design")
    assert ReachAnswer not in segment_output_models("developer")
    assert segment_output_models("business") == ()


def test_the_real_guard_of_the_design_role_permits_the_answer(built: Built) -> None:
    """In process: the `Guardrail` `build_roles` installs on the Architect, and on a detail
    segment's Architect, admits the tool by name and does not path-check its payload."""
    for agent in (built.roles.architect_design, built.roles.architect_segment_factory(1)):
        guard = _guardrail_of(agent)
        guard.check_tool_name("ReachAnswer")  # must not raise
        assert guard.check_call("ReachAnswer", ANSWER_NAMING_A_PATH) == ANSWER_NAMING_A_PATH
        assert "ReachAnswer" in guard.output_tools


def test_the_guard_of_a_role_container_and_a_hosted_session_permits_it(built: Built) -> None:
    """A role container and a hosted session build the role through `agent_main` with the product's
    own `build_roles`; the agent they run carries a guard that admits the tool."""
    spec = AgentSpec(kind=KIND_ROLE, role="architect_design", label="architect_design")
    agent, factory = agent_main.build_agent_and_factory(spec, built.settings, [], built.ledger)
    assert factory is not None
    for one in (agent, factory(2)):
        _guardrail_of(one).check_tool_name("ReachAnswer")
    assert agent_main._expected_model(spec) is ROLE_OUTPUT_MODELS["architect_design"]


def test_no_other_role_gains_the_answer(built: Built) -> None:
    from autonomous_agent.guardrails.hooks import GuardrailViolation

    for agent in (built.roles.business, built.roles.developer, built.roles.integration):
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(agent).check_tool_name("ReachAnswer")


def test_every_model_a_node_forces_on_a_call_is_permitted_for_its_role(built: Built) -> None:
    """The sweep: whatever model a `nodes/*.py` module hands to a forcing call is an output tool of
    the role it is asked of."""
    found = _forced_models()
    design = found[DESIGN_SEGMENTS.role]
    assert ReachAnswer in design, "the sweep sees the second look's call"
    assert {DESIGN_SEGMENTS.sketch_model, DESIGN_SEGMENTS.details_model} <= design
    assert len(design) >= 5, sorted(m.__name__ for m in design)  # + the two lone re-ask answers
    guards = {
        DESIGN_SEGMENTS.role: _guardrail_of(built.roles.architect_design),
        PLAN_SEGMENTS.role: _guardrail_of(built.roles.developer),
    }
    refused = [
        (role, model.__name__)
        for role, models in found.items()
        for model in models
        if model.__name__ not in guards[role].allowed_tools
    ]
    assert refused == []


def test_the_second_look_calls_as_a_detail_call_does() -> None:
    """The call goes through the engine's one forcing call (`segments._call`), on the agent the
    engine was handed - so the guard that admits the details model is the guard it meets."""
    source = Path(reach_reask.__file__).read_text()
    assert "seg._call(" in source and "invoke_async" not in source
    assert "structured_output_model" not in source

"""Segmented output tools — the jail admits every structured-output tool a role can be asked for.

The allowlist admits the name of every output model the segment engine forces per invocation
(`nodes/segments.py::_call` forces `DesignSketch` and then `StoryDetails`), not only the role's
*registered* output model (`Design`). These tests ask about every model the engine can force, against
the `Guardrail` objects `build_roles` really installs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.authoring import DescriptionRewrite, StoryFieldsRewrite
from autonomous_agent.config import SEGMENTED_ROLES
from autonomous_agent.contracts import Design
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.nodes.reach_reask import ReachAnswer
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    PLAN_SEGMENTS,
    SEGMENT_OUTPUT_MODELS,
    DesignSketch,
    PlanSketch,
    ScopeFollowup,
    StoryDetails,
    TaskDetails,
    segment_output_models,
)
from autonomous_agent.roles.factory import INTEGRATION_OUTPUT_MODEL, ROLE_OUTPUT_MODELS
from tests.unit.test_roles import Built, _build, _guardrail_of

#: The four names the segment engine forces per call.
SEGMENT_TOOL_NAMES = ("DesignSketch", "StoryDetails", "PlanSketch", "TaskDetails")

#: A structured-output payload that quotes a path: the jail must hand it back untouched, because a
#: role's artifact is not a filesystem access (the `RequirementSet` lesson in `hooks.py`).
PAYLOAD_NAMING_A_PATH: dict[str, Any] = {"markdown": "writes under /etc/passwd", "stories": []}


@pytest.fixture(scope="module")
def implementing(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """The four-role shape, built once: these tests only read the guardrails it installed."""
    return _build(tmp_path_factory.mktemp("segmented-output-tools"), implement_code=True)


def _segmented(built: Built) -> list[tuple[str, Any]]:
    roles = built.roles
    return [("architect_design", roles.architect_design), ("developer", roles.developer)]


def _not_segmented(built: Built) -> list[tuple[str, Any]]:
    roles = built.roles
    # The integration pass authors a report, not a segmented
    # document: `IntegrationReport` is its one output tool.
    return [("business", roles.business), ("integration", roles.integration)]


def test_segment_output_models_are_the_segment_specs_models() -> None:
    """One place names what a segmented role can be asked for, and it is the segment specs."""
    # And, for the design, the answer of a length re-ask made alone.
    assert segment_output_models("architect_design") == (
        DESIGN_SEGMENTS.sketch_model,
        DESIGN_SEGMENTS.details_model,
        DescriptionRewrite,
        StoryFieldsRewrite,  # the lone ask over identifier fields
        ReachAnswer,  # the one look at the finished design
        ScopeFollowup,  # the one ask after the scope rounds
    )
    assert segment_output_models("architect_design")[:2] == (DesignSketch, StoryDetails)
    assert segment_output_models("developer") == (
        PLAN_SEGMENTS.sketch_model,
        PLAN_SEGMENTS.details_model,
    )
    assert segment_output_models("developer") == (PlanSketch, TaskDetails)
    assert set(SEGMENT_OUTPUT_MODELS) == set(SEGMENTED_ROLES)
    for role in ROLE_OUTPUT_MODELS:
        if role not in SEGMENTED_ROLES:
            assert segment_output_models(role) == (), role
    assert segment_output_models("no-such-role") == ()


def test_every_segmented_role_may_emit_its_sketch_and_its_details(implementing: Built) -> None:
    """The real factory-built roles accept every output tool the engine forces."""
    for role_key, agent in _segmented(implementing):
        guard = _guardrail_of(agent)
        models = (ROLE_OUTPUT_MODELS[role_key], *segment_output_models(role_key))
        # The Architect's fourth is `DescriptionRewrite`; then `StoryFieldsRewrite`,
        # `ReachAnswer` and `ScopeFollowup`.
        assert len(models) == (7 if role_key == "architect_design" else 3), role_key
        for model in models:
            guard.check_tool_name(model.__name__)  # must not raise
            # The exemption from the path check travels with the name.
            assert guard.check_call(model.__name__, PAYLOAD_NAMING_A_PATH) == PAYLOAD_NAMING_A_PATH


def test_a_role_that_does_not_segment_gains_no_output_tool(implementing: Built) -> None:
    """The widening is per role: the Business Agent and the Executer still refuse the segment names."""
    for role_key, agent in _not_segmented(implementing):
        guard = _guardrail_of(agent)
        own = ROLE_OUTPUT_MODELS.get(role_key, INTEGRATION_OUTPUT_MODEL)
        guard.check_tool_name(own.__name__)  # its own
        for name in SEGMENT_TOOL_NAMES:
            with pytest.raises(GuardrailViolation, match="not permitted"):
                guard.check_tool_name(name)


def test_exit_criteria_segmented_output_tools(implementing: Built) -> None:
    """The segmented output tools end to end: accepted per role, never path-checked, refused elsewhere."""
    # (1) both segmented roles accept their three output tools and none of them is path-checked
    for role_key, agent in _segmented(implementing):
        guard = _guardrail_of(agent)
        for model in (ROLE_OUTPUT_MODELS[role_key], *segment_output_models(role_key)):
            guard.check_tool_name(model.__name__)
            assert guard.check_call(model.__name__, PAYLOAD_NAMING_A_PATH) == PAYLOAD_NAMING_A_PATH
    architect = _guardrail_of(implementing.roles.architect_design)
    developer = _guardrail_of(implementing.roles.developer)
    for name in ("Design", "DesignSketch", "StoryDetails"):
        architect.check_tool_name(name)
    for name in ("TaskPlan", "PlanSketch", "TaskDetails"):
        developer.check_tool_name(name)
    # (2) the roles that do not segment still refuse the sketch
    for _role_key, agent in _not_segmented(implementing):
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(agent).check_tool_name("DesignSketch")
    # (3) the mapping is exactly the two segment specs, and empty for every other role
    # (plus the design's lone length re-ask answer, `DescriptionRewrite`)
    assert segment_output_models("architect_design") == (
        DesignSketch,
        StoryDetails,
        DescriptionRewrite,
        StoryFieldsRewrite,
        ReachAnswer,
        ScopeFollowup,
    )
    assert segment_output_models("developer") == (PlanSketch, TaskDetails)
    assert [r for r in ROLE_OUTPUT_MODELS if segment_output_models(r)] == list(SEGMENTED_ROLES)
    # (4) the test discriminates: a jail built without the models refuses the sketch
    bare = Guardrail(role="architect", allowed_tools=set(), workspace=None, output_model=Design)
    bare.check_tool_name("Design")
    with pytest.raises(GuardrailViolation, match="not permitted for role architect"):
        bare.check_tool_name("DesignSketch")
    # (5) the docs say so
    guardrails_section = _architecture_guardrails_section()
    assert "sketch and details models" in guardrails_section


def _architecture_guardrails_section() -> str:
    text = (Path(__file__).resolve().parents[2] / "docs" / "architecture.md").read_text()
    start = text.index("**What bounds a role is not the same for every role.**")
    return text[start : start + 3000]

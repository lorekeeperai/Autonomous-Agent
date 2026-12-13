"""A `push` integration point's `api` that is not an identifier is refused once per story at the
detail call, like `emits`, and counted.

The design gate sets aside, before its consumers lookup, every entry that is prose
(`grounding/consumers.is_prose`): an `emits` entry, or the `api` of an integration point whose
direction is `push`. So


* the detail call refuses such an `api` once per story, with the field and the grammar named, by
  the gate's own rule - what the gate would search is never refused;
* the second answer is loaded as written (never a loop) and counted;
* the `segment`/`story_reask` event carries `field: api` and `api_not_identifiers`, and the
  `segment`/`emits_not_identifiers` event lists the story with `field: api`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from strands import Agent

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import DESCRIPTION_CAP_STATE, AuthoredStory, DescriptionCapState
from autonomous_agent.contracts import Design, UserStory
from autonomous_agent.grounding.consumers import is_prose, prose_entries
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SEGMENT_EMITS_NOT_IDENTIFIERS,
    SEGMENT_STORY_REASK,
    TRACE_NODE,
    StoryDetails,
    author_in_segments,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results
from tests.unit.test_segments import BLAST_RADIUS, GUIDANCE, design_sketch, story
from tests.unit.test_task_gate import _ledger

PROSE_API = "POST /orders/{id}/settle and GET /orders/{id}, both read by the reports screen"
ROUTE = "POST /orders/{id}/settle"
SIGNATURE = "OrderService.settle(Order order, String reason)"
EVIDENCE = "orders@main::OrderService.settle"


def _point(api: str, direction: str = "push") -> dict[str, Any]:
    return {
        "service": "orders",
        "api": api,
        "direction": direction,
        "evidence": EVIDENCE,
        "caller": "billing-service",
    }


def _one(ident: str, *points: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {**story(ident).model_dump(), "integration_points": list(points), **changes}


def _payload(*stories: dict[str, Any]) -> dict[str, Any]:
    return {"stories": list(stories)}


def _agent(model: ScriptedModel, led: Any) -> Agent:
    return Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )


def _refusals(model: ScriptedModel) -> list[str]:
    seen: list[str] = []
    for message in model.calls[-1]["messages"]:
        for result in _tool_results(message):
            if result.get("status") == "error":
                seen.append(" ".join(str(c.get("text")) for c in result["content"]))
    return seen


def _events(led: Any, phase: str) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e.get("node") == TRACE_NODE and e.get("phase") == phase]


def test_a_prose_api_on_a_push_point_is_refused_once() -> None:
    """The rule at the validator, no model: the first answer is refused with the story's field
    and the grammar named, the same answer sent again loads as written and is counted."""
    state = DescriptionCapState(order=["S1"])
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        answer = _payload(_one("S1", _point(PROSE_API)))
        with pytest.raises(ValidationError) as refused:
            StoryDetails.model_validate(answer)
        (error,) = refused.value.errors()
        assert error["loc"] == ("stories", 0, "integration_points")
        assert "`METHOD /path`" in error["msg"] and "not an identifier" in error["msg"]
        assert state.api_refused == ["S1"] and state.api_rejections == 1 and state.api_kept == []
        loaded = StoryDetails.model_validate(answer)
        assert loaded.stories[0].integration_points[0].api == PROSE_API
        assert state.api_refused == ["S1"] and state.api_rejections == 1, "never a second refusal"
        assert state.api_kept == [{"story": "S1", "entries": 1, "field": "api"}]
    finally:
        DESCRIPTION_CAP_STATE.reset(token)


def test_the_refusal_is_the_gates_rule() -> None:
    """What the gate would search is never refused; what it sets aside is."""
    design = Design(
        markdown="# d",
        stories=[
            UserStory(**_one("S1", _point(PROSE_API), _point(ROUTE), _point(SIGNATURE))),
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    assert prose_entries(design) == [(PROSE_API, "S1")]
    token = DESCRIPTION_CAP_STATE.set(DescriptionCapState())
    try:
        for api in (ROUTE, SIGNATURE, "OrderSettled", "topic:orders.settled", "x" * 120):
            assert not is_prose(api)
            AuthoredStory(**_one("S1", _point(api)))
        with pytest.raises(ValidationError, match="not an identifier"):
            AuthoredStory(**_one("S1", _point(PROSE_API)))
    finally:
        DESCRIPTION_CAP_STATE.reset(token)


def test_a_point_that_is_not_push_is_untouched() -> None:
    state = DescriptionCapState()
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        loaded = AuthoredStory(**_one("S1", _point(PROSE_API, "pull"), _point(ROUTE)))
        assert loaded.integration_points[0].api == PROSE_API
        assert state.api_refused == [] and state.api_kept == [] and state.api_rejections == 0
    finally:
        DESCRIPTION_CAP_STATE.reset(token)


def test_outside_a_segment_a_prose_api_is_refused_every_time() -> None:
    """No segment state, no count to bound: the plain refusal, as for `emits`."""
    assert DESCRIPTION_CAP_STATE.get() is None
    for _ in range(2):
        with pytest.raises(ValidationError, match="not an identifier"):
            AuthoredStory(**_one("S1", _point(PROSE_API)))
    # The artifact model loads every recorded design: nothing is refused there.
    assert UserStory(**_one("S1", _point(PROSE_API))).integration_points[0].api == PROSE_API


async def test_the_reask_is_taken_and_recorded_with_the_field(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            ("StoryDetails", _payload(_one("S1", _point(ROUTE)), _one("S2", _point(PROSE_API)))),
            # The refused `api` is asked again alone - one per point.
            ("StoryFieldsRewrite", {"apis": [ROUTE]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert [s.id for s in design.stories] == ["S1", "S2"]
    assert design.stories[1].integration_points[0].api == ROUTE
    assert len(model.calls) == 3 and not model.script
    assert _refusals(model) == [], "AA-825: nothing is refused inside the segment"
    (asked,) = model.calls[2]["messages"]
    said = " ".join(str(block.get("text")) for block in asked["content"])
    assert "Story S2" in said and PROSE_API in said and "`METHOD /path`" in said
    assert "S1" not in said
    (event,) = _events(led, SEGMENT_STORY_REASK)
    assert event["stories"] == [{"story": "S2", "field": "api", "taken": True, "alone": True}]
    assert event["taken"] == 1 and event["held"] == []
    assert event["api_not_identifiers"] == 0 and event["emits_not_identifiers"] == 0
    assert _events(led, SEGMENT_EMITS_NOT_IDENTIFIERS) == []


async def test_the_second_answer_is_loaded_as_written_and_counted(tmp_path: Path) -> None:
    kept = _payload(
        _one("S1", _point(PROSE_API), _point("first route then the second one"), _point(ROUTE))
    )
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", kept),
            # The lone answer writes the two refused points unchanged.
            ("StoryFieldsRewrite", {"apis": [PROSE_API, "first route then the second one"]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led
    )
    assert len(model.calls) == 3, "one re-ask, then the answer loads: never a loop"
    assert not model.script
    assert design.stories[0].integration_points[0].api == PROSE_API
    (event,) = _events(led, SEGMENT_STORY_REASK)
    assert event["stories"] == [{"story": "S1", "field": "api", "taken": False, "alone": True}]
    assert event["taken"] == 0
    assert event["api_not_identifiers"] == 2 and event["emits_not_identifiers"] == 0
    (listed,) = _events(led, SEGMENT_EMITS_NOT_IDENTIFIERS)
    assert listed["stories"] == [{"story": "S1", "entries": 2, "field": "api"}]
    assert listed["reasked"] == 1


async def test_a_story_refused_on_both_fields_is_asked_once(tmp_path: Path) -> None:
    """A sentence in `emits` and a prose `api` of one story are asked for in the same lone ask."""
    both = _payload(_one("S1", _point(PROSE_API), emits=["an event that says an order settled"]))
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", both),
            ("StoryFieldsRewrite", {"emits": ["OrderSettled"], "apis": [ROUTE]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    await author_in_segments(_agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(model.calls) == 3 and not model.script
    (asked,) = model.calls[2]["messages"]
    said = " ".join(str(block.get("text")) for block in asked["content"])
    assert "## `emits`" in said and "## The `api`" in said
    (event,) = _events(led, SEGMENT_STORY_REASK)
    assert event["stories"] == [
        {"story": "S1", "field": "emits", "taken": True, "alone": True},
        {"story": "S1", "field": "api", "taken": True, "alone": True},
    ]
    assert event["taken"] == 2

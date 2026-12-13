"""At the detail call an entry a story both emits and pushes to is counted once, and a story
refused on both fields is one re-ask.

The detail call refuses a story's `emits` and the `api` of its `push` integration points by one
rule, once per story and per field, and records what a later answer kept. The design gate counts an
entry the story writes in both fields once (`grounding/consumers.prose_entries`), and so does the
detail call:

* `not_identifiers` - on the `segment`/`story_reask` event, and `entries` on the
  `segment`/`emits_not_identifiers` event - is the count per story and per distinct entry, the
  gate's count for the same stories;
* `reasked` is the number of stories refused, on either event;
* the per-field rows and the per-field counters (`emits_not_identifiers`, `api_not_identifiers`)
  each count the entry in their own field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from strands import Agent

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.contracts import Design
from autonomous_agent.grounding.consumers import is_identifier, prose_entries
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SEGMENT_EMITS_NOT_IDENTIFIERS,
    SEGMENT_STORY_REASK,
    TRACE_NODE,
    author_in_segments,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

SHARED = "an event that says an order settled"
ONLY_EMITTED = "the table the settled orders are kept in"
ONLY_PUSHED = "first one route then the second one"
ROUTE = "POST /orders/{id}/settle"
EVIDENCE = "orders@main::OrderService.settle"


def _point(api: str) -> dict[str, Any]:
    return {"service": "orders", "api": api, "direction": "push", "evidence": EVIDENCE}


def _one(ident: str, *apis: str, emits: list[str]) -> dict[str, Any]:
    return {
        **story(ident).model_dump(),
        "integration_points": [_point(a) for a in apis],
        "emits": emits,
    }


def _agent(model: ScriptedModel, led: Any) -> Agent:
    return Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )


def _refusals(model: ScriptedModel) -> int:
    return sum(
        1
        for message in model.calls[-1]["messages"]
        for result in _tool_results(message)
        if result.get("status") == "error"
    )


def _lone_asks(model: ScriptedModel) -> int:
    """The calls that asked one story's refused fields again, alone."""
    return sum(1 for call in model.calls if "StoryFieldsRewrite" in call["tool_specs"])


def _as_written(one: dict[str, Any]) -> dict[str, Any]:
    """The lone answer of a model that writes a story's refused fields as it wrote them."""
    refused = [
        p["api"]
        for p in one["integration_points"]
        if p["direction"] == "push" and not is_identifier(p["api"])
    ]
    return {"emits": one["emits"], "apis": refused}


def _event(led: Any, phase: str) -> dict[str, Any]:
    (event,) = (
        e for e in read_trace(led) if e.get("node") == TRACE_NODE and e.get("phase") == phase
    )
    return dict(event)


async def _kept(tmp_path: Path, *stories: dict[str, Any]) -> tuple[Design, ScriptedModel, Any]:
    """A segment whose model writes each refused field again as it was: asked once per story,
    alone, then loaded as written."""
    answer = {"stories": list(stories)}
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch(*(s["id"] for s in stories)).model_dump()),
            ("StoryDetails", answer),
            *(("StoryFieldsRewrite", _as_written(s)) for s in stories),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=len(stories), ledger=led
    )
    assert not model.script and _refusals(model) == 0
    return design, model, led


async def test_an_entry_in_both_fields_of_a_story_counts_one(tmp_path: Path) -> None:
    design, model, led = await _kept(
        tmp_path, _one("S1", SHARED, ONLY_PUSHED, ROUTE, emits=[SHARED, ONLY_EMITTED])
    )
    assert _lone_asks(model) == 1
    event = _event(led, SEGMENT_STORY_REASK)
    # The per-field counters: the shared entry is in each.
    assert event["emits_not_identifiers"] == 2 and event["api_not_identifiers"] == 2
    # The total counts it once - what the design gate counts for the same story.
    assert event["not_identifiers"] == 3 == len(prose_entries(design))
    listed = _event(led, SEGMENT_EMITS_NOT_IDENTIFIERS)
    assert listed["entries"] == 3
    assert listed["stories"] == [
        {"story": "S1", "entries": 2},
        {"story": "S1", "entries": 2, "field": "api"},
    ]


async def test_a_story_refused_on_both_fields_adds_one_to_the_reask_count(tmp_path: Path) -> None:
    _, model, led = await _kept(tmp_path, _one("S1", SHARED, emits=[SHARED]))
    assert _lone_asks(model) == 1, "one lone ask named both fields"
    assert _event(led, SEGMENT_EMITS_NOT_IDENTIFIERS)["reasked"] == 1
    event = _event(led, SEGMENT_STORY_REASK)
    assert event["reasked"] == 1
    # The per-field rows of the event: one per story and field.
    assert event["stories"] == [
        {"story": "S1", "field": "emits", "taken": False, "alone": True},
        {"story": "S1", "field": "api", "taken": False, "alone": True},
    ]
    assert event["not_identifiers"] == 1


async def test_the_counts_are_per_story(tmp_path: Path) -> None:
    """The same entry in two stories is two entries, and two refused stories are two re-asks."""
    design, _, led = await _kept(
        tmp_path,
        _one("S1", SHARED, emits=[SHARED]),
        _one("S2", ROUTE, emits=[SHARED, SHARED]),
    )
    event = _event(led, SEGMENT_STORY_REASK)
    assert event["reasked"] == 2
    assert event["emits_not_identifiers"] == 3 and event["api_not_identifiers"] == 1
    assert event["not_identifiers"] == 2 == len(prose_entries(design))
    listed = _event(led, SEGMENT_EMITS_NOT_IDENTIFIERS)
    assert listed["reasked"] == 2 and listed["entries"] == 2


async def test_a_refused_answer_counts_nothing(tmp_path: Path) -> None:
    """A re-ask that is taken leaves no entry counted (what the first answer wrote is counted
    only if the lone answer keeps it)."""
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", SHARED, emits=[SHARED])]}),
            ("StoryFieldsRewrite", {"emits": ["OrderSettled"], "apis": [ROUTE]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    await author_in_segments(_agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    event = _event(led, SEGMENT_STORY_REASK)
    assert event["reasked"] == 1 and event["taken"] == 2
    assert event["not_identifiers"] == 0

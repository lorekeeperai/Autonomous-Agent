"""An identifier refusal is asked again with the story alone.

A `StoryDetails` answer refused on `emits` or on a `push` integration point's `api` is accepted
as written, and the refused field(s) are asked for again in a conversation of its own: the story's
id and title, the field as written, the refusal and the rule - the answer is the field(s), not the
story. A story refused on a field and over the cap is settled in one lone call that returns both.
A lone answer that still holds an entry that is not an identifier loads as written and is
recorded. A lone rewrite shorter than half the cap is recorded as `short`: a finding, not a
refusal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_SHORT_REWRITE_CHARS,
    StoryFieldsRewrite,
    over_cap_refusal,
)
from autonomous_agent.grounding.consumers import IDENTIFIER_GRAMMAR
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SEGMENT_EMITS_NOT_IDENTIFIERS,
    author_in_segments,
    lone_fields_prompt,
    segment_output_models,
)
from tests.unit.test_aa813_length_reask_alone import (
    LONG,
    OTHER,
    OVER,
    SENTENCE_AS_EMITS,
    SHORT,
    _agent,
    _described,
    _one,
    _reask_event,
    _text,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

PROSE_API = "settle wiring in the ledger module (unchanged path)"
PUSH = {
    "service": "reports",
    "api": PROSE_API,
    "direction": "push",
    "evidence": "",
    "caller": "billing-service",
}
PULL = {"service": "orders", "api": "a pull point is not read", "direction": "pull", "evidence": ""}


def _points(*points: dict[str, Any]) -> list[dict[str, Any]]:
    template = story("S1").model_dump()["integration_points"]
    base = template[0] if template else {}
    return [{**base, **p} for p in points]


async def _design(model: ScriptedModel, tmp_path: Path, size: int) -> tuple[Any, Any]:
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=size, ledger=led
    )
    return design, led


def test_the_fields_rewrite_is_an_output_tool_of_the_architect_only() -> None:
    assert StoryFieldsRewrite in segment_output_models("architect_design")
    assert StoryFieldsRewrite not in segment_output_models("developer")
    properties = StoryFieldsRewrite.model_json_schema()["properties"]
    assert set(properties) == {"description", "emits", "apis"}, "the fields, not the story"


def test_the_lone_prompt_holds_the_refused_field_the_refusal_and_the_rule() -> None:
    item = story("S1").model_copy(update={"emits": ["OrderSettled", SENTENCE_AS_EMITS]})
    refusal = "1 entry is not an identifier: write each as the code spells it"
    prompt = lone_fields_prompt(
        item, None, {"emits": {"entries": [SENTENCE_AS_EMITS], "refusal": refusal}}
    )
    assert "S1" in prompt and item.title in prompt
    assert SENTENCE_AS_EMITS in prompt and "OrderSettled" in prompt, "the field as written"
    assert refusal in prompt, "the refusal text"
    assert IDENTIFIER_GRAMMAR in prompt, "what the field must satisfy"
    assert "`emits`" in prompt and "`apis`" not in prompt, "only what was refused is asked for"
    assert "Segment " not in prompt and "Overview" not in prompt


async def test_an_emits_refusal_is_asked_again_with_the_story_alone(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {
                    "stories": [
                        _one("S1", emits=["OrderSettled", SENTENCE_AS_EMITS]),
                        _one("S2", description=OTHER),
                    ]
                },
            ),
            ("StoryFieldsRewrite", {"emits": ["OrderSettled", "orders.settled"]}),
        ]
    )
    design, led = await _design(model, tmp_path, 2)
    assert design.stories[0].emits == ["OrderSettled", "orders.settled"]
    assert design.stories[1].description == OTHER
    assert not model.script and len(model.calls) == 3, "one detail answer, one lone ask"

    detail, alone = model.calls[1], model.calls[2]
    assert "StoryFieldsRewrite" in alone["tool_specs"] and "StoryDetails" not in alone["tool_specs"]
    assert len(alone["messages"]) == 1, "a conversation of its own: one user message"
    asked = _text(alone["messages"])
    assert SENTENCE_AS_EMITS in asked and "not an identifier" in asked
    assert OTHER not in asked, "not the other stories of the segment"
    assert _text(detail["messages"][:1]) not in asked, "not the segment's prompt"
    assert not any(_tool_results(m) for m in alone["messages"]), "no refused answer replayed"

    event = _reask_event(led)
    assert event["stories"] == [{"story": "S1", "field": "emits", "taken": True, "alone": True}]
    (row,) = event["alone"]
    assert row["story"] == "S1" and row["fields"] == ["emits"]
    assert row["not_identifiers"] == 1 and row["left"] == 0 and row["taken"] is True
    assert row["request_tokens"] == 1_000 and row["output_tokens"] == 500
    assert row["elapsed_s"] >= 0 and "refusal" in row and "not an identifier" in row["refusal"]
    assert event["reasked"] == 1 and event["emits_not_identifiers"] == 0
    assert not [e for e in read_trace(led) if e.get("phase") == SEGMENT_EMITS_NOT_IDENTIFIERS]


async def test_a_push_api_refusal_is_asked_alone_and_answered_per_point(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", integration_points=_points(PULL, PUSH))]}),
            ("StoryFieldsRewrite", {"apis": ["Ledger.settle(order)"]}),
        ]
    )
    design, led = await _design(model, tmp_path, 1)
    pull, push = design.stories[0].integration_points
    assert push.api == "Ledger.settle(order)" and push.service == "reports"
    assert pull.api == PULL["api"], "a point that was not refused is not touched"
    assert len(model.calls) == 3
    asked = _text(model.calls[2]["messages"])
    assert PROSE_API in asked and "reports" in asked and PULL["api"] not in asked
    event = _reask_event(led)
    assert event["stories"] == [{"story": "S1", "field": "api", "taken": True, "alone": True}]
    (row,) = event["alone"]
    assert row["fields"] == ["api"] and row["left"] == 0 and row["taken"] is True


async def test_a_field_and_the_cap_refused_on_one_story_cost_one_lone_call(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=LONG, emits=[SENTENCE_AS_EMITS])]},
            ),
            ("StoryFieldsRewrite", {"description": SHORT, "emits": ["OrderSettled"]}),
        ]
    )
    design, led = await _design(model, tmp_path, 1)
    (written,) = design.stories
    assert written.description == SHORT and written.emits == ["OrderSettled"]
    assert not model.script and len(model.calls) == 3, "both refusals: one call"
    asked = _text(model.calls[2]["messages"])
    assert LONG in asked and over_cap_refusal(len(LONG)) in asked and SENTENCE_AS_EMITS in asked
    event = _reask_event(led)
    assert {(s["story"], s["field"], s["taken"], s.get("alone")) for s in event["stories"]} == {
        ("S1", "description", True, True),
        ("S1", "emits", True, True),
    }
    (row,) = event["alone"]
    assert row["fields"] == ["description", "emits"]
    assert row["chars"] == len(LONG) and row["over"] == OVER and row["to"] == len(SHORT)
    assert row["taken"] is True and event["reasked"] == 1


async def test_a_lone_answer_still_not_an_identifier_loads_and_is_recorded(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", emits=[SENTENCE_AS_EMITS])]}),
            ("StoryFieldsRewrite", {"emits": [SENTENCE_AS_EMITS]}),
        ]
    )
    design, led = await _design(model, tmp_path, 1)
    assert design.stories[0].emits == [SENTENCE_AS_EMITS], "nothing is lost"
    assert len(model.calls) == 3, "no second ask: the design gate sets the entry aside"
    event = _reask_event(led)
    assert event["stories"] == [{"story": "S1", "field": "emits", "taken": False, "alone": True}]
    assert event["emits_not_identifiers"] == 1 and event["not_identifiers"] == 1
    (row,) = event["alone"]
    assert row["left"] == 1 and row["taken"] is False
    (kept,) = [e for e in read_trace(led) if e.get("phase") == SEGMENT_EMITS_NOT_IDENTIFIERS]
    assert kept["stories"] == [{"story": "S1", "entries": 1}] and kept["reasked"] == 1


async def test_a_lone_ask_that_fails_keeps_the_field_and_says_why(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", integration_points=_points(PUSH))]}),
            ("NoSuchTool", {}),
            ("NoSuchTool", {}),
            ("NoSuchTool", {}),
        ]
    )
    design, led = await _design(model, tmp_path, 1)
    assert design.stories[0].integration_points[0].api == PROSE_API
    event = _reask_event(led)
    (row,) = event["alone"]
    assert row["taken"] is False and row["why"] and row["left"] == 1
    assert event["stories"] == [{"story": "S1", "field": "api", "taken": False, "alone": True}]
    assert event["api_not_identifiers"] == 1


async def test_an_answer_with_the_wrong_number_of_apis_changes_nothing(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", integration_points=_points(PUSH))]}),
            ("StoryFieldsRewrite", {"apis": ["Ledger.settle(order)", "Ledger.undo(order)"]}),
        ]
    )
    design, led = await _design(model, tmp_path, 1)
    assert design.stories[0].integration_points[0].api == PROSE_API
    (row,) = _reask_event(led)["alone"]
    assert row["taken"] is False and row["left"] == 1 and "2" in row["why"]


async def test_a_rewrite_under_half_the_cap_is_recorded_as_short(tmp_path: Path) -> None:
    assert DESCRIPTION_SHORT_REWRITE_CHARS == DESCRIPTION_MAX_CHARS // 2
    fitting = _described(DESCRIPTION_MAX_CHARS - 200)
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=LONG), _one("S2", description=LONG)]},
            ),
            ("DescriptionRewrite", {"description": SHORT}),
            ("DescriptionRewrite", {"description": fitting}),
        ]
    )
    design, led = await _design(model, tmp_path, 2)
    assert [s.description for s in design.stories] == [SHORT, fitting], "a finding: both taken"
    first, second = _reask_event(led)["alone"]
    assert first["short"] is True and first["taken"] is True and first["to"] == len(SHORT)
    assert second["short"] is False and second["taken"] is True

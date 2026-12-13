"""A length re-ask is made with the refused story alone.

The detail answer is accepted with the over-cap description held aside, and the description is
asked for again in a conversation of its own: the story's id and title, its text, the cap, the
overage and what to keep - not the other stories of the segment, not the sketch, not the
segment's tool history. The role's system prompt and tool definitions still travel (they are the
Agent's, and are read from the prompt cache). The `story_reask` event says the re-ask was made
alone, and its request size.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from strands import Agent

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_OVERAGE_ACCEPTED_CHARS,
    DescriptionRewrite,
    over_cap_refusal,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SEGMENT_STORY_REASK,
    TRACE_NODE,
    author_in_segments,
    lone_reask_prompt,
    segment_output_models,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

SENTENCE = "The ledger module exports `settle(order)` and raises `E_DUPLICATE` on a repeat. "
OVER = DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 60
SHORT = "Edit `Ledger.java`; export `settle(order)`; raise `E_DUPLICATE` on a repeat."
OTHER = "Edit `Report.java`; export `summary(day)` for the reports page."
SENTENCE_AS_EMITS = "an event telling the reports module that an order settled"


def _described(chars: int) -> str:
    """Whole sentences, then a last one padded so the text is exactly `chars` long."""
    body = SENTENCE * (chars // len(SENTENCE) - 1)
    return body + "It keeps " + "x" * (chars - len(body) - 10) + "."


LONG = _described(DESCRIPTION_MAX_CHARS + OVER)


def _one(ident: str, **changes: Any) -> dict[str, Any]:
    return {**story(ident).model_dump(), **changes}


def _agent(model: ScriptedModel, led: Any) -> Agent:
    return Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )


def _reask_event(led: Any) -> dict[str, Any]:
    (event,) = [
        e
        for e in read_trace(led)
        if e.get("node") == TRACE_NODE and e.get("phase") == SEGMENT_STORY_REASK
    ]
    return event


def _text(messages: list[dict[str, Any]]) -> str:
    return "\n".join(
        str(block.get("text", ""))
        for message in messages
        for block in message.get("content", [])
        if isinstance(block, dict)
    )


def test_the_lone_prompt_holds_the_story_its_cap_and_what_to_keep() -> None:
    prompt = lone_reask_prompt("S1", "Settle an order", LONG)
    assert "S1" in prompt and "Settle an order" in prompt and LONG in prompt
    assert f"{len(LONG):,} characters" in prompt, "the measured length"
    assert f"the cap is {DESCRIPTION_MAX_CHARS:,} characters" in prompt
    assert f"at least {OVER:,} characters" in prompt, "how much to cut"
    assert "Keep" in prompt and "signatures" in prompt and "error codes" in prompt
    assert "Segment " not in prompt and "Overview" not in prompt


def test_the_rewrite_is_an_output_tool_of_the_architect_only() -> None:
    assert DescriptionRewrite in segment_output_models("architect_design")
    assert DescriptionRewrite not in segment_output_models("developer")
    described = DescriptionRewrite.model_json_schema()["properties"]["description"]["description"]
    assert f"{DESCRIPTION_MAX_CHARS:,} characters" in described


async def test_a_large_overage_is_asked_again_with_the_story_alone(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=LONG), _one("S2", description=OTHER)]},
            ),
            ("DescriptionRewrite", {"description": SHORT}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert [s.description for s in design.stories] == [SHORT, OTHER]
    assert not model.script and len(model.calls) == 3

    detail, alone = model.calls[1], model.calls[2]
    assert "DescriptionRewrite" in alone["tool_specs"] and "StoryDetails" not in alone["tool_specs"]
    assert len(alone["messages"]) == 1, "a conversation of its own: one user message"
    asked = _text(alone["messages"])
    assert asked == lone_reask_prompt("S1", story("S1").title, LONG)
    assert OTHER not in asked, "not the other stories of the segment"
    assert _text(detail["messages"][:1]) not in asked, "not the segment's prompt"
    assert not any(_tool_results(m) for m in alone["messages"]), "no refused answer replayed"

    event = _reask_event(led)
    assert event["stories"] == [
        {"story": "S1", "field": "description", "taken": True, "alone": True}
    ]
    (row,) = event["alone"]
    assert row["story"] == "S1" and row["chars"] == len(LONG) and row["over"] == OVER
    assert row["request_tokens"] == 1_000, "the lone call's request size (the scripted usage)"
    assert row["output_tokens"] == 500 and row["to"] == len(SHORT) and row["taken"] is True
    assert row["elapsed_s"] >= 0 and row["refused_again"] is False
    assert event["over_cap"] == [{"story": "S1", "chars": len(LONG), "over": OVER}]
    assert event["reasked"] == 1 and event["description_truncated"] == 0


async def test_a_rewrite_still_over_is_told_its_figures_once_and_then_cut(tmp_path: Path) -> None:
    still = _described(DESCRIPTION_MAX_CHARS + 90)
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=LONG)]}),
            ("DescriptionRewrite", {"description": still}),
            ("DescriptionRewrite", {"description": still}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led
    )
    (written,) = design.stories
    assert len(written.description) <= DESCRIPTION_MAX_CHARS
    assert written.description.endswith("repeat."), "cut at a sentence end"
    assert not model.script and len(model.calls) == 4

    last = model.calls[3]["messages"]
    assert len(last) == 3, "the lone conversation: the prompt, the refused rewrite, its refusal"
    (refusal,) = _tool_results(last[-1])
    assert refusal["status"] == "error"
    assert over_cap_refusal(len(still)) in _text([{"content": refusal["content"]}])

    event = _reask_event(led)
    assert event["stories"] == [
        {"story": "S1", "field": "description", "taken": False, "alone": True}
    ]
    (row,) = event["alone"]
    assert row["taken"] is False and row["refused_again"] is True
    assert row["request_tokens"] == 2_000, "both calls of the lone conversation"
    assert row["to"] == len(written.description)
    cut = [e for e in read_trace(led) if e.get("phase") == "description_truncated"]
    assert [s for e in cut for s in e["stories"]] == [
        {"story": "S1", "from": len(still), "to": len(written.description)}
    ]


async def test_a_lone_ask_that_fails_keeps_the_cut_and_says_why(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=LONG)]}),
            # Not the rewrite: the lone call returns no `DescriptionRewrite`.
            ("NoSuchTool", {}),
            ("NoSuchTool", {}),
            ("NoSuchTool", {}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led
    )
    (written,) = design.stories
    assert len(written.description) <= DESCRIPTION_MAX_CHARS
    assert LONG.startswith(written.description), "the first answer's text, cut at a sentence end"
    event = _reask_event(led)
    (row,) = event["alone"]
    assert row["taken"] is False and row["why"]
    assert event["stories"][0]["taken"] is False and event["description_truncated"] == 1


async def test_a_story_refused_on_another_field_is_asked_alone_too(tmp_path: Path) -> None:
    """An identifier refusal is not answered inside the segment's
    conversation - each refused story has one lone ask of its own."""
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {
                    "stories": [
                        _one("S1", emits=[SENTENCE_AS_EMITS]),
                        _one("S2", description=LONG),
                    ]
                },
            ),
            ("StoryFieldsRewrite", {"emits": ["OrderSettled"]}),
            ("DescriptionRewrite", {"description": SHORT}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert design.stories[0].emits == ["OrderSettled"]
    assert design.stories[1].description == SHORT
    assert not model.script and len(model.calls) == 4
    assert len(model.calls[2]["messages"]) == 1, "the identifier ask: alone"
    assert SENTENCE_AS_EMITS in _text(model.calls[2]["messages"])
    assert len(model.calls[3]["messages"]) == 1, "the length re-ask came after, alone"
    event = _reask_event(led)
    assert {(s["story"], s["field"], s["taken"]) for s in event["stories"]} == {
        ("S1", "emits", True),
        ("S2", "description", True),
    }
    assert event["held"] == [] and [r["story"] for r in event["alone"]] == ["S1", "S2"]


async def test_a_small_overage_is_still_cut_without_any_ask(tmp_path: Path) -> None:
    small = _described(DESCRIPTION_MAX_CHARS + 40)
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=small)]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    await author_in_segments(_agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(model.calls) == 2
    assert not [e for e in read_trace(led) if e.get("phase") == SEGMENT_STORY_REASK]

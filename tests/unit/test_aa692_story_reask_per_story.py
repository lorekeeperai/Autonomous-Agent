"""The detail call is told the `emits` grammar and the description cap, and a refused story is
re-asked alone.

* the segment prompt and the output schema state the grammar the validator applies - one token or
  `kind:name` of at most 80 characters, or a route written `METHOD /path` - and the cap;
* every story is refused once, by name, and the refusal asks for the refused stories only: the
  ones that validated are held and merged with the answer, in the segment's order;
* one `segment`/`story_reask` event per segment that refused says, per story and field, whether
  the re-ask was taken, and counts what was loaded or cut after it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from strands import Agent

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import DESCRIPTION_MAX_CHARS, AuthoredStory
from autonomous_agent.contracts import EMITS_IDENTIFIER_MAX_CHARS
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_EMITS_SENTENCE,
    DESIGN_SEGMENTS,
    SEGMENT_STORY_REASK,
    TRACE_NODE,
    author_in_segments,
    segment_prompt,
)
from tests.unit.test_segment_description_cap import ScriptedModel, _tool_results
from tests.unit.test_segments import design_sketch, plan_sketch, story, task_skeleton
from tests.unit.test_task_gate import _ledger

SENTENCE = "an event telling the reports module that an order settled"
#: A list of routes: by the identifier rule it is a name the gate searches, and is not refused.
LONG_ROUTE = "PUT:/api/v1/orders/" + "/".join(["{segment}"] * 8) + " and its GET twin"
OVER_CAP = "The service exports `price(quote)` and raises on a duplicate. " * 45


def _payload(*stories: dict[str, Any]) -> dict[str, Any]:
    return {"stories": list(stories)}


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


def _refusals(model: ScriptedModel) -> list[str]:
    """The text of every refused `StoryDetails` answer, in order, as the model was handed it."""
    seen: list[str] = []
    for message in model.calls[-1]["messages"]:
        for result in _tool_results(message):
            if result.get("status") == "error":
                seen.append(" ".join(str(c.get("text")) for c in result["content"]))
    return seen


def _reask_events(led: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(led)
        if e.get("node") == TRACE_NODE and e.get("phase") == SEGMENT_STORY_REASK
    ]


def test_the_design_segment_prompt_states_the_grammar_and_the_cap() -> None:
    sketch = design_sketch("S1")
    prompt = segment_prompt(sketch, sketch.stories, [], number=1, of=1)
    assert DESIGN_EMITS_SENTENCE in prompt
    assert "`METHOD /path`" in DESIGN_EMITS_SENTENCE
    assert f"{EMITS_IDENTIFIER_MAX_CHARS} characters" in DESIGN_EMITS_SENTENCE
    assert "`push`" in DESIGN_EMITS_SENTENCE, "the gate applies the rule to a push `api` too"
    assert f"{DESCRIPTION_MAX_CHARS:,} characters" in prompt
    plan = plan_sketch(task_skeleton("T1", "S1"))
    assert DESIGN_EMITS_SENTENCE not in segment_prompt(plan, plan.tasks, [], number=1, of=1)


def test_the_output_schema_states_the_route_form() -> None:
    described = AuthoredStory.model_json_schema()["properties"]["emits"]["description"]
    assert "`METHOD /path`" in described and str(EMITS_IDENTIFIER_MAX_CHARS) in described


async def test_one_storys_rejection_reasks_that_story_only(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            ("StoryDetails", _payload(_one("S1"), _one("S2", emits=[SENTENCE]))),
            # The refused field is asked again alone - the answer is the field.
            ("StoryFieldsRewrite", {"emits": ["OrderSettled"]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert [s.id for s in design.stories] == ["S1", "S2"], "S1 stands as it was written"
    assert design.stories[1].emits == ["OrderSettled"]
    assert len(model.calls) == 3 and not model.script
    assert _refusals(model) == [], "AA-825: nothing is refused inside the segment"
    (asked,) = model.calls[2]["messages"]
    said = " ".join(str(block.get("text")) for block in asked["content"])
    assert "Story S2" in said and "`METHOD /path`" in said and "S1" not in said
    (event,) = _reask_events(led)
    assert event["role"] == ARCHITECT_NODE and event["segment"] == 1
    assert event["stories"] == [{"story": "S2", "field": "emits", "taken": True, "alone": True}]
    assert event["taken"] == 1 and event["held"] == []
    assert event["emits_not_identifiers"] == 0 and event["description_truncated"] == 0


async def test_every_offending_story_is_named_once_and_then_loaded(tmp_path: Path) -> None:
    both = _payload(_one("S1", emits=[SENTENCE, "Settled"]), _one("S2", emits=[LONG_ROUTE]))
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            ("StoryDetails", both),
            # One lone ask per refused story; each answers as it wrote.
            ("StoryFieldsRewrite", {"emits": [SENTENCE, "Settled"]}),
            ("StoryFieldsRewrite", {"emits": [LONG_ROUTE]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert len(model.calls) == 4, "each story asked once, alone; its second answer loaded"
    assert not model.script and _refusals(model) == []
    assert design.stories[1].emits == [LONG_ROUTE]
    (event,) = _reask_events(led)
    assert event["stories"] == [
        {"story": "S1", "field": "emits", "taken": False, "alone": True},
        {"story": "S2", "field": "emits", "taken": False, "alone": True},
    ]
    assert event["taken"] == 0 and event["held"] == []
    assert event["emits_not_identifiers"] == 2 and event["description_truncated"] == 0
    kept = [e for e in read_trace(led) if e.get("phase") == "emits_not_identifiers"]
    assert [e["stories"] for e in kept if e["node"] == TRACE_NODE] == [
        [{"story": "S1", "entries": 1}, {"story": "S2", "entries": 1}]
    ]


async def test_a_second_over_cap_description_is_cut_per_story_and_counted(tmp_path: Path) -> None:
    short = "Edit `A.java`; export `price(quote)`."
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2", "S3").model_dump()),
            (
                "StoryDetails",
                _payload(
                    _one("S1", description=OVER_CAP), _one("S2", description=OVER_CAP), _one("S3")
                ),
            ),
            # Each over-cap description is asked again alone, in story order; S2's rewrite is
            # over the cap twice (refused once with its figures, then cut).
            ("DescriptionRewrite", {"description": short}),
            ("DescriptionRewrite", {"description": OVER_CAP}),
            ("DescriptionRewrite", {"description": OVER_CAP}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=3, ledger=led
    )
    assert [s.id for s in design.stories] == ["S1", "S2", "S3"]
    assert design.stories[0].description == short
    assert len(design.stories[1].description) <= DESCRIPTION_MAX_CHARS
    (refusal,) = _refusals(model)
    assert "resend only" not in refusal and "characters over" in refusal, "the lone rewrite's"
    (event,) = _reask_events(led)
    assert event["stories"] == [
        {"story": "S1", "field": "description", "taken": True, "alone": True},
        {"story": "S2", "field": "description", "taken": False, "alone": True},
    ]
    assert event["held"] == [], "the one detail answer was accepted whole"
    assert event["description_truncated"] == 1 and event["emits_not_identifiers"] == 0
    cut = [e for e in read_trace(led) if e.get("phase") == "description_truncated"]
    assert len(cut) == 1 and [s["story"] for s in cut[0]["stories"]] == ["S2"]


async def test_a_segment_nothing_was_refused_in_writes_no_event(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", _payload(_one("S1", emits=["POST /orders/{id}/settle"]))),
        ]
    )
    led, _ = _ledger(tmp_path)
    await author_in_segments(_agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert _reask_events(led) == []

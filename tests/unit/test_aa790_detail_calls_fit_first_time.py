"""A story description fits the cap on the first attempt.

* The output tool's field text and the segment prompt state the cap with its unit and a worked
  length, and what happens past it;
* a description over the cap by at most `DESCRIPTION_OVERAGE_ACCEPTED_CHARS` is cut at a sentence
  end and accepted - no refusal, no re-ask - and recorded as a cut is (`description_truncated`, the
  row marked `asked: False`);
* a larger overage is refused and asked again once, and the `story_reask` event says by
  how many characters each refused description was over.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from strands import Agent

from autonomous_agent import authoring
from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import (
    DESCRIPTION_CAP_STATE,
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_OVERAGE_ACCEPTED_CHARS,
    DESCRIPTION_WORKED_LENGTH,
    AuthoredStory,
    DescriptionCapState,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SEGMENT_DESCRIPTION_TRUNCATED,
    SEGMENT_STORY_REASK,
    TRACE_NODE,
    author_in_segments,
    segment_prompt,
)
from tests.unit.test_segment_description_cap import ScriptedModel
from tests.unit.test_segments import design_sketch, plan_sketch, story, task_skeleton
from tests.unit.test_task_gate import _ledger

SENTENCE = "The service exports `price(quote)` and raises on a duplicate. "
SHORT = "Edit `A.java`; export `price(quote)`."


def _described(chars: int) -> str:
    """Whole sentences, then a last one padded so the text is exactly `chars` long."""
    body = SENTENCE * (chars // len(SENTENCE) - 1)
    return body + "It keeps " + "x" * (chars - len(body) - 10) + "."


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


def _events(led: Any, phase: str) -> list[dict[str, Any]]:
    return [e for e in read_trace(led) if e.get("node") == TRACE_NODE and e.get("phase") == phase]


def test_an_overage_within_the_threshold_is_cut_and_recorded_without_a_refusal() -> None:
    assert 0 < DESCRIPTION_OVERAGE_ACCEPTED_CHARS < DESCRIPTION_MAX_CHARS // 4
    over = _described(DESCRIPTION_MAX_CHARS + DESCRIPTION_OVERAGE_ACCEPTED_CHARS)
    state = DescriptionCapState()
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        loaded = AuthoredStory.model_validate(_one("S1", description=over))
        with pytest.raises(ValidationError):
            AuthoredStory.model_validate(_one("S2", description=over + "x"))
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    assert len(loaded.description) <= DESCRIPTION_MAX_CHARS
    assert loaded.description.endswith("duplicate."), "cut at a sentence end, nothing appended"
    assert state.truncated == [
        {"story": "S1", "from": len(over), "to": len(loaded.description), "asked": False}
    ]
    assert state.description_refused == ["S2"] and state.rejections == 1
    assert state.over_cap == [{"story": "S2", "chars": len(over) + 1, "over": len(over) + 1 - 2400}]


def test_outside_a_segment_the_cap_refuses_as_before() -> None:
    with pytest.raises(ValidationError):
        AuthoredStory.model_validate(_one("S1", description=_described(DESCRIPTION_MAX_CHARS + 1)))


def test_a_threshold_of_zero_asks_again_for_every_overage(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(authoring, "DESCRIPTION_OVERAGE_ACCEPTED_CHARS", 0)
    token = DESCRIPTION_CAP_STATE.set(DescriptionCapState())
    try:
        with pytest.raises(ValidationError):
            AuthoredStory.model_validate(
                _one("S1", description=_described(DESCRIPTION_MAX_CHARS + 1))
            )
    finally:
        DESCRIPTION_CAP_STATE.reset(token)


def test_the_schema_and_the_segment_prompt_state_the_cap_with_a_worked_length() -> None:
    described = AuthoredStory.model_json_schema()["properties"]["description"]["description"]
    sketch = design_sketch("S1")
    prompt = segment_prompt(sketch, sketch.stories, [], number=1, of=1)
    for text in (described, prompt):
        assert f"{DESCRIPTION_MAX_CHARS:,} characters" in text
        assert DESCRIPTION_WORKED_LENGTH in text
        assert f"{DESCRIPTION_OVERAGE_ACCEPTED_CHARS} characters" in text
    assert "words" in DESCRIPTION_WORKED_LENGTH and "lines" in DESCRIPTION_WORKED_LENGTH
    assert "spaces" in DESCRIPTION_WORKED_LENGTH, "the unit: every character counts"
    plan = plan_sketch(task_skeleton("T1", "S1"))
    assert DESCRIPTION_WORKED_LENGTH not in segment_prompt(plan, plan.tasks, [], number=1, of=1)


async def test_a_small_overage_costs_no_second_call(tmp_path: Path) -> None:
    over = _described(DESCRIPTION_MAX_CHARS + 40)
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            ("StoryDetails", {"stories": [_one("S1", description=over), _one("S2")]}),
            # Never sent: the first answer is accepted, so no re-ask reads this one.
            ("StoryDetails", {"stories": [_one("S1", description=SHORT)]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert len(model.calls) == 2, "the sketch and one detail call - no re-ask"
    cut = design.stories[0].description
    assert len(cut) <= DESCRIPTION_MAX_CHARS and cut.endswith("duplicate.") and over.startswith(cut)
    assert _events(led, SEGMENT_STORY_REASK) == []
    (event,) = _events(led, SEGMENT_DESCRIPTION_TRUNCATED)
    assert event["stories"] == [{"story": "S1", "from": len(over), "to": len(cut), "asked": False}]


async def test_a_larger_overage_is_asked_again_once_and_its_size_recorded(tmp_path: Path) -> None:
    small = _described(DESCRIPTION_MAX_CHARS + 40)
    large = _described(DESCRIPTION_MAX_CHARS + DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 300)
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=large), _one("S2", description=small)]},
            ),
            # Asked again alone - the description, not the story.
            ("DescriptionRewrite", {"description": SHORT}),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    assert len(model.calls) == 3, "one re-ask, for the story that was far over"
    assert design.stories[0].description == SHORT
    (event,) = _events(led, SEGMENT_STORY_REASK)
    assert event["stories"] == [
        {"story": "S1", "field": "description", "taken": True, "alone": True}
    ]
    assert event["held"] == [], "AA-813: the detail answer was accepted, nothing was held"
    assert event["over_cap"] == [
        {"story": "S1", "chars": len(large), "over": DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 300}
    ]
    # The other story's small overage is cut once, in the one accepted answer.
    assert event["description_truncated"] == 1
    (cut,) = _events(led, SEGMENT_DESCRIPTION_TRUNCATED)
    assert [(s["story"], s["asked"]) for s in cut["stories"]] == [("S2", False)]
    assert len(design.stories[1].description) <= DESCRIPTION_MAX_CHARS

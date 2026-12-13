"""The oversize exemption for routes accepts the route form the identifier rule accepts, and a
story's re-asks are counted per answer.

* The identifier rule and the oversize exemption (`contracts.is_emits_route`) read one definition
  of a route (`contracts.ROUTE_FORM`): `METHOD /path`, or `METHOD {base}/path` with one
  placeholder for the route's base before the slash. A long route of either form is an
  identifier and is not reported oversize.
* The re-ask count is per (story, answer): two answers refusing the story are two re-asks, one
  answer refusing two of its fields is one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from autonomous_agent import contracts
from autonomous_agent.authoring import DESCRIPTION_CAP_STATE, DescriptionCapState
from autonomous_agent.contracts import EMITS_MAX_CHARS, Design, is_emits_route
from autonomous_agent.grounding import consumers
from autonomous_agent.grounding.consumers import (
    EMITS_OVERSIZE,
    emits_findings,
    is_identifier,
    search_term,
)
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    SEGMENT_EMITS_NOT_IDENTIFIERS,
    SEGMENT_STORY_REASK,
    StoryDetails,
    author_in_segments,
)
from tests.unit.test_aa718_detail_call_counts_once import (
    _agent,
    _as_written,
    _event,
    _lone_asks,
    _one,
)
from tests.unit.test_segment_description_cap import ScriptedModel
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

LONG_PATH = "/" + "/".join(f"segment{n}" for n in range(12)) + "/{id}"
BASE_ROUTE = "POST {ordersBase}" + LONG_PATH
PLAIN_ROUTE = "POST " + LONG_PATH
PROSE = "an event that says an order settled"
ROUTE = "POST /orders/{id}/settle"


def _design(*emits: str) -> Design:
    """What `emits_findings` reads of a design: its stories."""
    stories = [story("S1").model_copy(update={"emits": list(emits)})]
    return cast(Design, SimpleNamespace(stories=stories))


def _oversize(*emits: str) -> list[str]:
    return [f for f in emits_findings(_design(*emits)) if f.startswith(EMITS_OVERSIZE)]


# --- (a) one route form ----------------------------------------------------------------------


def test_a_long_route_with_a_base_placeholder_is_not_reported_oversize() -> None:
    assert len(BASE_ROUTE) > EMITS_MAX_CHARS and is_identifier(BASE_ROUTE)
    assert is_emits_route(BASE_ROUTE)
    assert _oversize(BASE_ROUTE) == []
    # The plain route is exempt.
    assert is_emits_route(PLAIN_ROUTE) and _oversize(PLAIN_ROUTE) == []


def test_the_exemption_and_the_identifier_rule_read_one_definition() -> None:
    assert consumers._METHOD_PATH.pattern == f"^({contracts.ROUTE_FORM})"
    assert contracts._EMITS_ROUTE.pattern == contracts.ROUTE_FORM
    for entry in (
        "GET /a",
        "GET {base}/a",
        "GET {a}{b}/c",
        "GET {base}",
        "GET { base }/a",
        "GET a/b",
        "FETCH /a",
        "GET  /a",
    ):
        whole = search_term(entry) == entry and consumers._METHOD_PATH.match(entry) is not None
        assert is_emits_route(entry) is whole, entry


def test_a_long_name_that_is_not_a_route_is_still_oversize() -> None:
    long_name = "orders." + "settled" * 12
    assert not is_emits_route(long_name)
    assert len(_oversize(long_name)) == 1
    # Two placeholders before the slash are no route to either reader.
    twice = "POST {a}{b}" + LONG_PATH
    assert not is_emits_route(twice)


# --- (b) re-asks per (story, answer) ---------------------------------------------------------


async def _run(tmp_path: Path, answer: list[dict[str, Any]]) -> tuple[ScriptedModel, Any]:
    """One detail answer, then each story's lone ask answered as the story was written
    (an identifier refusal is asked again alone, once per story)."""
    ids = [s["id"] for s in answer]
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch(*ids).model_dump()),
            ("StoryDetails", {"stories": answer}),
            *(("StoryFieldsRewrite", _as_written(s)) for s in answer),
        ]
    )
    led, _ = _ledger(tmp_path)
    await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=len(ids), ledger=led
    )
    return model, led


def test_refusals_in_two_successive_answers_count_two() -> None:
    """Where refusals are answered in the conversation (a state that does not ask alone): the
    story is refused on `emits` by one answer and on `api` by the next - two re-asks. Driven
    through the detail model: a design segment asks alone, once."""
    kept = {"stories": [_one("S1", PROSE, emits=["OrderSettled"])]}
    state = DescriptionCapState(order=["S1"])
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        with pytest.raises(ValidationError, match="emits"):
            StoryDetails.model_validate({"stories": [_one("S1", ROUTE, emits=[PROSE])]})
        with pytest.raises(ValidationError, match="integration_points"):
            StoryDetails.model_validate(kept)
        StoryDetails.model_validate(kept)  # loaded as written
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    assert state.reasks == 2 == state.stories_reasked
    assert state.api_kept == [{"story": "S1", "entries": 1, "field": "api"}]


async def test_a_segment_that_asks_alone_counts_one_ask_per_story(tmp_path: Path) -> None:
    """Both fields of a story are found in the one detail answer and asked together."""
    model, led = await _run(tmp_path, [_one("S1", PROSE, emits=[PROSE, "OrderSettled"])])
    assert _lone_asks(model) == 1
    event = _event(led, SEGMENT_STORY_REASK)
    assert event["reasked"] == 1
    assert _event(led, SEGMENT_EMITS_NOT_IDENTIFIERS)["reasked"] == 1


async def test_one_answer_refusing_two_fields_counts_one(tmp_path: Path) -> None:
    both = _one("S1", PROSE, emits=[PROSE])
    model, led = await _run(tmp_path, [both])
    assert _lone_asks(model) == 1
    assert _event(led, SEGMENT_STORY_REASK)["reasked"] == 1
    assert _event(led, SEGMENT_EMITS_NOT_IDENTIFIERS)["reasked"] == 1


async def test_two_stories_refused_in_one_answer_count_two(tmp_path: Path) -> None:
    answer = [_one("S1", PROSE, emits=[PROSE]), _one("S2", ROUTE, emits=[PROSE])]
    _, led = await _run(tmp_path, answer)
    assert _event(led, SEGMENT_STORY_REASK)["reasked"] == 2


def test_the_state_counts_per_story_and_answer_without_a_segment_call() -> None:
    """Pure: the state alone - two fields in one answer are one, the next answer is another."""
    state = DescriptionCapState()
    state.refused("S1", "emits")
    state.refused("S1", "api")
    assert state.stories_reasked == 1 == state.reasks
    state.answers += 1
    state.refused("S1", "api")
    state.refused("S2", "description")
    assert state.stories_reasked == 2 and state.reasks == 3

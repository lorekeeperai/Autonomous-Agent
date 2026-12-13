"""`UserStory.emits` entries are identifiers; a sentence is re-asked once.

A sentence written in `emits` finds no surface in the consumers lookup. An entry is one token
(`kind:name` included, or an HTTP method and a path), at most 80 characters; the Architect's detail
call is refused once on a sentence, a second one loads and is counted (`emits_not_identifiers`),
and the lookup skips it.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError
from strands import Agent

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import AuthoredStory
from autonomous_agent.contracts import (
    EMITS_IDENTIFIER_MAX_CHARS,
    UserStory,
)
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    EMITS_NOT_IDENTIFIERS,
    emits_findings,
    emitted_identifiers,
    is_identifier,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    TRACE_NODE,
    author_in_segments,
)
from tests.unit.test_consumers import _design, _story
from tests.unit.test_consumers import _ledger as _gate_ledger
from tests.unit.test_segment_description_cap import ScriptedModel, _story_payload
from tests.unit.test_segments import design_sketch
from tests.unit.test_task_gate import _ledger

SENTENCE = "an event telling the reports module that an order settled"
IDENTIFIERS = [
    "OrderSettled",
    "orders.settled.v1",
    "table:settled_orders",
    "POST /orders/{id}/settle",
    "/orders/{id}",
    "settled-orders.csv",
]


def test_identifiers_pass_and_a_sentence_does_not() -> None:
    # One limit, the gate's oversize bound.
    assert EMITS_IDENTIFIER_MAX_CHARS == 80
    # One rule, the design gate's (`consumers.is_identifier`); the length bound is the gate's
    # oversize finding about an identifier, not a refusal.
    assert all(is_identifier(e) for e in IDENTIFIERS)
    assert not is_identifier(SENTENCE)
    assert not is_identifier("two words")
    assert is_identifier("x" * 81)
    assert not is_identifier("  ")


def test_the_artifact_model_loads_a_sentence_and_the_gate_counts_it() -> None:
    story = _story("S-1", emits=[SENTENCE, "OrderSettled"])
    assert UserStory.model_validate(story.model_dump()).emits == [SENTENCE, "OrderSettled"]
    design = _design(story, _story("S-2", emits=IDENTIFIERS))
    findings = emits_findings(design)
    assert findings == [f"{EMITS_NOT_IDENTIFIERS}: S-1 has 1 entry that is not an identifier"]
    # The lookup spends no call on a sentence.
    assert SENTENCE not in [i for i, _ in emitted_identifiers(design)]
    assert ("OrderSettled", "S-1") in emitted_identifiers(design)


def test_the_authored_story_refuses_a_sentence() -> None:
    payload = _story_payload("S1", "d.")["stories"][0]
    assert AuthoredStory.model_validate({**payload, "emits": IDENTIFIERS}).emits == IDENTIFIERS
    with pytest.raises(ValidationError, match="identifier"):
        AuthoredStory.model_validate({**payload, "emits": [SENTENCE]})


async def test_a_sentence_is_reasked_once_then_loaded_and_recorded(tmp_path: Path) -> None:
    payload = _story_payload("S1", "d.")
    payload["stories"][0]["emits"] = [SENTENCE, "OrderSettled"]
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", payload),
            # Asked again with the story alone - the answer is the field.
            ("StoryFieldsRewrite", {"emits": [SENTENCE, "OrderSettled"]}),
        ]
    )
    led, _ = _ledger(tmp_path)
    agent = Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(model.calls) == 3, "the first sentence was asked again, the second loaded"
    assert not model.script
    assert design.stories[0].emits == [SENTENCE, "OrderSettled"]
    events = [e for e in read_trace(led) if e.get("phase") == EMITS_NOT_IDENTIFIERS]
    assert len(events) == 1 and events[0]["node"] == TRACE_NODE and events[0]["segment"] == 1
    assert events[0]["reasked"] == 1
    assert events[0]["stories"] == [{"story": "S1", "entries": 1}]


async def test_the_gate_event_counts_emits_not_identifiers(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    design = _design(_story("S-1", emits=[SENTENCE, "OrderSettled"]))
    await build_design_gate(led, search_caller=lambda _i: "").invoke_async(
        design.model_dump_json(), led
    )
    event = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    assert event["emits_not_identifiers"] == 1 and event["identifiers"] == 1
    assert EMITS_NOT_IDENTIFIERS in [f["kind"] for f in event["findings"]]

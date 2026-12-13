"""An answer to a scope ask that drops a story the sketch had is recorded and reported.

Every `scope_reask` event (rounds 1-3) carries `dropped_stories` - the story ids of the sketch
the ask was put to that the answer does not have - with the story counts and the surfaces no
story of the answer writes, and the design gate adds one `scope_answer_dropped_story` finding per
such round. Nothing is refused: the answer is taken. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

#: `slot-service` is in scope beside the surface S1 writes; S2 writes a surface no term names.
STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is given back"},
)


def _sketch(writes: dict[str, list[str]], decisions: list[ScopeDecision] | None = None) -> Any:
    base = design_sketch(*writes)
    return base.model_copy(
        update={
            "stories": [
                skeleton(sid).model_copy(update={"writes_under": paths})
                for sid, paths in writes.items()
            ],
            "scope_decisions": decisions or [],
        }
    )


def _rounds(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


#: Two stories; `slot-service` is neither written nor decided, so round 1 asks about it.
FIRST = _sketch({"S1": ["ledger-service/src/"], "S2": ["depot-service/src/"]})
#: The answer writes the surface asked about - and does not hold S2.
FEWER = _sketch({"S1": ["ledger-service/src/", "slot-service/src/"]})
KEEPS = _sketch({"S1": ["ledger-service/src/", "slot-service/src/"], "S2": ["depot-service/src/"]})


async def _author(tmp_path: Path, *sketches: DesignSketch) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    last = sketches[-1]
    agent = StubAgent([*sketches, *[_story_details(s.id) for s in last.stories]])
    made = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    return led, made


async def test_an_answer_with_one_story_fewer_records_the_dropped_story(tmp_path: Path) -> None:
    led, made = await _author(tmp_path, FIRST, FEWER)
    [event] = _rounds(led)
    assert event["round"] == 1 and event["taken"] is True
    assert event["dropped_stories"] == ["S2"]
    assert event["stories"] == {"before": 2, "after": 1}
    assert event["dropped_writes"] == ["depot-service"], "no story writes it any more"
    assert [s.id for s in made.stories] == ["S1"], "nothing is refused: the answer is taken"


async def test_an_answer_that_keeps_every_story_records_none(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path, FIRST, KEEPS)
    [event] = _rounds(led)
    assert event["dropped_stories"] == [] and event["dropped_writes"] == []
    assert event["stories"] == {"before": 2, "after": 2}
    assert left_out.scope_answer_dropped_story(_rounds(led)) == []


async def test_the_extra_ask_and_a_failed_round_are_recorded_too(tmp_path: Path) -> None:
    kept = ScopeDecision(term="seat", decision="kept", reason="the ask keeps seats")
    decided = _sketch(
        {"S1": ["ledger-service/src/"], "S2": ["depot-service/src/"]}, decisions=[kept]
    )
    led, _ = await _author(tmp_path, FIRST, decided, FEWER)
    first, extra = _rounds(led)
    assert first["dropped_stories"] == []
    assert extra["round"] == 3 and extra["dropped_stories"] == ["S2"]
    # A round whose call failed keeps the sketch: nothing was dropped.
    led2, _ = _ledger(tmp_path / "failed")
    led2[SCOPE_KEY] = STASH
    agent = StubAgent([FIRST, FEWER, _story_details("S1"), _story_details("S2")], fails_on=2)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led2)
    failed = _rounds(led2)[0]
    assert failed["taken"] is False and failed["dropped_stories"] == []


async def test_the_dropped_story_is_a_finding_of_the_design_gate(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path, FIRST, FEWER)
    d = design(_story("S1", writes=["ledger-service/src/", "slot-service/src/"]))
    findings = left_out.left_out_findings(led, d, read_trace(led), [], stash=STASH)
    [dropped] = [f for f in findings if f.kind == "scope_answer_dropped_story"]
    assert "round 1" in dropped.text and "S2" in dropped.text
    assert "2 to 1" in dropped.text and "depot-service" in dropped.text
    assert "scope_answer_dropped_story" in left_out.KINDS
    assert "scope_answer_dropped_story" in left_out.SCOPE_LEFT_OUT_KINDS
    assert left_out.left_out_event(findings)["counts"]["scope_answer_dropped_story"] == 1


def test_the_finding_reads_every_shape_and_says_when_the_shape_was_asked_too() -> None:
    event = {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 1,
        "taken": True,
        "dropped_stories": ["S2", "S3"],
        "stories": {"before": 4, "after": 2},
        "dropped_writes": [],
    }
    shape = {"node": ARCHITECT_NODE, "phase": "shape", "round": 2, "taken": True}
    [finding] = left_out.scope_answer_dropped_story([shape, event])
    assert "S2, S3" in finding.text and "shape" in finding.text
    [plain] = left_out.scope_answer_dropped_story([event])
    assert "shape" not in plain.text
    # Events without the field, failed rounds and unknown shapes are not findings.
    old = {k: v for k, v in event.items() if not k.startswith("dropped") and k != "stories"}
    assert left_out.scope_answer_dropped_story([old, None, {"phase": SCOPE_REASK_PHASE}]) == []


def test_the_dump_carries_the_dropped_stories_of_each_round() -> None:
    from autonomous_agent.harness.flow_facts import _scope

    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    event = {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 1,
        "issues": [],
        "taken": True,
        "left": [],
        "dropped_stories": ["S2"],
    }
    scope = _scope([gate, event]) or {}
    assert scope["design_reask"]["dropped_stories"] == ["S2"]
    old = {k: v for k, v in event.items() if k != "dropped_stories"}
    before = (_scope([gate, old]) or {})["design_reask"]["dropped_stories"]
    assert "not_applicable" in before

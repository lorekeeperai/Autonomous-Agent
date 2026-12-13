"""The sketch each scope ask is put to is recorded beside its answer, and a story an answer
merged into another is told from a story it dropped.

Every `scope_reask` event (rounds 1-3) carries `before`: the story ids with the surfaces their
`writes_under` paths lie in and the scope decisions (term, word, cited component ids, the reason
cut at `SCOPE_BEFORE_REASON_CHARS`) as they stood before the ask, within
`SCOPE_BEFORE_MAX_BYTES`. `dropped_stories` does not list a story whose surfaces are all written
by stories of the answer: that one is under `merged_stories` with the stories that write them,
and the `scope_answer_dropped_story` finding is raised only for the stories listed as dropped.
Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.activity import MAX_EVENT_BYTES
from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out, segments
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
    dropped_stories,
    sketch_before,
)
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _term, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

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


FIRST = _sketch({"S1": ["ledger-service/src/"], "S2": ["depot-service/src/", "depot-service/db/"]})
KEPT = ScopeDecision(
    term="seat",
    decision="kept",  # type: ignore[arg-type]
    reason=f"the ask keeps seats as {SLOT} holds them " + "and so on " * 40,
)
DECIDED = _sketch(
    {"S1": ["ledger-service/src/"], "S2": ["depot-service/src/", "depot-service/db/"]},
    decisions=[KEPT],
)
#: S2 is gone and S1 writes its surface: merged. LOST drops S2 and its surface.
MERGED = _sketch({"S1": ["ledger-service/src/", "slot-service/src/", "depot-service/src/"]})
LOST = _sketch({"S1": ["ledger-service/src/", "slot-service/src/"]})


async def _author(tmp_path: Path, *sketches: DesignSketch, fails_on: int | None = None) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    last = sketches[-1]
    agent = StubAgent([*sketches, *[_story_details(s.id) for s in last.stories]], fails_on=fails_on)
    # The store holds the cited route; its name does not show the outcome, so the decision is asked.
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=Store(SLOT)
    )
    return led


# --- (1) the sketch before each ask ---------------------------------------------------------------


async def test_every_scope_round_records_the_sketch_it_was_put_to(tmp_path: Path) -> None:
    led = await _author(tmp_path, FIRST, DECIDED, MERGED)
    first, extra = _rounds(led)
    assert first["round"] == 1 and first["before"] == {
        "stories": [
            {"id": "S1", "writes": ["ledger-service"]},
            {"id": "S2", "writes": ["depot-service"]},
        ],
        "decisions": [],
    }
    assert extra["round"] == 3 and extra["before"]["stories"] == first["before"]["stories"]
    [decision] = extra["before"]["decisions"]
    assert decision["term"] == "seat" and decision["decision"] == "kept"
    assert decision["cited"] == [SLOT]
    cap = segments.SCOPE_BEFORE_REASON_CHARS
    assert (
        decision["reason"].startswith("the ask keeps seats") and "more chars" in decision["reason"]
    )
    assert len(decision["reason"]) < cap + 30 and cap == 120
    for event in (first, extra):
        assert len(json.dumps(event).encode()) <= MAX_EVENT_BYTES


async def test_a_failed_round_records_it_too(tmp_path: Path) -> None:
    # The re-ask's call fails and keeps the sketch; the one extra ask is then put to the same one.
    led = await _author(tmp_path, FIRST, LOST, fails_on=2)
    failed, extra = _rounds(led)
    assert failed["taken"] is False and extra["taken"] is True
    assert [s["id"] for s in failed["before"]["stories"]] == ["S1", "S2"]
    assert extra["before"] == failed["before"] and failed["merged_stories"] == []


def _wide(stories: int, decisions: int) -> Any:
    return _sketch(
        {
            f"S{n}": [f"part{n:03d}-service/src/", "shared-service/lib/"]
            for n in range(1, stories + 1)
        },
        decisions=[
            ScopeDecision(
                term=f"a term of some length number {n}",
                decision="kept",  # type: ignore[arg-type]
                reason=f"cited part{n:03d}-service@main::route:POST:/api/v1/things/{n} "
                + "x" * 300,
            )
            for n in range(decisions)
        ],
    )


async def test_the_event_gives_the_record_the_room_it_has_and_stays_in_budget(
    tmp_path: Path,
) -> None:
    # 30 stories and 12 decisions are over the default bound and fit the event: recorded whole.
    mid = _wide(30, 12)
    assert "truncated_here" in sketch_before(None, mid)
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    # The re-ask and its one refusal: the in-scope surface stays neither written nor decided.
    agent = StubAgent([mid, mid, mid, *[_story_details(s.id) for s in mid.stories]])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    for event in _rounds(led):
        assert "truncated_here" not in event["before"] and len(event["before"]["stories"]) == 30
        assert len(json.dumps(event).encode()) <= MAX_EVENT_BYTES
    assert [e["round"] for e in _rounds(led)] == [1, 2]
    # 90 stories and 40 decisions do not: cut, marked, and the line is still within its budget.
    big = _wide(90, 40)
    led2, _ = _ledger(tmp_path / "big")
    led2[SCOPE_KEY] = STASH
    agent = StubAgent([big, big, big, *[_story_details(s.id) for s in big.stories]])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led2)
    event = _rounds(led2)[0]
    assert "truncated_here" in event["before"] and event["before"]["stories"][-1].endswith("more»")
    assert event["stories"] == {"before": 90, "after": 90}
    assert MAX_EVENT_BYTES - 1200 < len(json.dumps(event).encode()) <= MAX_EVENT_BYTES


def test_the_record_stays_within_its_bound() -> None:
    many = _wide(90, 40)
    before = sketch_before(None, many)
    assert len(json.dumps(before).encode()) <= segments.SCOPE_BEFORE_MAX_BYTES == 3000
    stories, decisions = before["stories"], before["decisions"]
    assert stories[0] == {"id": "S1", "writes": ["part001-service", "shared-service"]}
    assert stories[-1] == f"«{90 - (len(stories) - 1)} more»"
    assert decisions[-1] == f"«{40 - (len(decisions) - 1)} more»"
    assert len(stories) > 10 and len(decisions) > 3, "both lists keep a share of the budget"
    assert "truncated_here" in before and "3000" in before["truncated_here"]
    # A small sketch is whole and carries no marker.
    assert "truncated_here" not in sketch_before(None, FIRST)
    # Never raises on a shape it cannot read.
    assert sketch_before(None, object()) == {"stories": [], "decisions": []}  # type: ignore[arg-type]


# --- (2) merged or dropped ------------------------------------------------------------------------


async def test_a_story_whose_surfaces_the_answer_still_writes_is_merged(tmp_path: Path) -> None:
    led = await _author(tmp_path, FIRST, MERGED)
    [event] = _rounds(led)
    assert event["merged_stories"] == [{"id": "S2", "into": ["S1"]}]
    assert event["dropped_stories"] == [] and event["dropped_writes"] == []
    assert event["stories"] == {"before": 2, "after": 1}
    assert left_out.scope_answer_dropped_story(_rounds(led)) == []


async def test_a_story_whose_surface_no_story_writes_is_dropped(tmp_path: Path) -> None:
    led = await _author(tmp_path, FIRST, LOST)
    [event] = _rounds(led)
    assert event["dropped_stories"] == ["S2"] and event["merged_stories"] == []
    assert event["dropped_writes"] == ["depot-service"]
    [finding] = left_out.scope_answer_dropped_story(_rounds(led))
    assert "S2" in finding.text and "depot-service" in finding.text


def test_merged_and_dropped_are_told_apart_in_one_answer() -> None:
    before = _sketch(
        {
            "S1": ["ledger-service/src/"],
            "S2": ["depot-service/src/"],
            "S3": ["yard-service/src/"],
            "S4": [],
        }
    )
    after = _sketch({"S1": ["ledger-service/src/"], "S9": ["depot-service/src/"]})
    got = dropped_stories(None, before, after)
    assert got["merged_stories"] == [{"id": "S2", "into": ["S9"]}]
    # A story that declared no surface cannot be shown merged: it stays dropped.
    assert got["dropped_stories"] == ["S3", "S4"] and got["dropped_writes"] == ["yard-service"]
    assert dropped_stories(None, before, None)["merged_stories"] == []


def test_the_finding_names_only_the_dropped_and_mentions_the_merged() -> None:
    event = {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 1,
        "taken": True,
        "dropped_stories": ["S3"],
        "merged_stories": [{"id": "S2", "into": ["S9"]}],
        "stories": {"before": 3, "after": 2},
        "dropped_writes": ["yard-service"],
    }
    [finding] = left_out.scope_answer_dropped_story([event])
    assert "no longer holds S3 " in finding.text and "yard-service" in finding.text
    assert "S2 was merged into S9" in finding.text
    merged_only = {**event, "dropped_stories": [], "dropped_writes": []}
    assert left_out.scope_answer_dropped_story([merged_only]) == []


def test_the_dump_keeps_both() -> None:
    from autonomous_agent.harness.flow_facts import _scope

    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    event = {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 1,
        "issues": [],
        "taken": True,
        "left": [],
        "dropped_stories": [],
        "merged_stories": [{"id": "S2", "into": ["S1"]}],
        "before": sketch_before(None, FIRST),
    }
    facts = (_scope([gate, event]) or {})["design_reask"]
    assert facts["merged_stories"] == [{"id": "S2", "into": ["S1"]}]
    assert facts["before"]["stories"][1] == {"id": "S2", "writes": ["depot-service"]}
    old = {k: v for k, v in event.items() if k not in ("merged_stories", "before")}
    facts = (_scope([gate, old]) or {})["design_reask"]
    assert "not_applicable" in facts["merged_stories"] and "not_applicable" in facts["before"]

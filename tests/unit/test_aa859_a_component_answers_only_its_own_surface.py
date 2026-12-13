"""The extra ask takes a component for an answer only when it lies in the surface and serves the
outcome; a citation outside its surface is asked for the right citation, never for a story.

A component answers a surface only when it lies in **that** surface and, where the ask phrases an
outcome for the term, its name or route shows it; anything else leaves the surface open - a
`scope_open` finding, first in the delivery and status pages - and the ask says so, so a story is
the answer when no such component exists. A decision whose citation lies outside its surface is
asked for a citation inside the surface or for a stated `not needed` with its reason, which is
accepted and recorded (`answered: not_needed`). Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_WITHOUT_STORY,
    EVIDENCE_KIND,
    EVIDENCE_ROUND,
    OUTSIDE_SURFACE,
    REUSED_UNSUPPORTED,
    EvidenceIssue,
    evidence_prompt,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

RELEASE = "slot-service@main::route:POST:/api/v1/slots/release"
NEIGHBOUR = "desk-service@main::route:POST:/api/v1/desk/seats/release"
STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is released again"},
)
HELD = Store(SLOT, RELEASE, NEIGHBOUR)


def _decision(word: str, reason: str) -> ScopeDecision:
    return ScopeDecision(term="seat", decision=word, reason=reason)  # type: ignore[arg-type]


def _sketch(*, writes: list[str], decisions: list[ScopeDecision] | None = None) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [skeleton("S1").model_copy(update={"writes_under": writes})],
            "scope_decisions": decisions or [],
        }
    )


def _rounds(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


async def _author(tmp_path: Path, first: ScopeDecision, answer: DesignSketch) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    sketch = _sketch(writes=["ledger-service/src/"], decisions=[first])
    agent = StubAgent([sketch, answer, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD)
    # A surface the ask leaves without a story is asked for one once more.
    asks = [c for c in agent.calls if c.output_model is DesignSketch]
    assert len(asks) == 2, "the sketch and ONE scope ask"
    assert len(agent.calls) <= 4, "then at most the follow-up, and the detail call"
    return led, agent


UNSERVED = _decision("reused", f"seats are held through {SLOT}")
OUTSIDE = _decision("reused", f"the desk gives the seat back through {NEIGHBOUR}")


async def test_a_component_of_another_surface_is_not_an_answer(tmp_path: Path) -> None:
    answer = _sketch(
        writes=["ledger-service/src/"],
        decisions=[_decision("kept", f"the seat is released by the desk's {NEIGHBOUR}")],
    )
    led, _ = await _author(tmp_path, UNSERVED, answer)
    [extra] = _rounds(led)
    [given] = extra["answers"]
    assert given["answered"] == "none" and given["verdict"] == OUTSIDE_SURFACE
    assert "desk-service" in given["detail"]
    assert extra["open"] == ["slot-service"] and extra["resolved"]["by_decision"] == 0


async def test_a_component_of_the_surface_that_does_not_serve_the_outcome_is_not_an_answer(
    tmp_path: Path,
) -> None:
    answer = _sketch(
        writes=["ledger-service/src/"],
        decisions=[_decision("kept", f"seats are reserved by {SLOT} and stay so")],
    )
    led, _ = await _author(tmp_path, UNSERVED, answer)
    [extra] = _rounds(led)
    assert extra["answers"][0]["verdict"] == "outcome_unserved"
    assert extra["open"] == ["slot-service"]


async def test_a_component_of_the_surface_that_serves_the_outcome_is_the_answer(
    tmp_path: Path,
) -> None:
    answer = _sketch(
        writes=["ledger-service/src/"],
        decisions=[_decision("kept", f"the seat is released by {RELEASE} today")],
    )
    led, _ = await _author(tmp_path, UNSERVED, answer)
    [extra] = _rounds(led)
    [given] = extra["answers"]
    assert given["answered"] == "component" and given["component"] == RELEASE
    assert extra["open"] == [] and extra["not_needed"] == []


async def test_a_citation_outside_its_surface_is_asked_for_the_citation_not_a_story(
    tmp_path: Path,
) -> None:
    answer = _sketch(
        writes=["ledger-service/src/"],
        decisions=[
            _decision(
                "kept",
                # The reason names the ask's outcome and the story that carries it.
                "slot-service: not needed - the seat is released again by the desk in S1 and "
                "the slot store derives free seats from bookings",
            )
        ],
    )
    led, agent = await _author(tmp_path, OUTSIDE, answer)
    prompt = str(agent.calls[1].prompt)
    assert "[outside its surface]" in prompt
    assert "no story is asked for" in prompt and "`slot-service: not needed`" not in prompt
    assert "`<surface>: not needed`" in prompt
    [extra] = _rounds(led)
    assert extra["issues"] == [
        {
            "kind": REUSED_UNSUPPORTED,
            "surface": "slot-service",
            "term": "seat",
            "verdict": OUTSIDE_SURFACE,
        }
    ]
    [given] = extra["answers"]
    assert given["answered"] == "not_needed" and "derives free seats" in given["detail"]
    assert extra["open"] == [] and extra["left"] == [] and extra["not_needed"] == ["slot-service"]
    # `not_needed` is counted under its own key, neither settled nor left.
    assert extra["resolved"] == {
        "by_story": 0,
        "by_decision": 0,
        "left": 0,
        "not_needed": 1,
        "not_asked": 0,
    }


async def test_not_needed_is_no_answer_where_the_citation_lay_in_the_surface(
    tmp_path: Path,
) -> None:
    # With a reason or without one.
    answer = _sketch(
        writes=["ledger-service/src/"],
        decisions=[
            _decision(
                "kept",
                "slot-service: not needed - the desk releases the seat and the slot store "
                "derives free seats from bookings",
            )
        ],
    )
    led, _ = await _author(tmp_path, UNSERVED, answer)
    [extra] = _rounds(led)
    assert extra["answers"][0]["answered"] == "none" and extra["open"] == ["slot-service"]
    assert extra["not_needed"] == []


def test_the_asks_fixed_text_says_what_answers_a_surface() -> None:
    issues = [
        EvidenceIssue(
            DECIDED_WITHOUT_STORY, "slot-service", "seat", "the seat is released again", "why"
        )
    ]
    prompt = evidence_prompt(issues)
    assert "lies in that same surface" in prompt
    assert "A component of another surface" in prompt and "the answer is a story" in prompt
    assert "Keep every story the sketch has" in prompt
    assert "reported open, first in the delivery and status pages" in prompt
    assert "asked once" in prompt and "`writes_under`" in prompt
    # The two special cases are explained only when the ask holds one.
    assert "not needed" not in prompt and "outcome unstated" not in prompt


# --- the gate's finding ---------------------------------------------------------------------------


def _round(open_: list[str], answers: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": EVIDENCE_ROUND,
        "kind": EVIDENCE_KIND,
        "issues": [{"kind": "decided_unasked", "surface": s, "term": "seat"} for s in open_],
        "taken": True,
        "left": [],
        "resolved": {"by_story": 0, "by_decision": 0, "left": len(open_)},
        "answers": answers,
        "open": open_,
    }


def test_an_open_surface_only_a_decision_named_is_reported_open_too() -> None:
    # `depot-service` is cited by no term: the extra ask named it from a decision and left it open.
    d = design(
        _story("S1", writes=["ledger-service/src/", "slot-service/src/"]),
        decisions=[{"term": "seat", "decision": "kept", "reason": "the depot is a stand-in"}],
    )
    event = _round(
        ["depot-service"],
        [{"surface": "depot-service", "term": "seat", "answered": "none", "detail": "no evidence"}],
    )
    [finding] = left_out.scope_open(STASH, d, [event], None)
    assert finding.kind == left_out.SCOPE_OPEN and finding.text.startswith("depot-service ")
    assert "the seat is released again" in finding.text and "no evidence" in finding.text
    # Once a story of the finished design writes it, it is not open.
    written = design(_story("S1", writes=["ledger-service/src/", "depot-service/src/"]))
    assert [
        f for f in left_out.scope_open(STASH, written, [event], None) if "depot" in f.text
    ] == []


def test_the_dump_keeps_the_not_needed_answers() -> None:
    from autonomous_agent.harness.flow_facts import _scope

    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    event = {
        **_round([], [{"surface": "slot-service", "term": "seat", "answered": "not_needed"}]),
        "not_needed": ["slot-service"],
    }
    facts = (_scope([gate, event]) or {})["design_evidence"]
    assert facts["not_needed"] == ["slot-service"]
    assert facts["answers"] == [{"surface": "slot-service", "answered": "not_needed"}]
    old = (_scope([gate, _round([], [])]) or {})["design_evidence"]
    assert "not_applicable" in old["not_needed"]

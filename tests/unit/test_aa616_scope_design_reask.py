"""The Architect is asked once about an in-scope surface it leaves unwritten without a decision, and
about a `reused` decision without evidence.

The sketch is measured against the stashed terms: an in-scope surface no story writes and no
`scope_decisions` entry names, or a `reused` reason that cites no component id of the route, is one
re-ask in the same conversation - the shape re-ask's mechanism, shared with it, never a refusal.
`design_gate`'s `scope` event counts the decisions; `flow_facts` reads `x.scope.reused`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.scope import (
    REUSED_WITHOUT_EVIDENCE,
    SCOPE_KEY,
    SCOPE_REASK_PHASE,
    UNWRITTEN_UNDECIDED,
    decision_counts,
    scope_reask_prompt,
    sketch_scope_issues,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _term, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

STASH = stash(_term("account", "in_scope", LEDGER), _term("seat", "in_scope", SLOT))
EVIDENCED = ScopeDecision(
    term="seat", decision="reused", reason=f"the reserve route already holds a seat - {SLOT}"
)
ROUTE_ONLY = ScopeDecision(term="seat", decision="reused", reason="POST /api/v1/slots/reserve")


def test_an_unwritten_in_scope_surface_without_a_decision_is_an_issue() -> None:
    issues = sketch_scope_issues(STASH, [["ledger-service/src/"]], [])
    assert [(i.kind, i.surface, i.term) for i in issues] == [
        (UNWRITTEN_UNDECIDED, "slot-service", "seat")
    ]
    prompt = scope_reask_prompt(issues)
    assert "slot-service" in prompt and "asked once" in prompt
    assert len(prompt.split()) <= 120


def test_reused_with_evidence_passes_and_a_bare_route_does_not() -> None:
    writes = [["ledger-service/src/"]]
    assert sketch_scope_issues(STASH, writes, [EVIDENCED]) == []
    issues = sketch_scope_issues(STASH, writes, [ROUTE_ONLY])
    assert [(i.kind, i.term) for i in issues] == [(REUSED_WITHOUT_EVIDENCE, "seat")]
    # Another decision on the term, or a story that writes the surface, asks nothing.
    kept = ScopeDecision(term=" Seat ", decision="kept", reason="the ask says so")
    assert sketch_scope_issues(STASH, writes, [kept]) == []
    assert sketch_scope_issues(STASH, [["ledger-service/src/", "slot-service/src/"]], []) == []
    # No stash, no terms: nothing to ask.
    assert sketch_scope_issues(None, writes, []) == []
    assert decision_counts([EVIDENCED, kept]) == {"kept": 1, "reversed": 0, "reused": 1}


def _sketch(*, writes: list[str], decisions: list[ScopeDecision] | None = None) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [skeleton("S1").model_copy(update={"writes_under": writes})],
            "scope_decisions": decisions or [],
        }
    )


def _reasks(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


async def test_the_sketch_is_reasked_once_and_the_second_taken(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    first = _sketch(writes=["ledger-service/src/"])
    # The second answer still carries an issue (a bare route): taken. A surface the re-ask named,
    # left to a decision without a component id, is asked about once more (`round: 3`,
    # `kind: evidence`) - and that answer is taken, never asked again.
    second = _sketch(writes=["ledger-service/src/"], decisions=[ROUTE_ONLY])
    agent = StubAgent([first, second, second, _story_details("S1")])
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert [c.output_model for c in agent.calls[:3]] == [DesignSketch] * 3
    # The surface left without a story is asked for one once more, in its own call.
    assert len(agent.calls) == 5, "one re-ask, the one extra ask, the follow-up, the detail"
    assert [d.decision for d in design.scope_decisions] == ["reused"]
    event, extra = _reasks(led)
    assert extra["round"] == 3 and extra["kind"] == "evidence" and extra["open"] == ["slot-service"]
    assert event["issues"] == [
        {"kind": UNWRITTEN_UNDECIDED, "surface": "slot-service", "term": "seat"}
    ]
    assert event["taken"] is True
    assert event["left"] == [
        {"kind": REUSED_WITHOUT_EVIDENCE, "surface": "slot-service", "term": "seat"}
    ]


async def test_a_decided_sketch_is_not_reasked(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent(
        [_sketch(writes=["ledger-service/src/"], decisions=[EVIDENCED]), _story_details("S1")]
    )
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    # No scope round - and the decided surface no store could check is put to the role once for a
    # story (`scope_followup`, its own phase).
    assert len(agent.calls) == 3 and _reasks(led) == []

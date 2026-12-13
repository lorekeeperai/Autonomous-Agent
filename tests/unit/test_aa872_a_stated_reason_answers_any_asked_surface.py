"""A stated `not needed` reason is an answer to the extra scope ask, and every such answer is a
finding.

`<surface>: not needed` answers only a surface whose decision cited a component outside it. The
stated reason is accepted when it says something beyond the bare phrase
(`NOT_NEEDED_REASON_WORDS_MIN` words after it that are neither function words nor the surface's
own name) and is not the earlier decision repeated word for word. Every `not_needed` answer is a
`scope_not_needed` finding, listed directly after the `scope_open` ones in the delivery and
status pages: a needed surface dropped with a sentence is visible on the first page. A surface
cited inside itself: `test_aa882_not_needed_answers_only_a_citation_outside_its_surface.py`.
Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out, scope_evidence
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_UNASKED,
    DECIDED_WITHOUT_STORY,
    EVIDENCE_KIND,
    EVIDENCE_PROMPT_MAX_CHARS,
    EVIDENCE_ROUND,
    OUTCOME_UNSTATED,
    OUTSIDE_SURFACE,
    SCOPE_EVIDENCE_ISSUES_MAX,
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

STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is released again"},
)
NEIGHBOUR = "desk-service@main::route:POST:/api/v1/desk/seats/release"
HELD = Store(SLOT, NEIGHBOUR)
WHY = (
    # The reason names the ask's outcome (`released`) and the story that carries it.
    "the seat is released again by the desk in S1 and the slot store derives free seats from "
    "bookings"
)


def _decision(word: str, reason: str) -> ScopeDecision:
    return ScopeDecision(term="seat", decision=word, reason=reason)  # type: ignore[arg-type]


def _sketch(decisions: list[ScopeDecision]) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [
                skeleton("S1").model_copy(update={"writes_under": ["ledger-service/src/"]})
            ],
            "scope_decisions": decisions,
        }
    )


def _rounds(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


async def _author(tmp_path: Path, first: ScopeDecision, answer: ScopeDecision) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent([_sketch([first]), _sketch([answer]), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD)
    # A surface the ask leaves without a story is asked for one once more.
    asks = [c for c in agent.calls if c.output_model is DesignSketch]
    assert len(asks) == 2, "the sketch and ONE scope ask"
    assert len(agent.calls) <= 4, "then at most the follow-up, and the detail call"
    return led, agent


#: The citation lies OUTSIDE the surface - the one case `not needed` answers.
OUTSIDE = _decision("reused", f"the desk gives the seat back through {NEIGHBOUR}")


async def test_a_stated_reason_answers_a_surface_cited_outside_itself(tmp_path: Path) -> None:
    led, agent = await _author(
        tmp_path, OUTSIDE, _decision("kept", f"slot-service: not needed - {WHY}")
    )
    assert scope_evidence.OUTSIDE_SURFACE_PARAGRAPH in str(agent.calls[1].prompt)
    [extra] = _rounds(led)
    [given] = extra["answers"]
    assert given["answered"] == "not_needed" and "derives free seats" in given["detail"]
    assert extra["not_needed"] == ["slot-service"]
    assert extra["open"] == [] and extra["left"] == []
    # Out of `resolved`'s story / decision counts and out of `left`: its own key.
    assert extra["resolved"] == {
        "by_story": 0,
        "by_decision": 0,
        "left": 0,
        "not_needed": 1,
        "not_asked": 0,
    }


async def test_the_bare_phrase_is_not_a_reason(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path, OUTSIDE, _decision("kept", "slot-service: not needed"))
    [extra] = _rounds(led)
    [given] = extra["answers"]
    assert given["answered"] == "none" and "no reason" in given["detail"]
    assert extra["open"] == ["slot-service"] and extra["not_needed"] == []
    assert extra["resolved"]["not_needed"] == 0 and extra["resolved"]["left"] == 1


async def test_the_earlier_decision_repeated_is_not_a_reason(tmp_path: Path) -> None:
    # The first sketch already said it; no round asked (`decided_unasked`), the answer repeats it.
    # No citation lay outside the surface, so `not needed` is no answer here at all.
    said = _decision("kept", f"slot-service: not needed - {WHY}")
    led, _ = await _author(tmp_path, said, said)
    [extra] = _rounds(led)
    assert extra["issues"][0]["kind"] == DECIDED_UNASKED
    [given] = extra["answers"]
    assert given["answered"] == "none" and "does not answer this surface" in given["detail"]
    assert extra["open"] == ["slot-service"] and extra["not_needed"] == []
    # Where it may answer - a citation outside the surface - the reason asked about, repeated, is none.
    asked = EvidenceIssue(
        DECIDED_UNASKED, "slot-service", "seat", "", "why", OUTSIDE_SURFACE, said.reason
    )
    [again] = scope_evidence.judge(
        STASH,
        [["ledger-service/src/"]],
        [said],
        ["slot-service"],
        None,
        {"slot-service": "seat"},
        asked=[asked],
    )
    assert again.answered == "none" and "repeated" in again.detail


def test_what_counts_as_a_reason() -> None:
    reason = scope_evidence.not_needed_reason
    assert reason(f"slot-service: not needed - {WHY}", "slot-service") == WHY
    assert reason(f"Slot-Service: NOT NEEDED because {WHY}", "slot-service")
    # Too little after the phrase: the phrase alone, the surface's own name, function words.
    assert reason("slot-service: not needed", "slot-service") == ""
    assert (
        reason("slot-service: not needed for slot-service, the slot service", "slot-service") == ""
    )
    assert reason("slot-service: not needed because it is not so", "slot-service") == ""
    assert reason("slot-service: not needed - seats free themselves", "slot-service") == ""
    # The surface must be named, and the earlier reason repeated word for word is no reason.
    assert reason(f"not needed - {WHY}", "slot-service") == ""
    assert reason(f"slot-service: not needed - {WHY}", "") == ""
    said = f"slot-service: not needed - {WHY}"
    assert reason(said, "slot-service", earlier=f"  {said.upper()} ") == ""
    assert scope_evidence.NOT_NEEDED_REASON_WORDS_MIN == 4
    # The plain reading of the answer, for its other callers.
    assert scope_evidence.says_not_needed("slot-service: not needed", "slot-service")


def test_the_ask_says_it_for_a_citation_outside_its_surface_and_stays_within_its_bound() -> None:
    # Offered where the ask holds a citation outside its surface, nowhere else.
    plain = [
        EvidenceIssue(DECIDED_WITHOUT_STORY, "slot-service", "seat", "the seat is free", "why")
    ]
    assert "not needed" not in evidence_prompt(plain)
    assert "one of two" in evidence_prompt(plain)
    outside = [
        EvidenceIssue(
            DECIDED_WITHOUT_STORY,
            "slot-service",
            "seat",
            "the seat is free",
            "why",
            OUTSIDE_SURFACE,
        )
    ]
    prompt = evidence_prompt(outside)
    assert scope_evidence.OUTSIDE_SURFACE_PARAGRAPH in prompt
    assert "`<surface>: not needed`" in prompt and "listed as a finding" in prompt
    assert "one of two" in prompt
    # The worst case: the bound's count of surfaces, every quote at its cut, both marks, a tail.
    verdicts = [OUTCOME_UNSTATED, OUTSIDE_SURFACE]
    worst = [
        EvidenceIssue(
            DECIDED_WITHOUT_STORY,
            f"a-rather-long-surface-name-service-{n:02d}",
            "a term of several words " + "w" * 20,
            "n" * 400,
            "d" * 400,
            verdicts[n % 2],
        )
        for n in range(SCOPE_EVIDENCE_ISSUES_MAX + 3)
    ]
    assert len(evidence_prompt(worst)) <= EVIDENCE_PROMPT_MAX_CHARS


# --- the finding ----------------------------------------------------------------------------------


def _round(answers: list[dict[str, Any]], open_: list[str] | None = None) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": EVIDENCE_ROUND,
        "kind": EVIDENCE_KIND,
        "issues": [
            {"kind": DECIDED_UNASKED, "surface": a["surface"], "term": "seat"} for a in answers
        ],
        "taken": True,
        "left": [],
        "resolved": {"by_story": 0, "by_decision": 0, "left": len(open_ or [])},
        "answers": answers,
        "open": open_ or [],
        "not_needed": [a["surface"] for a in answers if a["answered"] == "not_needed"],
    }


NOT_NEEDED = {
    "surface": "slot-service",
    "term": "seat",
    "answered": "not_needed",
    "decision": "kept",
    "detail": f"slot-service: not needed - {WHY}",
}


def test_every_not_needed_answer_is_a_finding_with_the_ask_and_the_reason() -> None:
    d = design(_story("S1", writes=["ledger-service/src/"]))
    [finding] = left_out.scope_not_needed(STASH, d, [_round([NOT_NEEDED])], None)
    assert finding.kind == left_out.SCOPE_NOT_NEEDED == "scope_not_needed"
    assert finding.text.startswith("slot-service ")
    assert "'seat'" in finding.text and "the seat is released again" in finding.text
    assert "derives free seats" in finding.text
    assert left_out.SCOPE_NOT_NEEDED in left_out.KINDS
    assert left_out.SCOPE_NOT_NEEDED in left_out.SCOPE_LEFT_OUT_KINDS
    # A surface a story of the finished design writes after all is no finding.
    written = design(_story("S1", writes=["ledger-service/src/", "slot-service/src/"]))
    assert left_out.scope_not_needed(STASH, written, [_round([NOT_NEEDED])], None) == []
    # No extra ask, or none answered that way: none.
    assert left_out.scope_not_needed(STASH, d, [], None) == []


def test_the_findings_come_directly_after_the_open_ones() -> None:
    d = design(
        _story("S1", writes=["ledger-service/src/"]),
        decisions=[{"term": "seat", "decision": "kept", "reason": "the depot is a stand-in"}],
    )
    event = _round(
        [
            NOT_NEEDED,
            {"surface": "depot-service", "term": "seat", "answered": "none", "detail": "nothing"},
        ],
        ["depot-service"],
    )
    found = left_out.left_out_findings({}, d, [event], [], stash=STASH)
    kinds = [f.kind for f in found]
    assert kinds[:2] == [left_out.SCOPE_OPEN, left_out.SCOPE_NOT_NEEDED]
    sentences = left_out.open_first(["layering: something"], found)
    assert sentences[0].startswith("scope_open: depot-service")
    assert sentences[1].startswith("scope_not_needed: slot-service")
    assert sentences[2] == "layering: something"
    assert left_out.left_out_event(found)["counts"]["scope_not_needed"] == 1


def test_the_status_page_lists_them_after_the_open_surfaces() -> None:
    from autonomous_agent.nodes.terminal import open_scope_block

    d = design(_story("S1", writes=["ledger-service/src/"]))
    found = left_out.scope_not_needed(STASH, d, [_round([NOT_NEEDED])], None)
    opened = left_out.Finding(left_out.SCOPE_OPEN, "depot-service is in scope and open")
    block = open_scope_block({left_out.LEFT_OUT_KEY: [f.as_dict() for f in (*found, opened)]})
    lines = block.splitlines()
    assert lines[0].startswith("**Open in-scope surfaces:** 1")
    assert lines[1].startswith("- depot-service")
    assert lines[2].startswith("**Answered `not needed`:** 1")
    assert lines[3].startswith("- slot-service")
    # Without an open surface the block still shows them; without either it is empty.
    only = open_scope_block({left_out.LEFT_OUT_KEY: [f.as_dict() for f in found]})
    assert only.startswith("**Answered `not needed`:** 1")
    assert open_scope_block({left_out.LEFT_OUT_KEY: []}) == ""

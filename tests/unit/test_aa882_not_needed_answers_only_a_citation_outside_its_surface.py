"""`not needed` answers only a surface whose citation lay outside it.

`<surface>: not needed` is an answer only where the decision asked about cited a component of
another surface (`outside_surface`), and there only with a reason. Anywhere else the answer
leaves the surface open - `answered: none`, a `scope_open` finding - and the detail says so: a
stated reason accepted for any asked surface would drop parts the task needs. The ask's fixed
text offers `not needed` only in its `[outside its surface]` paragraph. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out, scope_evidence
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_UNASKED,
    DECIDED_WITHOUT_STORY,
    EVIDENCE_PROMPT_MAX_CHARS,
    NO_CITATION,
    OUTCOME_UNSERVED,
    OUTCOME_UNSTATED,
    OUTSIDE_SURFACE,
    REUSED_UNSUPPORTED,
    SCOPE_EVIDENCE_ISSUES_MAX,
    UNWRITTEN_UNASKED,
    EvidenceIssue,
    StoreLookup,
    evidence_prompt,
    judge,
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

NEIGHBOUR = "desk-service@main::route:POST:/api/v1/desk/seats/release"
STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is released again"},
)
HELD = Store(SLOT, NEIGHBOUR)
WRITES = [["ledger-service/src/"]]
WHY = (
    # The reason names the ask's outcome (`released`) and the story that carries it.
    "the seat is released again by the desk in S1 and the slot store derives free seats from "
    "bookings"
)


def _decision(word: str, reason: str) -> ScopeDecision:
    return ScopeDecision(term="seat", decision=word, reason=reason)  # type: ignore[arg-type]


REASONED = _decision("kept", f"slot-service: not needed - {WHY}")
BARE = _decision("kept", "slot-service: not needed")
#: The citation lies inside the surface and does not show the outcome (`outcome_unserved`).
INSIDE = _decision("reused", f"seats are held through {SLOT}")
#: The citation lies in another surface (`outside_surface`).
OUTSIDE = _decision("reused", f"the desk gives the seat back through {NEIGHBOUR}")


def _judged(issue: EvidenceIssue, answer: ScopeDecision) -> scope_evidence.Standing:
    [standing] = judge(
        STASH,
        WRITES,
        [answer],
        ["slot-service"],
        None,
        {"slot-service": "seat"},
        StoreLookup(HELD),
        asked=[issue],
        stories=["S1"],  # the sketch's stories, which a `not needed` reason may name
    )
    return standing


def _issue(kind: str, verdict: str, reason: str = "an earlier decision") -> EvidenceIssue:
    return EvidenceIssue(
        kind, "slot-service", "seat", "the seat is released again", "why", verdict, reason
    )


# --- the judgement --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "verdict"),
    [
        (REUSED_UNSUPPORTED, OUTCOME_UNSERVED),
        (DECIDED_WITHOUT_STORY, NO_CITATION),
        (DECIDED_WITHOUT_STORY, ""),
        (DECIDED_WITHOUT_STORY, OUTCOME_UNSERVED),
        (DECIDED_WITHOUT_STORY, OUTCOME_UNSTATED),
        (DECIDED_UNASKED, NO_CITATION),
        (UNWRITTEN_UNASKED, ""),
    ],
)
def test_a_reasoned_not_needed_leaves_any_other_surface_open(kind: str, verdict: str) -> None:
    standing = _judged(_issue(kind, verdict), REASONED)
    assert standing.answered == "none"
    assert "`not needed` does not answer this surface" in standing.detail
    assert scope_evidence.open_after([standing]) == ["slot-service"]


def test_a_reasoned_not_needed_answers_a_citation_outside_its_surface() -> None:
    standing = _judged(_issue(REUSED_UNSUPPORTED, OUTSIDE_SURFACE), REASONED)
    assert standing.answered == "not_needed" and standing.verdict == OUTSIDE_SURFACE
    assert "derives free seats" in standing.detail
    assert scope_evidence.open_after([standing]) == []
    # Whatever kind the surface was asked under, it is the verdict that decides.
    assert _judged(_issue(DECIDED_WITHOUT_STORY, OUTSIDE_SURFACE), REASONED).answered == (
        "not_needed"
    )


def test_without_a_reason_a_citation_outside_its_surface_stays_open() -> None:
    bare = _judged(_issue(REUSED_UNSUPPORTED, OUTSIDE_SURFACE), BARE)
    assert bare.answered == "none" and "no reason" in bare.detail
    few = _judged(
        _issue(REUSED_UNSUPPORTED, OUTSIDE_SURFACE),
        _decision("kept", "slot-service: not needed - seats free themselves"),
    )
    assert few.answered == "none" and "no reason" in few.detail
    # The decision the ask was about, repeated word for word, is no reason either.
    repeat = _judged(_issue(REUSED_UNSUPPORTED, OUTSIDE_SURFACE, REASONED.reason), REASONED)
    assert repeat.answered == "none" and "repeated" in repeat.detail


# --- the round, as the event records it -----------------------------------------------------------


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


async def _round(tmp_path: Path, first: ScopeDecision, answer: ScopeDecision) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent([_sketch([first]), _sketch([answer]), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD)
    # A surface the ask leaves without a story is asked for one once more.
    asks = [c for c in agent.calls if c.output_model is DesignSketch]
    assert len(asks) == 2, "the sketch and ONE scope ask"
    assert len(agent.calls) <= 4, "then at most the follow-up, and the detail call"
    [extra] = [
        e
        for e in read_trace(led)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]
    return extra, str(agent.calls[1].prompt)


async def test_a_surface_cited_inside_itself_stays_open_and_is_no_not_needed_finding(
    tmp_path: Path,
) -> None:
    extra, prompt = await _round(tmp_path, INSIDE, REASONED)
    assert extra["issues"][0]["verdict"] == OUTCOME_UNSERVED
    assert "not needed" not in prompt
    [given] = extra["answers"]
    assert given["answered"] == "none"
    assert "`not needed` does not answer this surface" in given["detail"]
    assert extra["open"] == ["slot-service"] and extra["not_needed"] == []
    assert [i["surface"] for i in extra["left"]] == ["slot-service"]
    assert extra["resolved"] == {
        "by_story": 0,
        "by_decision": 0,
        "left": 1,
        "not_needed": 0,
        "not_asked": 0,
    }
    d = design(_story("S1", writes=["ledger-service/src/"]))
    assert left_out.scope_not_needed(STASH, d, [extra], None) == []


async def test_a_citation_outside_its_surface_is_answered_and_is_a_finding(tmp_path: Path) -> None:
    extra, prompt = await _round(tmp_path, OUTSIDE, REASONED)
    assert extra["issues"][0]["verdict"] == OUTSIDE_SURFACE
    assert "`<surface>: not needed`" in prompt
    [given] = extra["answers"]
    assert given["answered"] == "not_needed"
    assert extra["open"] == [] and extra["not_needed"] == ["slot-service"]
    assert extra["resolved"]["not_needed"] == 1 and extra["resolved"]["left"] == 0
    d = design(_story("S1", writes=["ledger-service/src/"]))
    [finding] = left_out.scope_not_needed(STASH, d, [extra], None)
    assert finding.kind == "scope_not_needed" and finding.text.startswith("slot-service ")
    assert "derives free seats" in finding.text


async def test_a_citation_outside_its_surface_without_a_reason_stays_open(tmp_path: Path) -> None:
    extra, _ = await _round(tmp_path, OUTSIDE, BARE)
    [given] = extra["answers"]
    assert given["answered"] == "none" and "no reason" in given["detail"]
    assert extra["open"] == ["slot-service"] and extra["not_needed"] == []


# --- the ask's fixed text -------------------------------------------------------------------------


def _worst(verdicts: list[str]) -> list[EvidenceIssue]:
    return [
        EvidenceIssue(
            DECIDED_WITHOUT_STORY,
            f"a-rather-long-surface-name-service-{n:02d}",
            "a term of several words " + "w" * 20,
            "n" * 400,
            "d" * 400,
            verdicts[n % len(verdicts)],
        )
        for n in range(SCOPE_EVIDENCE_ISSUES_MAX + 3)
    ]


def test_the_ask_offers_not_needed_only_for_a_citation_outside_its_surface() -> None:
    for verdict in ("", NO_CITATION, OUTCOME_UNSERVED, OUTCOME_UNSTATED):
        prompt = evidence_prompt([_issue(DECIDED_WITHOUT_STORY, verdict)])
        assert "not needed" not in prompt, verdict
        assert "For each, one of two:" in prompt and "one of three" not in prompt
        assert "when no such component exists, the answer is a story." in prompt
    mixed = evidence_prompt(
        [
            _issue(DECIDED_WITHOUT_STORY, OUTCOME_UNSERVED),
            EvidenceIssue(REUSED_UNSUPPORTED, "depot-service", "seat", "", "why", OUTSIDE_SURFACE),
        ]
    )
    assert "For each, one of two:" in mixed
    offering = [line for line in mixed.splitlines() if "not needed" in line]
    assert len(offering) == 1 and offering[0].startswith("[outside its surface]:")
    assert "`<surface>: not needed` and why" in offering[0]
    assert "in your own words" in offering[0] and "repeated" in offering[0]
    assert "only" in offering[0], "the paragraph says the answer is for such a surface only"


def test_the_ask_stays_within_its_bound_at_its_worst() -> None:
    longest = max(
        len(evidence_prompt(_worst(verdicts)))
        for verdicts in (
            [OUTCOME_UNSTATED, OUTSIDE_SURFACE],
            [OUTSIDE_SURFACE],
            [OUTCOME_UNSTATED],
            [""],
        )
    )
    assert longest <= EVIDENCE_PROMPT_MAX_CHARS

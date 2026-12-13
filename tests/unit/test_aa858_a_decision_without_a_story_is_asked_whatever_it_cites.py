"""A surface settled by a decision and no story is asked about whatever the decision cites, and
one kept by a first-sketch decision no round named is asked too.

Every unwritten surface under a decision is in the one extra ask unless the store lookup bears
the decision out (a component of that surface whose name or route shows the outcome the ask
phrases): `decided_without_story` when a taken round named it, `decided_unasked` when none did -
also for a surface only the decision ties to an in-scope term (its reason cites a component
there). The issues are ordered so the ask's bound cuts the least likely to matter. Without a
store no such issue is raised. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_WITHOUT_STORY,
    REUSED_UNSUPPORTED,
    SCOPE_EVIDENCE_ISSUES_MAX,
    UNWRITTEN_UNASKED,
    EvidenceIssue,
    StoreLookup,
    evidence_issues,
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
from tests.unit.test_scope_reads_writes import GATEWAY, LEDGER, SLOT, _term, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

#: `slot-service` is in scope: the ask wants the seat given back. It holds a route that reserves
#: and one that releases; `depot-service` is named by no term.
RELEASE = "slot-service@main::route:POST:/api/v1/slots/release"
DEPOT = "depot-service@main::route:POST:/api/v1/depot/stock"
STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is released again"},
    {**_term("card", "excluded", GATEWAY), "ask_phrase": "paid by card"},
)
WRITES = [["ledger-service/src/"]]


def _kept(term: str, reason: str) -> ScopeDecision:
    return ScopeDecision(term=term, decision="kept", reason=reason)


KEPT_HELD = _kept("seat", f"seats are untouched: {SLOT} stays as it is")
KEPT_SERVING = _kept("seat", f"the seat is released by {RELEASE} today")


def _issues(decisions: list[ScopeDecision], store: Store | None, **kw: Any) -> list[EvidenceIssue]:
    lookup = StoreLookup(store) if store is not None else None
    judged = judge(STASH, WRITES, decisions, lookup=lookup)
    return evidence_issues(STASH, WRITES, decisions, standings=judged, **kw)


def test_a_decision_citing_a_held_component_and_no_story_is_asked() -> None:
    # The round named the surface; the decision cites a component the store holds - it reserves.
    [issue] = _issues([KEPT_HELD], Store(SLOT), named=["slot-service"], quoted=["slot-service"])
    assert issue.kind == DECIDED_WITHOUT_STORY and issue.surface == "slot-service"
    assert issue.verdict == "outcome_unserved" and "released" in issue.detail
    assert issue.as_dict()["verdict"] == "outcome_unserved"


def test_a_decision_the_lookup_bears_out_is_not_asked() -> None:
    assert _issues([KEPT_SERVING], Store(RELEASE), named=["slot-service"]) == []


def test_a_first_sketch_decision_no_round_named_is_asked() -> None:
    [issue] = _issues([KEPT_HELD], Store(SLOT))
    assert issue.kind == "decided_unasked" and issue.surface == "slot-service"
    # A bare sentence no round asked about is asked too.
    [bare] = _issues([_kept("seat", "the ask keeps seats")], Store(SLOT))
    assert bare.kind == "decided_unasked"


def test_a_surface_only_the_decision_ties_to_an_in_scope_term_is_asked() -> None:
    # `depot-service` is cited by no term; the decision on the in-scope `seat` keeps it out.
    decisions = [KEPT_SERVING, _kept("seat", f"the depot's {DEPOT} is a stand-in and not extended")]
    [issue] = _issues(decisions, Store(RELEASE, DEPOT))
    assert (issue.kind, issue.surface, issue.term) == ("decided_unasked", "depot-service", "seat")
    assert "the seat is released again" == issue.needed
    # A story that writes it, or a decision on an excluded term, asks nothing.
    lookup = StoreLookup(Store(RELEASE, DEPOT))
    written = [*WRITES, ["depot-service/src/"]]
    judged = judge(STASH, written, decisions, lookup=lookup)
    assert evidence_issues(STASH, written, decisions, standings=judged) == []
    excluded = [KEPT_SERVING, _kept("card", f"cards stay out: {GATEWAY}")]
    assert _issues(excluded, Store(RELEASE, GATEWAY)) == []


def test_each_surface_of_one_term_is_read_against_its_own_decision() -> None:
    both = stash(
        _term("account", "in_scope", LEDGER),
        {**_term("seat", "in_scope", SLOT, DEPOT), "ask_phrase": "the seat is released again"},
    )
    decisions = [
        _kept("seat", f"slot-service: released by {RELEASE}"),
        _kept("seat", f"depot-service: {DEPOT} is unchanged"),
    ]
    judged = judge(both, WRITES, decisions, lookup=StoreLookup(Store(RELEASE, DEPOT)))
    assert [(s.surface, s.answered, s.verdict) for s in judged] == [
        ("depot-service", "none", "outcome_unserved"),
        ("slot-service", "component", "supported"),
    ]


def test_without_a_store_a_cited_decision_stands_as_before() -> None:
    assert _issues([KEPT_HELD], None, named=["slot-service"]) == []


def test_the_issues_most_likely_to_matter_come_first() -> None:
    wide = stash(
        _term("account", "in_scope", LEDGER),
        {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is released again"},
        {**_term("stock", "in_scope", DEPOT), "ask_phrase": "stock is counted"},
        {**_term("mail", "in_scope", "mail-service@main::mail.Sender.send"), "ask_phrase": "x"},
        {**_term("audit", "in_scope", "audit-service@main::audit.Log.write"), "ask_phrase": "y"},
    )
    decisions = [
        _kept("audit", "audits stay"),
        ScopeDecision(term="stock", decision="reused", reason=f"read through {DEPOT}"),
        _kept("seat", "seats stay"),
    ]
    judged = judge(wide, WRITES, decisions, lookup=StoreLookup(Store(DEPOT)))
    issues = evidence_issues(wide, WRITES, decisions, named=["slot-service"], standings=judged)
    assert [(i.kind, i.surface) for i in issues] == [
        (REUSED_UNSUPPORTED, "depot-service"),
        (DECIDED_WITHOUT_STORY, "slot-service"),
        (UNWRITTEN_UNASKED, "mail-service"),
        ("decided_unasked", "audit-service"),
    ]


def test_the_ask_names_eight_surfaces_and_stays_readable() -> None:
    from autonomous_agent.nodes.scope_evidence import EVIDENCE_PROMPT_MAX_CHARS

    assert SCOPE_EVIDENCE_ISSUES_MAX == 8
    issues = [
        EvidenceIssue(
            "decided_unasked", f"surface-{n}", "seat", "x " * 60, "y " * 200, "outside_surface"
        )
        for n in range(SCOPE_EVIDENCE_ISSUES_MAX + 1)
    ]
    prompt = evidence_prompt(issues)
    assert len(prompt) <= EVIDENCE_PROMPT_MAX_CHARS == 5000 and "(+1 more)" in prompt
    assert f"surface-{SCOPE_EVIDENCE_ISSUES_MAX - 1}" in prompt


# --- the sketch ----------------------------------------------------------------------------------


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


async def test_a_round_settled_by_a_held_citation_gets_the_extra_ask(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    first = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_HELD])
    written = _sketch(writes=["ledger-service/src/", "slot-service/src/"])
    agent = StubAgent([first, decided, written, _story_details("S1")])
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=Store(SLOT, RELEASE)
    )
    assert len(agent.calls) == 4, "the sketch, the re-ask, ONE more ask, the detail call"
    first_round, extra = _rounds(led)
    assert first_round["resolved"] == {"by_story": 0, "by_decision": 1, "left": 0}
    assert extra["round"] == 3 and extra["issues"][0]["kind"] == DECIDED_WITHOUT_STORY
    assert "slot-service" in str(agent.calls[2].prompt)
    assert extra["answers"][0]["answered"] == "story" and extra["open"] == []


async def test_a_first_sketch_decision_gets_the_extra_ask_and_no_other_round(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    first = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_HELD])
    agent = StubAgent([first, first, _story_details("S1")])
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=Store(SLOT)
    )
    assert len(agent.calls) == 4, "the sketch, ONE ask, the follow-up (AA-886), the detail call"
    [extra] = _rounds(led)
    assert extra["round"] == 3 and extra["issues"][0]["kind"] == "decided_unasked"
    assert extra["open"] == ["slot-service"], "repeated: reported open, never a halt"

"""Scope findings read what the design writes.

An excluded term whose evidence names a service an in-scope term also cites raises no
`scope_excluded_touched` when the design changes that service for the in-scope term, and an in-scope
surface that is only *called* through its existing routes, never written, is recorded. The Architect may
state that as `reused` in `scope_decisions` and `design_gate` records it beside the surface.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    IntegrationPoint,
    ScopeDecision,
    UserStory,
)
from autonomous_agent.nodes.scope import (
    SCOPE_EXCLUDED_TOUCHED,
    SCOPE_IN_SCOPE_UNTOUCHED,
    SCOPE_IN_SCOPE_UNWRITTEN,
    UNWRITTEN_PHASE,
    design_scope_findings,
    in_scope_unwritten,
    story_writes,
    unwritten_event,
)
from tests.unit.test_scope import DESIGN_GUIDANCE

#: Neutral estate: `ledger-service` settles the in-scope account and is cited by the excluded `card`
#: too; `slot-service` is the in-scope surface the design only calls; `gateway-service` is card-only.
LEDGER = "ledger-service@main::route:POST:/api/v1/ledger/settle"
SLOT = "slot-service@main::route:POST:/api/v1/slots/reserve"
GATEWAY = "gateway-service@main::route:POST:/api/v1/gateway/charge"


def _term(term: str, resolution: str, *evidence: str) -> dict[str, Any]:
    return {
        "requirement": "R1",
        "term": term,
        "kind": "surface",
        "resolution": resolution,
        "evidence": list(evidence),
        "reason": "looked up",
    }


def stash(*terms: dict[str, Any]) -> dict[str, Any]:
    return {"terms": list(terms), "counts": {}, "findings": [], "reasked_terms": []}


def _point(service: str, evidence: str) -> IntegrationPoint:
    return IntegrationPoint(service=service, api="POST /x", direction="push", evidence=evidence)


def _story(
    sid: str, *, writes: list[str], calls: list[IntegrationPoint] | None = None
) -> UserStory:
    return UserStory(
        id=sid,
        requirement_ids=["R1"],
        title="t",
        description="d",
        integration_points=calls or [],
        test_plan=["one"],
        measurable_done="done",
        writes_under=writes,
    )


def design(*stories: UserStory, decisions: list[dict[str, Any]] | None = None) -> Design:
    return Design(
        markdown="# d",
        stories=list(stories),
        guidance=DESIGN_GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
        scope_decisions=[ScopeDecision.model_validate(d) for d in decisions or []],
    )


# --- an excluded term skips the surfaces an in-scope term also cites ------------------------------


def test_excluded_term_sharing_a_surface_with_an_in_scope_term_is_not_touched() -> None:
    record = stash(
        _term("account", "in_scope", LEDGER),
        _term("card", "excluded", LEDGER),
    )
    d = design(_story("S1", writes=["ledger-service/src/main/java/"]))
    assert [f.kind for f in design_scope_findings(record, d)] == []


def test_an_unshared_surface_of_an_excluded_term_is_still_touched() -> None:
    record = stash(
        _term("account", "in_scope", LEDGER),
        _term("card", "excluded", LEDGER, GATEWAY),
    )
    d = design(
        _story("S1", writes=["ledger-service/src/main/java/"]),
        _story("S2", writes=["gateway-service/src/main/java/"]),
    )
    findings = design_scope_findings(record, d)
    assert [f.kind for f in findings] == [SCOPE_EXCLUDED_TOUCHED]
    assert "gateway-service" in findings[0].text and "ledger-service" not in findings[0].text
    assert "S2" in findings[0].text


def test_an_in_scope_term_without_evidence_shares_nothing() -> None:
    record = stash(_term("account", "in_scope"), _term("card", "excluded", LEDGER))
    d = design(_story("S1", writes=["ledger-service/src/"]))
    assert [f.kind for f in design_scope_findings(record, d)] == [SCOPE_EXCLUDED_TOUCHED]


# --- an in-scope surface named but never written -------------------------------------------------


def _called_design(decisions: list[dict[str, Any]] | None = None) -> Design:
    return design(
        _story(
            "S1",
            writes=["ledger-service/src/main/java/"],
            calls=[_point("slot-service", SLOT)],
        ),
        _story("S2", writes=["ledger-service/src/test/"], calls=[_point("slot-service", SLOT)]),
        decisions=decisions,
    )


def test_story_writes_reads_only_writes_under() -> None:
    writes = story_writes(_called_design())
    assert writes == {"ledger-service": {"S1", "S2"}}


def test_an_in_scope_surface_only_called_is_unwritten() -> None:
    record = stash(_term("account", "in_scope", LEDGER), _term("seat", "in_scope", SLOT))
    findings = design_scope_findings(record, _called_design())
    assert [f.kind for f in findings] == [SCOPE_IN_SCOPE_UNWRITTEN]
    assert "slot-service" in findings[0].text and "S1, S2" in findings[0].text
    assert "'seat'" in findings[0].text
    rows = in_scope_unwritten(record, _called_design())
    assert rows == [{"surface": "slot-service", "terms": ["seat"], "stories": ["S1", "S2"]}]


def test_a_written_surface_and_an_unnamed_surface_are_not_unwritten() -> None:
    record = stash(_term("seat", "in_scope", SLOT))
    written = design(
        _story("S1", writes=["slot-service/src/"], calls=[_point("slot-service", SLOT)])
    )
    assert in_scope_unwritten(record, written) == []
    assert design_scope_findings(record, written) == []
    unnamed = design(_story("S1", writes=["ledger-service/src/"]))
    # A surface no story calls is unwritten too (one list for the re-ask, the
    # finding and the event); the term's finding stays `untouched`, said once.
    assert in_scope_unwritten(record, unnamed) == [
        {"surface": "slot-service", "terms": ["seat"], "stories": []}
    ]
    assert [f.kind for f in design_scope_findings(record, unnamed)] == [SCOPE_IN_SCOPE_UNTOUCHED]


def test_excluded_terms_never_count_as_unwritten() -> None:
    record = stash(_term("card", "excluded", SLOT))
    assert in_scope_unwritten(record, _called_design()) == []


def test_unknown_shapes_are_empty() -> None:
    assert in_scope_unwritten(None, _called_design()) == []
    assert in_scope_unwritten({"terms": "x"}, _called_design()) == []
    assert unwritten_event(None, _called_design()) is None


# --- `reused` and the event ----------------------------------------------------------------------


def test_scope_decision_accepts_reused_and_keeps_the_old_values() -> None:
    for value in ("kept", "reversed", "reused"):
        assert ScopeDecision(term="seat", decision=value).decision == value  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ScopeDecision(term="seat", decision="ignored")  # type: ignore[arg-type]


def test_the_event_records_the_stated_decision_by_term() -> None:
    record = stash(_term("seat", "in_scope", SLOT))
    stated = _called_design(
        [{"term": "  Seat ", "decision": "reused", "reason": "POST /api/v1/slots/reserve"}]
    )
    event = unwritten_event(record, stated)
    assert event == {
        "node": "design_gate",
        "phase": UNWRITTEN_PHASE,
        "surfaces": [
            {
                "surface": "slot-service",
                "terms": ["seat"],
                "stories": ["S1", "S2"],
                "stated": "reused",
            }
        ],
    }
    silent = unwritten_event(record, _called_design())
    assert silent is not None and silent["surfaces"][0]["stated"] == "none"
    assert unwritten_event(stash(_term("seat", "in_scope", LEDGER)), _called_design()) is None


async def test_design_gate_writes_the_unwritten_event_only_with_the_finding(
    tmp_path: Path,
) -> None:
    from autonomous_agent.ledger import read_trace
    from autonomous_agent.nodes.design_gate import build_design_gate
    from autonomous_agent.nodes.req_gate import build_req_gate
    from tests.unit.test_scope import _ledger, requirement, requirement_set, term

    led = _ledger(tmp_path)
    rs = requirement_set(
        requirement(
            "R1",
            scope_terms=[
                term(term="account", kind="surface", resolution="in_scope", evidence=[LEDGER]),
                term(term="seat", kind="surface", resolution="in_scope", evidence=[SLOT]),
            ],
        )
    )
    await build_req_gate(led).invoke_async(rs.model_dump_json(), led)
    d = _called_design([{"term": "seat", "decision": "reused", "reason": "POST /reserve"}])
    await build_design_gate(led).invoke_async(d.model_dump_json(), led)
    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    [scope] = [e for e in events if e.get("phase") == "scope"]
    assert [f["kind"] for f in scope["findings"]] == [SCOPE_IN_SCOPE_UNWRITTEN]
    [unwritten] = [e for e in events if e.get("phase") == UNWRITTEN_PHASE]
    assert unwritten["surfaces"][0]["stated"] == "reused"

    other = _ledger(tmp_path / "written")
    await build_req_gate(other).invoke_async(rs.model_dump_json(), other)
    written = design(
        _story("S1", writes=["ledger-service/src/", "slot-service/src/"]),
    )
    await build_design_gate(other).invoke_async(written.model_dump_json(), other)
    assert [
        e
        for e in read_trace(other)
        if e["node"] == "design_gate" and e.get("phase") == UNWRITTEN_PHASE
    ] == []

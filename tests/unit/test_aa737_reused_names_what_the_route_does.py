"""A `reused` scope decision must say what the existing route already does.

A surface decided `reused` is left out of the design. At the design gate each `reused` decision's
reason is read: it must cite the route or component it reuses AND name what that already does.
Otherwise the finding `reused_unchecked` - reported (the `left_out` event, the delivery findings,
the gate's `scope` findings), never a halt. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready
from tests.unit.test_design_gate import _ledger, _state, design, story

GOOD = (
    "Credits go through the existing route GET /api/v1/alpha/credit/{userId}/{amount} "
    "(alpha-service@main::alpha.service.AlphaServiceImpl.credit#2:ab12cd), which already adds the "
    "amount to the account balance."
)
CITED_ONLY = (
    "Reused through the existing route GET /api/v1/alpha/credit/{userId}/{amount} "
    "(alpha-service@main::alpha.service.AlphaServiceImpl.credit#2:ab12cd)."
)


def _decision(decision: str, reason: str, term: str = "payout") -> ScopeDecision:
    return ScopeDecision(term=term, decision=decision, reason=reason)  # type: ignore[arg-type]


def _with(*decisions: ScopeDecision):  # type: ignore[no-untyped-def]
    subject = design(story("S-1"))
    return subject.model_copy(update={"scope_decisions": list(decisions)})


def test_evidence_naming_the_route_and_what_it_does_passes() -> None:
    assert left_out.reused_unchecked(_with(_decision("reused", GOOD))) == []


@pytest.mark.parametrize(
    ("reason", "says"),
    [
        ("", "cites no route or component"),
        ("alpha-service is reused.", "cites no route or component"),
        ("The payout surface is reused as it is.", "cites no route or component"),
        (CITED_ONLY, "does not say what"),
    ],
)
def test_no_evidence_or_only_the_surface_is_a_finding(reason: str, says: str) -> None:
    findings = left_out.reused_unchecked(_with(_decision("reused", reason)))
    assert [f.kind for f in findings] == [left_out.REUSED_UNCHECKED]
    assert "'payout'" in findings[0].text and says in findings[0].text
    # It says what to write instead.
    assert "what it already does" in findings[0].text


def test_other_decisions_are_untouched() -> None:
    subject = _with(_decision("kept", "left alone", "alpha"), _decision("reversed", "", "beta"))
    assert left_out.reused_unchecked(subject) == []
    assert left_out.reused_unchecked(design(story("S-1"))) == []


async def test_the_gate_reports_it_and_does_not_refuse(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    subject = _with(
        _decision("reused", "alpha-service is reused."), _decision("reused", GOOD, "food")
    )
    result = await build_design_gate(led).invoke_async(subject.model_dump_json(), led)
    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.REUSED_UNCHECKED] == 1
    assert [f for f in led[DELIVERY_KEY]["findings"] if f.startswith(left_out.REUSED_UNCHECKED)]


def test_status_lists_it_among_the_scope_findings(tmp_path: Path) -> None:
    from autonomous_agent.nodes.scope import SCOPE_KEY
    from autonomous_agent.nodes.terminal import _scope_section

    finding = left_out.reused_unchecked(_with(_decision("reused", "")))[0]
    led = _ledger(tmp_path)
    led[SCOPE_KEY] = {"terms": [{"requirement": "R-1", "term": "payout", "kind": "surface"}]}
    led[left_out.LEFT_OUT_KEY] = [finding.as_dict()]
    assert f"`{left_out.REUSED_UNCHECKED}`" in _scope_section(led)

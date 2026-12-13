"""The plan's reach record carries the design's dismissals.

`task_gate` classifies every reached service against the plan's own `blast_radius.summary` and
against the design gate's dismissals: a service the Architect dismissed by name reads `dismissed`
in the plan record, marked `by: design`, and only what neither artifact addressed stays
`unaddressed`.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import BlastRadius, Design
from autonomous_agent.grounding.reach import (
    REACH_KEY,
    REACH_PHASE,
    REACH_UNADDRESSED,
    reach_record,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.task_gate import _record_plan_reach
from tests.unit.test_design_gate import GUIDANCE as DESIGN_GUIDANCE
from tests.unit.test_reach import STASH, _ledger, _story
from tests.unit.test_task_gate import plan as make_plan
from tests.unit.test_task_gate import task as make_task


def test_a_service_dismissed_at_design_reads_dismissed_not_unaddressed() -> None:
    record = reach_record(
        STASH,
        named_surfaces={"alpha-service", "beta-ui"},
        summary="epsilon reads nothing this plan changes",
        changed=[],
        artifact="plan",
        dismissed_at_design=["gamma-events@main", "beta-ui@main", "not-reached@main"],
    )
    # Covered wins over a carried dismissal; the plan's own dismissal carries no mark.
    assert [r["service"] for r in record.covered] == ["beta-ui@main"]
    assert record.dismissed == [
        {
            "service": "gamma-events@main",
            "source": "blast_radius/alpha-service@main.upstream.md",
            "by": "design",
        },
        {"service": "epsilon@main", "source": "blast_radius/alpha-service@main.downstream.md"},
    ]
    assert record.dismissed_by_design == ["gamma-events@main"]
    # An undismissed one stays unaddressed, and the finding counts it alone.
    assert [r["service"] for r in record.unaddressed] == ["delta-svc@main"]
    (finding,) = [f for f in record.findings if f["kind"] == REACH_UNADDRESSED]
    assert "named 1 service(s)" in finding["text"] and "gamma-events" not in finding["text"]


def test_without_carried_dismissals_the_record_reads_as_before() -> None:
    record = reach_record(STASH, {"alpha-service"}, "delta-svc is unaffected", [])
    assert [r["service"] for r in record.dismissed] == ["delta-svc@main"]
    assert all("by" not in r for r in record.dismissed) and record.dismissed_by_design == []
    assert len(record.unaddressed) == 3


def test_the_task_gate_carries_the_design_gates_dismissals(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[DESIGN_KEY] = Design(
        markdown="# d",
        stories=[_story("S-1", writes_under=["alpha-service/src/"])],
        guidance=DESIGN_GUIDANCE,
        blast_radius=BlastRadius(summary="gamma-events and delta-svc read nothing changed here"),
    ).model_dump(mode="json")
    design_reach = reach_record(
        STASH, {"alpha-service"}, "gamma-events and delta-svc read nothing changed here", []
    )
    led[REACH_KEY] = {"architect_design": design_reach.as_dict()}
    # The merged plan's summary names none of them.
    _record_plan_reach(led, make_plan(make_task("T-1", stories=["S-1"])))
    (event,) = [
        e for e in read_trace(led) if e["node"] == "blast_radius" and e.get("phase") == REACH_PHASE
    ]
    assert event["role"] == "developer"
    assert sorted(r["service"] for r in event["dismissed"]) == [
        "delta-svc@main",
        "gamma-events@main",
    ]
    assert all(r["by"] == "design" for r in event["dismissed"])
    assert event["dismissed_by_design"] == ["delta-svc@main", "gamma-events@main"]
    assert sorted(r["service"] for r in event["unaddressed"]) == ["beta-ui@main", "epsilon@main"]
    assert led[REACH_KEY]["developer"]["dismissed_by_design"] == event["dismissed_by_design"]
    # The design's own record is untouched.
    assert led[REACH_KEY]["architect_design"] == design_reach.as_dict()

"""Scope findings read what the design writes.

One pass through the product's own pieces: the Business record keeps an
in-scope `account` term and an excluded `card` term that both cite the settlement service, and an in-scope
`seat` term whose service the design only calls. The Architect's sketch states `reused` for the seat
surface; the assembled design goes through `req_gate` and `design_gate`; the `scope` event carries no
`scope_excluded_touched` and one `scope_in_scope_unwritten`; the `unwritten` event records `reused`; the
facts dump counts the finding kind.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.harness import flow_facts
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import build_req_gate
from autonomous_agent.nodes.scope import (
    SCOPE_EXCLUDED_TOUCHED,
    SCOPE_IN_SCOPE_UNWRITTEN,
    UNWRITTEN_PHASE,
)
from autonomous_agent.nodes.segments import assemble_design
from tests.harness.test_flow_facts import synthetic_run
from tests.unit.test_scope import _ledger, requirement, requirement_set, term
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _point, _story
from tests.unit.test_segments import design_sketch


async def test_exit_criteria_scope_reads_writes(tmp_path: Path) -> None:
    led = _ledger(tmp_path / "run")
    rs = requirement_set(
        requirement(
            "R1",
            scope_terms=[
                term(term="account", kind="surface", resolution="in_scope", evidence=[LEDGER]),
                term(term="card", kind="channel", resolution="excluded", evidence=[LEDGER]),
                term(term="seat", kind="surface", resolution="in_scope", evidence=[SLOT]),
            ],
        )
    )
    await build_req_gate(led).invoke_async(rs.model_dump_json(), led)

    sketch = design_sketch("S1").model_copy(
        update={
            "scope_decisions": [
                ScopeDecision(
                    term="Seat",
                    decision="reused",
                    reason="called through POST /api/v1/slots/reserve",
                )
            ]
        }
    )
    s1 = _story(
        "S1", writes=["ledger-service/src/main/java/"], calls=[_point("slot-service", SLOT)]
    )
    design = assemble_design(sketch, [[s1]])
    await build_design_gate(led).invoke_async(design.model_dump_json(), led)

    events = [e for e in read_trace(led) if e["node"] == "design_gate"]
    [scope] = [e for e in events if e.get("phase") == "scope"]
    kinds = [f["kind"] for f in scope["findings"]]
    assert SCOPE_EXCLUDED_TOUCHED not in kinds
    assert kinds == [SCOPE_IN_SCOPE_UNWRITTEN]
    [unwritten] = [e for e in events if e.get("phase") == UNWRITTEN_PHASE]
    assert unwritten["surfaces"] == [
        {"surface": "slot-service", "terms": ["seat"], "stories": ["S1"], "stated": "reused"}
    ]

    # The facts dump counts the kind off the `scope` event it reads.
    run = synthetic_run(tmp_path / "dump")
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    with trace.open("a", encoding="utf-8") as fh:
        for e in [e for e in read_trace(led) if e.get("phase") in ("scope", UNWRITTEN_PHASE)]:
            fh.write(json.dumps(e) + "\n")
    facts = flow_facts.collect(run)["x"]["scope"]
    assert facts["finding_kinds"].get(SCOPE_IN_SCOPE_UNWRITTEN) == 1
    assert SCOPE_EXCLUDED_TOUCHED not in facts["finding_kinds"]

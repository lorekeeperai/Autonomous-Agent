"""The dump carries the design gate's left-out event.

`design_gate`/`left_out` (what the design went on past: an unanswered research question, an unbacked
`reused`, a triggered story without an identity, a scope round settled by words, an open surface
nobody asked about) is an event of `trace.jsonl`. `trace.design_gate.left_out` holds its `counts`
per kind, their `total` and the `findings`; a run recorded without the event reads `not_applicable`
with the reason. Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import NO_LEFT_OUT, _trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.scope import Finding

EXIT = {"node": "design_gate", "phase": "exit", "stories": 3, "waves": 2, "width": 2}


def _dump(tmp_path: Path, *events: dict[str, Any]) -> dict[str, Any]:
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    trace = _trace(tmp_path)
    assert trace is not None
    return trace


def test_the_counts_and_findings_are_under_the_design_block(tmp_path: Path) -> None:
    findings = [
        Finding(left_out.TRIGGER_IDENTITY_UNSTATED, "S-4 is started by a schedule"),
        Finding(left_out.SCOPE_OPEN_UNASKED, "mail-service is in scope"),
    ]
    block = _dump(tmp_path, EXIT, left_out.left_out_event(findings))["design_gate"]
    assert (block["stories"], block["waves"], block["width"]) == (3, 2, 2)
    assert block["left_out"]["counts"][left_out.TRIGGER_IDENTITY_UNSTATED] == 1
    assert block["left_out"]["counts"][left_out.RESEARCH_UNANSWERED] == 0
    assert block["left_out"]["total"] == 2
    assert block["left_out"]["findings"] == [f.as_dict() for f in findings]


def test_a_gate_that_found_nothing_reads_checked_none(tmp_path: Path) -> None:
    block = _dump(tmp_path, EXIT, left_out.left_out_event([]))["design_gate"]
    assert block["left_out"]["total"] == 0 and block["left_out"]["findings"] == []


def test_a_run_recorded_before_the_event_reads_not_applicable(tmp_path: Path) -> None:
    block = _dump(tmp_path, EXIT)["design_gate"]
    assert block["left_out"] == {"not_applicable": NO_LEFT_OUT}


def test_an_event_of_an_unknown_shape_costs_nothing(tmp_path: Path) -> None:
    odd = {"node": "design_gate", "phase": left_out.PHASE, "counts": "many", "findings": None}
    block = _dump(tmp_path, EXIT, odd)["design_gate"]
    assert block["left_out"] == {"counts": {}, "total": 0, "findings": []}
    # No design gate, no block.
    assert _dump(tmp_path, {"node": "req_gate", "phase": "exit"})["design_gate"] is None

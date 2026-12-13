"""The facts dump's `x.scope` carries the re-ask and the assumed exclusions with the Architect's
decisions; a run that recorded neither reads `None` for both."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import synthetic_run


def _append(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event) + "\n")


ROW = {
    "requirement": "R8",
    "term": "email notification",
    "surfaces": ["ts-notification-service"],
    "reasked": True,
    "stated": "reversed",
    "reason": "one message is a notification",
    "observed": "reversed",
    "stories": ["S-6"],
}


def test_x_scope_carries_the_reask_and_the_assumed_exclusions(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "business",
                "phase": "scope_reask",
                "role": "business",
                "reasked": ["R8 email notification"],
                "unresolved": 0,
                "unresolved_issues": [],
            },
            {
                "node": "req_gate",
                "phase": "scope",
                "terms": 1,
                "counts": {},
                "reasked_terms": ["R8 email notification"],
                "basis": [
                    {"requirement": "R8", "term": "email notification", "basis": "assumption"}
                ],
                "findings": [
                    {"kind": "scope_assumed_exclusion", "text": "R8 'email notification' …"}
                ],
            },
            {"node": "design_gate", "phase": "assumed_exclusion", "decisions": [ROW]},
        ],
    )
    scope = flow_facts.collect(run)["x"]["scope"]
    assert scope["reasked_terms"] == ["R8 email notification"]
    assert scope["reask"] == {"reasked": ["R8 email notification"], "unresolved": 0}
    assert scope["basis"] == [
        {"requirement": "R8", "term": "email notification", "basis": "assumption"}
    ]
    assert scope["assumed_exclusions"] == [ROW]
    assert scope["finding_kinds"] == {"scope_assumed_exclusion": 1}


def test_a_run_with_the_feature_but_nothing_assumed_reads_empty_lists(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "req_gate",
                "phase": "scope",
                "terms": 1,
                "counts": {},
                "reasked_terms": [],
                "basis": [],
                "findings": [],
            }
        ],
    )
    scope = flow_facts.collect(run)["x"]["scope"]
    assert scope["reasked_terms"] == [] and scope["assumed_exclusions"] == []
    assert scope["reask"] is None


def test_a_run_before_the_feature_reads_none(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace, [{"node": "req_gate", "phase": "scope", "terms": 1, "counts": {}, "findings": []}]
    )
    scope = flow_facts.collect(run)["x"]["scope"]
    assert scope["reasked_terms"] is None and scope["assumed_exclusions"] is None
    assert scope["basis"] is None

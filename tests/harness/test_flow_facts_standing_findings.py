"""The facts dump's `x.findings` lists the gate findings left standing - read from the events a
run already wrote - and the fan-out's ordered pairs; an empty list on a run without one."""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import synthetic_run
from tests.harness.test_flow_facts_assumed_exclusions import _append

CLAIMED = "'svc/src/Shared.java' is claimed by 2 stories (S-1, S-2); the merged implementation …"
PAIRS = [{"path": "svc/a", "first": "S-1", "then": "S-2"}]


def test_x_findings_lists_what_was_left_standing(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    before = flow_facts.collect(run)["x"]["findings"]
    _append(
        trace,
        [
            {"node": "design_gate", "phase": "verbosity", "findings": 25},
            {"node": "task_gate", "phase": "verbosity", "findings": 0},
            {
                "node": "developer",
                "phase": "fanout",
                "role": "developer",
                "findings": [CLAIMED, "S-2 was ready but the cap of 1 was reached"],
                "claimed_paths": PAIRS,
            },
            {
                "node": "task_gate",
                "phase": "shape",
                "task_findings": ["p0_tasks: S-1 has 8 tasks (max 6)"],
            },
            {"node": "task_gate", "phase": "overview_oversize", "chars": 33868},
        ],
    )
    findings = flow_facts.collect(run)["x"]["findings"]
    new = [f for f in findings["standing"] if f not in before["standing"]]
    assert [(f["node"], f["kind"]) for f in new] == [
        ("design_gate", "verbosity"),
        ("developer", "path_claimed_twice"),
        ("task_gate", "p0_tasks"),
        ("task_gate", "overview_oversize"),
    ]
    assert new[0]["text"] == "25 fields over their budget"
    assert new[3]["text"] == "33868 chars"
    assert findings["kinds"]["p0_tasks"] == 1
    assert findings["claimed_paths"] == PAIRS


def test_a_run_without_events_reads_an_empty_list() -> None:
    findings = flow_facts._standing_findings(None)
    # `claimed_files`, the two counts and `not_applicable` sit beside these three.
    assert {k: findings[k] for k in ("standing", "kinds", "claimed_paths")} == {
        "standing": [],
        "kinds": {},
        "claimed_paths": None,
    }


def test_an_outcome_without_a_producer_reaches_the_flow_facts() -> None:
    from autonomous_agent.nodes.design_checks import (
        OUTCOME_WITHOUT_PRODUCER,
        design_checks_event,
        outcome_without_producer,
    )

    requirement = {
        "id": "R1",
        "producers": [{"outcome": "the card declines", "system": "billing-stub", "today": False}],
    }
    event = design_checks_event(outcome_without_producer([], [requirement]))
    findings = flow_facts._standing_findings([event])
    [standing] = findings["standing"]
    assert (standing["node"], standing["kind"]) == ("design_gate", OUTCOME_WITHOUT_PRODUCER)
    assert "R1: the card declines must be produced by billing-stub" in standing["text"]
    assert findings["kinds"][OUTCOME_WITHOUT_PRODUCER] == 1

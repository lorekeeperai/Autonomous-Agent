"""The facts dump's `x.scope` counts the Architect's `reused` decisions, lists the unwritten
in-scope surfaces and carries the design's one scope re-ask; `None` on a run without the events."""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import synthetic_run
from tests.harness.test_flow_facts_assumed_exclusions import _append

SURFACES = [
    {"surface": "slot-service", "terms": ["seat"], "stories": ["S-1"], "stated": "reused"},
    {"surface": "mail-service", "terms": ["message"], "stories": ["S-2"], "stated": "none"},
]


def test_x_scope_counts_reused_and_carries_the_design_reask(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "architect_design",
                "phase": "scope_reask",
                "issues": [{"kind": "unwritten_undecided", "surface": "mail-service"}],
                "taken": True,
                "left": [],
            },
            {
                "node": "design_gate",
                "phase": "scope",
                "surfaces": ["slot-service"],
                "in_scope": ["slot-service"],
                "decisions": {"kept": 0, "reversed": 1, "reused": 2},
                "findings": [],
            },
            {"node": "design_gate", "phase": "unwritten", "surfaces": SURFACES},
        ],
    )
    scope = flow_facts.collect(run)["x"]["scope"]
    assert scope["reused"] == 2
    assert scope["decisions"] == {"kept": 0, "reversed": 1, "reused": 2}
    assert scope["unwritten"] == SURFACES
    # The block also carries `round`, `retried`, `reasoning_dropped`.
    reask = scope["design_reask"]
    assert {key: reask[key] for key in ("issues", "taken", "left")} == {
        "issues": 1,
        "taken": True,
        "left": 0,
    }


def test_a_run_before_the_events_reads_none(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(trace, [{"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}])
    scope = flow_facts.collect(run)["x"]["scope"]
    assert scope["reused"] is None and scope["unwritten"] is None
    assert scope["design_reask"] is None
    # Without the counts, the unwritten event's `stated` is the count.
    _append(trace, [{"node": "design_gate", "phase": "unwritten", "surfaces": SURFACES}])
    assert flow_facts.collect(run)["x"]["scope"]["reused"] == 1

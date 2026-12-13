"""The record of *Scope resolution against the estate*: the overreach
sweep, the facts dump's `x.scope` / `x.consumers`, and the docs.

The feature must never push an arm to touch more: `overreach` (`autonomous_agent/harness/scoring.py`) is the opposite
failure, so a recorded-run sweep measures it per arm over every `trials.jsonl` on this checkout
and asserts non-vacuity only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.harness.recorded_runs import measure, sweep, sweep_journal_rows
from tests.harness.test_flow_facts import synthetic_run


@sweep("journals")
def test_recorded_journals_measure_overreach() -> None:
    """Every parsed journal row's `score.overreach`, measured never asserted: the services an arm
    changed outside its task's list, per arm letter, over the whole corpus."""
    rows = [
        r for r in sweep_journal_rows() if not r.error and isinstance(r.payload.get("score"), dict)
    ]
    by_arm: dict[str, list[int]] = {}
    for row in rows:
        overreach = row.payload["score"].get("overreach")
        count = (
            len(overreach)
            if isinstance(overreach, list)
            else int(row.payload["score"].get("overreach_count") or 0)
        )
        by_arm.setdefault(row.arm_on_disk, []).append(count)
    figures: dict[str, int | float | str] = {"rows": len(rows)}
    for arm, counts in sorted(by_arm.items()):
        figures[f"{arm}_rows_with_overreach"] = sum(1 for c in counts if c)
        figures[f"{arm}_overreach_services"] = sum(counts)
    note = measure("overreach", **figures)
    assert rows, note


def _append(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        for event in events:
            fh.write(json.dumps(event) + "\n")


def test_x_carries_scope_and_consumers(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "req_gate",
                "phase": "scope",
                "terms": 2,
                "counts": {
                    "by_kind": {"actor": 1, "channel": 1},
                    "by_resolution": {"excluded": 1, "in_scope": 1},
                },
                "findings": [
                    {"kind": "scope_excluded_with_surface", "text": "R1 'staff' (actor) …"}
                ],
            },
            {
                "node": "design_gate",
                "phase": "scope",
                "surfaces": ["alpha-service"],
                "in_scope": ["bus-events"],
                "findings": [{"kind": "scope_in_scope_untouched", "text": "R1 'a message' …"}],
            },
            {
                "node": "blast_radius",
                "phase": "consumers",
                "role": "architect_design",
                "identifiers": 3,
                "looked_up": 3,
                "truncated": [],
                "consumers": {"reporting-events-processor": ["transfer_out"]},
                "findings": [
                    {
                        "kind": "reach_consumer_unaddressed",
                        "text": "reporting-events-processor consumes transfer_out …",
                    },
                    {"kind": "single_surface_design", "text": "one surface …"},
                ],
                "page": "design/consumers.md",
            },
        ],
    )
    x = flow_facts.collect(run)["x"]
    scope = x["scope"]
    assert scope["terms"] == 2
    assert scope["counts"]["by_resolution"] == {"excluded": 1, "in_scope": 1}
    assert scope["surfaces"] == ["alpha-service"] and scope["in_scope"] == ["bus-events"]
    assert [f["kind"] for f in scope["findings"]] == [
        "scope_excluded_with_surface",
        "scope_in_scope_untouched",
    ]
    assert scope["finding_kinds"] == {
        "scope_excluded_with_surface": 1,
        "scope_in_scope_untouched": 1,
    }
    consumers = x["consumers"]
    assert consumers["identifiers"] == 3 and consumers["looked_up"] == 3
    assert consumers["consumers"] == {"reporting-events-processor": ["transfer_out"]}
    assert consumers["finding_kinds"] == {
        "reach_consumer_unaddressed": 1,
        "single_surface_design": 1,
    }
    assert consumers["page"] == "design/consumers.md" and consumers["skipped"] is None
    # A run with no such events: both keys None, nothing raised.
    older = flow_facts.collect(synthetic_run(tmp_path / "older"))["x"]
    assert older["scope"] is None and older["consumers"] is None

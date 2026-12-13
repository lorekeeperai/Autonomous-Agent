"""The dump carries `x.conventions` - the design gate's counts and findings, the task gate's
per-story record."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness import flow_facts
from tests.harness.test_flow_facts import synthetic_run


def _append(path: Path, events: list[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def test_x_conventions_reads_both_gates_events(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "design_gate",
                "phase": "conventions",
                "conventions": 3,
                "owners": 2,
                "consumers": 4,
                "findings": [
                    {
                        "kind": "convention_conflict",
                        "convention": "ReturnErrors",
                        "story": "S-1, S-3",
                        "detail": "2 values",
                    },
                    {
                        "kind": "convention_in_prose_only",
                        "convention": "returnRules",
                        "story": "",
                        "detail": "heuristic",
                    },
                ],
                "finding_kinds": {"convention_conflict": 1, "convention_in_prose_only": 1},
            },
            {
                "node": "task_gate",
                "phase": "conventions",
                "role": "developer",
                "stories": {
                    "S-1": {"unplanned": ["cacheKeys"], "unused": []},
                    "S-3": {"unplanned": [], "unused": ["cacheKeys"]},
                },
                "findings": [
                    {
                        "kind": "convention_unplanned",
                        "convention": "cacheKeys",
                        "story": "S-1",
                        "detail": "…",
                    },
                    {
                        "kind": "convention_unused",
                        "convention": "cacheKeys",
                        "story": "S-3",
                        "detail": "…",
                    },
                ],
                "finding_kinds": {"convention_unplanned": 1, "convention_unused": 1},
            },
        ],
    )
    x = flow_facts.collect(run)["x"]
    conventions = x["conventions"]
    assert (conventions["conventions"], conventions["owners"], conventions["consumers"]) == (
        3,
        2,
        4,
    )
    assert conventions["conflicts"] == 1
    assert conventions["finding_kinds"] == {"convention_conflict": 1, "convention_in_prose_only": 1}
    assert [f["kind"] for f in conventions["findings"]] == [
        "convention_conflict",
        "convention_in_prose_only",
    ]
    plan = conventions["plan"]
    assert plan["stories"]["S-1"] == {"unplanned": ["cacheKeys"], "unused": []}
    assert plan["finding_kinds"] == {"convention_unplanned": 1, "convention_unused": 1}
    assert conventions["unplanned"] == 1 and conventions["unused"] == 1
    assert conventions["row"] == "shared conventions: 3 · owners 2 · conflicts 1 · unplanned 1"


def test_x_conventions_is_none_without_the_events(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    x = flow_facts.collect(run)["x"]
    assert x["conventions"] is None
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "design_gate",
                "phase": "conventions",
                "conventions": 0,
                "owners": 0,
                "consumers": 0,
                "findings": [],
                "finding_kinds": {},
            }
        ],
    )
    conventions = flow_facts.collect(run)["x"]["conventions"]
    assert conventions["plan"] is None and conventions["unplanned"] is None
    assert conventions["row"] == "shared conventions: 0 · owners 0 · conflicts 0 · unplanned n/a"

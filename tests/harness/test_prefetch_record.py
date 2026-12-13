"""The record of *Pre-fetched blast radius and the reach check*: the
facts dump's `x.blast_radius` (`prefetch`, `reach`)."""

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


def test_x_carries_prefetch_and_reach(tmp_path: Path) -> None:
    run = synthetic_run(tmp_path)
    trace = run / "aa-runs" / "demo-task-x-1" / "trace.jsonl"
    _append(
        trace,
        [
            {
                "node": "blast_radius_prefetch",
                "phase": "fetched",
                "role": "req_gate",
                "space_id": "a@m",
                "direction": "upstream",
                "state": "fetched",
                "page": "blast_radius/a@m.upstream.md",
                "affected_services": ["b@m"],
                "truncated": True,
            },
            {
                "node": "blast_radius_prefetch",
                "phase": "cached",
                "role": "req_gate",
                "space_id": "a@m",
                "direction": "downstream",
                "state": "cached",
                "page": "blast_radius/a@m.downstream.md",
                "affected_services": [],
                "truncated": False,
            },
            {
                "node": "blast_radius_prefetch",
                "phase": "done",
                "role": "req_gate",
                "seeds": 1,
                "pages": 2,
                "affected": ["b@m"],
                "unresolved": ["train-ticket"],
                "truncated_seeds": [],
                "errors": 0,
                "findings": [{"kind": "prefetch_unresolved", "text": "…"}],
            },
            {
                "node": "blast_radius",
                "phase": "reach",
                "role": "architect_design",
                "affected": 2,
                "covered": [{"service": "b@m", "source": "blast_radius/a@m.upstream.md"}],
                "dismissed": [],
                "unaddressed": [{"service": "c", "source": "consumers"}],
                "changed_outside_pages": [],
                "findings": [{"kind": "reach_unaddressed", "text": "…"}],
            },
            {
                "node": "blast_radius",
                "phase": "reach",
                "role": "developer",
                "affected": 2,
                "covered": [],
                "dismissed": [{"service": "b@m", "source": "blast_radius/a@m.upstream.md"}],
                "unaddressed": [{"service": "c", "source": "consumers"}],
                "changed_outside_pages": ["z@m::x"],
                "findings": [
                    {"kind": "reach_unaddressed", "text": "…"},
                    {"kind": "changed_outside_pages", "text": "…"},
                ],
            },
        ],
    )
    x = flow_facts.collect(run)["x"]
    blast = x["blast_radius"]
    prefetch = blast["prefetch"]
    assert prefetch["seeds"] == 1 and prefetch["pages"] == 2 and prefetch["affected"] == ["b@m"]
    assert prefetch["unresolved"] == ["train-ticket"] and prefetch["skipped"] is None
    assert prefetch["page_states"] == {"fetched": 1, "cached": 1}
    assert prefetch["finding_kinds"] == {"prefetch_unresolved": 1}
    reach = blast["reach"]
    assert set(reach) == {"architect_design", "developer"}
    assert reach["architect_design"]["counts"] == {
        "affected": 2,
        "covered": 1,
        "dismissed": 0,
        "unaddressed": 1,
        # `None` on an event recorded without the field.
        "dismissed_by_design": None,
    }
    assert reach["architect_design"]["unaddressed"] == ["c"]
    assert reach["developer"]["changed_outside_pages"] == ["z@m::x"]
    assert reach["developer"]["finding_kinds"] == {
        "reach_unaddressed": 1,
        "changed_outside_pages": 1,
    }
    # A run with no such events: the key is there with both halves None, nothing raised.
    older = flow_facts.collect(synthetic_run(tmp_path / "older"))["x"]
    # `late_fetched` says why it holds nothing on such a run.
    assert older["blast_radius"]["prefetch"] is None and older["blast_radius"]["reach"] is None
    assert set(older["blast_radius"]["late_fetched"]) == {"not_applicable"}

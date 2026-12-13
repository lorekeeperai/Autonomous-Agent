"""The flow document's Architect row counts the blast radius the accepted design lists.

A synthetic run whose design was authored through segments carries one `blast_radius` exit event
per role and, after it, the gate's later events under the same node (`consumers`, `reach`), which
have no `changed`, `traced` or `impacts`. The row reads the exit event only, falls back to
`design.json` of the run directory when the trace has no exit event for the family, and still
reads zeros for a record that is empty.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.grounding.blast_radius import BLAST_RADIUS_NODE, blast_radius_counts
from autonomous_agent.harness.abx_flow import collect, render
from tests.harness.test_abx_flow import TASK, _synthetic_run

CHANGED = [f"billing-service@main::orders.Billing.charge#{n}" for n in range(4)]
TRACED = [*CHANGED, "billing-service@main::orders.Billing.refund#1"]
IMPACTS = [
    {"component": "orders@main::orders.Checkout.pay#2", "service": "orders", "repaired_by": "S-2"},
    {"component": "orders@main::orders.CheckoutTest.pay#0", "service": "orders"},
]
BLAST = {"summary": "traced upstream", "changed": CHANGED, "traced": TRACED, "impacts": IMPACTS}
EXPECTED = "blast radius 4 changed / 5 traced / 2 impacts"


def _aa_run(run: Path) -> Path:
    return run / "aa-runs" / f"{TASK}-x-1"


def _events(run: Path) -> list[dict[str, Any]]:
    text = (_aa_run(run) / "trace.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_events(run: Path, events: list[dict[str, Any]]) -> None:
    (_aa_run(run) / "trace.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
    )


def _set_design_blast(run: Path, blast: dict[str, Any] | None) -> None:
    path = _aa_run(run) / "design.json"
    design = json.loads(path.read_text(encoding="utf-8"))
    if blast is None:
        design.pop("blast_radius", None)
    else:
        design["blast_radius"] = blast
    path.write_text(json.dumps(design), encoding="utf-8")


def _is_exit(event: dict[str, Any], role: str) -> bool:
    return (
        event.get("node") == BLAST_RADIUS_NODE
        and event.get("phase") == "exit"
        and event.get("role") == role
    )


def _later_gate_events(role: str) -> list[dict[str, Any]]:
    """What the gate writes under the same node after the exit event."""
    return [
        {
            "node": BLAST_RADIUS_NODE,
            "phase": "consumers",
            "role": role,
            "identifiers": 6,
            "looked_up": 3,
            "consumers": {"orders": ["POST /billing/charge"]},
            "findings": [],
        },
        {
            "node": BLAST_RADIUS_NODE,
            "phase": "reach",
            "role": role,
            "affected": 2,
            "covered": [],
            "dismissed": [],
            "unaddressed": [{"service": "orders", "source": "consumers"}],
            "findings": [{"kind": "reach_unaddressed", "text": "one service left unaddressed"}],
        },
    ]


def _segmented_run(tmp_path: Path) -> Path:
    """A run whose design, authored through segments, has a non-empty blast radius, and whose
    trace carries the gate's later `blast_radius` events after each exit event."""
    run = _synthetic_run(tmp_path)
    _set_design_blast(run, BLAST)
    events: list[dict[str, Any]] = []
    for event in _events(run):
        if _is_exit(event, "architect_design"):
            event = {**event, "changed": CHANGED, "traced": TRACED, "impacts": IMPACTS}
        events.append(event)
        for role in ("architect_design", "developer"):
            if _is_exit(event, role):
                events.extend(_later_gate_events(role))
    _write_events(run, events)
    return run


def _row(run: Path, name: str) -> str:
    text = render(collect(run))
    return next(
        line for line in text.splitlines() if line.startswith("|") and f"**{name}**" in line
    )


def test_the_architect_row_counts_what_the_segmented_design_lists(tmp_path: Path) -> None:
    run = _segmented_run(tmp_path)
    assert any(e.get("node") == "segment" for e in _events(run))
    design = json.loads((_aa_run(run) / "design.json").read_text(encoding="utf-8"))
    radius = design["blast_radius"]
    row = _row(run, "Solutions-Architect")
    assert (
        f"blast radius {len(radius['changed'])} changed / {len(radius['traced'])} traced / "
        f"{len(radius['impacts'])} impacts"
    ) in row
    assert EXPECTED in row


def test_the_later_gate_events_do_not_reset_the_developer_row_either(tmp_path: Path) -> None:
    run = _segmented_run(tmp_path)
    assert "blast radius 1 changed / 2 traced / 1 impacts" in _row(run, "Developer fan-out")


def test_the_row_falls_back_to_design_json_when_the_trace_has_no_exit_event(
    tmp_path: Path,
) -> None:
    run = _segmented_run(tmp_path)
    _write_events(run, [e for e in _events(run) if not _is_exit(e, "architect_design")])
    assert EXPECTED in _row(run, "Solutions-Architect")

    _write_events(run, [e for e in _events(run) if e.get("node") != BLAST_RADIUS_NODE])
    assert EXPECTED in _row(run, "Solutions-Architect")


def test_a_truly_empty_record_still_reads_zeros(tmp_path: Path) -> None:
    empty = {"summary": "", "changed": [], "traced": [], "impacts": []}
    run = _segmented_run(tmp_path)
    _set_design_blast(run, empty)
    _write_events(
        run,
        [{**e, **empty} if _is_exit(e, "architect_design") else e for e in _events(run)],
    )
    zeros = "blast radius 0 changed / 0 traced / 0 impacts"
    assert zeros in _row(run, "Solutions-Architect")

    _write_events(run, [e for e in _events(run) if e.get("node") != BLAST_RADIUS_NODE])
    assert zeros in _row(run, "Solutions-Architect")


def test_a_run_with_no_record_at_all_states_no_blast_radius(tmp_path: Path) -> None:
    run = _synthetic_run(tmp_path)
    _set_design_blast(run, None)
    _write_events(run, [e for e in _events(run) if e.get("node") != BLAST_RADIUS_NODE])
    assert "blast radius" not in _row(run, "Solutions-Architect")


def test_the_counts_of_a_record_never_raise() -> None:
    assert blast_radius_counts(BLAST) == {"changed": 4, "traced": 5, "impacts": 2}
    assert blast_radius_counts({"changed": [], "traced": [], "impacts": []}) == {
        "changed": 0,
        "traced": 0,
        "impacts": 0,
    }
    assert blast_radius_counts({"changed": "x", "traced": None}) == {
        "changed": 0,
        "traced": 0,
        "impacts": 0,
    }
    assert blast_radius_counts({"affected": 2, "findings": []}) is None
    assert blast_radius_counts(None) is None
    assert blast_radius_counts(["changed"]) is None

"""An in-scope surface with no story and no stated decision is a design-gate finding when no re-ask
round took it.

The gate's `unwritten` event can read `reasked: false` with a surface under `open`: the sketch
passed its own scope reading and the finished design does not write the surface. Each such
surface is the finding `scope_open_unasked` on the `left_out` event, the delivery findings and
`status.md`'s scope findings - reported, never a halt. A surface a taken re-ask round named is
not: the round's own record says how it ended. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE, UNWRITTEN_UNDECIDED
from autonomous_agent.nodes.segments import ARCHITECT_NODE
from tests.unit.test_aa640_scope_second_refusal import STASH
from tests.unit.test_consumers import _ledger as _gate_ledger
from tests.unit.test_design_gate import _state
from tests.unit.test_scope_reads_writes import SLOT, _point, _story, design


def _round(*surfaces: str, taken: bool = True) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 1,
        "issues": [{"kind": UNWRITTEN_UNDECIDED, "surface": s, "term": "t"} for s in surfaces],
        "taken": taken,
        "left": [],
    }


def test_an_open_surface_no_round_named_is_a_finding() -> None:
    findings = left_out.scope_open_unasked(["mail-service", "slot-service"], [])
    assert [f.kind for f in findings] == [left_out.SCOPE_OPEN_UNASKED] * 2
    assert findings[0].text.startswith("mail-service ")
    # It says what to write instead.
    assert "scope_decisions" in findings[0].text


def test_a_surface_a_taken_round_named_is_not() -> None:
    events = [_round("mail-service")]
    assert [
        f.text.split(" ")[0] for f in left_out.scope_open_unasked(["mail-service"], events)
    ] == []
    # Another surface the round did not name still is; a round that failed asked nothing.
    assert len(left_out.scope_open_unasked(["slot-service"], events)) == 1
    assert (
        len(left_out.scope_open_unasked(["mail-service"], [_round("mail-service", taken=False)]))
        == 1
    )
    # Total on shapes it does not know.
    assert left_out.scope_open_unasked(None, [None, {"phase": SCOPE_REASK_PHASE}]) == []


def test_the_kind_is_counted_and_is_a_scope_finding() -> None:
    assert left_out.SCOPE_OPEN_UNASKED in left_out.KINDS
    assert left_out.SCOPE_OPEN_UNASKED in left_out.SCOPE_LEFT_OUT_KINDS
    assert left_out.left_out_event([])["counts"][left_out.SCOPE_OPEN_UNASKED] == 0


def _design():  # type: ignore[no-untyped-def]
    # `mail-service` is in scope, no story writes it and no decision names it.
    return design(
        _story("S1", writes=["ledger-service/src/"], calls=[_point("slot-service", SLOT)]),
        decisions=[{"term": "seat", "decision": "kept", "reason": "the ask keeps seats"}],
    )


def _left_out(led: Any) -> dict[str, Any]:
    return next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )


async def test_the_gate_reports_it_and_does_not_refuse(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    result = await build_design_gate(led).invoke_async(_design().model_dump_json(), led)
    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    event = _left_out(led)
    assert event["counts"][left_out.SCOPE_OPEN_UNASKED] == 1
    [finding] = [f for f in event["findings"] if f["kind"] == left_out.SCOPE_OPEN_UNASKED]
    assert finding["text"].startswith("mail-service ")
    assert [f for f in led[DELIVERY_KEY]["findings"] if f.startswith(left_out.SCOPE_OPEN_UNASKED)]


async def test_a_surface_a_round_closed_or_took_is_not_reported(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    append_trace(led, _round("mail-service"))
    await build_design_gate(led).invoke_async(_design().model_dump_json(), led)
    assert _left_out(led)["counts"][left_out.SCOPE_OPEN_UNASKED] == 0
    assert not [
        f for f in led[DELIVERY_KEY]["findings"] if f.startswith(left_out.SCOPE_OPEN_UNASKED)
    ]

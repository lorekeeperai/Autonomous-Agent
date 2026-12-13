"""The gate records when it really started, beside when it was requested.

The ``gate.<arm>`` start mark is derived - the arm's start plus its own clock - which is the moment
the gate was *requested*. With one gate at a time the second and third arms' gates start the wait
later (``wait_s``). The slot notes the wall clock at the moment it was taken, the gate row carries
``gate_started_at`` and ``gate_requested_at`` (the start minus the wait), the ``gate.<arm>`` end
event carries both, and so does the dump - ``not_applicable`` on a row recorded without them.

Hermetic.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from autonomous_agent.harness import abx_harness, flow_facts
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Gate, Trial
from autonomous_agent.harness.gate_slots import GateSlots, Slot

REQUESTED = 1_800_000_000.0
WAIT = 730.25


def _ticks(*values: float) -> Callable[[], float]:
    left = list(values)
    return lambda: left.pop(0)


def _waited_slot() -> Slot:
    """The slot a second gate gets at width 1: asked at ``REQUESTED``, taken ``WAIT`` later."""
    slots = GateSlots(clock=_ticks(50.0, 50.0 + WAIT), wall=_ticks(REQUESTED + WAIT))
    with slots.slot() as slot:
        return slot


def test_the_slot_notes_the_wall_clock_when_it_was_taken() -> None:
    slot = _waited_slot()
    assert slot.waited_s == WAIT
    assert slot.taken_at == REQUESTED + WAIT


def test_the_second_gates_start_is_its_request_plus_the_wait() -> None:
    trial = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    trial.score.detail["gate"] = {"ran": True}
    abx_harness._record_slot(trial, _waited_slot())
    row = trial.score.detail["gate"]
    requested = datetime.fromisoformat(row["gate_requested_at"])
    started = datetime.fromisoformat(row["gate_started_at"])
    assert requested.timestamp() == REQUESTED
    assert started - requested == timedelta(seconds=WAIT)
    assert row["wait_s"] == WAIT and row["width"] == 1


def test_a_gate_that_did_not_wait_starts_when_it_was_requested() -> None:
    trial = Trial(task_id="tiny-task", arm="a", trial=1, status="ok")
    trial.score.detail["gate"] = {"ran": True}
    slots = GateSlots(clock=_ticks(7.0, 7.0), wall=_ticks(REQUESTED))
    with slots.slot() as slot:
        abx_harness._record_slot(trial, slot)
    row = trial.score.detail["gate"]
    assert row["gate_started_at"] == row["gate_requested_at"]


def test_the_gate_end_event_carries_both(tmp_path: Path) -> None:
    trial = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    trial.score.gate_summary = "1 repositories; 2 tests; 0 failing; 0 regressions"
    trial.score.detail["gate"] = {"ran": True}
    abx_harness._record_slot(trial, _waited_slot())
    abx_benchmark._record_trial_activity(
        tmp_path,
        "x",
        trial,
        started="2027-01-15T08:00:00.000000+00:00",
        returned="2027-01-15T08:40:00.000000+00:00",
        gate=Gate(enabled=True),
    )
    events = [
        json.loads(line)
        for line in (tmp_path / "harness-activity.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    end = next(e for e in events if e["step"] == "gate.x" and e["phase"] == "end")
    row = trial.score.detail["gate"]
    assert end["data"]["gate_started_at"] == row["gate_started_at"]
    assert end["data"]["gate_requested_at"] == row["gate_requested_at"]


def test_the_dump_prints_both() -> None:
    trial = Trial(task_id="tiny-task", arm="x", trial=1, status="ok")
    trial.score.detail["gate"] = {"ran": True, "by_service": {}}
    abx_harness._record_slot(trial, _waited_slot())
    facts = flow_facts._gate_facts(trial.score.detail["gate"])
    assert facts is not None
    assert facts["gate_started_at"] == trial.score.detail["gate"]["gate_started_at"]
    assert facts["gate_requested_at"] == trial.score.detail["gate"]["gate_requested_at"]


def test_an_older_record_reads_not_applicable() -> None:
    facts = flow_facts._gate_facts({"ran": True, "by_service": {}, "wait_s": 12.0, "width": 1})
    assert facts is not None
    for key in ("gate_started_at", "gate_requested_at"):
        assert set(facts[key]) == {"not_applicable"}, key
        assert "AA-732" in facts[key]["not_applicable"]


def test_the_runbook_and_the_dump_docstring_name_the_field() -> None:
    assert "gate_started_at" in (flow_facts.__doc__ or "")

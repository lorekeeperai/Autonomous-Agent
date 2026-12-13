"""A many-part gate row keeps the baseline outcomes of what it reports failing, a single-trial
report says which gate-clean reading it uses, and the in-process gate records that it takes no
limit.

With the baseline outcomes of its failing ids and of its suites that failed to run, a recorded
many-part row can be judged again from itself; the note on the gate-clean reading is printed for
a run of one trial as for a run of several; and the run record of a hosted run does not read
`gate_limits: {cpus, memory}` for a gate no limit can be set on.
"""

from __future__ import annotations

import inspect
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness import flow_facts, gate_slots, node_gate
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.maven import LOCAL_RUNTIME, GateResult
from tests.harness.gate_rows_support import canned

SUITE = "test/unit/widget.test.ts"
SUITE_ID = f"alpha::{SUITE}::{node_gate.JEST_SUITE_FAILED}"
KEPT = "alpha::test/unit/kept.test.ts::Kept › holds"
RED = "alpha::test/unit/kept.test.ts::Kept › was red"
NEW = "alpha::test/unit/new.test.ts::New › fails"

# --- (a) the baseline outcomes of what a row reports failing -------------------------------------


def test_the_outcomes_are_pass_fail_or_absent_for_the_ids_given_and_bounded() -> None:
    baseline = {KEPT: "pass", RED: "fail"}

    assert node_gate.baseline_of([RED, KEPT, NEW], baseline) == {
        "baseline_of": {KEPT: "pass", RED: "fail", NEW: "absent"}
    }
    assert node_gate.baseline_of([], baseline) == {}
    # No baseline could be read: nothing is claimed about it.
    assert node_gate.baseline_of([RED], None) == {}
    many = [f"alpha::f.test.ts::case {n:03d}" for n in range(node_gate.BASELINE_OF_CAP + 7)]
    cut = node_gate.baseline_of(many, baseline)
    assert list(cut["baseline_of"]) == sorted(many)[: node_gate.BASELINE_OF_CAP]
    assert cut["baseline_of_omitted"] == 7


def _gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    current: dict[str, str],
    baseline: dict[str, str],
) -> GateResult:
    clone = tmp_path / "arm" / "alpha"
    clone.mkdir(parents=True)
    (clone / "package.json").write_text(
        json.dumps({"name": "@tiny/alpha", "scripts": {"test": "jest"}}), encoding="utf-8"
    )
    monkeypatch.setattr(node_gate, "run_repo", lambda *a, **k: canned("", 1))
    monkeypatch.setattr(node_gate, "outcomes", lambda *a, **k: (dict(current), "jest_json"))
    monkeypatch.setattr(node_gate, "changed_since_pin", lambda clone, sha, files: set())
    pins: dict[str, Any] = {"alpha": object()}
    return node_gate.run_node_gate(
        {"alpha": clone},
        pins,
        lambda name: dict(baseline),
        tmp_path / "gate",
        LOCAL_RUNTIME,
        tmp_path / "npm",
    )


def test_a_row_keeps_them_for_its_failing_ids_and_its_suites_that_failed_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    current = {KEPT: "fail", RED: "fail", NEW: "fail", SUITE_ID: "fail"}
    baseline = {KEPT: "pass", RED: "fail", "alpha::other.test.ts::Other › passes": "pass"}
    before = _gate(tmp_path / "a", monkeypatch, current, baseline).as_dict()
    row = before["by_service"]["alpha"]

    assert row["baseline_of"] == {KEPT: "pass", RED: "fail", NEW: "absent", SUITE_ID: "absent"}
    assert "baseline_of_omitted" not in row
    # Not the whole baseline: the id the row does not report failing is not kept.
    assert "alpha::other.test.ts::Other › passes" not in row["baseline_of"]
    # A recorded row can be judged again from itself: the regression is the id that passed.
    assert [t for t, was in row["baseline_of"].items() if was == "pass"] == row["regressions"]


def test_a_row_without_a_failing_id_gains_no_key_and_no_verdict_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    green = _gate(tmp_path / "a", monkeypatch, {KEPT: "pass"}, {KEPT: "pass"}).as_dict()
    assert "baseline_of" not in green["by_service"]["alpha"]

    current = {KEPT: "fail", RED: "fail"}
    red = _gate(tmp_path / "b", monkeypatch, current, {KEPT: "pass", RED: "fail"})
    assert red.regressions == [KEPT] and red.newly_passing == []
    assert red.summary == "1 repositories; 2 tests; 2 failing; 1 regressions"
    assert red.compiled is True and red.no_regressions is False


def test_the_dump_carries_the_rows_as_they_are() -> None:
    row = {"built": "failure", "baseline_of": {KEPT: "pass"}}
    dumped = flow_facts._gate_facts({"ran": True, "by_service": {"alpha": row}})
    assert dumped is not None and dumped["by_service"]["alpha"]["baseline_of"] == {KEPT: "pass"}


# --- (b) the gate-clean reading in a report of one trial per arm ---------------------------------

BEFORE = datetime(2026, 11, 12, 23, 59, tzinfo=UTC)
AFTER = datetime(2026, 11, 13, 0, 1, tzinfo=UTC)


def _row(arm: str, n: int, gate_started: datetime | None) -> Trial:
    trial = Trial(task_id="t", arm=arm, trial=n, status="ok")
    trial.score.gate_ran = True
    trial.score.detail["gate"] = {"ran": True}
    if gate_started is not None:
        trial.score.detail["gate"]["gate_started_at"] = gate_started.isoformat()
    return trial


def test_a_single_trial_report_says_it_when_its_rows_precede_or_straddle_the_day() -> None:
    lines = abx_benchmark.single_trial_gate_clean_lines
    earlier = lines(
        {"a": [_row("a", 1, None)], "x": [_row("x", 1, None)]},
        started_at=BEFORE.timestamp(),
        toolchain="node",
    )
    assert len(earlier) == 2 and earlier[0].startswith("> **Gate-clean reading: earlier.**")
    mixed = lines(
        {"a": [_row("a", 1, BEFORE)], "x": [_row("x", 1, AFTER)]},
        started_at=BEFORE.timestamp(),
        toolchain="node",
    )
    assert mixed[0].startswith("> **Gate-clean reading: mixed.**") and mixed[1] == ""


def test_it_says_nothing_for_the_current_reading_a_single_tree_gate_or_several_trials() -> None:
    lines = abx_benchmark.single_trial_gate_clean_lines
    current = {"a": [_row("a", 1, AFTER)]}
    assert lines(current, started_at=AFTER.timestamp(), toolchain="node") == []
    old = {"a": [_row("a", 1, None)]}
    assert lines(old, started_at=BEFORE.timestamp(), toolchain="maven") == []
    # Several trials per arm: the block of every trial carries the note, once.
    several = {"a": [_row("a", 1, None), _row("a", 2, None)]}
    assert lines(several, started_at=BEFORE.timestamp(), toolchain="node") == []
    assert abx_benchmark.gate_clean_reading_lines(
        several["a"], started_at=BEFORE.timestamp(), toolchain="node"
    )
    src = inspect.getsource(abx_benchmark.render_report)
    assert "single_trial_gate_clean_lines(" in src


# --- (c) the in-process gate takes no limit and says so -------------------------------------------


def test_the_in_process_gate_records_that_no_limit_applies() -> None:
    env = {gate_slots.GATE_CPUS_ENV: "2", gate_slots.GATE_MEMORY_ENV: "6g"}

    record = gate_slots.gate_limits_record(env, in_process=True)

    assert record == {
        "applies": False,
        "why": gate_slots.IN_PROCESS_GATE_WHY,
        "cpus": "2",
        "memory": "6g",
    }
    assert "process" in gate_slots.IN_PROCESS_GATE_WHY
    assert gate_slots.gate_limits_record({}, in_process=True) == {
        "applies": False,
        "why": gate_slots.IN_PROCESS_GATE_WHY,
        "cpus": None,
        "memory": None,
    }
    # A gate in containers: the record is what it was.
    assert gate_slots.gate_limits_record(env) == {"cpus": "2", "memory": "6g"}
    assert gate_slots.gate_limits_record({}) == {"cpus": None, "memory": None}


def test_the_launch_line_says_a_set_limit_is_not_applied_there() -> None:
    env = {gate_slots.GATE_CPUS_ENV: "2"}

    assert gate_slots.gate_limits_line(env) == "gate limits: --cpus 2"
    assert gate_slots.gate_limits_line(env, in_process=True) == (
        f"gate limits: not applied (--cpus 2) - {gate_slots.IN_PROCESS_GATE_WHY}"
    )
    assert gate_slots.gate_limits_line({}, in_process=True) == ""
    # A value the runtime would refuse is still refused, whichever gate runs.
    with pytest.raises(ValueError, match=gate_slots.GATE_CPUS_ENV):
        gate_slots.gate_limits_record({gate_slots.GATE_CPUS_ENV: "many"}, in_process=True)


def test_the_launch_hands_the_gates_kind_to_the_record_and_no_default_moved() -> None:
    src = inspect.getsource(abx_benchmark._run_task)
    assert "gate_limits_record(os.environ, in_process=" in src
    assert "gate_limits_line(os.environ, in_process=" in src
    assert gate_slots.gate_container_limits({}) == []
    assert gate_slots.DEFAULT_GATE_WIDTH == 1

"""`abx_orchestrator.py`: one worker per arm, one locked journal, one record per run.

Every test here is hermetic and deterministic: the "arms" are functions, the clock is injected,
overlap is proven with a `threading.Barrier` rather than with sleeps, and nothing spends anything.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from autonomous_agent.harness.abx_harness import ARM_NAMING, JOURNAL_NAME, Trial
from autonomous_agent.harness.abx_orchestrator import (
    RECORD_NAME,
    SCHEDULING_CONCURRENT,
    SCHEDULING_SEQUENTIAL,
    ArmOrchestrator,
    ArmOutcome,
    Journal,
    overlap_s,
    read_record,
    scheduling_cell,
    scheduling_deviation,
    scheduling_for,
)
from tests.harness.launch_support import SAMPLE_TASK

ARMS = ("a", "b", "x")
TASK = SAMPLE_TASK


def _trial(arm: str, n: int = 1) -> Trial:
    return Trial(task_id=TASK.id, arm=arm, trial=n, status="ok")


class _Clock:
    """A clock that advances one second per reading, so intervals are exact and never zero."""

    def __init__(self) -> None:
        self.now = 0.0
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            self.now += 1.0
            return self.now


# --- the two schedulings ---------------------------------------------------------------


def test_concurrent_arms_overlap() -> None:
    """Three jobs that each wait for the other two can only complete if they run at once."""
    barrier = threading.Barrier(3, timeout=10)

    def job(arm: str) -> list[Trial]:
        barrier.wait()
        return [_trial(arm)]

    orch = ArmOrchestrator(ARMS, scheduling=SCHEDULING_CONCURRENT, clock=_Clock())
    outcomes = orch.run(job)
    assert set(outcomes) == set(ARMS)
    assert all(len(o.trials) == 1 and o.error == "" for o in outcomes.values())
    assert overlap_s(outcomes) > 0


def test_sequential_runs_in_arm_order_one_at_a_time() -> None:
    events: list[tuple[str, str]] = []
    lock = threading.Lock()

    def job(arm: str) -> list[Trial]:
        with lock:
            events.append(("start", arm))
        with lock:
            events.append(("end", arm))
        return [_trial(arm)]

    orch = ArmOrchestrator(ARMS, scheduling=SCHEDULING_SEQUENTIAL, clock=_Clock())
    outcomes = orch.run(job)
    assert [e[1] for e in events if e[0] == "start"] == list(ARMS)
    # no start precedes the previous arm's end
    assert events == [(k, a) for a in ARMS for k in ("start", "end")]
    assert overlap_s(outcomes) == 0.0
    assert list(outcomes) == list(ARMS), "outcomes keep spend order"


def test_the_last_arm_runs_on_the_calling_thread() -> None:
    barrier = threading.Barrier(3, timeout=10)
    threads: dict[str, threading.Thread] = {}

    def job(arm: str) -> list[Trial]:
        threads[arm] = threading.current_thread()
        barrier.wait()
        return [_trial(arm)]

    ArmOrchestrator(ARMS, scheduling=SCHEDULING_CONCURRENT, clock=_Clock()).run(job)
    assert threads["x"] is threading.current_thread()
    assert threads["a"] is not threading.current_thread()
    assert threads["b"] is not threading.current_thread()
    assert threads["a"].name == "arm-a" and threads["b"].name == "arm-b"


def test_a_raising_job_is_an_outcome_not_a_crash(capsys: pytest.CaptureFixture[str]) -> None:
    def job(arm: str) -> list[Trial]:
        if arm == "b":
            raise ValueError("boom")
        return [_trial(arm)]

    orch = ArmOrchestrator(ARMS, scheduling=SCHEDULING_CONCURRENT, clock=_Clock())
    outcomes = orch.run(job)
    assert outcomes["b"].error == "ValueError: boom"
    assert outcomes["b"].trials == []
    assert outcomes["a"].trials and outcomes["x"].trials
    assert orch.record()["arms"]["b"]["error"] == "ValueError: boom"
    assert "arm b" in capsys.readouterr().err


def test_keyboard_interrupt_propagates() -> None:
    def job(arm: str) -> list[Trial]:
        if arm == "x":
            raise KeyboardInterrupt
        return [_trial(arm)]

    with pytest.raises(KeyboardInterrupt):
        ArmOrchestrator(ARMS, scheduling=SCHEDULING_CONCURRENT, clock=_Clock()).run(job)


def test_one_arm_runs_on_the_calling_thread_whatever_the_scheduling() -> None:
    seen: list[threading.Thread] = []

    def job(arm: str) -> list[Trial]:
        seen.append(threading.current_thread())
        return [_trial(arm)]

    for scheduling in (SCHEDULING_CONCURRENT, SCHEDULING_SEQUENTIAL):
        ArmOrchestrator(("x",), scheduling=scheduling, clock=_Clock()).run(job)
    assert all(t is threading.current_thread() for t in seen)


def test_the_orchestrator_refuses_an_empty_selection_or_an_unknown_scheduling() -> None:
    with pytest.raises(ValueError):
        ArmOrchestrator((), scheduling=SCHEDULING_CONCURRENT)
    with pytest.raises(ValueError):
        ArmOrchestrator(ARMS, scheduling="interleaved")


# --- the journal -----------------------------------------------------------------------


def test_journal_append_is_serialised_and_rewrites_results(tmp_path: Path) -> None:
    journal = Journal(tmp_path, TASK)
    barrier = threading.Barrier(6, timeout=10)

    def appender(arm: str, n: int) -> None:
        barrier.wait()
        journal.append(_trial(arm, n))

    workers = [threading.Thread(target=appender, args=(arm, n)) for arm in ARMS for n in (1, 2)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    rows = [json.loads(ln) for ln in (tmp_path / JOURNAL_NAME).read_text().splitlines()]
    assert len(rows) == 6 and {(r["arm"], r["trial"]) for r in rows} == {
        (a, n) for a in ARMS for n in (1, 2)
    }
    results = json.loads((tmp_path / "trials.json").read_text())
    assert len(results["trials"]) == 6, "results.json reflects every append, never a stale list"
    snap = journal.snapshot()
    assert len(snap) == 6 and snap is not journal.snapshot()
    snap.clear()
    assert len(journal.snapshot()) == 6, "snapshot is a copy"


def test_journal_starts_from_the_trials_it_is_given(tmp_path: Path) -> None:
    earlier = [_trial("b", 1)]
    journal = Journal(tmp_path, TASK, trials=earlier)
    assert journal.snapshot() == earlier
    journal.append(_trial("x", 1))
    assert [t.arm for t in journal.snapshot()] == ["b", "x"]
    assert len((tmp_path / JOURNAL_NAME).read_text().splitlines()) == 1, "only the new row"


# --- the record ------------------------------------------------------------------------


def test_record_round_trips_and_missing_record_reads_none(tmp_path: Path) -> None:
    barrier = threading.Barrier(2, timeout=10)

    def job(arm: str) -> list[Trial]:
        barrier.wait()
        return [_trial(arm)]

    orch = ArmOrchestrator(("b", "x"), scheduling=SCHEDULING_CONCURRENT, clock=_Clock())
    orch.run(job)
    path = orch.write_record(tmp_path)
    assert path == tmp_path / RECORD_NAME
    record = read_record(tmp_path)
    assert record is not None
    assert record["scheduling"] == SCHEDULING_CONCURRENT
    assert record["arm_naming"] == ARM_NAMING
    assert set(record["arms"]) == {"b", "x"}
    for arm_record in record["arms"].values():
        assert set(arm_record) == {"started_at", "finished_at", "wall_clock_s", "trials", "error"}
        assert arm_record["trials"] == 1 and arm_record["error"] == ""
    assert record["overlap_s"] > 0
    assert read_record(tmp_path / "nowhere") is None
    (tmp_path / RECORD_NAME).write_text("{not json")
    assert read_record(tmp_path) is None


def test_write_record_never_raises(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    orch = ArmOrchestrator(("b",), scheduling=SCHEDULING_SEQUENTIAL, clock=_Clock())
    orch.run(lambda arm: [_trial(arm)])
    assert orch.write_record(tmp_path / "missing" / "dir") is None
    assert RECORD_NAME in capsys.readouterr().err


def test_overlap_is_the_time_two_or_more_arms_were_running() -> None:
    def outcome(arm: str, start: float, end: float) -> ArmOutcome:
        return ArmOutcome(arm=arm, started_at=start, finished_at=end)

    assert overlap_s([outcome("a", 0, 10)]) == 0.0
    assert overlap_s([outcome("a", 0, 10), outcome("b", 10, 20)]) == 0.0, "touching is not overlap"
    assert overlap_s([outcome("a", 0, 10), outcome("b", 5, 20)]) == 5.0
    three = [outcome("a", 0, 10), outcome("b", 5, 20), outcome("x", 8, 30)]
    assert overlap_s(three) == 15.0, "5..10 (three arms) and 10..20 (two) - counted once each"


# --- the cells and the sentence --------------------------------------------------------


def test_scheduling_for() -> None:
    assert scheduling_for(("b", "x"), sequential=False) == SCHEDULING_CONCURRENT
    assert scheduling_for(("a", "b", "x"), sequential=False) == SCHEDULING_CONCURRENT
    assert scheduling_for(("b", "x"), sequential=True) == SCHEDULING_SEQUENTIAL
    assert scheduling_for(("x",), sequential=False) == SCHEDULING_SEQUENTIAL


def test_scheduling_deviation_is_empty_unless_arms_really_ran_concurrently() -> None:
    assert scheduling_deviation(("x",), SCHEDULING_CONCURRENT) == ""
    assert scheduling_deviation(("b", "x"), SCHEDULING_SEQUENTIAL) == ""
    sentence = scheduling_deviation(("b", "x"), SCHEDULING_CONCURRENT)
    assert "concurrently" in sentence and "--sequential" in sentence
    assert "shared load" in sentence and "cheapest-first" in sentence


def test_scheduling_cell_for_the_three_shapes() -> None:
    assert scheduling_cell(None) == "not recorded (run predates the orchestration record)"
    assert scheduling_cell({"scheduling": SCHEDULING_SEQUENTIAL, "arms": {"b": {}, "x": {}}}) == (
        "sequential"
    )
    cell = scheduling_cell(
        {
            "scheduling": SCHEDULING_CONCURRENT,
            "arms": {"a": {}, "b": {}, "x": {}},
            "overlap_s": 1234.4,
        }
    )
    assert cell == "concurrent — 3 arms, 20:34 (1,234 s) overlapping"
    assert "not recorded" in scheduling_cell({"scheduling": "interleaved"})

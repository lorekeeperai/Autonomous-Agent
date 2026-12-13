"""A preflight suite run that completed with known failures is a measured
duration for the run's other sessions. On a tree whose baseline has failing tests the suite run
exits non-zero, so it is never "clean". A run
counts when its command returned by itself (an exit status on the record: no timeout, no clamp,
not killed), ran a whole suite, and the preflight read test results; "clean" stays a flag - on
the event as `selection_clean`, on the ledger as the value's shape: a number for a clean run (what
an older image reads), `{"s": seconds, "clean": false}` for the other (which an older image
leaves out). The multiple and the floor apply to both.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.errors import SandboxTimeoutError

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.test_preflight import (
    PHASE_DONE,
    TEST_PREFLIGHT_NODE,
    PreflightReport,
    TestPreflight,
    counts_with_failures,
)
from autonomous_agent.roles.sandbox import (
    PHASE_HUNG,
    TRACE_NODE_SHELL_TIMEOUT,
    ProbablyHungError,
)
from autonomous_agent.run_durations import (
    RUN_DURATIONS_KEY,
    measured_selections,
    selection_durations,
    stash_value,
    stashed_clean,
    stashed_durations,
)
from tests.unit.test_aa855_a_hung_call_ends_early import _Scripted, _shell, _wrapper
from tests.unit.test_aa880_a_selection_is_one_whatever_runs_it import _call, _ShellingAgent
from tests.unit.test_build_lock import _ledger
from tests.unit.test_test_preflight_runner import _run

INTEGRATION = "developer[integration]"
SUITE = "cd /workspace; (mvn -B -o -fae test > /tmp/t.log 2>&1; echo exit $?); tail -50 /tmp/t.log"
SELECTION = ".: mvn -fae -o test"
FAILED = {"ok": False, "exit_code": 0, "masked_exit": 1, "error": '{"output": "BUILD FAILURE"}'}

SESSION = [
    # The suite run of a tree with failing tests: it returned by itself, its status says failed.
    *_call(1, SUITE, 306.5, **FAILED),
    # A clean run of another selection.
    *_call(2, "cd /workspace/repo-b && npm test 2>&1 | tail -20", 12.25, exit_code=0),
    # Not a suite: a failed compile of one module, a failed narrowed run.
    *_call(3, "cd /workspace; mvn -o -q -pl mod-a compile", 9.0, ok=False, exit_code=1),
    *_call(4, "cd /workspace; mvn -o -pl mod-a test -Dtest=FooTest", 31.0, ok=False, exit_code=1),
    # Not completed by itself: a timeout (no status), a run its own `timeout` killed.
    *_call(
        5,
        "cd /workspace/repo-c && npm test",
        120.0,
        ok=False,
        error="Error: SandboxTimeoutError - Execution timed out after 120 seconds",
    ),
    *_call(6, "cd /workspace/repo-d && timeout 60 npm test", 60.0, ok=False, exit_code=124),
    *_call(
        7,
        "cd /workspace/repo-e && timeout -s KILL 60 npm test; echo rc=$?",
        60.1,
        ok=False,
        exit_code=0,
        masked_exit=137,
    ),
]


def _all(command: str) -> bool:
    return counts_with_failures(command, "/workspace", None, results_read=True)


def test_a_suite_run_that_completed_with_failures_is_measured_and_flagged() -> None:
    seconds, clean = measured_selections(SESSION, with_failures=_all)
    assert seconds == {SELECTION: 306.5, "repo-b: npm test": 12.25}
    assert clean == {SELECTION: False, "repo-b: npm test": True}
    # Without the caller's word no failed run counts.
    assert measured_selections(SESSION) == ({"repo-b: npm test": 12.25}, {"repo-b: npm test": True})
    assert selection_durations(SESSION) == {"repo-b: npm test": 12.25}
    # Never raises.
    assert measured_selections([{"node": "tool"}, {}], with_failures=_all) == ({}, {})


def test_a_failed_run_counts_only_as_a_whole_suite_whose_results_were_read() -> None:
    assert counts_with_failures(SUITE, "/workspace", None, results_read=True)
    assert not counts_with_failures(SUITE, "/workspace", None, results_read=False)
    narrowed = "cd /workspace; mvn -o -pl mod-a test -Dtest=FooTest"
    assert not counts_with_failures(narrowed, "/workspace", None, results_read=True)
    assert not counts_with_failures("cd /workspace; mvn -o compile", "/workspace", None, True)


def test_the_longest_run_of_a_selection_gives_the_flag() -> None:
    longer_clean = [*_call(1, SUITE, 20.0, **FAILED), *_call(2, SUITE, 300.0, exit_code=0)]
    assert measured_selections(longer_clean, with_failures=_all) == (
        {SELECTION: 300.0},
        {SELECTION: True},
    )
    longer_failed = [*_call(1, SUITE, 20.0, exit_code=0), *_call(2, SUITE, 300.0, **FAILED)]
    assert measured_selections(longer_failed, with_failures=_all) == (
        {SELECTION: 300.0},
        {SELECTION: False},
    )


def test_the_ledger_value_is_read_in_both_shapes() -> None:
    value = stash_value({"a": 121.7, "b": 306.5}, {"a": True, "b": False})
    # A clean run keeps the number an older image reads; the other is a shape it leaves out.
    assert value == {"a": 121.7, "b": {"s": 306.5, "clean": False}}
    ledger = {RUN_DURATIONS_KEY: value}
    assert stashed_durations(ledger) == {"a": 121.7, "b": 306.5}
    assert stashed_clean(ledger) == {"a": True, "b": False}
    # What cannot be read is nothing; never raises.
    odd = {RUN_DURATIONS_KEY: {"a": {"s": "x"}, "b": {"clean": False}, "c": {"s": True}, "d": []}}
    assert stashed_durations(odd) == {} and stashed_clean(odd) == {}
    assert stashed_clean(None) == {} and stashed_clean({RUN_DURATIONS_KEY: [1]}) == {}
    # A map with no flag is clean: the record of an older host.
    assert stashed_clean({RUN_DURATIONS_KEY: {"a": {"s": 3.0}}}) == {"a": True}


def test_a_first_run_in_another_session_is_bounded_by_a_run_with_failures(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, INTEGRATION)
    ledger[RUN_DURATIONS_KEY] = stash_value({SELECTION: 306.5}, {SELECTION: False})
    inner = _Scripted(5000.0, 290.0)
    wrapper = _wrapper(inner, ledger, max_timeout_s=3600.0)
    wrapper.role = INTEGRATION

    async def scenario() -> ProbablyHungError:
        with pytest.raises(SandboxTimeoutError) as caught:
            await _shell(wrapper, SUITE, 3600)
        assert isinstance(caught.value, ProbablyHungError)
        await _shell(wrapper, SUITE, 3600)
        return caught.value

    error = asyncio.run(scenario())
    # The multiple and the floor apply whatever the flag.
    bound = 4 * 306.5
    assert inner.timeouts == [bound, 2 * bound]
    assert "took 306 s at most" in str(error) and "earlier run of this run" in str(error)
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["phase"] == PHASE_HUNG and event["earlier_from"] == "run"
    assert (event["earlier_s"], event["timeout_s"]) == (306.5, bound)
    assert event["earlier_clean"] is False


def test_a_clean_record_says_so_on_the_hung_event(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, INTEGRATION)
    ledger[RUN_DURATIONS_KEY] = {SELECTION: 100.0}
    wrapper = _wrapper(_Scripted(5000.0), ledger, max_timeout_s=3600.0)

    async def scenario() -> None:
        with pytest.raises(ProbablyHungError):
            await _shell(wrapper, SUITE, 3600)

    asyncio.run(scenario())
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["earlier_clean"] is True


def _preflight(tmp_path: Path, cases: dict[str, str] | None) -> tuple[Any, dict[str, Any]]:
    ledger, workspace = _run(tmp_path)
    report = PreflightReport(command="mvn -B -o -fae test", tests_passed=1, tests_failed=1)
    agent = _ShellingAgent(ledger, SESSION, report=report, workspace=workspace, cases=cases)
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None
    (done,) = [
        e
        for e in read_trace(ledger)
        if e.get("node") == TEST_PREFLIGHT_NODE and e.get("phase") == PHASE_DONE
    ]
    return ledger, done


def test_the_preflight_records_its_failed_suite_run_when_it_read_results(tmp_path: Path) -> None:
    ledger, done = _preflight(tmp_path, {"ok": "", "fails": "expected 1"})
    assert done["cases_failed"] == 1, "the tree's baseline has a failing test"
    assert done["selection_s"] == {SELECTION: 306.5, "repo-b: npm test": 12.25}
    assert done["selection_clean"] == {SELECTION: False, "repo-b: npm test": True}
    assert ledger[RUN_DURATIONS_KEY] == {
        SELECTION: {"s": 306.5, "clean": False},
        "repo-b: npm test": 12.25,
    }
    assert stashed_durations(ledger) == done["selection_s"]


def test_a_preflight_that_read_no_results_records_its_clean_runs_only(tmp_path: Path) -> None:
    ledger, done = _preflight(tmp_path, None)
    assert done["cases_total"] == 0
    assert done["selection_s"] == {"repo-b: npm test": 12.25}
    assert done["selection_clean"] == {"repo-b: npm test": True}
    assert ledger[RUN_DURATIONS_KEY] == {"repo-b: npm test": 12.25}

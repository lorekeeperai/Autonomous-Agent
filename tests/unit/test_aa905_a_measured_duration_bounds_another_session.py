"""A duration the test preflight measured for a build or test selection
bounds the same selection in the run's other Developer-family sessions - the record travels on
the ledger (`run_durations.RUN_DURATIONS_KEY`), which every session is handed: the run's own
ledger in-process, `ledger.json` of the launch input in a container and in a hosted session.
Only a preflight run that completed cleanly is carried; the multiple and the floor are those of
the bound a session's own earlier run gives.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from strands.sandbox.errors import SandboxTimeoutError

from autonomous_agent import agent_protocol
from autonomous_agent.agent_main import local_ledger
from autonomous_agent.build_commands import build_selection
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.test_preflight import (
    PHASE_DONE,
    TEST_PREFLIGHT_LABEL,
    TEST_PREFLIGHT_NODE,
    PreflightReport,
    TestPreflight,
)
from autonomous_agent.roles.sandbox import (
    PHASE_HUNG,
    TRACE_NODE_SHELL_TIMEOUT,
    ProbablyHungError,
)
from autonomous_agent.run_durations import (
    MAX_RUN_DURATIONS,
    RUN_DURATIONS_KEY,
    selection_durations,
    stashed_clean,
    stashed_durations,
)
from tests.unit.test_aa855_a_hung_call_ends_early import _Scripted, _shell, _wrapper
from tests.unit.test_aa880_a_selection_is_one_whatever_runs_it import _call, _ShellingAgent
from tests.unit.test_build_lock import _ledger
from tests.unit.test_test_preflight_runner import _run

INTEGRATION_ROLE = "developer[integration]"
SUITE = "cd /workspace/repo-a && timeout -s KILL 3000 npm run test:unit > /tmp/t.log 2>&1"
SELECTION = "repo-a: npm run test:unit"

SESSION = [
    *_call(1, "cd /workspace/repo-a; yarn install --immutable", 188.3, exit_code=0),
    # A run that stopped at once, then the suite's real run: the longest is the selection's.
    *_call(2, "cd /workspace/repo-a; yarn run test:unit > /tmp/t.log 2>&1", 3.2, exit_code=0),
    *_call(3, "cd /workspace/repo-a; timeout -s KILL 2400 yarn test:unit", 121.7, exit_code=0),
    *_call(4, "cd /workspace/repo-b && npm test 2>&1 | tail -20", 12.25, exit_code=0),
    # Not carried: a run that failed, one that printed a failed status, one that timed out.
    *_call(5, "cd /workspace/repo-c && npm test", 2.0, exit_code=1),
    *_call(6, "cd /workspace/repo-d && npm test; echo rc=$?", 4.0, exit_code=0, masked_exit=1),
    *_call(
        7,
        "cd /workspace/repo-e && npm test",
        120.0,
        ok=False,
        error="Error: SandboxTimeoutError - Execution timed out after 120 seconds",
    ),
    *_call(8, "cd /workspace/repo-a; ls", 0.1, exit_code=0),
]


def test_the_preflights_clean_runs_are_read_per_selection() -> None:
    assert build_selection(SUITE, "/workspace") == SELECTION
    measured = selection_durations(SESSION)
    assert measured == {SELECTION: 121.7, "repo-b: npm test": 12.25}
    # Another role's calls are not the preflight's; nothing readable is nothing; never raises.
    other = [{**e, "role": "developer[S-1]"} for e in SESSION]
    assert selection_durations(other) == {}
    assert selection_durations([]) == {} and selection_durations([{"node": "tool"}, {}]) == {}
    # Bounded: the longest runs are kept.
    many = [
        e
        for n in range(MAX_RUN_DURATIONS + 5)
        for e in _call(n, f"cd /workspace/r{n} && npm test", 10.0 + n, exit_code=0)
    ]
    kept = selection_durations(many)
    assert len(kept) == MAX_RUN_DURATIONS and "r0: npm test" not in kept


def test_the_record_is_read_back_from_a_ledger_and_never_raises() -> None:
    assert stashed_durations({RUN_DURATIONS_KEY: {SELECTION: 121.7, "x": "y", "z": True}}) == {
        SELECTION: 121.7
    }
    for ledger in (None, {}, {RUN_DURATIONS_KEY: [1]}, {RUN_DURATIONS_KEY: None}):
        assert stashed_durations(ledger) == {}


def test_a_first_run_in_another_session_is_bounded_by_the_preflights(tmp_path: Path) -> None:
    """The preflight ran the suite in two minutes, the integration pass's
    first run of it hangs to the limit it asked for."""
    ledger = _ledger(tmp_path, INTEGRATION_ROLE)
    ledger[RUN_DURATIONS_KEY] = {SELECTION: 121.7}
    inner = _Scripted(5000.0, 130.0, 20.0)
    wrapper = _wrapper(inner, ledger, max_timeout_s=3600.0)
    wrapper.role = INTEGRATION_ROLE

    async def scenario() -> ProbablyHungError:
        with pytest.raises(SandboxTimeoutError) as caught:
            await _shell(wrapper, SUITE, 3100)
        assert isinstance(caught.value, ProbablyHungError)
        # The next try gets twice the bound and completes; another selection keeps its limit.
        await _shell(wrapper, SUITE, 3100)
        await _shell(wrapper, "cd /workspace/repo-z && npm run test:unit", 3100)
        return caught.value

    error = asyncio.run(scenario())
    bound = 4 * 121.7
    assert inner.timeouts == [bound, 2 * bound, 3100]
    text = str(error)
    assert "probably hung" in text and "took 122 s at most" in text
    assert "earlier run of this run" in text and "of this session" not in text
    assert len(text.split()) <= 70
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["phase"] == PHASE_HUNG and event["role"] == INTEGRATION_ROLE
    assert event["earlier_from"] == "run"
    assert (event["earlier_s"], event["earlier_runs"], event["timeout_s"]) == (121.7, 1, bound)
    assert event["selection"] == SELECTION


def test_a_run_within_the_bound_completes_and_the_floor_holds(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, INTEGRATION_ROLE)
    # A short preflight run: the floor, not the multiple, is the bound.
    ledger[RUN_DURATIONS_KEY] = {SELECTION: 2.6}
    inner = _Scripted(241.5, 30.0, 30.0)
    wrapper = _wrapper(inner, ledger)

    async def scenario() -> None:
        await _shell(wrapper, SUITE, 900)
        await _shell(wrapper, SUITE, 900)
        await _shell(wrapper, SUITE, 3100)

    asyncio.run(scenario())
    # Then the session's own run counts too - the longest of both: above the 900 s asked for it
    # bounds nothing, under the child's window of 900 s the window stays the limit.
    assert inner.timeouts == [300.0, 900, 900.0]
    assert not [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]


def test_the_sessions_own_runs_and_the_runs_are_named_together(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, INTEGRATION_ROLE)
    ledger[RUN_DURATIONS_KEY] = {SELECTION: 40.0}
    inner = _Scripted(50.0, 5000.0)
    wrapper = _wrapper(inner, ledger)

    async def scenario() -> ProbablyHungError:
        await _shell(wrapper, SUITE, 900)
        with pytest.raises(ProbablyHungError) as caught:
            await _shell(wrapper, SUITE, 900)
        return caught.value

    error = asyncio.run(scenario())
    assert "2 earlier runs of this run" in str(error)
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["earlier_from"] == "both" and event["earlier_runs"] == 2


def test_a_session_with_no_record_is_bounded_as_before(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, INTEGRATION_ROLE)
    inner = _Scripted(45.0, 5000.0)
    wrapper = _wrapper(inner, ledger)

    async def scenario() -> ProbablyHungError:
        await _shell(wrapper, SUITE, 900)
        with pytest.raises(ProbablyHungError) as caught:
            await _shell(wrapper, SUITE, 900)
        return caught.value

    error = asyncio.run(scenario())
    assert inner.timeouts == [900, 300.0]
    assert "earlier run of this session" in str(error)
    (event,) = [e for e in read_trace(ledger) if e["node"] == TRACE_NODE_SHELL_TIMEOUT]
    assert event["earlier_from"] == "session"
    # A sandbox with no ledger at all (the attach path) reads none either.
    bare = _wrapper(_Scripted(1.0), None)
    asyncio.run(_shell(bare, SUITE, 900))


def test_every_session_is_handed_the_record(tmp_path: Path) -> None:
    """A container's and a hosted session's ledger is built from the launch input's stash."""
    assert RUN_DURATIONS_KEY in agent_protocol.LEDGER_STASH_KEYS
    host: Any = {"run_id": "r", RUN_DURATIONS_KEY: {SELECTION: 121.7}}
    stash = agent_protocol.ledger_subset(host)
    assert stash[RUN_DURATIONS_KEY] == {SELECTION: 121.7}
    session = local_ledger(tmp_path / "agent", stash)
    assert stashed_durations(session) == {SELECTION: 121.7}


def test_the_preflight_puts_its_runs_on_the_ledger_and_its_event(tmp_path: Path) -> None:
    ledger, workspace = _run(tmp_path)
    report = PreflightReport(command="yarn test:unit", tests_passed=2, tests_failed=0)
    agent = _ShellingAgent(ledger, SESSION, report=report, workspace=workspace, cases={"ok": ""})
    assert all(e["role"] == TEST_PREFLIGHT_LABEL for e in SESSION)
    baseline = asyncio.run(TestPreflight(agent, ledger).result())
    assert baseline is not None
    # A suite run that completed with a failed status counts only when results were read
    # under its own directory - here they were read at the workspace's root, in neither
    # repository - so the record holds the clean runs; the timed-out one stays out.
    expected = {SELECTION: 121.7, "repo-b: npm test": 12.25}
    assert stashed_durations(ledger) == expected
    assert all(stashed_clean(ledger).values())
    (done,) = [
        e
        for e in read_trace(ledger)
        if e.get("node") == TEST_PREFLIGHT_NODE and e.get("phase") == PHASE_DONE
    ]
    assert done["selection_s"] == expected

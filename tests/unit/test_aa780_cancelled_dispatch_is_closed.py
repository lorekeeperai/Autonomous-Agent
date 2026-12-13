"""A dispatch cancelled mid-flight writes a closing event and its jobs without a digest are
unanswered.

A cancellation reaching `dispatch()` cancels the running jobs and re-raises. Before the
cancellation propagates, every job without an outcome gets its `job` event and an unanswered
entry - a job in flight `failed`, a job not yet released `not-started`, both with the cancellation
as `why` - and the dispatch gets a `done` event with `cancelled: true` and its counts. Findings,
never a halt. Synthetic names only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import ResearchDigest, records_from_trace
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out

ROLE = "architect_design"
QUERIES = [f"what reaches alpha.web.Route{n}?" for n in (1, 2, 3, 4)]


class _Researcher:
    """Job 1 answers at once; every other job waits until it is cancelled."""

    def __init__(self, job: int, answered: asyncio.Event) -> None:
        self._job = job
        self._answered = answered

    async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
        if self._job == 1:
            self._answered.set()
            return SimpleNamespace(structured_output=ResearchDigest(query="q", notes="n"))
        await asyncio.sleep(3600)


def _cancelled(tmp_path: Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    ledger: dict[str, Any] = {"run_dir": str(run)}

    async def scenario() -> None:
        answered = asyncio.Event()
        task = asyncio.ensure_future(
            rd.dispatch(
                QUERIES,
                lambda job, attempt: _Researcher(job, answered),
                semaphore=asyncio.Semaphore(2),
                retries=0,
                timeout=3600,
                ledger=ledger,
                dispatch_number=1,
                cap=2,
                role=ROLE,
            )
        )
        await answered.wait()
        for _ in range(5):  # job 1 is harvested and job 3 takes its slot
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    return ledger


def test_a_cancelled_dispatch_leaves_a_closing_event_with_its_counts(tmp_path: Path) -> None:
    ledger = _cancelled(tmp_path)
    closing = [e for e in read_trace(ledger) if e.get("phase") == "done"]
    assert len(closing) == 1
    event = closing[0]
    assert event["cancelled"] is True
    assert (event["jobs"], event["done"], event["failed"], event["not_started"]) == (4, 1, 2, 1)
    assert rd.RESEARCH_KEY not in ledger  # no record: the dispatch did not complete


def test_every_job_without_a_digest_is_one_unanswered_entry(tmp_path: Path) -> None:
    ledger = _cancelled(tmp_path)
    entries = ledger[rd.UNANSWERED_KEY]
    assert [(e["job"], e["query"]) for e in entries] == [
        (2, QUERIES[1]),
        (3, QUERIES[2]),
        (4, QUERIES[3]),
    ]
    assert [e["why"] for e in entries] == [rd.CANCELLED_RUNNING] * 2 + [rd.CANCELLED_PENDING]
    jobs = {e["job"]: e["status"] for e in read_trace(ledger) if e.get("phase") == "job"}
    assert jobs == {1: rd.JOB_DONE, 2: rd.JOB_FAILED, 3: rd.JOB_FAILED, 4: rd.JOB_NOT_STARTED}
    assert left_out.unanswered_research({}, read_trace(ledger)) == left_out.unanswered_research(
        ledger, []
    )


def test_the_trace_reader_rebuilds_the_cancelled_dispatch_whole(tmp_path: Path) -> None:
    ledger = _cancelled(tmp_path)
    (record,) = records_from_trace(read_trace(ledger), [])
    assert record["counts"] == {"done": 1, "failed": 2, "not_started": 1}
    assert len(record["jobs"]) == 4
    assert record["cancelled"] is True


def test_a_dispatch_that_completes_says_nothing_of_a_cancellation(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run)}
    answered = asyncio.Event()
    asyncio.run(
        rd.dispatch(
            QUERIES[:1],
            lambda job, attempt: _Researcher(job, answered),
            semaphore=asyncio.Semaphore(1),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=1,
            role=ROLE,
        )
    )
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == "done"]
    assert "cancelled" not in event
    assert rd.UNANSWERED_KEY not in ledger


class _Cut(BaseException):
    """A `BaseException` that is no `Exception` and that the event loop hands to the awaiting frame."""


def test_a_job_whose_task_raised_past_exception_is_recorded_too(tmp_path: Path) -> None:
    """The job whose task raised is by then in no set the loop still holds."""
    run = tmp_path / "run"
    run.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run)}

    class _Interrupted:
        async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
            raise _Cut

    with pytest.raises(_Cut):
        asyncio.run(
            rd.dispatch(
                QUERIES[:2],
                lambda job, attempt: _Interrupted(),
                semaphore=asyncio.Semaphore(1),
                retries=0,
                timeout=5,
                ledger=ledger,
                dispatch_number=1,
                cap=1,
                role=ROLE,
            )
        )
    assert [(e["job"], e["why"]) for e in ledger[rd.UNANSWERED_KEY]] == [
        (1, rd.CANCELLED_RUNNING),
        (2, rd.CANCELLED_PENDING),
    ]
    (event,) = [e for e in read_trace(ledger) if e.get("phase") == "done"]
    assert (event["cancelled"], event["failed"], event["not_started"]) == (True, 1, 1)

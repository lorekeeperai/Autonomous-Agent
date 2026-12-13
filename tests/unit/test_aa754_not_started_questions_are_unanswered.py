"""Questions left not-started after a failed job are unanswered too, and an unanswered question keeps
its whole query.

One failed research job stops the dispatch; the questions after it are never asked. Every job that
ends without a digest (failed, or not started because the dispatch stopped) is an unanswered entry
on `ledger["research_unanswered"]` with its reason, and a `job` event of such a job whose query the
bound cut carries `query_whole`, which the trace reader prefers. Findings, never a halt. Synthetic
names only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.activity import MAX_STRING_CHARS
from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out

ROLE = "architect_design"
LONG = "which callers of alpha.web.AlphaController reach beta_store " + "and gamma-route " * 60
QUERIES = [f"{LONG}(question {n})" for n in (1, 2, 3)]


class _Researcher:
    def __init__(self, outcome: Any) -> None:
        self._outcome = outcome

    async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return SimpleNamespace(structured_output=self._outcome)


def _run(tmp_path: Path, queries: list[str], outcomes: list[Any]) -> tuple[Any, dict[str, Any]]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    ledger: dict[str, Any] = {"run_dir": str(run)}
    script = iter(outcomes)
    record = asyncio.run(
        rd.dispatch(
            queries,
            lambda job, attempt: _Researcher(next(script)),
            semaphore=asyncio.Semaphore(1),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=1,
            role=ROLE,
        )
    )
    return record, ledger


def test_one_failed_job_and_two_not_started_are_three_unanswered_entries(tmp_path: Path) -> None:
    """Three entries, each with the whole query and its reason."""
    assert all(len(query) > MAX_STRING_CHARS for query in QUERIES)
    record, ledger = _run(tmp_path, QUERIES, [RuntimeError("boom")])
    assert [job.status for job in record.jobs] == [
        rd.JOB_FAILED,
        rd.JOB_NOT_STARTED,
        rd.JOB_NOT_STARTED,
    ]
    entries = ledger[rd.UNANSWERED_KEY]
    assert [(e["role"], e["dispatch"], e["job"]) for e in entries] == [
        (ROLE, 1, 1),
        (ROLE, 1, 2),
        (ROLE, 1, 3),
    ]
    assert [e["query"] for e in entries] == QUERIES
    assert entries[0]["why"] == "RuntimeError: boom"
    assert entries[1]["why"] == entries[2]["why"] == record.jobs[1].why
    assert entries[1]["why"]
    findings = left_out.unanswered_findings(left_out.unanswered_research(ledger, []))
    assert len(findings) == 3


def test_the_trace_alone_gives_the_same_three_entries_with_the_whole_query(tmp_path: Path) -> None:
    _, ledger = _run(tmp_path, QUERIES, [RuntimeError("boom")])
    from_ledger = left_out.unanswered_research(ledger, [])
    from_trace = left_out.unanswered_research({}, read_trace(ledger))
    assert [row["query"] for row in from_trace] == QUERIES
    assert from_trace == from_ledger


def test_a_short_query_and_a_done_job_carry_no_second_copy(tmp_path: Path) -> None:
    _, ledger = _run(
        tmp_path,
        [QUERIES[0], "what calls alpha.Api?"],
        [ResearchDigest(query="q", notes="n"), RuntimeError("x")],
    )
    done, failed = [e for e in read_trace(ledger) if e.get("phase") == "job"]
    assert (done["status"], failed["status"]) == (rd.JOB_DONE, rd.JOB_FAILED)
    assert "query_whole" not in done and "query_whole" not in failed
    assert [e["job"] for e in ledger[rd.UNANSWERED_KEY]] == [2]


def test_a_dispatch_whose_jobs_all_answer_leaves_nothing(tmp_path: Path) -> None:
    digest = ResearchDigest(query="q", notes="n")
    _, ledger = _run(tmp_path, QUERIES[:2], [digest, digest])
    assert rd.UNANSWERED_KEY not in ledger
    assert left_out.unanswered_research(ledger, read_trace(ledger)) == []

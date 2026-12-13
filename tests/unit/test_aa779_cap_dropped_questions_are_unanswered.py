"""A question the role's jobs cap dropped is on the unanswered list with the cap as its reason.

A call that asks more questions than the role has jobs left runs the admitted ones. `with_dropped`,
handed the ledger, writes one `job` event (`not-started`, the cap as `why`) and one entry on
`ledger["research_unanswered"]` per dropped question, numbered on after the admitted jobs. Under
the cap it writes nothing. Findings, never a halt. Synthetic names only.
"""

from __future__ import annotations

import asyncio
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent import dispatcher
from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out

ROLE = "architect_design"
QUERIES = [f"what reaches alpha.web.Route{n}?" for n in (1, 2, 3, 4)]
MAX_JOBS = 2


class _Researcher:
    async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
        return SimpleNamespace(structured_output=ResearchDigest(query="q", notes="n"))


def _call(tmp_path: Path, queries: list[str]) -> tuple[Any, dict[str, Any]]:
    """What both callers do: admit, dispatch the admitted, hand the dropped to `with_dropped`."""
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    ledger: dict[str, Any] = {"run_dir": str(run)}
    budget = rd.ResearchBudget(MAX_JOBS, 3, lambda: None)
    admission = budget.admit(len(queries))
    record = asyncio.run(
        rd.dispatch(
            queries[: admission.admitted],
            lambda job, attempt: _Researcher(),
            semaphore=asyncio.Semaphore(2),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=2,
            role=ROLE,
        )
    )
    full = rd.with_dropped(record, queries[admission.admitted :], budget.max_jobs, ledger=ledger)
    return full, ledger


def test_the_questions_past_the_cap_are_unanswered_entries_saying_the_cap(tmp_path: Path) -> None:
    full, ledger = _call(tmp_path, QUERIES)
    assert [job.status for job in full.jobs] == [rd.JOB_DONE] * 2 + [rd.JOB_NOT_STARTED] * 2
    entries = ledger[rd.UNANSWERED_KEY]
    assert [(e["role"], e["dispatch"], e["job"], e["query"]) for e in entries] == [
        (ROLE, 1, 3, QUERIES[2]),
        (ROLE, 1, 4, QUERIES[3]),
    ]
    assert {e["why"] for e in entries} == {rd.jobs_cap_reason(MAX_JOBS)}
    assert len(left_out.unanswered_findings(left_out.unanswered_research(ledger, []))) == 2


def test_the_trace_alone_gives_the_same_entries(tmp_path: Path) -> None:
    _, ledger = _call(tmp_path, QUERIES)
    events = [e for e in read_trace(ledger) if e.get("phase") == "job"]
    assert [(e["job"], e["of"], e["status"]) for e in events[2:]] == [
        (3, 4, rd.JOB_NOT_STARTED),
        (4, 4, rd.JOB_NOT_STARTED),
    ]
    assert left_out.unanswered_research({}, read_trace(ledger)) == left_out.unanswered_research(
        ledger, []
    )


def test_under_the_cap_nothing_changes(tmp_path: Path) -> None:
    full, ledger = _call(tmp_path, QUERIES[:2])
    assert len(full.jobs) == 2
    assert rd.UNANSWERED_KEY not in ledger
    assert len([e for e in read_trace(ledger) if e.get("phase") == "job"]) == 2


def test_without_a_ledger_the_record_is_what_it_was(tmp_path: Path) -> None:
    full, ledger = _call(tmp_path, QUERIES)
    again = rd.with_dropped(
        rd.replace(full, jobs=full.jobs[:2]), QUERIES[2:], MAX_JOBS  # no ledger: pure
    )
    assert again == full
    assert len(ledger[rd.UNANSWERED_KEY]) == 2


def test_both_callers_hand_their_ledger_to_the_dropped_questions() -> None:
    tool_source = inspect.getsource(rd.build_dispatch_research)
    broker_source = inspect.getsource(dispatcher.ResearchBroker.answer)
    assert "budget.max_jobs, ledger=ledger" in " ".join(tool_source.split())
    assert "budget.max_jobs, ledger=self._ledger" in " ".join(broker_source.split())

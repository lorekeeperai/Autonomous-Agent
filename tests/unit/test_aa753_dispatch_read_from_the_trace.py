"""A dispatch recorded only in the trace is in the Research section.

`status.md`'s `## Research` reads the ledger's dispatch records. A dispatch whose record never
reached that ledger - its role ran where another ledger was written, or the dispatch was cut
before its record was stored - leaves its `research` events in `trace.jsonl`. `records_from_trace`
rebuilds one record per (role, dispatch) the ledger does not hold from the `dispatch`, `job` and
`done` events, and the section lists it, saying it was read from the trace. A dispatch the ledger
holds is never doubled. Synthetic names only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from autonomous_agent.grounding import research as rs
from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.terminal import _research_section

ROLE = "architect_design"


def _events(dispatch: int = 1, role: str = ROLE) -> list[dict[str, Any]]:
    base = {"node": "research", "role": role, "dispatch": dispatch}
    return [
        {**base, "phase": "dispatch", "jobs": 3, "cap": 4, "retries": 1, "timeout_s": 900,
         "queries": ["what calls alpha.Api?", "who reads beta_table?", "where is gamma-route?"]},
        {"node": "research", "phase": "attempt", "role": role, "dispatch": dispatch, "job": 2},
        {**base, "phase": "job", "job": 1, "of": 3, "status": "done", "attempts": 1,
         "query": "what calls alpha.Api?", "why": None, "notes_over_budget": False},
        {**base, "phase": "job", "job": 2, "of": 3, "status": "failed", "attempts": 2,
         "query": "who reads beta_table?", "why": "timed out after 900 s"},
        {**base, "phase": "job", "job": 3, "of": 3, "status": "not-started", "attempts": 0,
         "query": "where is gamma-route?", "why": "not started: job 2 failed"},
        {**base, "phase": "done", "jobs": 3, "done": 1, "failed": 1, "not_started": 1,
         "stopped": True, "stopped_after": 2, "elapsed_s": 12.5,
         "overlap": {"components": 2, "services": 1, "files": 0, "shared_resources": 0}},
    ]  # fmt: skip


def _ledger(tmp_path: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    (run / "trace.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    return {"run_dir": str(run)}


def test_a_dispatch_recorded_only_in_the_trace_is_rebuilt() -> None:
    (record,) = rs.records_from_trace(_events())
    assert record[rs.FROM_TRACE] is True
    assert (record["role"], record["dispatch"], record["cap"]) == (ROLE, 1, 4)
    assert (record["retries"], record["timeout_s"]) == (1, 900)
    assert [(j["job"], j["status"]) for j in record["jobs"]] == [
        (1, "done"),
        (2, "failed"),
        (3, "not-started"),
    ]
    assert record["jobs"][1]["why"] == "timed out after 900 s"
    assert record["counts"] == {"done": 1, "failed": 1, "not_started": 1}
    assert record["overlap_counts"] == {
        "components": 2,
        "services": 1,
        "files": 0,
        "shared_resources": 0,
    }
    assert (record["stopped"], record["stopped_after"], record["unrecorded"]) == (True, 2, 0)


def test_a_dispatch_the_ledger_holds_is_not_rebuilt() -> None:
    known = [{"role": ROLE, "dispatch": 1, "jobs": []}]
    assert rs.records_from_trace(_events(), known) == []
    # A record without the role key is the Architect's.
    assert rs.records_from_trace(_events(), [{"dispatch": 1, "jobs": []}]) == []
    (other,) = rs.records_from_trace([*_events(), *_events(1, "business")], known)
    assert other["role"] == "business"


def test_the_reader_is_total() -> None:
    assert rs.records_from_trace([]) == []
    assert rs.records_from_trace([None, 3, {"node": "research"}, {"phase": "job"}], "x") == []
    # A dispatch cut before any job ended: the jobs it asked are counted, none has an outcome.
    (cut,) = rs.records_from_trace(_events()[:1])
    assert (cut["jobs"], cut["unrecorded"], cut["overlap_counts"]) == ([], 3, None)


def test_the_research_section_lists_a_dispatch_recorded_only_in_the_trace(tmp_path: Path) -> None:
    """Jobs, failures and overlap of a dispatch the ledger never held."""
    text = _research_section(_ledger(tmp_path, _events()))
    assert "not recorded" not in text
    assert f"**{ROLE}**" in text
    assert "**Dispatches:** 1 · **jobs:** 3 · done 1 · failed 1 · not-started 1" in text
    assert "cap 4 · retries 1 · timeout 900 s" in text
    assert "- dispatch 1 job 2 — who reads beta_table? — timed out after 900 s" in text
    assert "- dispatch 1 job 3 — where is gamma-route? — not started: job 2 failed" in text
    assert "**Read from the trace:** dispatch 1" in text
    assert "- dispatch 1 · 2 component(s), 1 service(s) named by two jobs" in text
    assert "no resource was named by two jobs" not in text


def test_a_ledger_record_and_a_trace_only_dispatch_are_both_listed(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path, [*_events(1), *_events(2)])
    ledger["research"] = [
        {"role": ROLE, "dispatch": 1, "cap": 4, "retries": 1, "timeout_s": 900, "overlap": {},
         "jobs": [{"job": 1, "status": "done", "query": "what calls alpha.Api?"}]}
    ]  # fmt: skip
    text = _research_section(ledger)
    assert "**Dispatches:** 2 · **jobs:** 4 · done 2 · failed 1 · not-started 1" in text
    assert "**Read from the trace:** dispatch 2" in text
    assert "dispatch 1 job 2" not in text


def test_no_research_event_and_no_record_still_reads_not_recorded(tmp_path: Path) -> None:
    assert "**not recorded**" in _research_section(_ledger(tmp_path, [{"node": "other"}]))
    assert "**not recorded**" in _research_section({"run_dir": str(tmp_path / "absent")})


def test_a_dispatch_cut_before_its_record_is_stored_is_in_the_section(tmp_path: Path) -> None:
    """How the trace gets ahead of the ledger: the dispatch is cancelled while a job runs."""
    run = tmp_path / "run"
    run.mkdir()
    ledger: dict[str, Any] = {"run_dir": str(run)}

    class _Hangs:
        async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
            await asyncio.sleep(3600)

    async def scenario() -> None:
        task = asyncio.ensure_future(
            rd.dispatch(
                ["what calls alpha.Api?", "who reads beta_table?"],
                lambda job, attempt: _Hangs(),
                semaphore=asyncio.Semaphore(2),
                retries=0,
                timeout=3600,
                ledger=ledger,
                dispatch_number=1,
                role=ROLE,
            )
        )
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    asyncio.run(scenario())
    assert "research" not in ledger
    # The cancelled dispatch closes its trace, so both jobs have an outcome.
    assert [e["phase"] for e in read_trace(ledger) if e.get("node") == "research"] == [
        "dispatch",
        "job",
        "job",
        "done",
    ]
    text = _research_section(ledger)
    assert "**Read from the trace:** dispatch 1" in text
    assert "without a recorded outcome" not in text
    assert "dispatch cancelled while the job was running" in text

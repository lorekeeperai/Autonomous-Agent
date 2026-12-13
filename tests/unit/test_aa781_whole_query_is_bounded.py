"""The whole query kept on a `job` event is bounded, so the trace line stays under the event byte
budget, and says when it was cut.

A job that ended without a digest keeps its whole question on its `research`/`job` event as
`query_whole`. The copy is the longest head of the question that keeps the serialised line within
`activity.MAX_EVENT_BYTES`, ending in the shared truncation marker, with `query_whole_cut: true`
beside it; a question that fits is kept whole. The ledger's unanswered entry keeps the question
entire. Synthetic names only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.activity import MAX_EVENT_BYTES, MAX_STRING_CHARS
from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.nodes import left_out

ROLE = "architect_design"
HEAD = "which callers of alpha.web.AlphaController reach beta_store "
FITS = HEAD + "and gamma-route " * 100
VERY_LONG = HEAD + "and gamma-route " * 3000
#: Every character of this one is six bytes on the line (`json.dumps` escapes it).
VERY_LONG_ESCAPED = HEAD + "— δ-route " * 1500


class _Fails:
    async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
        raise RuntimeError("boom " * 400)


def _failed(tmp_path: Path, query: str) -> tuple[dict[str, Any], bytes, dict[str, Any]]:
    """One failed job: the ledger, the `job` event's line as written, and the event."""
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    ledger: dict[str, Any] = {"run_dir": str(run)}
    asyncio.run(
        rd.dispatch(
            [query],
            lambda job, attempt: _Fails(),
            semaphore=asyncio.Semaphore(1),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=1,
            role=ROLE,
        )
    )
    lines = (run / "trace.jsonl").read_bytes().splitlines()
    (line,) = [raw for raw in lines if json.loads(raw).get("phase") == "job"]
    return ledger, line, json.loads(line)


@pytest.mark.parametrize("query", [VERY_LONG, VERY_LONG_ESCAPED], ids=["ascii", "escaped"])
def test_a_very_long_query_is_kept_up_to_the_budget_and_marked_cut(
    tmp_path: Path, query: str
) -> None:
    ledger, line, event = _failed(tmp_path, query)
    assert len(line) <= MAX_EVENT_BYTES
    assert "args_omitted" not in event
    assert event["query_whole_cut"] is True
    whole = event["query_whole"]
    kept, _, marker = whole.partition("…(+")
    assert marker.endswith(" more chars)")
    assert query.startswith(kept) and len(kept) > MAX_STRING_CHARS
    # The budget is used, not merely respected: the line is within a few hundred bytes of it.
    assert len(line) > MAX_EVENT_BYTES - 512
    # The ledger keeps the question entire; the trace reader gives the bounded copy.
    assert ledger[rd.UNANSWERED_KEY][0]["query"] == query
    (row,) = left_out.unanswered_research({}, [event])
    assert row["query"] == whole


def test_a_query_that_fits_is_kept_whole_and_not_marked(tmp_path: Path) -> None:
    assert len(FITS) > MAX_STRING_CHARS
    _, line, event = _failed(tmp_path, FITS)
    assert event["query_whole"] == FITS
    assert "query_whole_cut" not in event
    assert len(line) <= MAX_EVENT_BYTES


def test_a_short_query_carries_no_second_copy(tmp_path: Path) -> None:
    _, _, event = _failed(tmp_path, "what calls alpha.Api?")
    assert "query_whole" not in event and "query_whole_cut" not in event

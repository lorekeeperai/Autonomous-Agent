"""The second look's bound and order.

The order is page first, then identifier count; no identifier is dropped for being widely
mentioned (a needed part is often named by such an identifier alone); the bound is 24 parts. The
event names the parts the bound cut. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.reach_reask import (
    CUT_PARTS_MAX,
    REACH_REASK_MAX,
    REACH_REASK_PHASE,
    ReachAnswer,
    asked,
    parts,
    ranked,
)
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger


def _many(count: int) -> dict[str, dict[str, list[str]]]:
    return {
        f"svc-{i:02d}": {"ledger.settled": [f"svc-{i:02d}@main::a.B.c#1"]} for i in range(count)
    }


def test_the_bound_is_the_measured_one() -> None:
    kept, cut = parts(_many(30), written=set(), named=set())
    assert REACH_REASK_MAX == 24 and len(kept) == 24 and cut == 6


def test_the_order_is_page_first_then_identifier_count_then_name() -> None:
    consumers = {
        "b-service": {"one": ["b-service@main::x.Y.z#1"]},
        "a-service": {"one": ["a-service@main::x.Y.z#1"]},
        "wide-service": {
            "one": ["wide-service@main::x.Y.z#1"],
            "two": ["wide-service@main::x.Y.q#1"],
        },
        "paged-service": {"one": ["paged-service@main::x.Y.z#1"]},
    }
    order = ranked(consumers, written=set(), named=set(), affected={"paged-service@main"})
    assert [p.part for p in order] == ["paged-service", "wide-service", "a-service", "b-service"]


def test_a_part_named_only_by_a_widely_mentioned_identifier_is_still_asked() -> None:
    """There is no generic-identifier filter: every part here mentions the
    one identifier, and each is asked about."""
    kept, cut = parts(_many(12), written=set(), named=set())
    assert len(kept) == 12 and cut == 0
    assert all(p.consumes == ("ledger.settled",) for p in kept)


class Wide:
    """Every identifier is mentioned by thirty parts."""

    def __call__(self, term: str, *_: Any) -> str:
        return "\n".join(f"svc-{i:02d}@main::a.B.c#1" for i in range(30))


async def test_the_event_names_the_parts_the_bound_cut(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(
        update={"emits": ["ledger.settled"]}
    )
    await asked(StubAgent([ReachAnswer()]), design(story), led, None, None, Wide())
    event = next(e for e in read_trace(led) if e.get("phase") == REACH_REASK_PHASE)
    assert event["named"] == 30 and event["cut"] == 6 and event["bound"] == 24
    assert len(event["issues"]) == 24
    assert event["cut_parts"] == [f"svc-{i:02d}" for i in range(24, 30)]
    assert CUT_PARTS_MAX >= 24

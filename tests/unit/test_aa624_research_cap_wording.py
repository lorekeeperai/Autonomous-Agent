"""The research cap is one number, said the same way everywhere.

The dispatch's *width* is `max_concurrent_researchers`; the jobs cap is `research_max_jobs`. The
`ResearchBudget` is the one source of the jobs cap: the refusal text names jobs used / cap, the
`research`/`refused` event carries the same two numbers as `used` and `cap`, and the `dispatch` event
names the jobs cap as `jobs_cap` beside its width.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research_dispatch import ResearchBudget, log_refused
from autonomous_agent.ledger import read_trace


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {"run_dir": str(run)}


@pytest.mark.parametrize("cap", [3, 8, 12])
def test_the_refusal_text_and_the_events_cap_come_from_the_budget(tmp_path: Path, cap: int) -> None:
    ledger = _ledger(tmp_path)
    budget = ResearchBudget(cap, 1, lambda: None)
    first = budget.admit(cap + 2)
    assert (first.admitted, first.dropped) == (cap, 2)
    log_refused(ledger, role="architect_design", dispatch_number=1, requested=cap + 2,
                admission=first, budget=budget)  # fmt: skip
    second = budget.admit(1)
    assert second.admitted == 0 and second.refusal is not None
    assert f"research cap of {cap} jobs per run reached" in second.refusal
    assert f"{cap} of {cap} jobs used" in second.refusal
    log_refused(ledger, role="architect_design", dispatch_number=2, requested=1,
                admission=second, budget=budget)  # fmt: skip
    capped, refused = read_trace(ledger)
    for event in (capped, refused):
        assert event["node"] == rd.RESEARCH_NODE and event["phase"] == rd.PHASE_REFUSED
        assert event["cap"] == cap == budget.max_jobs
        assert event["used"] == cap == budget.jobs_admitted
    assert refused["reason"] == second.refusal
    assert f"{refused['used']} of {refused['cap']} jobs used" in refused["reason"]


def test_a_dispatch_cap_refusal_names_jobs_used_of_the_cap() -> None:
    budget = ResearchBudget(8, 1, lambda: None)
    assert budget.admit(3).refusal is None
    refusal = budget.admit(2).refusal
    assert refusal is not None
    assert "research cap of 1 dispatch(es) per run reached" in refusal
    assert "3 of 8 jobs used in 1 dispatch(es)" in refusal


def test_the_dispatch_event_names_the_jobs_cap_beside_its_width(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)

    def build(job: int, attempt: int) -> Any:
        raise RuntimeError("no researcher in this test")

    asyncio.run(
        rd.dispatch(
            ["one question"],
            build,
            semaphore=asyncio.Semaphore(10),
            retries=0,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            cap=10,
            jobs_cap=8,
        )
    )
    event = next(e for e in read_trace(ledger) if e.get("phase") == rd.PHASE_DISPATCH)
    assert event["cap"] == 10  # the width: how many researchers run at once
    assert event["jobs_cap"] == 8  # the budget: how many jobs the role may start per run


def test_the_callers_hand_the_budgets_cap_to_the_dispatch() -> None:
    source = Path(rd.__file__).read_text("utf-8")
    broker = Path(rd.__file__).parents[1].joinpath("dispatcher.py").read_text("utf-8")
    assert "jobs_cap=budget.max_jobs," in source
    assert "jobs_cap=budget.max_jobs," in broker

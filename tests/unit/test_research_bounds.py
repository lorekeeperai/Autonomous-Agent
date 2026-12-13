"""Research bounded on every backend: one `ResearchBudget` per dispatching role caps the jobs per
run (`research_max_jobs`) and the dispatches (`research_max_dispatches`); a further dispatch needs
jobs left **and** a remaining budget above twice the median job time. The in-process tool and the
host `ResearchBroker` apply the same budget, and a refused or capped call writes a
`research`/`refused` event. Stand-in researchers only.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.dispatcher import RESEARCH_DIR
from autonomous_agent.grounding.research import JOB_DONE, JOB_NOT_STARTED, RESEARCH_NODE
from autonomous_agent.grounding.research_dispatch import (
    PHASE_REFUSED,
    ResearchBudget,
    build_dispatch_research,
    remaining_seconds,
)
from autonomous_agent.ledger import read_trace
from tests.unit.test_dispatcher import FakeRunner, _dispatcher
from tests.unit.test_dispatcher import _settings as _dispatcher_settings
from tests.unit.test_research_dispatch import Lab, _ledger, queries_of

pytestmark = pytest.mark.unit


def _events(ledger: Any, phase: str) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == RESEARCH_NODE and e.get("phase") == phase
    ]


async def test_eighteen_queries_admit_eight(tmp_path: Path) -> None:
    settings, ledger = _ledger(tmp_path)
    assert settings.research_max_jobs == 8
    lab = Lab()
    tool = build_dispatch_research(lab, settings, ledger, role="architect_design")
    assert "at most 8 questions in all, in one call" in tool.tool_spec["description"]

    body = json.loads(await tool(queries=queries_of(18)))

    assert len(lab.built) == 8, "only the admitted queries start a researcher"
    statuses = [job["status"] for job in body["jobs"]]
    assert statuses == [JOB_DONE] * 8 + [JOB_NOT_STARTED] * 10
    dropped = body["jobs"][8:]
    assert [job["job"] for job in dropped] == list(range(9, 19))
    assert [job["query"] for job in dropped] == queries_of(18)[8:]
    assert all(job["why"] == "research cap of 8 jobs per run reached" for job in dropped)
    (refused,) = _events(ledger, PHASE_REFUSED)
    assert refused["role"] == "architect_design"
    assert refused["dispatch"] == 1
    assert (refused["requested"], refused["admitted"]) == (18, 8)
    assert "8 jobs" in refused["reason"]
    (event,) = _events(ledger, "dispatch")
    assert event["jobs"] == 8 and event["cap"] == settings.max_concurrent_researchers


async def test_second_dispatch_refused_at_the_cap_with_its_reason(tmp_path: Path) -> None:
    settings, ledger = _ledger(tmp_path)
    lab = Lab()
    tool = build_dispatch_research(lab, settings, ledger)
    await tool(queries=queries_of(8))

    text = await tool(queries=["one more?"])

    assert text.startswith("error:") and "research cap of 8 jobs per run reached" in text, text
    assert len(lab.built) == 8
    (refused,) = _events(ledger, PHASE_REFUSED)
    assert (refused["dispatch"], refused["requested"], refused["admitted"]) == (2, 1, 0)
    assert "8 jobs" in refused["reason"]
    assert len(_events(ledger, "dispatch")) == 1


def test_second_dispatch_allowed_under_cap_with_budget() -> None:
    budget = ResearchBudget(8, 1, lambda: 1000.0)
    first = budget.admit(3)
    assert (first.admitted, first.refusal, first.dropped) == (3, None, 0)
    budget.record_jobs([100.0, 120.0, 300.0])  # median 120 s; 1000 > 240

    second = budget.admit(7)

    assert second.refusal is None
    assert (second.admitted, second.dropped) == (5, 2), "only what is left of the cap"
    third = budget.admit(1)
    assert third.admitted == 0 and third.refusal is not None and "8 jobs" in third.refusal


def test_second_dispatch_refused_without_budget() -> None:
    short = ResearchBudget(8, 1, lambda: 200.0)
    short.admit(3)
    short.record_jobs([100.0, 120.0, 300.0])  # 200 <= 2 x 120
    refused = short.admit(2)
    assert refused.admitted == 0 and refused.refusal is not None
    assert "twice the median job time" in refused.refusal and "1 dispatch" in refused.refusal

    unknown = ResearchBudget(8, 1, lambda: None)
    unknown.admit(1)
    unknown.record_jobs([10.0])
    refused = unknown.admit(1)
    assert refused.admitted == 0 and refused.refusal is not None
    assert "unknown" in refused.refusal


def test_remaining_seconds_reads_the_ledger_budget_else_the_timeout(tmp_path: Path) -> None:
    settings, ledger = _ledger(tmp_path)
    ledger["started_at"] = 1000.0
    remaining = remaining_seconds(settings, ledger, wall=lambda: 1100.0)
    assert remaining() == pytest.approx(settings.execution_timeout_seconds - 100.0)
    ledger["execution_budget_s"] = 500
    assert remaining() == pytest.approx(400.0)
    assert remaining_seconds(settings, None)() is None
    del ledger["started_at"]
    assert remaining() is None


def _request(agent_dir: Path, n: int, queries: list[str]) -> Path:
    request = agent_dir / RESEARCH_DIR / f"request-{n}.json"
    request.write_text(json.dumps({"queries": queries, "dispatch": n}), encoding="utf-8")
    return request


def test_broker_applies_the_same_budget(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner)
    agent_dir = tmp_path / "agents" / "role-architect_design-1"
    (agent_dir / RESEARCH_DIR).mkdir(parents=True)

    first = asyncio.run(d.broker.answer(_request(agent_dir, 1, queries_of(10)), "architect_design"))
    body = json.loads(first.read_text(encoding="utf-8"))
    assert [job["status"] for job in body["jobs"]] == [JOB_DONE] * 8 + [JOB_NOT_STARTED] * 2
    assert len(runner.started) == 8

    second = asyncio.run(d.broker.answer(_request(agent_dir, 2, ["more?"]), "architect_design"))
    text = second.read_text(encoding="utf-8")
    assert text.startswith("error:") and "research cap of 8 jobs per run reached" in text, text
    assert len(runner.started) == 8, "a refused request starts no researcher"
    refused = _events(ledger, PHASE_REFUSED)
    assert [(e["dispatch"], e["requested"], e["admitted"]) for e in refused] == [
        (1, 10, 8),
        (2, 1, 0),
    ]
    assert all(e["role"] == "architect_design" for e in refused)

    # The budget is per role: the Business role starts with its own.
    business_dir = tmp_path / "agents" / "role-business-1"
    (business_dir / RESEARCH_DIR).mkdir(parents=True)
    answer = asyncio.run(d.broker.answer(_request(business_dir, 1, ["b?"]), "business"))
    assert json.loads(answer.read_text(encoding="utf-8"))["jobs"][0]["status"] == JOB_DONE


def test_cap_recorded_under_agentcore_is_a_number(tmp_path: Path) -> None:
    settings = _dispatcher_settings(tmp_path, AA_AGENT_BACKEND="agentcore")
    assert settings.researcher_concurrency == 8
    d, ledger = _dispatcher(tmp_path, FakeRunner(), settings)
    agent_dir = tmp_path / "agents" / "role-architect_design-1"
    (agent_dir / RESEARCH_DIR).mkdir(parents=True)

    asyncio.run(d.broker.answer(_request(agent_dir, 1, queries_of(2)), "architect_design"))

    (event,) = _events(ledger, "dispatch")
    assert event["cap"] == 8 and isinstance(event["cap"], int)

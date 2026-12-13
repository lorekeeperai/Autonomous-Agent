"""The host research broker and the graph follow the rules the in-process run follows.

A contained role's dispatch is admitted by its questions: two questions naming one file start one
researcher, and a dispatch whose questions name repositories gets the repository cap. A dispatch
naming one or two repositories starts up to four jobs. The graph hands the requirements gate the
`research_business_digests` of the settings object it was built with. Synthetic names only.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import RESEARCH_BUSINESS_DIGESTS_ENV
from autonomous_agent.dispatcher import RESEARCH_DIR
from autonomous_agent.graph import build_graph
from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import (
    JOB_DONE,
    JOB_NOT_STARTED,
    RESEARCH_KEY,
    RESEARCH_NODE,
)
from autonomous_agent.ledger import new_run, read_trace, shared_dir
from tests.unit.test_aa1014_business_digests_reach_the_architect import (
    PAGE,
    _digest,
    _job,
    _record,
    _set,
)
from tests.unit.test_contained_graph import _roles
from tests.unit.test_contained_graph import _settings as _graph_settings
from tests.unit.test_dispatcher import FakeRunner, _dispatcher
from tests.unit.test_dispatcher import _settings as _dispatcher_settings

pytestmark = pytest.mark.unit

ROLE = "architect_design"
FILE = "billing-service/src/main/java/billing/InvoiceService.java"


def _events(ledger: Any, phase: str) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == RESEARCH_NODE and e.get("phase") == phase
    ]


def _answer(tmp_path: Path, queries: list[str], **setting: int) -> tuple[Any, FakeRunner, Any]:
    """One brokered dispatch of `queries`: the digest body, the runner and the ledger."""
    settings = replace(_dispatcher_settings(tmp_path), **setting)  # type: ignore[arg-type]
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner, settings)
    directory = tmp_path / "agents" / f"role-{ROLE}-1" / RESEARCH_DIR
    directory.mkdir(parents=True)
    request = directory / "request-1.json"
    request.write_text(json.dumps({"queries": queries, "dispatch": 1}), encoding="utf-8")
    digest = asyncio.run(d.broker.answer(request, ROLE))
    return json.loads(digest.read_text(encoding="utf-8")), runner, ledger


# --- the broker admits the questions ---------------------------------------------------------------


def test_a_brokered_dispatch_naming_one_file_twice_starts_one_job(tmp_path: Path) -> None:
    queries = [f"What does {FILE} define?", f"Who calls the methods of `{FILE}:42`?"]

    body, runner, ledger = _answer(tmp_path, queries, research_jobs_per_repository=0)

    assert len(runner.started) == 1, "one researcher per file"
    jobs = body["jobs"]
    assert [job["status"] for job in jobs] == [JOB_DONE, JOB_NOT_STARTED]
    assert jobs[1]["query"] == queries[1]
    assert jobs[1]["why"] == rd.same_file_reason(1, FILE)
    entries = ledger[rd.UNANSWERED_KEY]
    assert [(e["role"], e["job"], e["query"], e["why"]) for e in entries] == [
        (ROLE, 2, queries[1], rd.same_file_reason(1, FILE))
    ]


def test_a_brokered_dispatch_naming_one_repository_gets_the_repository_cap(
    tmp_path: Path,
) -> None:
    queries = [f"What reaches component {i} of orders@main?" for i in range(1, 7)]

    body, runner, ledger = _answer(tmp_path, queries, research_jobs_per_repository=1)

    floor = rd.REPOSITORY_CAP_FLOOR
    assert len(runner.started) == floor
    why = rd.repository_cap_reason(floor, 1, 1)
    assert [job["status"] for job in body["jobs"]] == [JOB_DONE] * floor + [JOB_NOT_STARTED] * (
        6 - floor
    )
    assert {job["why"] for job in body["jobs"][floor:]} == {why}
    (refused,) = _events(ledger, rd.PHASE_REFUSED)
    assert (refused["requested"], refused["admitted"], refused["reason"]) == (6, floor, why)
    assert {e["why"] for e in ledger[rd.UNANSWERED_KEY]} == {why}


def test_a_brokered_dispatch_naming_no_repository_keeps_the_run_cap(tmp_path: Path) -> None:
    queries = [f"What reaches component {i}?" for i in range(1, 11)]

    body, runner, _ = _answer(tmp_path, queries)

    assert len(runner.started) == 8
    assert {job["why"] for job in body["jobs"][8:]} == {rd.jobs_cap_reason(8)}


# --- the looser cap ---------------------------------------------------------------------------------


def test_the_floor_is_four_and_the_default_is_two_per_repository(tmp_path: Path) -> None:
    assert rd.REPOSITORY_CAP_FLOOR == 4
    assert _dispatcher_settings(tmp_path).research_jobs_per_repository == 2


@pytest.mark.parametrize(
    ("repositories", "expected"),
    [(1, 4), (2, 4), (3, 6), (4, 8), (5, 8)],
)
def test_the_default_cap_by_repositories_named(
    tmp_path: Path, repositories: int, expected: int
) -> None:
    settings = _dispatcher_settings(tmp_path)
    budget = rd.research_budget(settings, None)
    assert budget.max_jobs == 8
    names = [f"service-{n}@main" for n in range(1, repositories + 1)]
    queries = [f"What reaches component {i} in {names[i % len(names)]}?" for i in range(10)]

    assert budget.admit(queries).admitted == expected


def test_the_reason_and_the_tool_state_the_floor() -> None:
    assert "at least 4" in rd.repository_cap_reason(4, 1, 2)
    assert "never fewer than 4" in rd.dispatch_rules(2)


# --- the graph passes the setting -------------------------------------------------------------------


@pytest.mark.parametrize(("setting", "environment"), [(False, "true"), (True, "false")])
def test_the_graph_hands_the_gate_the_settings_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: bool, environment: str
) -> None:
    monkeypatch.setenv(RESEARCH_BUSINESS_DIGESTS_ENV, environment)
    settings = replace(
        _graph_settings(tmp_path, contained=False), research_business_digests=setting
    )
    ledger = new_run(settings, "r1")
    ledger[RESEARCH_KEY] = [_record("business", [_job(1, _digest())])]
    graph = build_graph(_roles(executer=False, dispatcher=None), ledger, settings)

    payload = graph.nodes["req_gate"].executor.func(_set().model_dump_json(), ledger)

    assert (PAGE in payload) is setting
    assert (shared_dir(ledger) / PAGE).exists() is setting

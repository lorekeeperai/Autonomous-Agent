"""One researcher per file, and a job cap that follows the repositories the questions name.

Two questions of one dispatch that name the same source file are one job: the later one is not
started and its `why` names the earlier job. With `research_jobs_per_repository` above 0 a dispatch
starts at most `min(research_max_jobs, max(4, n x research_jobs_per_repository))` jobs, n the
distinct repositories its questions name; a dispatch naming none keeps `research_max_jobs`. A
dropped question is an unanswered one. Synthetic names only.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import JOB_DONE, JOB_NOT_STARTED, RESEARCH_NODE
from autonomous_agent.ledger import read_trace
from tests.unit.test_research_dispatch import Lab, _ledger, queries_of

pytestmark = pytest.mark.unit

ROLE = "architect_design"
FILE = "billing-service/src/main/java/billing/InvoiceService.java"
OTHER = "billing-service/src/main/java/billing/Ledger.java"


def _events(ledger: Any, phase: str) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == RESEARCH_NODE and e.get("phase") == phase
    ]


def _tool(tmp_path: Path, per_repository: int) -> tuple[Any, Lab, Any]:
    settings, ledger = _ledger(tmp_path)
    settings = replace(settings, research_jobs_per_repository=per_repository)
    lab = Lab()
    return rd.build_dispatch_research(lab, settings, ledger, role=ROLE), lab, ledger


# --- (1) one researcher per file ------------------------------------------------------------------


async def test_two_questions_naming_one_file_are_one_job(tmp_path: Path) -> None:
    tool, lab, _ = _tool(tmp_path, 0)
    queries = [
        "What reaches component 1 upstream?",
        f"What does {FILE} define?",
        f"Who calls the methods of `{FILE}:42`?",
        f"What does {OTHER} define?",
    ]

    body = json.loads(await tool(queries=queries))

    assert len(lab.built) == 3, "one researcher per file"
    jobs = body["jobs"]
    assert [job["status"] for job in jobs] == [JOB_DONE] * 3 + [JOB_NOT_STARTED]
    assert [job["query"] for job in jobs] == [queries[0], queries[1], queries[3], queries[2]]
    assert [job["job"] for job in jobs] == [1, 2, 3, 4]
    assert jobs[3]["why"] == rd.same_file_reason(2, FILE)
    assert "job 2" in jobs[3]["why"] and FILE in jobs[3]["why"]


async def test_the_same_get_file_components_target_is_one_job(tmp_path: Path) -> None:
    tool, lab, _ = _tool(tmp_path, 0)
    queries = [
        'Run get_file_components("InvoiceService.java") and list the public methods.',
        "From get_file_components(file_path='InvoiceService.java'), which methods write?",
        "What does the dotted name billing.InvoiceService.java mean?",
    ]

    body = json.loads(await tool(queries=queries))

    assert len(lab.built) == 2
    assert [job["status"] for job in body["jobs"]] == [JOB_DONE, JOB_DONE, JOB_NOT_STARTED]
    assert body["jobs"][2]["query"] == queries[1]
    assert body["jobs"][2]["why"] == rd.same_file_reason(1, "InvoiceService.java")


def test_a_question_naming_a_file_the_earlier_one_does_not_is_kept() -> None:
    budget = rd.ResearchBudget(8, 1, lambda: None)
    admission = budget.admit(
        [f"What does {FILE} define?", f"How do {FILE} and {OTHER} share state?", "No file here?"]
    )
    assert admission.kept == (0, 1, 2) and admission.dropped == 0


def test_a_count_is_admitted_as_before() -> None:
    budget = rd.ResearchBudget(2, 1, lambda: None, jobs_per_repository=1)
    admission = budget.admit(4)
    assert (admission.admitted, admission.refusal, admission.dropped) == (2, None, 2)
    assert admission.kept == (0, 1)
    assert admission.whys == ((2, rd.jobs_cap_reason(2)), (3, rd.jobs_cap_reason(2)))


# --- (2) the cap follows the repositories ---------------------------------------------------------


@pytest.mark.parametrize(
    ("max_jobs", "per_repository", "repositories", "asked", "expected"),
    [
        (8, 1, 1, 6, 4),  # max(4, 1 x 1)
        (8, 1, 3, 6, 4),  # max(4, 3 x 1)
        (8, 2, 2, 8, 4),  # max(4, 2 x 2)
        (8, 2, 3, 8, 6),  # 3 x 2
        (8, 2, 4, 10, 8),  # research_max_jobs
        (4, 3, 3, 8, 4),  # research_max_jobs is the lower bound
        (8, 0, 1, 6, 6),  # 0: no repository cap
        (8, 1, 0, 6, 6),  # no repository named: research_max_jobs
    ],
)
def test_the_job_cap_of_a_dispatch(
    max_jobs: int, per_repository: int, repositories: int, asked: int, expected: int
) -> None:
    budget = rd.ResearchBudget(max_jobs, 1, lambda: None, jobs_per_repository=per_repository)
    names = [f"service-{n}@main" for n in range(1, repositories + 1)]
    queries = [
        f"What reaches component {i} in {names[i % len(names)]}?" if names else f"Component {i}?"
        for i in range(asked)
    ]

    admission = budget.admit(queries)

    assert admission.refusal is None
    assert admission.admitted == expected and admission.kept == tuple(range(expected))
    assert admission.dropped == asked - expected
    assert budget.jobs_admitted == expected


def test_a_version_or_a_scoped_package_is_not_a_repository() -> None:
    assert rd.repositories_named(
        [
            "What does orders@main expose? And orders@main:src/app.py, billing-service@release/2.x.",
            "Is left-pad@1.4.2 used, or @scope/package?",
        ]
    ) == ["orders@main", "billing-service@release/2.x"]


async def test_the_reason_says_which_rule_applied(tmp_path: Path) -> None:
    tool, lab, ledger = _tool(tmp_path, 1)
    queries = [f"What reaches component {i} of orders@main?" for i in range(1, 7)]

    body = json.loads(await tool(queries=queries))

    assert len(lab.built) == 4
    why = rd.repository_cap_reason(4, 1, 1)
    assert "1 repository" in why and "per repository" in why and "per run" not in why
    assert "at least 4" in why
    assert [job.get("why") for job in body["jobs"][4:]] == [why, why]
    (refused,) = _events(ledger, rd.PHASE_REFUSED)
    assert (refused["requested"], refused["admitted"], refused["reason"]) == (6, 4, why)
    (event,) = _events(ledger, "dispatch")
    assert event["jobs"] == 4


async def test_the_run_cap_keeps_its_reason(tmp_path: Path) -> None:
    tool, lab, ledger = _tool(tmp_path, 1)

    body = json.loads(await tool(queries=queries_of(10)))

    assert len(lab.built) == 8, "no repository named: research_max_jobs"
    assert {job["why"] for job in body["jobs"][8:]} == {rd.jobs_cap_reason(8)}
    (refused,) = _events(ledger, rd.PHASE_REFUSED)
    assert refused["reason"] == rd.jobs_cap_reason(8)


def test_what_is_left_of_the_run_cap_still_binds() -> None:
    budget = rd.ResearchBudget(3, 5, lambda: 1000.0, jobs_per_repository=2)
    first = budget.admit(["a of orders@main?", "b of orders@main?"])
    assert first.admitted == 2 and first.dropped == 0
    second = budget.admit([f"{c} of orders@main and billing-service@main?" for c in "cde"])
    assert second.admitted == 1
    assert {why for _, why in second.whys} == {rd.jobs_cap_reason(3)}


def test_the_budget_reads_the_setting(tmp_path: Path) -> None:
    settings, ledger = _ledger(tmp_path)
    assert rd.research_budget(settings, ledger).jobs_per_repository == (
        settings.research_jobs_per_repository
    )
    lifted = replace(settings, research_jobs_per_repository=0)
    assert rd.research_budget(lifted, ledger).jobs_per_repository == 0


def test_the_tool_tells_the_role_both_rules(tmp_path: Path) -> None:
    capped, _, _ = _tool(tmp_path, 1)
    assert "per repository" in capped.tool_spec["description"]
    assert "same file" in capped.tool_spec["description"]
    lifted, _, _ = _tool(tmp_path, 0)
    assert "per repository" not in lifted.tool_spec["description"]


# --- a dropped question is unanswered -------------------------------------------------------------


async def test_a_dropped_question_is_reported_as_unanswered(tmp_path: Path) -> None:
    tool, _, ledger = _tool(tmp_path, 1)
    queries = [
        f"What does {FILE} of billing-service@main define?",
        f"Who calls {FILE}?",
        "What reaches component 2 of billing-service@main?",
        "What reaches component 3 of billing-service@main?",
        "What reaches component 4 of billing-service@main?",
        "What reaches component 5 of billing-service@main?",
    ]

    body = json.loads(await tool(queries=queries))

    assert [job["query"] for job in body["jobs"]] == [
        queries[0],
        queries[2],
        queries[3],
        queries[4],
        queries[1],
        queries[5],
    ]
    entries = ledger[rd.UNANSWERED_KEY]
    assert [(e["role"], e["dispatch"], e["job"], e["query"], e["why"]) for e in entries] == [
        (ROLE, 1, 5, queries[1], rd.same_file_reason(1, FILE)),
        (ROLE, 1, 6, queries[5], rd.repository_cap_reason(4, 1, 1)),
    ]
    dropped = [e for e in _events(ledger, "job") if e["status"] == JOB_NOT_STARTED]
    assert [(e["job"], e["of"]) for e in dropped] == [(5, 6), (6, 6)]

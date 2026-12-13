"""*Run-unique researcher idents*.

`dispatch_research` numbers jobs from 1 inside each call and the contained dispatcher names the
researcher's label, container and agent directory from `(role, job, attempt)`, so two calls of one run
would launch the same name twice. These tests drive the two seams that make a researcher's number the
run's
- the engine's `job_offset` and the dispatcher's per-role reservation - and the guard that refuses a reused
agent directory before any process starts. Every researcher and every container is a stand-in
(`tests.unit.test_research_dispatch.Lab`, `tests.unit.test_dispatcher.FakeRunner`): no model, no docker.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from autonomous_agent.agent_protocol import (
    KIND_RESEARCHER,
    RESEARCH_DIR,
    AgentSpec,
    write_agent_output,
)
from autonomous_agent.dispatcher import (
    AGENTS_DIR,
    PHASE_LAUNCHED,
    PHASE_REFUSED,
    AgentDirCollision,
)
from autonomous_agent.grounding.research import (
    JOB_DONE,
    PHASE_ATTEMPT,
    PHASE_JOB,
    RESEARCH_NODE,
    research_label,
)
from autonomous_agent.grounding.research_dispatch import build_dispatch_research, dispatch
from autonomous_agent.ledger import read_trace
from tests.unit.test_dispatcher import (
    FakeRunner,
    _artifact_for,
    _container_events,
    _dispatcher,
    _rows,
)
from tests.unit.test_research_dispatch import Lab, _ledger, research_events

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = ("README.md", "docs/gotchas.md", "docs/architecture.md", ".sdd/DESIGN.md")
#: The documents that state the present only, and so carry no bracket.
UNDATED = ("README.md",)


def _name_of(argv: list[str]) -> str:
    return argv[argv.index("--name") + 1]


# --- (1) the host tool counts across calls -------------------------------------------------------


async def test_two_host_dispatches_number_researchers_across_calls(tmp_path: Path) -> None:
    settings, ledger = _ledger(
        tmp_path,
        AA_MAX_CONCURRENT_RESEARCHERS="3",
        AA_RESEARCH_RETRIES="0",
        AA_RESEARCH_TIMEOUT="5",
    )
    lab = Lab()
    tool = build_dispatch_research(lab, settings, ledger)

    first = json.loads(await tool(queries=["q1", "q2", "q3"]))
    assert lab.built == [(1, 1), (2, 1), (3, 1)]
    second = json.loads(await tool(queries=["q4", "q5", "q6"]))
    assert lab.built[3:] == [
        (4, 1),
        (5, 1),
        (6, 1),
    ], "the second call continues the run's numbering"

    # The per-call job is what the Architect reads: prompts and records still count from 1.
    assert "Research question 1 of 3" in str(lab.researchers[(4, 1)].seen_prompt)
    assert [job["job"] for job in first["jobs"]] == [1, 2, 3]
    assert [job["job"] for job in second["jobs"]] == [1, 2, 3]
    assert [job["status"] for job in second["jobs"]] == [JOB_DONE] * 3

    # The labels are the run's: six distinct, on the job events, joinable to usage and containers.
    labels = [e["label"] for e in research_events(ledger, PHASE_JOB)]
    assert sorted(labels) == sorted(research_label(n, 1) for n in range(1, 7))
    assert len(set(labels)) == 6

    # A refused call advances nothing; the next accepted call takes the next number.
    assert (await tool(queries=[])).startswith("error:")
    await tool(queries=["q7"])
    assert lab.built[-1] == (7, 1)


# --- (2) job_offset shifts the researcher and its label, never the record -------------------------


async def test_job_offset_shifts_the_researcher_and_its_label_not_the_record(
    tmp_path: Path,
) -> None:
    _settings, ledger = _ledger(tmp_path)
    lab = Lab(fails_first={11: 1})  # the run's researcher 11 fails once, then answers
    record = await dispatch(
        ["one question"],
        lab,
        semaphore=asyncio.Semaphore(1),
        retries=1,
        timeout=5,
        ledger=ledger,
        dispatch_number=2,
        cap=1,
        job_offset=10,
    )
    assert lab.built == [(11, 1), (11, 2)]
    job = record.jobs[0]
    assert job.job == 1 and job.status == JOB_DONE and job.attempts == 2
    assert "Research question 1 of 1" in str(lab.researchers[(11, 2)].seen_prompt)
    (attempt_event,) = research_events(ledger, PHASE_ATTEMPT)
    assert attempt_event["job"] == 1 and attempt_event["label"] == research_label(11, 1)
    (job_event,) = research_events(ledger, PHASE_JOB)
    assert job_event["job"] == 1 and job_event["label"] == research_label(11, 2)


# --- (3) the dispatcher reserves per role --------------------------------------------------------


def test_the_dispatcher_reserves_research_jobs_per_role(tmp_path: Path) -> None:
    d, _ = _dispatcher(tmp_path, FakeRunner())
    assert d.reserve_research_jobs("architect_design", 3) == 0
    assert d.reserve_research_jobs("architect_design", 3) == 3
    assert (
        d.reserve_research_jobs("architect_design", 0) == 6
    ), "nothing to reserve advances nothing"
    assert d.reserve_research_jobs("architect_design", 1) == 6
    assert d.reserve_research_jobs("business", 2) == 0, "roles count independently"
    assert d.reserve_research_jobs("business", 1) == 2


# --- (4) two brokered waves, disjoint directories and containers ----------------------------------


def test_two_brokered_waves_land_in_disjoint_directories_and_containers(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner)
    run_dir = Path(ledger["run_dir"])
    agent_dir = tmp_path / "agents" / "role-architect_design-1"
    (agent_dir / RESEARCH_DIR).mkdir(parents=True)
    for n, queries in ((1, ["a?", "b?"]), (2, ["c?", "d?"])):
        request = agent_dir / RESEARCH_DIR / f"request-{n}.json"
        request.write_text(json.dumps({"queries": queries, "dispatch": n}))
        answer = json.loads(asyncio.run(d.broker.answer(request, "architect_design")).read_text())
        assert [job["job"] for job in answer["jobs"]] == [
            1,
            2,
        ], "the Architect's numbering is per call"
        assert [job["status"] for job in answer["jobs"]] == [JOB_DONE, JOB_DONE]

    names = [_name_of(argv) for argv in runner.started]
    assert len(names) == 4 and len(set(names)) == 4, names
    assert [name.rsplit("-researcher-", 1)[1] for name in names] == [
        "architect_design-1-1",
        "architect_design-2-1",
        "architect_design-3-1",
        "architect_design-4-1",
    ]
    dirs = sorted(p.name for p in (run_dir / AGENTS_DIR).glob("researcher-*"))
    assert dirs == [f"researcher-architect_design-{n}-1" for n in range(1, 5)]
    launched = [r["name"] for r in _rows(ledger) if r["status"] == PHASE_LAUNCHED]
    assert len(launched) == len(set(launched)) == 4
    labels = [e["label"] for e in research_events(ledger, PHASE_JOB)]
    assert sorted(labels) == [research_label(n, 1) for n in range(1, 5)]

    # The Business role counts on its own.
    business_dir = tmp_path / "agents" / "role-business-1"
    (business_dir / RESEARCH_DIR).mkdir(parents=True)
    request = business_dir / RESEARCH_DIR / "request-1.json"
    request.write_text(json.dumps({"queries": ["e?"], "dispatch": 1}))
    asyncio.run(d.broker.answer(request, "business"))
    assert _name_of(runner.started[-1]).endswith("-researcher-business-1-1")
    assert (run_dir / AGENTS_DIR / "researcher-business-1-1").is_dir()


# --- (5) a reused agent directory is refused before any process starts ----------------------------


def test_a_reused_agent_directory_is_refused_before_any_process_starts(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner)
    spec = AgentSpec(
        kind=KIND_RESEARCHER, role="architect_design", label=research_label(1, 1), job=1, attempt=1
    )
    agent_dir = d.agent_dir_for(spec)
    agent_dir.mkdir(parents=True)
    write_agent_output(agent_dir, _artifact_for(spec))  # a previous launch's answer, still there

    with pytest.raises(AgentDirCollision) as caught:
        asyncio.run(d.run_agent(spec, "the question"))
    assert str(agent_dir) in str(caught.value) and spec.label in str(caught.value)
    assert runner.started == [], "refused before docker run"
    (row,) = _rows(ledger)
    assert (
        row["status"] == PHASE_REFUSED and row["exit_code"] is None and row["label"] == spec.label
    )
    (event,) = _container_events(ledger)
    assert event["phase"] == PHASE_REFUSED and event["label"] == spec.label

    # Through the engine the collision is one failed attempt; the retry takes a fresh directory.
    settings, _ = _ledger(tmp_path / "second", AA_RESEARCH_RETRIES="1")
    runner2 = FakeRunner()
    d2, _ = _dispatcher(tmp_path / "second", runner2, settings=settings)
    stale = d2.agent_dir_for(
        AgentSpec(kind=KIND_RESEARCHER, role="architect_design", label="x", job=1, attempt=1)
    )
    stale.mkdir(parents=True)
    write_agent_output(stale, _artifact_for(spec))
    record = asyncio.run(
        dispatch(
            ["q?"],
            d2.build_researcher("architect_design"),
            semaphore=asyncio.Semaphore(1),
            retries=1,
            timeout=5,
            ledger=d2.ledger,
            dispatch_number=1,
            cap=1,
        )
    )
    job = record.jobs[0]
    assert job.status == JOB_DONE and job.attempts == 2
    assert len(runner2.started) == 1 and _name_of(runner2.started[0]).endswith("-1-2")
    (attempt_event,) = [
        e
        for e in read_trace(d2.ledger)
        if e.get("node") == RESEARCH_NODE and e.get("phase") == PHASE_ATTEMPT
    ]
    assert "AgentDirCollision" in attempt_event["error"]


# --- (6) the documents ------------------------------------------------------------------------------


def test_the_documents_carry_the_bracket() -> None:
    for name in DOCUMENTS:
        text = (ROOT / name).read_text(encoding="utf-8")
        if not name.startswith("docs/") and name not in UNDATED:
            assert "AA-259" in text and "28/09/2026" in text, name
    design = (ROOT / ".sdd/DESIGN.md").read_text(encoding="utf-8")
    r4 = next(line for line in design.splitlines() if line.startswith("- **R4 — The host side.**"))
    assert "AA-259" in r4 and "run" in r4


def test_exit_criteria_run_unique_researcher_idents(tmp_path: Path) -> None:
    asyncio.run(test_two_host_dispatches_number_researchers_across_calls(tmp_path / "1"))
    asyncio.run(test_job_offset_shifts_the_researcher_and_its_label_not_the_record(tmp_path / "2"))
    test_the_dispatcher_reserves_research_jobs_per_role(tmp_path / "3")
    test_two_brokered_waves_land_in_disjoint_directories_and_containers(tmp_path / "4")
    test_a_reused_agent_directory_is_refused_before_any_process_starts(tmp_path / "5")
    test_the_documents_carry_the_bracket()

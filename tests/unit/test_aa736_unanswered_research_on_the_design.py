"""An unanswered research question is on the design, and a filtered job gets one reworded attempt.

(1) After the ordinary attempts of a research job end `content_filtered` the job gets ONE further
attempt whose query is rewritten in code as a neutral lookup (`reworded: true` on its `attempt`
event, counted in the job's `attempts`), and (2) a job that still fails is on the ledger
(`research_unanswered`: role, job, query, why), is a design-gate finding beside the delivery
findings, and is one line of `status.md`. A finding, never a halt. Synthetic names only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready
from autonomous_agent.nodes.terminal import _research_section
from tests.unit.test_design_gate import _ledger, _state, design, story

QUERY = (
    "Which route of alpha-service returns the full records, and does "
    "alpha.web.AlphaController or src/main/alpha/AlphaStore.java already expose them to beta_client?"
)
FILTERED = "RuntimeError: the agent returned no ResearchDigest (stop reason content_filtered)"


def _digest() -> ResearchDigest:
    return ResearchDigest(query="q", notes="n")


class _Researcher:
    """A scripted researcher: answers with `outcome` (a digest, or an exception to raise)."""

    def __init__(self, outcome: Any, prompts: list[str]) -> None:
        self._outcome, self._prompts = outcome, prompts

    async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
        self._prompts.append(prompt)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return SimpleNamespace(structured_output=self._outcome)


def _run(
    tmp_path: Path, outcomes: list[Any], retries: int = 1
) -> tuple[Any, dict[str, Any], list[str]]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    ledger: dict[str, Any] = {"run_dir": str(run)}
    prompts: list[str] = []
    script = iter(outcomes)

    def build(job: int, attempt: int) -> Any:
        return _Researcher(next(script), prompts)

    record = asyncio.run(
        rd.dispatch(
            [QUERY],
            build,
            semaphore=asyncio.Semaphore(2),
            retries=retries,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            role="architect_design",
        )
    )
    return record, ledger, prompts


def _filtered() -> RuntimeError:
    return RuntimeError("the agent returned no ResearchDigest (stop reason content_filtered)")


def test_the_neutral_lookup_keeps_the_names_and_drops_the_prose() -> None:
    neutral = rd.neutral_lookup(QUERY)
    assert neutral is not None
    for name in ("alpha-service", "alpha.web.AlphaController", "src/main/alpha/AlphaStore.java"):
        assert name in neutral
    assert "beta_client" in neutral
    assert "full records" not in neutral and "already expose" not in neutral
    # Deterministic, and nothing to ask when the query names nothing.
    assert rd.neutral_lookup(QUERY) == neutral
    assert rd.neutral_lookup("why does it do that and who is told about it?") is None


def test_a_filtered_job_gets_one_reworded_attempt_and_it_is_counted(tmp_path: Path) -> None:
    record, ledger, prompts = _run(tmp_path, [_filtered(), _filtered(), _filtered()])
    job = record.jobs[0]
    assert (job.status, job.attempts, job.reworded) == (rd.JOB_FAILED, 3, True)
    attempts = [e for e in read_trace(ledger) if e.get("phase") == rd.PHASE_ATTEMPT]
    assert [e["attempt"] for e in attempts] == [1, 2, 3]
    assert [e.get("reworded", False) for e in attempts] == [False, False, True]
    # The third researcher was asked the neutral lookup, not the question as written.
    assert "already expose" in prompts[1] and "already expose" not in prompts[2]
    assert "alpha.web.AlphaController" in prompts[2]
    done = next(e for e in read_trace(ledger) if e.get("phase") == rd.PHASE_JOB)
    assert done["attempts"] == 3 and done["reworded"] is True
    # Still unanswered: on the ledger with the question as the role wrote it.
    assert ledger[rd.UNANSWERED_KEY] == [
        {"role": "architect_design", "dispatch": 1, "job": 1, "query": QUERY, "why": FILTERED}
    ]


def test_the_reworded_attempt_can_answer_and_then_nothing_is_left(tmp_path: Path) -> None:
    record, ledger, _ = _run(tmp_path, [_filtered(), _filtered(), _digest()])
    job = record.jobs[0]
    assert (job.status, job.attempts, job.reworded) == (rd.JOB_DONE, 3, True)
    assert rd.UNANSWERED_KEY not in ledger


def test_a_job_that_fails_otherwise_is_not_reworded_and_is_unanswered(tmp_path: Path) -> None:
    record, ledger, prompts = _run(tmp_path, [RuntimeError("boom"), RuntimeError("boom")])
    job = record.jobs[0]
    assert (job.status, job.attempts, job.reworded) == (rd.JOB_FAILED, 2, False)
    assert len(prompts) == 2
    assert [u["why"] for u in ledger[rd.UNANSWERED_KEY]] == ["RuntimeError: boom"]


def test_a_job_that_succeeds_leaves_nothing(tmp_path: Path) -> None:
    record, ledger, prompts = _run(tmp_path, [_digest()])
    assert record.jobs[0].status == rd.JOB_DONE and len(prompts) == 1
    assert rd.UNANSWERED_KEY not in ledger
    assert left_out.unanswered_research(ledger, read_trace(ledger)) == []


def test_the_unanswered_questions_are_read_from_the_trace_when_the_ledger_lost_them() -> None:
    # A dispatching role that ran in another process leaves the events and no ledger entry.
    events = [
        {"node": "research", "phase": "job", "role": "architect_design", "dispatch": 1, "job": 2,
         "status": "failed", "query": "what calls gamma.Api?", "why": "x: content_filtered"},
        {"node": "research", "phase": "job", "role": "architect_design", "dispatch": 1, "job": 1,
         "status": "done", "query": "fine", "why": None},
    ]  # fmt: skip
    assert left_out.unanswered_research({}, events) == [
        {"role": "architect_design", "dispatch": 1, "job": 2, "query": "what calls gamma.Api?",
         "why": "x: content_filtered"}
    ]  # fmt: skip


async def test_an_unanswered_research_question_is_on_the_design(tmp_path: Path) -> None:
    """The ledger, a design-gate finding, the delivery findings, and `status.md`."""
    led = _ledger(tmp_path)
    led[rd.UNANSWERED_KEY] = [
        {"role": "architect_design", "dispatch": 1, "job": 3, "query": QUERY, "why": FILTERED}
    ]
    result = await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    text = payload_of(result.results["design_gate"])
    # Reported, never a halt.
    assert design_ready(_state(text), invocation_state={}) is True
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.RESEARCH_UNANSWERED] == 1
    finding = next(f for f in event["findings"] if f["kind"] == left_out.RESEARCH_UNANSWERED)
    assert "architect_design" in finding["text"] and "alpha.web.AlphaController" in finding["text"]
    assert any(f.startswith(left_out.RESEARCH_UNANSWERED) for f in led[DELIVERY_KEY]["findings"])
    assert led[rd.UNANSWERED_KEY][0]["query"] == QUERY
    # One line of `status.md`, whatever the research records hold.
    lines = [line for line in _research_section(led).splitlines() if "Unanswered" in line]
    assert len(lines) == 1
    assert "1" in lines[0] and "architect_design" in lines[0] and "content_filtered" in lines[0]


async def test_a_design_with_every_question_answered_carries_no_finding(tmp_path: Path) -> None:
    led = _ledger(tmp_path)
    await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.RESEARCH_UNANSWERED] == 0 and event["findings"] == []
    assert led[DELIVERY_KEY]["findings"] == []
    assert "Unanswered" not in _research_section(led)

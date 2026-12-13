"""A filtered research question that holds no identifier gets one reworded attempt too.

After its ordinary attempts end with the provider's content filter a job is asked once more with its
query rewritten in code as a neutral lookup of the names it holds. A question written in plain
prose names nothing: it is asked once more as a neutral lookup of its topic words - the words of
the question that are not grammar, in order, once each, without the sentence around them. A
question that failed for another reason is not reworded, and a question with no topic word is not
asked again. Never a model call. Synthetic names only.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.grounding import research_dispatch as rd
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.ledger import read_trace

PROSE = (
    "Which screens let an operator cancel a payment, and who is told about the refund afterwards?"
)
NAMED = "Does alpha.web.AlphaController expose the refund to beta_client?"


def _filtered() -> RuntimeError:
    return RuntimeError("the agent returned no ResearchDigest (stop reason content_filtered)")


class _Researcher:
    def __init__(self, outcome: Any, prompts: list[str]) -> None:
        self._outcome, self._prompts = outcome, prompts

    async def invoke_async(self, prompt: str, invocation_state: dict[str, Any]) -> Any:
        self._prompts.append(prompt)
        if isinstance(self._outcome, BaseException):
            raise self._outcome
        return SimpleNamespace(structured_output=self._outcome)


def _run(tmp_path: Path, query: str, outcomes: list[Any]) -> tuple[Any, dict[str, Any], list[str]]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    ledger: dict[str, Any] = {"run_dir": str(run)}
    prompts: list[str] = []
    script = iter(outcomes)
    record = asyncio.run(
        rd.dispatch(
            [query],
            lambda job, attempt: _Researcher(next(script), prompts),
            semaphore=asyncio.Semaphore(2),
            retries=1,
            timeout=5,
            ledger=ledger,
            dispatch_number=1,
            role="architect_design",
        )
    )
    return record, ledger, prompts


def test_a_prose_question_is_reworded_as_a_lookup_of_its_topic_words() -> None:
    assert rd.neutral_lookup(PROSE) is None
    neutral = rd.neutral_wording(PROSE)
    assert neutral is not None
    for word in ("screens", "operator", "cancel", "payment", "refund"):
        assert word in neutral
    terms = neutral.split(": ", 1)[1].split(", ")
    assert terms == ["screens", "operator", "cancel", "payment", "refund"]
    assert rd.neutral_wording(PROSE) == neutral
    # A question that names something is reworded by its names, not its topic words.
    assert rd.neutral_wording(NAMED) == rd.neutral_lookup(NAMED)
    # Nothing but grammar: nothing neutral to ask.
    assert rd.neutral_wording("why does it do that and who is it for?") is None
    assert rd.neutral_wording("") is None


def test_a_filtered_prose_question_is_asked_once_more_in_neutral_wording(tmp_path: Path) -> None:
    """The third researcher is asked the neutral wording, and it can answer."""
    digest = ResearchDigest(query="q", notes="n")
    record, ledger, prompts = _run(tmp_path, PROSE, [_filtered(), _filtered(), digest])
    job = record.jobs[0]
    assert (job.status, job.attempts, job.reworded) == (rd.JOB_DONE, 3, True)
    assert len(prompts) == 3
    assert PROSE in prompts[0] and PROSE in prompts[1]
    assert PROSE not in prompts[2] and str(rd.neutral_wording(PROSE)) in prompts[2]
    attempts = [e for e in read_trace(ledger) if e.get("phase") == "attempt"]
    assert [e.get("reworded", False) for e in attempts] == [False, False]
    assert rd.UNANSWERED_KEY not in ledger


def test_a_filtered_prose_question_still_unanswered_is_counted_once(tmp_path: Path) -> None:
    record, ledger, prompts = _run(tmp_path, PROSE, [_filtered(), _filtered(), _filtered()])
    job = record.jobs[0]
    assert (job.status, job.attempts, job.reworded) == (rd.JOB_FAILED, 3, True)
    assert len(prompts) == 3
    assert [u["query"] for u in ledger[rd.UNANSWERED_KEY]] == [PROSE]


def test_a_prose_question_failed_for_another_reason_is_not_reworded(tmp_path: Path) -> None:
    record, _, prompts = _run(tmp_path, PROSE, [RuntimeError("boom"), TimeoutError()])
    job = record.jobs[0]
    assert (job.status, job.attempts, job.reworded) == (rd.JOB_FAILED, 2, False)
    assert len(prompts) == 2 and all(PROSE in prompt for prompt in prompts)


def test_a_filtered_question_with_no_topic_word_is_not_asked_again(tmp_path: Path) -> None:
    record, _, prompts = _run(tmp_path, "why does it do that?", [_filtered(), _filtered()])
    assert (record.jobs[0].attempts, record.jobs[0].reworded, len(prompts)) == (2, False, 2)

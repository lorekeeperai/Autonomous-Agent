"""A design stage that fails on a model-service error after its model retries is tried once more,
from what the run already holds - the requirements (its task) and the research digests of the
first attempt (the run ledger's dispatch records) - with its own trace events.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from botocore.exceptions import ClientError
from strands.types.exceptions import EventLoopException

from autonomous_agent.config import Settings
from autonomous_agent.dispatcher import ContainerFailed
from autonomous_agent.graph import build_graph
from autonomous_agent.grounding.research import RESEARCH_KEY
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import stage_retry
from autonomous_agent.nodes.contained import ContainedRole
from autonomous_agent.nodes.segments import SegmentedAuthor
from tests.unit.test_roles import _build

STAGE = "architect_design"


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path), **env})


def _ledger(tmp_path: Path) -> Any:
    return new_run(_settings(tmp_path), "r1")


def _unavailable() -> Exception:
    error = ClientError(
        {
            "Error": {"Code": "ServiceUnavailableException", "Message": "unable to process"},
            "ResponseMetadata": {"HTTPStatusCode": 503},
        },
        "ConverseStream",
    )
    return EventLoopException(error)


#: A role session's failure as the dispatcher words it: the session's exception chain, as text.
SESSION_FAILED = ContainerFailed(
    "architect_design (role-session-1): EventLoopException: An error occurred "
    "(ServiceUnavailableException) when calling the ConverseStream operation (reached max "
    "retries: 2): the service is unable to process your request."
)


def _record(role: str, dispatch: int, digests: int) -> dict[str, Any]:
    jobs = [
        {
            "job": n,
            "query": f"what reaches part-{dispatch}-{n}",
            "status": "done",
            "attempts": 1,
            "why": None,
            "digest": {"components": [f"cmp-{dispatch}-{n}"], "notes": f"notes {dispatch}.{n}"},
            "notes_chars": 9,
            "notes_tokens_est": 3,
            "elapsed_s": 41.0,
        }
        for n in range(1, digests + 1)
    ]
    jobs.append(
        {"job": digests + 1, "query": "a lost one", "status": "failed", "why": "x", "digest": None}
    )
    return {
        "role": role,
        "dispatch": dispatch,
        "jobs": jobs,
        "overlap": {"components": {}},
        "stopped": False,
        "stopped_after": None,
    }


def _events(ledger: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if str(e.get("phase", "")).startswith("stage_retry")]


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


# -- which failure is retried -----------------------------------------------------------------------


@pytest.mark.parametrize("exc", [_unavailable(), SESSION_FAILED], ids=["in_process", "session"])
def test_a_model_service_error_is_recognised_on_every_backend(exc: Exception) -> None:
    assert stage_retry.service_failure(exc) is True


@pytest.mark.parametrize(
    "exc",
    [
        GuardrailViolation("path '/etc/x' resolves outside the run workspace"),
        ValueError("the segment returned no DesignSketch"),
        ContainerFailed("architect_design: the container's Design does not validate as Design: x"),
        ContainerFailed("architect_design (s-1): the container was killed"),
        EventLoopException(
            ClientError(
                {
                    "Error": {"Code": "ValidationException", "Message": "bad"},
                    "ResponseMetadata": {"HTTPStatusCode": 400},
                },
                "ConverseStream",
            )
        ),
    ],
    ids=["guard", "validation", "artifact", "killed", "refused_request"],
)
def test_no_other_failure_is_retried(exc: Exception, tmp_path: Path) -> None:
    assert stage_retry.service_failure(exc) is False
    ledger = _ledger(tmp_path)
    calls: list[Any] = []

    async def attempt(task: Any) -> str:
        calls.append(task)
        raise exc

    with pytest.raises(type(exc)):
        _run(stage_retry.run_stage(STAGE, ledger, "the requirements", attempt))
    assert len(calls) == 1
    assert _events(ledger) == []


def test_the_class_word_is_the_retry_modules() -> None:
    from autonomous_agent.roles.retry import CLASS_TRANSIENT

    assert stage_retry.CLASS_TRANSIENT == CLASS_TRANSIENT


# -- the second attempt -----------------------------------------------------------------------------


def test_the_stage_is_tried_once_more_with_the_digests_it_already_paid_for(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [
        _record(STAGE, 1, 3),
        _record("business", 1, 2),
        _record(STAGE, 2, 1),
    ]
    tasks: list[Any] = []
    resets: list[int] = []

    async def attempt(task: Any) -> str:
        tasks.append(task)
        if len(tasks) == 1:
            raise SESSION_FAILED
        return "the design"

    out = _run(
        stage_retry.run_stage(
            STAGE, ledger, "the requirements", attempt, reset=lambda: resets.append(1)
        )
    )

    assert out == "the design"
    assert tasks[0] == "the requirements"
    second = tasks[1]
    assert second.startswith("the requirements"), "the requirements are the same artifact"
    assert stage_retry.REUSE_HEADING in second
    for part in ("cmp-1-1", "cmp-1-2", "cmp-1-3", "cmp-2-1", "notes 2.1", "what reaches part-1-2"):
        assert part in second
    assert "cmp-1-1" in second and "business" not in second.split(stage_retry.REUSE_HEADING)[1]
    assert "a lost one" not in second, "a job without a digest is not handed on as an answer"
    assert resets == [1], "the second attempt starts a fresh conversation"

    decided, result = _events(ledger)
    assert decided["node"] == STAGE
    assert decided["phase"] == stage_retry.PHASE_STAGE_RETRY
    assert decided["taken"] is True
    assert (decided["attempt"], decided["of"]) == (2, 2)
    assert decided["classification"] == "transient"
    assert "ServiceUnavailableException" in decided["reason"]
    assert decided["reused"] == {
        "requirements": True,
        "research_dispatches": 2,
        "research_digests": 4,
        "research_chars": len(second) - len("the requirements"),
    }
    assert decided["first_attempt_s"] >= 0
    assert result["phase"] == stage_retry.PHASE_STAGE_RETRY_RESULT
    assert result["ok"] is True


def test_a_task_of_content_blocks_gains_one_block(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [_record(STAGE, 1, 1)]
    task = [{"text": "the requirements"}]
    again = stage_retry.task_with_research(task, stage_retry.research_block(ledger, STAGE)[0])
    assert again[0] == {"text": "the requirements"}
    assert len(again) == 2 and "cmp-1-1" in again[1]["text"]
    assert task == [{"text": "the requirements"}], "the first attempt's task is not mutated"


def test_the_digests_are_whole(tmp_path: Path) -> None:
    """What the first attempt's tool results carried per job, entry for entry."""
    ledger = _ledger(tmp_path)
    record = _record(STAGE, 1, 2)
    ledger[RESEARCH_KEY] = [record]
    block, dispatches, digests = stage_retry.research_block(ledger, STAGE)
    body = json.loads(block.split("```json\n")[1].split("\n```")[0])
    assert (dispatches, digests) == (1, 2)
    assert [job["digest"] for job in body[0]["jobs"]] == [
        job["digest"] for job in record["jobs"] if job["status"] == "done"
    ]
    assert body[0]["overlap"] == record["overlap"]


def test_one_retry_at_most(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    calls: list[Any] = []

    async def attempt(task: Any) -> str:
        calls.append(task)
        raise _unavailable()

    with pytest.raises(EventLoopException):
        _run(stage_retry.run_stage(STAGE, ledger, "the requirements", attempt))
    assert len(calls) == 2
    decided, result = _events(ledger)
    assert decided["reused"]["research_digests"] == 0
    assert result["ok"] is False
    assert "ServiceUnavailableException" in result["error"]


def test_no_retry_past_the_pipelines_time_budget(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger["started_at"] = 1_000.0
    ledger["execution_budget_s"] = 600
    calls: list[Any] = []

    async def attempt(task: Any) -> str:
        calls.append(task)
        raise _unavailable()

    with pytest.raises(EventLoopException):
        _run(stage_retry.run_stage(STAGE, ledger, "t", attempt, wall=lambda: 1_700.0))
    assert len(calls) == 1
    (decided,) = _events(ledger)
    assert decided["taken"] is False
    assert decided["remaining_s"] == -100
    assert "budget" in decided["why"]


def test_only_a_design_stage_is_retried(tmp_path: Path) -> None:
    """The design and requirements stages are retried stages; a Developer's is not."""
    ledger = _ledger(tmp_path)
    calls: list[Any] = []

    async def attempt(task: Any) -> str:
        calls.append(task)
        raise _unavailable()

    with pytest.raises(EventLoopException):
        _run(stage_retry.run_stage("developer", ledger, "t", attempt))
    assert len(calls) == 1
    assert _events(ledger) == []
    assert stage_retry.RETRIED_STAGES == {"architect_design", "business"}


# -- the three shapes of the stage -------------------------------------------------------------------


class _Session:
    """A dispatcher's stand-in: the first launch fails as a session does, the second answers."""

    def __init__(self) -> None:
        self.tasks: list[Any] = []
        self.event_loop_metrics = SimpleNamespace(accumulated_usage={})

    async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
        self.tasks.append(task)
        if len(self.tasks) == 1:
            raise SESSION_FAILED
        return SimpleNamespace(structured_output=None, message={"content": [{"text": "a design"}]})


def test_a_role_container_and_a_hosted_session_are_launched_once_more(tmp_path: Path) -> None:
    """Both run behind `ContainedRole`: a second launch, a fresh session, the digests in its task."""
    ledger = _ledger(tmp_path)
    ledger[RESEARCH_KEY] = [_record(STAGE, 1, 2)]
    session = _Session()
    node = ContainedRole(session, STAGE, ledger)

    result = _run(node.invoke_async("the requirements"))

    assert len(session.tasks) == 2
    assert "cmp-1-2" in session.tasks[1]
    assert STAGE in result.results
    assert [e["phase"] for e in _events(ledger)] == [
        stage_retry.PHASE_STAGE_RETRY,
        stage_retry.PHASE_STAGE_RETRY_RESULT,
    ]


def test_a_contained_developer_stage_is_not_retried(tmp_path: Path) -> None:
    """A contained Developer stage that fails on a model-service error is launched once."""
    ledger = _ledger(tmp_path)
    session = _Session()
    with pytest.raises(ContainerFailed):
        _run(ContainedRole(session, "developer", ledger).invoke_async("a task"))
    assert len(session.tasks) == 1


def test_the_in_process_design_node_of_the_real_roles_is_tried_once_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real role construction and the real graph: the design node `build_graph` puts in
    place authors twice, the second time from a fresh conversation with the digests in its task."""
    built = _build(tmp_path, implement_code=True)
    settings = dataclasses.replace(built.settings, contained_roles=False)
    graph = build_graph(built.roles, built.ledger, settings)
    node = graph.nodes[STAGE].executor
    assert isinstance(node, SegmentedAuthor)
    built.ledger[RESEARCH_KEY] = [_record(STAGE, 1, 2)]
    agent = built.roles.architect_design
    agent.messages = [{"role": "user", "content": [{"text": "left by the failed attempt"}]}]
    seen: list[tuple[Any, int]] = []

    async def author(role: Any, segments: Any, task: Any, **kwargs: Any) -> str:
        seen.append((task, len(role.messages)))
        if len(seen) == 1:
            raise _unavailable()
        return "{}"

    monkeypatch.setattr("autonomous_agent.nodes.segments.author_in_segments", author)

    _run(node.invoke_async("the requirements"))

    assert [task == "the requirements" for task, _ in seen] == [True, False]
    assert "cmp-1-1" in seen[1][0]
    assert seen[1][1] == 0, "the failed attempt's conversation is not carried into the second"
    assert _events(built.ledger)[0]["reused"]["research_digests"] == 2

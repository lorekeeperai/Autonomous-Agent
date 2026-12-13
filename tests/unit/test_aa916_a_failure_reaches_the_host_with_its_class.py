"""A session's failure reaches the host with its class, not only as text,
and a recorded attempt says how many requests the provider client's own retries made.

`agent_main` writes `failure_record` (`class`, `error_name`, `status_code`) beside the exception
chain in words (`output.json`'s `failure`); the host reads the record first and matches the text
for an output that carries no record. `model`/`retry` and `model`/`exhausted` carry
`client_retries` when the failure says it.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from botocore.exceptions import ClientError, ReadTimeoutError
from pydantic import BaseModel, ValidationError
from strands.hooks.events import AfterModelCallEvent
from strands.types.exceptions import EventLoopException

from autonomous_agent.agent_main import run_agent
from autonomous_agent.agent_protocol import (
    KIND_ROLE,
    OUTPUT_FILE,
    AgentOutput,
    AgentSpec,
    read_agent_output,
)
from autonomous_agent.config import Settings
from autonomous_agent.dispatcher import AgentOutcome, ContainerFailed, result_of
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes import stage_retry
from autonomous_agent.nodes.contained import ContainedRole
from autonomous_agent.roles.retry import (
    FAILURE_CLASSES,
    TransientModelRetry,
    client_retries,
    failure_record,
)
from tests.unit.test_agent_main import FakeAgent, FakeClient, _launch, _settings

STAGE = "architect_design"


def _client_error(code: str, status: int, retries: int | None = None) -> ClientError:
    meta: dict[str, Any] = {"HTTPStatusCode": status}
    if retries is not None:
        meta["RetryAttempts"] = retries
    return ClientError(
        {"Error": {"Code": code, "Message": "unable to process"}, "ResponseMetadata": meta},
        "ConverseStream",
    )


def _invalid() -> ValidationError:
    class Shape(BaseModel):
        count: int

    try:
        Shape.model_validate({"count": "many"})
    except ValidationError as exc:
        return exc
    raise AssertionError("unreachable")


# -- the record ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            EventLoopException(_client_error("ServiceUnavailableException", 503)),
            {"class": "transient", "error_name": "ServiceUnavailableException", "status_code": 503},
        ),
        (
            _client_error("ThrottlingException", 429),
            {"class": "transient", "error_name": "ThrottlingException", "status_code": 429},
        ),
        (
            _client_error("ValidationException", 400),
            {"class": "clear", "error_name": "ValidationException", "status_code": 400},
        ),
        (
            ReadTimeoutError(endpoint_url="https://model.example/"),
            {"class": "unclear", "error_name": "ReadTimeoutError", "status_code": None},
        ),
        (
            GuardrailViolation("path '/etc/x' resolves outside the run workspace"),
            {"class": "guard", "error_name": "GuardrailViolation", "status_code": None},
        ),
        (
            TimeoutError("the call did not return"),
            {"class": "timeout", "error_name": "TimeoutError", "status_code": None},
        ),
        (
            _invalid(),
            {"class": "validation", "error_name": "ValidationError", "status_code": None},
        ),
        (
            RuntimeError("something else"),
            {"class": "clear", "error_name": "RuntimeError", "status_code": None},
        ),
    ],
    ids=["503", "throttle", "refused", "transport", "guard", "timeout", "validation", "other"],
)
def test_a_failure_has_a_class_a_name_and_a_status(
    exc: Exception, expected: dict[str, Any]
) -> None:
    assert failure_record(exc) == expected
    assert expected["class"] in FAILURE_CLASSES


def test_the_provider_failure_under_a_wrapper_is_the_one_named() -> None:
    try:
        try:
            raise _client_error("ServiceUnavailableException", 503)
        except ClientError as inner:
            raise RuntimeError("the role failed") from inner
    except RuntimeError as outer:
        assert failure_record(outer)["class"] == "transient"


# -- written by the session, read by the host ------------------------------------------------------


def test_a_failed_session_writes_the_record_beside_the_text(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    failing = FakeAgent(
        raises=EventLoopException(_client_error("ServiceUnavailableException", 503))
    )
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=failing),
        client_factory=lambda s, e: FakeClient(),
    )
    assert not output.ok and "ServiceUnavailableException" in output.failure
    assert output.failure_record == {
        "class": "transient",
        "error_name": "ServiceUnavailableException",
        "status_code": 503,
    }
    written = json.loads((agent_dir / OUTPUT_FILE).read_text(encoding="utf-8"))
    assert written["failure_record"]["class"] == "transient"
    assert isinstance(written["failure"], str), "the text an older host reads is still the text"
    assert read_agent_output(agent_dir) == output


def test_a_session_without_an_artifact_is_a_validation_failure(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=FakeAgent(None)),
        client_factory=lambda s, e: FakeClient(),
    )
    assert not output.ok
    assert output.failure_record is not None and output.failure_record["class"] == "validation"


def test_a_successful_session_writes_no_record(tmp_path: Path) -> None:
    assert AgentOutput(ok=True, model="Design", artifact={}).to_json()["failure_record"] is None


def test_an_output_of_an_older_image_reads_without_the_record() -> None:
    older = {"ok": False, "model": "", "artifact": None, "failure": "RuntimeError: x", "text": ""}
    assert AgentOutput.from_json(older).failure_record is None
    assert AgentOutput.from_json({**older, "failure_record": "not a record"}).failure_record is None


def _outcome(output: AgentOutput, tmp_path: Path) -> AgentOutcome:
    return AgentOutcome(
        spec=AgentSpec(kind=KIND_ROLE, role=STAGE, label=STAGE),
        name="role-session-1",
        status="exited",
        exit_code=1,
        output=output,
        agent_dir=tmp_path,
        elapsed_s=1.0,
    )


def _failed(output: AgentOutput, tmp_path: Path) -> ContainerFailed:
    with pytest.raises(ContainerFailed) as caught:
        result_of(_outcome(output, tmp_path))
    return caught.value


def test_the_host_reads_the_class_and_not_the_words(tmp_path: Path) -> None:
    """The record decides: a service error whose text names nothing is one, and a refusal whose
    text quotes a service error's name is not."""
    unnamed = _failed(
        AgentOutput(
            ok=False,
            failure="EventLoopException: the provider did not answer",
            failure_record={"class": "transient", "error_name": "X", "status_code": 503},
        ),
        tmp_path,
    )
    assert unnamed.record == {"class": "transient", "error_name": "X", "status_code": 503}
    assert stage_retry.service_failure(unnamed) is True
    quoting = _failed(
        AgentOutput(
            ok=False,
            failure="GuardrailViolation: a note quoting ThrottlingException is not permitted",
            failure_record={
                "class": "guard",
                "error_name": "GuardrailViolation",
                "status_code": None,
            },
        ),
        tmp_path,
    )
    assert stage_retry.service_failure(quoting) is False


def test_the_text_is_still_read_for_an_older_image(tmp_path: Path) -> None:
    older = _failed(
        AgentOutput(
            ok=False,
            failure="EventLoopException: An error occurred (ServiceUnavailableException) when "
            "calling the ConverseStream operation (reached max retries: 2): unable",
        ),
        tmp_path,
    )
    assert older.record is None
    assert stage_retry.service_failure(older) is True


def test_the_stage_retry_records_what_it_recognised_the_failure_by(tmp_path: Path) -> None:
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    record = {"class": "transient", "error_name": "ServiceUnavailableException", "status_code": 503}
    failure = ContainerFailed("architect_design (s-1): it ended", record=record)
    tasks: list[Any] = []

    class Session:
        event_loop_metrics = SimpleNamespace(accumulated_usage={})

        async def invoke_async(self, task: Any, invocation_state: Any = None) -> Any:
            tasks.append(task)
            if len(tasks) == 1:
                raise failure
            return SimpleNamespace(structured_output=None, message={"content": [{"text": "{}"}]})

    asyncio.run(ContainedRole(Session(), STAGE, ledger).invoke_async("the requirements"))
    decided = next(e for e in read_trace(ledger) if e.get("phase") == "stage_retry")
    assert decided["failure"] == record
    assert decided["recognised_by"] == "record"


# -- the client's own retries ----------------------------------------------------------------------


def test_the_clients_retries_are_read_from_the_failure() -> None:
    assert client_retries(_client_error("ServiceUnavailableException", 503, retries=4)) == 4
    worded = RuntimeError(
        "An error occurred (ServiceUnavailableException) when calling the ConverseStream "
        "operation (reached max retries: 2): unable"
    )
    assert client_retries(worded) == 2
    assert client_retries(EventLoopException(_client_error("ThrottlingException", 429, 3))) == 3
    assert client_retries(RuntimeError("nothing said")) is None


async def test_a_retry_and_an_exhausted_call_carry_the_clients_retries(tmp_path: Path) -> None:
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = TransientModelRetry(
        "architect_design", ledger, service_attempts=2, service_initial_delay=0, service_max_delay=0
    )
    exc = _client_error("ServiceUnavailableException", 503, retries=4)
    for _ in range(2):
        event = AfterModelCallEvent(agent=cast(Any, None), exception=exc)
        await strategy._handle_after_model_call(event)
    events = [e for e in read_trace(ledger) if e.get("node") == "model"]
    assert [e["phase"] for e in events] == ["retry", "exhausted"]
    assert [e["client_retries"] for e in events] == [4, 4]

    quiet = TransientModelRetry("business", ledger, max_attempts=1)
    event = AfterModelCallEvent(agent=cast(Any, None), exception=RuntimeError("no figure"))
    await quiet._handle_after_model_call(event)
    last = [e for e in read_trace(ledger) if e.get("role") == "business"][-1]
    assert last["phase"] == "exhausted" and "client_retries" not in last

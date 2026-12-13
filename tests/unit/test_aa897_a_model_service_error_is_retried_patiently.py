"""A model-service error ("service unavailable", throttling) is retried on its own, more patient
budget, on every backend, and the budget is on the settings record.

The budget travels in the settings document a role container and a hosted session read, so a
hosted launch resolves the same attempts and waits as a local one.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any, cast

import pytest
from botocore.exceptions import ClientError, EventStreamError
from strands.hooks.events import AfterModelCallEvent
from strands.types.exceptions import ModelThrottledException
from urllib3.exceptions import ReadTimeoutError as Urllib3ReadTimeout

from autonomous_agent import config
from autonomous_agent.agent_protocol import settings_from_json, settings_to_json
from autonomous_agent.config import Settings
from autonomous_agent.harness.arm_run import role_settings_record
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.role_settings import role_settings_event
from autonomous_agent.roles import retry
from autonomous_agent.roles.retry import TransientModelRetry, build_model_retry, classify
from extensions.agentcore import client
from extensions.agentcore import overrides as overrides_module
from tests.harness.launch_support import SAMPLE_CORPUS, register_sample_task
from tests.unit.test_roles import Built, _build

ROOT = Path(__file__).resolve().parents[2]


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "ConverseStream",
    )


#: A model-service error's shape.
UNAVAILABLE = _client_error("ServiceUnavailableException", 503)
READ_TIMEOUT = Urllib3ReadTimeout(None, "https://model.example/", "Read timed out.")


def _ledger(tmp_path: Path) -> Any:
    return new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )


async def _drive(strategy: TransientModelRetry, exc: Exception, times: int) -> list[bool]:
    decisions = []
    for _ in range(times):
        event = AfterModelCallEvent(agent=cast(Any, None), exception=exc)
        await strategy._handle_after_model_call(event)
        decisions.append(event.retry)
    return decisions


# -- classification --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        UNAVAILABLE,
        _client_error("ThrottlingException", 429),
        _client_error("TooManyRequestsException", 429),
        _client_error("SomethingNobodyHasSeen", 503),
        EventStreamError(
            {"Error": {"Code": "serviceUnavailableException", "Message": "x"}}, "ConverseStream"
        ),
        ModelThrottledException("slow down"),
    ],
    ids=lambda e: type(e).__name__ + ":" + str(e)[:40],
)
def test_service_unavailable_and_throttling_are_transient(exc: Exception) -> None:
    assert classify(exc) == retry.CLASS_TRANSIENT


def test_other_provider_failures_keep_their_class() -> None:
    assert classify(_client_error("InternalServerException", 500)) == retry.CLASS_UNCLEAR
    assert classify(READ_TIMEOUT) == retry.CLASS_UNCLEAR
    assert classify(_client_error("ValidationException", 400)) == retry.CLASS_CLEAR


# -- the two budgets -------------------------------------------------------------------------------


async def test_a_service_error_is_retried_on_the_service_budget(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    strategy = build_model_retry("architect_design", ledger, service_initial_delay=0)

    decisions = await _drive(strategy, UNAVAILABLE, retry.SERVICE_RETRY_ATTEMPTS + 2)

    assert retry.SERVICE_RETRY_ATTEMPTS >= 6
    assert decisions.count(True) == retry.SERVICE_RETRY_ATTEMPTS - 1
    assert decisions[-1] is False
    events = [e for e in read_trace(ledger) if e.get("node") == "model"]
    retries = [e for e in events if e["phase"] == "retry"]
    assert {e["classification"] for e in retries} == {retry.CLASS_TRANSIENT}
    assert {e["of"] for e in retries} == {retry.SERVICE_RETRY_ATTEMPTS}
    exhausted = [e for e in events if e["phase"] == retry.PHASE_EXHAUSTED]
    assert exhausted[0]["of"] == retry.SERVICE_RETRY_ATTEMPTS
    assert exhausted[0]["attempts"] == retry.SERVICE_RETRY_ATTEMPTS
    assert "waited_s" in exhausted[0]


async def test_a_transport_failure_keeps_its_budget(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)

    decisions = await _drive(strategy, READ_TIMEOUT, 4)

    assert decisions == [True, False, False, False]
    event = next(e for e in read_trace(ledger) if e.get("phase") == "retry")
    assert (event["of"], event["classification"]) == (
        retry.MODEL_RETRY_ATTEMPTS,
        retry.CLASS_UNCLEAR,
    )


def test_the_service_backoff_grows_to_a_ceiling_with_jitter_and_a_total_bound() -> None:
    strategy = TransientModelRetry("business", rng=random.Random(7))
    strategy._use_budget(UNAVAILABLE)
    delays = [strategy._calculate_delay(n) for n in range(retry.SERVICE_RETRY_ATTEMPTS - 1)]

    assert delays == [strategy._calculate_delay(n) for n in range(len(delays))], "one draw per step"
    for step, delay in enumerate(delays):
        nominal = min(retry.SERVICE_RETRY_INITIAL_DELAY * 2**step, retry.SERVICE_RETRY_MAX_DELAY)
        assert nominal <= delay <= nominal * (1 + retry.SERVICE_RETRY_JITTER)
    assert delays[0] >= 8, "the recorded wait was 4 s"
    assert sum(delays) >= 120, "an outage lasts tens of seconds to minutes"
    worst = retry.service_wait_ceiling_s(retry.SERVICE_RETRY_ATTEMPTS)
    assert sum(delays) <= worst <= retry.SERVICE_RETRY_MAX_WAIT_S
    # Far under a role's time budget: five minutes against an hour of execution.
    assert retry.SERVICE_RETRY_MAX_WAIT_S * 6 <= 3600


async def test_the_total_wait_bounds_a_raised_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An operator's 50 attempts do not wait past the stated total."""
    slept: list[float] = []

    async def no_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("strands.event_loop._retry.asyncio.sleep", no_sleep)
    ledger = _ledger(tmp_path)
    strategy = build_model_retry("business", ledger, service_attempts=50)

    decisions = await _drive(strategy, UNAVAILABLE, 50)

    assert sum(slept) <= retry.SERVICE_RETRY_MAX_WAIT_S
    assert decisions.count(True) < 49
    exhausted = next(e for e in read_trace(ledger) if e.get("phase") == retry.PHASE_EXHAUSTED)
    assert exhausted["stopped_by"] == "wait_budget"
    assert exhausted["waited_s"] == sum(slept)


# -- the setting -----------------------------------------------------------------------------------


def _settings(**env: str) -> Settings:
    return Settings.from_env({"LOREKEEPER_PYTHON": "/x", **env})


def test_the_default_service_budget_is_six_and_configurable() -> None:
    assert _settings().model_for("architect_design").service_retry_attempts == 6
    assert _settings().model_for("architect_design").retry_attempts == 2
    one = _settings(AA_MODEL_SERVICE_RETRY_ATTEMPTS="9")
    assert one.model_for("business").service_retry_attempts == 9
    per_role = _settings(AA_MODEL_SERVICE_RETRY_ATTEMPTS_DEVELOPER="4")
    assert per_role.model_for("developer").service_retry_attempts == 4
    assert per_role.model_for("business").service_retry_attempts == 6


def test_a_raised_general_budget_raises_the_service_budget_too() -> None:
    """The launch's `AA_MODEL_RETRY_ATTEMPTS=8` is never answered with fewer service attempts."""
    raised = _settings(AA_MODEL_RETRY_ATTEMPTS="8").model_for("architect_design")
    assert (raised.retry_attempts, raised.service_retry_attempts) == (8, 8)


def test_the_budget_travels_in_the_settings_document_of_a_role_session() -> None:
    """What a role container and a hosted session read: `settings.json`."""
    sent = _settings(AA_MODEL_RETRY_ATTEMPTS="6", AA_MODEL_SERVICE_RETRY_ATTEMPTS="7")
    read = settings_from_json(settings_to_json(sent))
    assert read.model_for("architect_design").retry_attempts == 6
    assert read.model_for("architect_design").service_retry_attempts == 7
    assert "service_retry_attempts" in overrides_module.ROLE_MODEL_FIELDS


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return _build(tmp_path_factory.mktemp("aa897"), implement_code=True)


def test_every_real_role_carries_its_resolved_budget(built: Built) -> None:
    """Through the real role construction: the strategy each agent holds."""
    for name in ("business", "architect_design", "developer"):
        agent = getattr(built.roles, name)
        strategy = agent._retry_strategy
        assert isinstance(strategy, TransientModelRetry), name
        model = built.settings.model_for(name)
        assert strategy.budget() == retry.retry_budget_record(
            model.retry_attempts, model.service_retry_attempts
        )


# -- the record ------------------------------------------------------------------------------------


def test_the_settings_event_carries_the_budget_and_the_backoff() -> None:
    settings = _settings(AA_MODEL_RETRY_ATTEMPTS="3")
    event = role_settings_event("business", settings.built_model("business"), settings)
    assert event["retry_attempts"] == 3
    assert event["service_retry_attempts"] == 6
    assert event["retry_backoff"] == {
        "initial_s": retry.MODEL_RETRY_INITIAL_DELAY,
        "ceiling_s": retry.MODEL_RETRY_MAX_DELAY,
        "service_initial_s": retry.SERVICE_RETRY_INITIAL_DELAY,
        "service_ceiling_s": retry.SERVICE_RETRY_MAX_DELAY,
        "service_jitter": retry.SERVICE_RETRY_JITTER,
        "service_max_wait_s": retry.SERVICE_RETRY_MAX_WAIT_S,
    }


def test_run_meta_carries_the_budget_per_role() -> None:
    record = role_settings_record({"LOREKEEPER_PYTHON": "/x", "AA_MODEL_RETRY_ATTEMPTS": "6"})
    assert record is not None
    assert record["architect_design"]["retry_attempts"] == 6
    assert record["architect_design"]["service_retry_attempts"] == 6
    assert record["retry_backoff"]["service_max_wait_s"] == retry.SERVICE_RETRY_MAX_WAIT_S


# -- the hosted launch -----------------------------------------------------------------------------


@pytest.fixture
def sample_corpus(monkeypatch: pytest.MonkeyPatch) -> None:
    """The corpus the hosted launches of these tests name is registered."""
    register_sample_task(monkeypatch)


def _abx_args(overrides: Path | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        command="abx", arm="X", tasks=["task-a"], corpus=SAMPLE_CORPUS.name, overrides=overrides
    )


@pytest.mark.usefixtures("sample_corpus")
def test_the_hosted_launch_forwards_the_operators_retry_budget() -> None:
    env = {
        "AA_MODEL_RETRY_ATTEMPTS": "6",
        "AA_MODEL_SERVICE_RETRY_ATTEMPTS_DEVELOPER": "4",
        "AA_SANDBOX_IMAGE": "an-image",
        "AA_MODEL_READ_TIMEOUT": "900",
    }
    forwarded: list[str] = []
    payload = client.build_payload(_abx_args(), env, forwarded=forwarded)

    assert payload["overrides"]["env"] == {
        "AA_MODEL_RETRY_ATTEMPTS": "6",
        "AA_MODEL_SERVICE_RETRY_ATTEMPTS_DEVELOPER": "4",
    }
    assert forwarded == ["AA_MODEL_RETRY_ATTEMPTS", "AA_MODEL_SERVICE_RETRY_ATTEMPTS_DEVELOPER"]
    # The server accepts the document, and its sessions resolve the same budget from it.
    parsed = overrides_module.parse_overrides(
        {k: v for k, v in payload["overrides"].items() if k != "harness"}
    )
    hosted = Settings.from_env({"LOREKEEPER_PYTHON": "/x", **parsed.env})
    assert hosted.model_for("architect_design").retry_attempts == 6


@pytest.mark.usefixtures("sample_corpus")
def test_the_overrides_file_wins_over_the_environment(tmp_path: Path) -> None:
    document = tmp_path / "overrides.json"
    document.write_text('{"env": {"AA_MODEL_RETRY_ATTEMPTS": "3"}}', encoding="utf-8")
    forwarded: list[str] = []
    payload = client.build_payload(
        _abx_args(document), {"AA_MODEL_RETRY_ATTEMPTS": "6"}, forwarded=forwarded
    )
    assert payload["overrides"]["env"] == {"AA_MODEL_RETRY_ATTEMPTS": "3"}
    assert forwarded == []


@pytest.mark.usefixtures("sample_corpus")
def test_nothing_is_forwarded_without_the_variables() -> None:
    payload = client.build_payload(_abx_args(), {"AA_SANDBOX_IMAGE": "an-image"})
    assert "env" not in payload["overrides"]


def test_the_readme_names_the_setting() -> None:
    assert config.SERVICE_RETRY_ATTEMPTS_ENV in (ROOT / "README.md").read_text(encoding="utf-8")

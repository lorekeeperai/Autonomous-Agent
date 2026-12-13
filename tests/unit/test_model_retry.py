"""A transient Bedrock error must not end a paid run.

Nothing here touches Bedrock. Retry policy is a decision about an exception object, so the whole
policy is testable by handing the strategy the exceptions botocore and urllib3 actually raise.
"""

import json
from pathlib import Path
from typing import Any, cast

import pytest
from botocore.exceptions import ClientError, EventStreamError, ReadTimeoutError
from botocore.exceptions import ConnectTimeoutError as BotoConnectTimeout
from pydantic import BaseModel, ValidationError
from strands.event_loop._retry import ModelRetryStrategy
from strands.hooks.events import AfterModelCallEvent
from strands.types.exceptions import MaxTokensReachedException, ModelThrottledException
from urllib3.exceptions import ProtocolError
from urllib3.exceptions import ReadTimeoutError as Urllib3ReadTimeout

from autonomous_agent.config import Settings
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles.retry import (
    CLASS_CLEAR,
    CLASS_TRANSIENT,
    CLASS_UNCLEAR,
    FAILED_REQUEST_ARTIFACT,
    MAX_REQUEST_FIXES,
    MODEL_RETRY_ATTEMPTS,
    PHASE_EXHAUSTED,
    RETRYABLE_ERROR_CODES,
    TRANSIENT_SERVICE_CODES,
    TransientModelRetry,
    build_model_retry,
    classify,
    prompt_size,
)


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "ConverseStream",
    )


#: The read-timeout failure. `AWSHTTPSConnectionPool(host=..., port=443): Read timed out.` is urllib3's
#: own message, not botocore's ("Read timeout on endpoint URL"), because a read timeout *inside* an
#: event stream is raised while iterating the raw response and never passes through the wrapper that
#: would translate it. Both are listed here: the wrapped form is what a timeout on the initial
#: request raises.
B3_READ_TIMEOUT = Urllib3ReadTimeout(
    None, "https://bedrock-runtime.us-east-1.amazonaws.com/", "Read timed out. (read timeout=60)"
)


class _Payload(BaseModel):
    story_id: str


def _validation_error() -> ValidationError:
    with pytest.raises(ValidationError) as caught:
        _Payload.model_validate({})
    return caught.value


TRANSIENT = [
    B3_READ_TIMEOUT,
    ProtocolError("Connection broken: IncompleteRead"),
    ReadTimeoutError(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com/"),
    BotoConnectTimeout(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com/"),
    ModelThrottledException("too many tokens, please wait"),
    _client_error("ThrottlingException", 429),
    _client_error("ServiceUnavailableException", 503),
    _client_error("InternalServerException", 500),
    _client_error("ModelNotReadyException", 429),
]

#: Deterministic failures. Retrying any of these buys nothing and pays for the same answer again -
#: which is the whole reason this is an allowlist of transient types rather than a bare `except`.
DETERMINISTIC = [
    _client_error("ValidationException", 400),
    _client_error("AccessDeniedException", 403),
    _client_error("ResourceNotFoundException", 404),
    MaxTokensReachedException("max tokens reached"),
    GuardrailViolation("path '/etc/passwd' resolves outside the run workspace /w"),
    _validation_error(),
    RuntimeError("a bug in the pipeline"),
]


def test_the_sdk_default_does_not_retry_the_failure_that_killed_b3() -> None:
    """The SDK default, pinned. Every `Agent` already carries a `ModelRetryStrategy`, but
    it retries throttling and nothing else,
    so a read timeout reaches run level with one attempt made. Anyone
    reverting to the SDK default should fail here rather than discover it in a paid trial.
    """
    assert ModelRetryStrategy().is_retryable(ModelThrottledException("slow down")) is True
    assert ModelRetryStrategy().is_retryable(B3_READ_TIMEOUT) is False


@pytest.mark.parametrize("exc", TRANSIENT, ids=lambda e: type(e).__name__ + ":" + str(e)[:24])
def test_a_transient_provider_failure_is_retryable(exc: Exception) -> None:
    assert build_model_retry("developer").is_retryable(exc) is True


@pytest.mark.parametrize("exc", DETERMINISTIC, ids=lambda e: type(e).__name__ + ":" + str(e)[:24])
def test_a_deterministic_failure_is_never_retried(exc: Exception) -> None:
    assert build_model_retry("developer").is_retryable(exc) is False


class _FakeAgent:
    """The two attributes the retry path reads off an agent, and nothing else.

    A real `Agent` would build a Bedrock client. The path reads the agent —
    `system_prompt` and `messages`, to size and record the request that failed — so a stand-in is
    needed. `None` is passed by other tests on purpose, because
    "the documentation must survive an agent it cannot read" is itself a property worth holding.
    """

    def __init__(self, system_prompt: str = "", messages: list[Any] | None = None) -> None:
        self.system_prompt = system_prompt
        self.messages = messages if messages is not None else []


def _event(exc: Exception, agent: Any = None) -> AfterModelCallEvent:
    # `agent` defaults to None: most of this file is about the retry *decision*, which reads nothing
    # off it. Tests for the failure document pass a `_FakeAgent`.
    return AfterModelCallEvent(agent=cast(Any, agent), exception=exc)


async def _drive(strategy: TransientModelRetry, exc: Exception, times: int) -> list[bool]:
    """Ask the strategy `times` times whether to retry the same failing call."""
    decisions = []
    for _ in range(times):
        event = _event(exc)
        await strategy._handle_after_model_call(event)
        decisions.append(event.retry)
    return decisions


async def test_retries_are_bounded(tmp_path: Path) -> None:
    """Bounded, and the bound holds once reached rather than resetting.

    The bound is configurable, and a ladder cannot run
    past its bound — `MIN_MODEL_RETRY_ATTEMPTS` plus the graph's acyclic shape are what stop a
    configured retry becoming an unlimited-retry lever or a second pass."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)

    decisions = await _drive(strategy, B3_READ_TIMEOUT, MODEL_RETRY_ATTEMPTS + 3)

    assert decisions.count(True) == MODEL_RETRY_ATTEMPTS - 1, "the first attempt is not a retry"
    assert decisions[-1] is False, "the bound holds once reached, rather than resetting"


async def test_every_retry_is_visible_in_the_trace_and_the_ledger(tmp_path: Path) -> None:
    """What a retry spends has to be visible. A silent retry bills a second full model call and
    leaves the run's own record claiming one."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    # `max_attempts` is stated rather than inherited, because the subject here is *visibility of each
    # retry* and not the size of the bound — and the default of 2 would leave
    # only one retry to observe.
    strategy = build_model_retry(
        "architect_review", ledger, max_attempts=3, initial_delay=0, max_delay=0
    )

    await _drive(strategy, B3_READ_TIMEOUT, 2)

    events = [e for e in read_trace(ledger) if e.get("node") == "model"]
    assert len(events) == 2
    assert events[0]["role"] == "architect_review"
    assert events[0]["attempt"] == 1
    assert events[1]["attempt"] == 2
    assert "ReadTimeoutError" in events[0]["error"]
    assert ledger["model_retries"] == {"architect_review": 2}
    # The ledger is Strands' graph checkpoint, so anything recorded in it has to survive a round
    # trip through JSON.
    assert json.loads(json.dumps(ledger))["model_retries"] == {"architect_review": 2}


async def test_a_deterministic_failure_records_no_retry_but_is_now_documented(
    tmp_path: Path,
) -> None:
    """A clear failure is not retried, and it *is* written down.

    The policy is "document the errors, the
    prompt and its size, stop the flow", so a deterministic failure that nothing can repair must leave
    evidence rather than only a `HALT.md` naming the exception. A failure nobody retried must not
    be recorded **as a retry**,
    which is the accounting error `model_retries` exists to make visible. So: no `retry` event, no
    counter, and exactly one `exhausted` event per failed call.
    """
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)

    decisions = await _drive(strategy, MaxTokensReachedException("max tokens reached"), 2)

    assert decisions == [False, False]
    assert "model_retries" not in ledger
    events = read_trace(ledger)
    assert [e["phase"] for e in events] == [PHASE_EXHAUSTED, PHASE_EXHAUSTED]
    assert all(e["classification"] == CLASS_CLEAR for e in events)
    assert all(e["repairs_applied"] == 0 for e in events)


async def test_a_strategy_without_a_ledger_still_retries(tmp_path: Path) -> None:
    """Roles are built against a run, but not every caller has one — `build_roles(ledger=None)` is
    how the tests construct roles. Losing the accounting must not lose the retry."""
    strategy = build_model_retry("developer", None, initial_delay=0, max_delay=0)
    assert await _drive(strategy, B3_READ_TIMEOUT, 1) == [True]


async def test_a_successful_call_resets_the_budget(tmp_path: Path) -> None:
    """Per model call, not per run: the bound exists to stop one call retrying forever, and a run
    that survived a blip must not carry a spent budget into the next role."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)

    await _drive(strategy, B3_READ_TIMEOUT, MODEL_RETRY_ATTEMPTS)
    success = AfterModelCallEvent(
        agent=cast(Any, None),
        stop_response=AfterModelCallEvent.ModelStopResponse(
            message={"role": "assistant", "content": [{"text": "ok"}]}, stop_reason="end_turn"
        ),
    )
    await strategy._handle_after_model_call(success)

    assert await _drive(strategy, B3_READ_TIMEOUT, 1) == [True]


def test_the_retry_module_still_reads_no_environment() -> None:
    """This module reads no environment of its own.

    The bound is configurable (`config.RETRY_ATTEMPTS_ENV`), and the resolved value arrives as a
    parameter from `config.py`, so there is
    exactly one place that decides it and one place a reader has to look — and a retry is one
    model call re-issued, never another developer round, which the acyclic graph enforces and no
    configuration can reach.
    """
    import inspect

    import autonomous_agent.roles.retry as retry_module

    # Asserted against the module's namespace rather than its source, because the source says the
    # word "environment" in the paragraph explaining why it never reads one.
    namespace = vars(retry_module)
    assert not {"os", "environ", "getenv"} & set(namespace), "nothing here can read the environment"
    signature = inspect.signature(build_model_retry)
    assert signature.parameters["max_attempts"].default == MODEL_RETRY_ATTEMPTS
    assert signature.parameters["max_attempts"].kind is inspect.Parameter.KEYWORD_ONLY


# --- The two-branch policy, and the event-stream error shape. ---
#
# An *unclear* failure (a Bedrock 5xx) gets another try, and if that
# fails too the prompt and its size are documented and the flow stops; a *clear* failure gets one
# attempt at a fix and one retry, and if that fails the errors, the prompt and its size are documented
# and the flow stops.
#
# What would make the first branch unreachable for an event-stream error is shown below.


def _event_stream_error(code: str) -> EventStreamError:
    """A Bedrock error raised *inside* the ConverseStream stream.

    **The shape is the whole point:** botocore builds
    `EventStreamError.response` as `{"Error": {...}}` with **no `ResponseMetadata`**, because the HTTP
    response had already returned 200 before the stream failed. So there is no `HTTPStatusCode` for a
    `>= 500` test to read, and the error code is the only signal left.
    """
    return EventStreamError({"Error": {"Code": code, "Message": code}}, "ConverseStream")


#: A Bedrock 5xx raised inside the event stream, in the provider's own casing. Classified by a
#: case-sensitive comparison it is not retried and no `model`/`retry` event is written at all: the
#: ladder never starts.
SMOKETEST_KILLER = _event_stream_error("internalServerException")


async def test_the_event_stream_five_hundred_that_killed_a_paid_run_is_now_retried(
    tmp_path: Path,
) -> None:
    """A 5xx raised inside the event stream is retried whatever the casing of its code."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)

    assert classify(SMOKETEST_KILLER) == CLASS_UNCLEAR
    assert await _drive(strategy, SMOKETEST_KILLER, 1) == [True]
    assert ledger["model_retries"] == {"developer": 1}
    assert [e["phase"] for e in read_trace(ledger)] == ["retry"]


@pytest.mark.parametrize("code", sorted(RETRYABLE_ERROR_CODES))
def test_every_retryable_code_classifies_the_same_in_either_casing(code: str) -> None:
    """No code may depend on its casing, which is the class of the defect rather than its instance.

    A set holding `throttlingException` **beside** `ThrottlingException` is one string added
    instead of a comparison fixed. This test is what stops such an entry being added, because it
    fails for *every* member rather than for the one somebody remembered.
    """
    lowered = code[0].lower() + code[1:]
    uppered = code[0].upper() + code[1:]
    # The service codes (unavailable, throttling) are `transient`, the rest
    # `unclear`; both are retried, and neither depends on the casing.
    expected = CLASS_TRANSIENT if code.casefold() in TRANSIENT_SERVICE_CODES else CLASS_UNCLEAR
    assert classify(_event_stream_error(lowered)) == expected
    assert classify(_event_stream_error(uppered)) == expected
    assert classify(_event_stream_error(code.upper())) == expected


def test_an_unrecognised_failure_is_clear_rather_than_assumed_transient() -> None:
    """The conservative direction: an unknown failure costs a retry rather than spending one."""
    assert classify(_event_stream_error("SomethingNobodyHasSeen")) == CLASS_CLEAR
    assert classify(ValueError("a bug in this pipeline")) == CLASS_CLEAR
    assert classify(_client_error("ValidationException", 400)) == CLASS_CLEAR
    # ...but a 5xx is unclear whatever its code says, because a server-side failure is by definition
    # not a statement about the request.
    # (A 503 is the service's "not now", `transient`; any other 5xx `unclear`.)
    assert classify(_client_error("SomethingNobodyHasSeen", 503)) == CLASS_TRANSIENT
    assert classify(_client_error("SomethingNobodyHasSeen", 500)) == CLASS_UNCLEAR


async def test_the_exhausted_call_writes_the_prompt_and_its_size(tmp_path: Path) -> None:
    """The "document ... and stop" half: sizes to the log, bytes to their own artifact.

    The split is the point. `trace.jsonl` masks by key and truncates at 512 characters a string and
    8 KB an event, and three consumers depend on those bounds, so the prompt cannot go there. The
    artifact is the only place it can go, and the trace names it so the two are joinable.
    """
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("architect_design", ledger, initial_delay=0, max_delay=0)
    agent = _FakeAgent(
        system_polite := "You are the Solutions-Architect. " * 40,
        [{"role": "user", "content": [{"text": "design the per-category allocation"}]}],
    )

    await strategy._handle_after_model_call(
        _event(_client_error("ValidationException", 400), agent)
    )

    event = read_trace(ledger)[-1]
    assert event["phase"] == PHASE_EXHAUSTED
    assert event["role"] == "architect_design"
    assert event["classification"] == CLASS_CLEAR
    assert event["prompt_chars"] > len(system_polite)
    assert event["prompt_tokens_estimate"] == event["prompt_chars"] // 4
    # The size is recorded and the prompt is **not**: that is what keeps the 8 KB bound true.
    assert "design the per-category allocation" not in json.dumps(event)

    artifact = Path(ledger["run_dir"]) / FAILED_REQUEST_ARTIFACT.format(role="architect_design")
    assert event["artifact"] == artifact.name
    body = artifact.read_text()
    assert "design the per-category allocation" in body, "the artifact holds what the log cannot"
    assert "You are the Solutions-Architect." in body
    assert "estimated at ~4 chars/token" in body, "a token figure must be labelled an estimate"
    assert "**Attempts:**" in body and "**Repairs applied:** 0" in body


async def test_two_roles_failures_do_not_overwrite_each_other(tmp_path: Path) -> None:
    """One artifact per role, which is why the filename carries the role."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    for role in ("business", "developer"):
        strategy = build_model_retry(role, ledger, initial_delay=0, max_delay=0)
        await strategy._handle_after_model_call(
            _event(_client_error("ValidationException", 400), _FakeAgent(f"prompt for {role}"))
        )

    for role in ("business", "developer"):
        body = (Path(ledger["run_dir"]) / FAILED_REQUEST_ARTIFACT.format(role=role)).read_text()
        assert f"prompt for {role}" in body


async def test_documenting_a_failure_never_raises_however_broken_the_agent(tmp_path: Path) -> None:
    """A lost note must never become a lost halt: the exception is already on its way to `HALT.md`."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )

    class _Exploding:
        @property
        def messages(self) -> Any:
            raise RuntimeError("the agent is in no state to be asked")

        @property
        def system_prompt(self) -> Any:
            raise RuntimeError("nor this")

    for agent in (None, _Exploding(), object(), _FakeAgent("s", [{"content": [b"\xff"]}])):
        strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)
        await strategy._handle_after_model_call(
            _event(_client_error("ValidationException", 400), agent)
        )


def test_the_prompt_size_of_an_unreadable_request_is_zero_not_a_raise() -> None:
    assert prompt_size(None, None) == (0, 0)
    assert prompt_size("abcd", []) == (6, 1)  # "abcd" + "[]"
    chars, tokens = prompt_size("x" * 400, [{"text": "y" * 400}])
    assert tokens == chars // 4


async def test_a_clear_failure_that_can_be_repaired_gets_one_fix_and_one_retry(
    tmp_path: Path,
) -> None:
    """The clear branch: repair the request once, then allow exactly one more paid attempt.

    The repair is `history.repair_orphaned_tool_uses`, reused rather than reimplemented, applied
    *reactively* here where `history.py`
    applies it preventively. The conversation below is the orphan shape: a `toolUse` that no
    `toolResult` answers, followed by an ordinary user turn.
    """
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)
    agent = _FakeAgent(
        "developer prompt",
        [
            {"role": "user", "content": [{"text": "write the tasks"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "tu_1", "name": "x"}}]},
            {"role": "user", "content": [{"text": "emit your TaskPlan"}]},
        ],
    )
    refusal = _client_error("ValidationException", 400)
    refusal.args = (
        "messages.2: `tool_use` ids were found without `tool_result` blocks immediately after: tu_1",
    )

    first = _event(refusal, agent)
    await strategy._handle_after_model_call(first)

    assert first.retry is True, "a repaired request is a different request, so it earns one attempt"
    assert (
        len(agent.messages) == 4
    ), "the synthesised toolResult was inserted adjacent to the orphan"
    retry_event = read_trace(ledger)[-1]
    assert retry_event["phase"] == "retry"
    assert retry_event["classification"] == CLASS_CLEAR
    assert "orphaned toolUse" in retry_event["repair"], "the repair is named, not merely implied"

    # And the budget is spent: the same failure again is documented rather than repaired a second time.
    second = _event(refusal, agent)
    await strategy._handle_after_model_call(second)
    assert second.retry is False
    assert read_trace(ledger)[-1]["phase"] == PHASE_EXHAUSTED
    assert read_trace(ledger)[-1]["repairs_applied"] == MAX_REQUEST_FIXES


async def test_a_clear_failure_with_nothing_to_repair_is_not_retried(tmp_path: Path) -> None:
    """The repair must be narrow: aiming it at the wrong refusal spends a paid call for nothing."""
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)
    # A ValidationException whose message names no tool_use, and a healthy conversation behind it.
    agent = _FakeAgent("p", [{"role": "user", "content": [{"text": "hello"}]}])

    event = _event(_client_error("ValidationException", 400), agent)
    await strategy._handle_after_model_call(event)

    assert event.retry is False
    assert "model_retries" not in ledger
    assert read_trace(ledger)[-1]["repairs_applied"] == 0


async def test_the_exhausted_event_is_invisible_to_every_consumer_of_the_shared_log(
    tmp_path: Path,
) -> None:
    """The standing rule for anything added to `trace.jsonl`, applied to `model`/`exhausted`.

    Three consumers read that file by filter: `nodes/terminal.py` selects `phase == "exit"` for the
    traceability matrix and `node == "guidance"` for the provenance table, and `recount_events` counts
    `node in {"model", "tool"}`. The third is the one this event *does* reach, and it must move nothing
    — a call that finally failed is not a turn, and inventing a turn for work that produced no answer is
    the instrument defect this rule exists to prevent. Same reasoning as `model`/`retry`, which
    is likewise not a turn.
    """
    from autonomous_agent.activity import recount_events
    from autonomous_agent.nodes import terminal

    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    ledger["requirement_ids"] = []
    before = (terminal._joins(ledger), terminal._guidance_section(ledger))

    strategy = build_model_retry("developer", ledger, initial_delay=0, max_delay=0)
    await strategy._handle_after_model_call(
        _event(_client_error("AccessDeniedException", 403), _FakeAgent("p", [{"text": "x"}]))
    )

    events = read_trace(ledger)
    assert any(e["phase"] == PHASE_EXHAUSTED for e in events), "vacuous without the event"
    assert recount_events(events)["turns"] == 0, "a call that failed is not a turn"
    assert recount_events(events) == recount_events(
        [e for e in events if e.get("phase") != PHASE_EXHAUSTED]
    )
    assert (terminal._joins(ledger), terminal._guidance_section(ledger)) == before


async def test_the_trace_reports_the_configured_bound_not_the_module_default(
    tmp_path: Path,
) -> None:
    """`of` must be the bound this strategy is actually running under.

    A role can be configured with its own bound, so the module constant there would make the run's
    own record disagree
    with the run. Every figure the strategy
    reports comes off `self._max_attempts` for that reason.
    """
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    strategy = build_model_retry(
        "architect_design", ledger, max_attempts=4, initial_delay=0, max_delay=0
    )

    await _drive(strategy, B3_READ_TIMEOUT, 5)

    events = read_trace(ledger)
    retries = [e for e in events if e["phase"] == "retry"]
    assert len(retries) == 3, "4 attempts is 3 retries"
    assert {e["of"] for e in retries} == {4}, "not MODEL_RETRY_ATTEMPTS, which is 2"
    exhausted = [e for e in events if e["phase"] == PHASE_EXHAUSTED]
    assert exhausted[0]["of"] == 4
    assert exhausted[0]["attempts"] == 4, "clamped to the configured bound, never above it"


def test_a_bound_below_one_is_floored_at_the_strategy_too(tmp_path: Path) -> None:
    """Floored in two places on purpose: `config.py` for the configured path, and here for a caller
    that bypasses `Settings` entirely — which every test in this file does."""
    assert build_model_retry("developer", max_attempts=0)._max_attempts == 1
    assert build_model_retry("developer", max_attempts=-3)._max_attempts == 1
    assert build_model_retry("developer")._max_attempts == MODEL_RETRY_ATTEMPTS == 2


def test_every_role_is_built_with_its_own_configured_bound(tmp_path: Path) -> None:
    """The wiring, end to end: a per-role environment variable reaches that role's strategy.

    Asserted through `build_roles` rather than by reading `factory.py`, because the thing that breaks
    is a call site forgetting to pass it — which reading the constant would not catch.
    """
    from autonomous_agent.roles import factory
    from autonomous_agent.roles.factory import build_roles

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path),
            "ANTHROPIC_DEFAULT_OPUS_MODEL": "m",
            "AA_MODEL_RETRY_ATTEMPTS": "5",
            "AA_MODEL_RETRY_ATTEMPTS_ARCHITECT_DESIGN": "9",
        }
    )
    seen: dict[str, int] = {}
    real = factory.build_model_retry

    def spy(role: str, ledger: Any = None, **kwargs: Any) -> Any:
        seen[role] = int(kwargs.get("max_attempts", -1))
        return real(role, ledger, **kwargs)

    factory.build_model_retry = spy  # type: ignore[assignment]
    try:
        build_roles(settings, lorekeeper_tools=[], ledger=None, require_sandbox=False)
    finally:
        factory.build_model_retry = real  # type: ignore[assignment]

    assert seen["architect_design"] == 9, "the per-role variable reaches that role's strategy"
    assert seen["business"] == 5
    assert seen["developer"] == 5
    assert -1 not in seen.values(), "every call site passes the bound rather than inheriting it"

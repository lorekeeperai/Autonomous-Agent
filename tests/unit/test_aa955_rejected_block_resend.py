"""A request the model service rejects for a reasoning block of its history
is re-sent once without that block.

The refusal reads `messages.1.content.11: Invalid `signature` in `thinking` block` - the provider
counts the blocks of the whole tool loop from the first assistant message, so the path names the
reasoning block of the newest assistant message.
"""

from __future__ import annotations

import asyncio
import copy
from pathlib import Path
from typing import Any, cast

from botocore.exceptions import ClientError
from strands.hooks.events import AfterModelCallEvent

from autonomous_agent.config import Settings
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.roles.retry import (
    PHASE_EXHAUSTED,
    PHASE_RESEND,
    PHASE_RESEND_RESULT,
    RESEND_REASON,
    build_model_retry,
)

REFUSAL = (
    "An error occurred (ValidationException) when calling the ConverseStream operation: The model "
    "returned the following errors: messages.1.content.11: Invalid `signature` in `thinking` block. "
    "The block is bound to a different conversation. Remove the block, or set "
    '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block". The `thinking` block that '
    "preceded this one when it was created is missing from this request."
)


def _reasoning(text: str) -> dict[str, Any]:
    return {"reasoningContent": {"reasoningText": {"text": text, "signature": "sig-" + text}}}


def _tool_use(n: int) -> dict[str, Any]:
    return {"toolUse": {"toolUseId": f"tu_{n}", "name": "sandbox_shell", "input": {"command": "x"}}}


def _tool_result(n: int) -> dict[str, Any]:
    return {
        "toolResult": {"toolUseId": f"tu_{n}", "content": [{"text": "ok"}], "status": "success"}
    }


def _conversation() -> list[dict[str, Any]]:
    """The refused request's shape: block 11 counted from the first assistant message is the
    reasoning block of message 9."""
    return [
        {"role": "user", "content": [{"text": "measure the baseline"}]},
        {"role": "assistant", "content": [_reasoning("one"), {"text": "looking"}, _tool_use(1)]},
        {"role": "user", "content": [_tool_result(1)]},
        {"role": "assistant", "content": [_tool_use(2)]},
        {"role": "user", "content": [_tool_result(2)]},
        {"role": "assistant", "content": [_tool_use(3)]},
        {"role": "user", "content": [_tool_result(3)]},
        {"role": "assistant", "content": [_reasoning("seven"), _tool_use(4)]},
        {"role": "user", "content": [_tool_result(4)]},
        {"role": "assistant", "content": [_reasoning("nine"), _tool_use(5)]},
        {"role": "user", "content": [_tool_result(5)]},
    ]


class _Agent:
    def __init__(self, messages: list[dict[str, Any]]) -> None:
        self.system_prompt = "preflight prompt"
        self.messages = messages


def _refusal(text: str = REFUSAL, code: str = "ValidationException") -> ClientError:
    error = ClientError(
        {"Error": {"Code": code, "Message": text}, "ResponseMetadata": {"HTTPStatusCode": 400}},
        "ConverseStream",
    )
    error.args = (text,)
    return error


def _event(exc: Exception | None, agent: Any) -> AfterModelCallEvent:
    return AfterModelCallEvent(agent=cast(Any, agent), exception=exc)


def _strategy(tmp_path: Path, **kwargs: Any) -> tuple[Any, Any]:
    ledger = new_run(
        Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)}), "r1"
    )
    return build_model_retry("developer[test_preflight]", ledger, **kwargs), ledger


def _kinds(message: dict[str, Any]) -> list[str]:
    return [next(iter(block)) for block in message["content"]]


def _tool_blocks(messages: list[dict[str, Any]]) -> list[Any]:
    return [
        block
        for message in messages
        for block in message["content"]
        if "toolUse" in block or "toolResult" in block
    ]


async def test_a_rejected_reasoning_block_is_dropped_and_the_turn_resent_once(
    tmp_path: Path,
) -> None:
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    agent = _Agent(_conversation())

    first = _event(_refusal(), agent)
    await strategy._handle_after_model_call(first)

    assert first.retry is True, "the same turn is sent again, without the rejected block"
    assert _kinds(agent.messages[9]) == ["toolUse"], "the named reasoning block is gone"
    assert _kinds(agent.messages[1]) == ["reasoningContent", "text", "toolUse"]
    assert _kinds(agent.messages[7]) == ["reasoningContent", "toolUse"], "earlier blocks stay"
    resend = read_trace(ledger)[-1]
    assert (resend["node"], resend["phase"]) == ("model", PHASE_RESEND)
    assert resend["reason"] == RESEND_REASON == "rejected_block"
    assert resend["path"] == "messages.1.content.11"
    assert resend["block"] == "reasoningContent"
    assert resend["located"] == "messages.9.content.0"
    assert resend["dropped"] == 1

    # The re-sent turn succeeds: one result event, and a later call may be re-sent again.
    await strategy._handle_after_model_call(_event(None, agent))
    result = read_trace(ledger)[-1]
    assert (result["phase"], result["result"]) == (PHASE_RESEND_RESULT, "ok")
    agent.messages.extend(
        [
            {"role": "assistant", "content": [_reasoning("eleven"), _tool_use(6)]},
            {"role": "user", "content": [_tool_result(6)]},
        ]
    )
    again = _event(_refusal(REFUSAL.replace("content.11", "content.12")), agent)
    await strategy._handle_after_model_call(again)
    assert again.retry is True
    assert _kinds(agent.messages[11]) == ["toolUse"]


async def test_a_block_after_the_rejected_one_goes_with_it(tmp_path: Path) -> None:
    # What follows a removed block was created with it before it: it is dropped in the same step.
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    agent = _Agent(_conversation())
    event = _event(_refusal(REFUSAL.replace("content.11", "content.8")), agent)
    await strategy._handle_after_model_call(event)
    assert event.retry is True
    assert _kinds(agent.messages[7]) == ["toolUse"]
    assert _kinds(agent.messages[9]) == ["toolUse"]
    assert _kinds(agent.messages[1]) == ["reasoningContent", "text", "toolUse"]
    assert read_trace(ledger)[-1]["dropped"] == 2


async def test_a_second_rejection_fails_as_before(tmp_path: Path) -> None:
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    agent = _Agent(_conversation())
    await strategy._handle_after_model_call(_event(_refusal(), agent))

    second = _event(_refusal(REFUSAL.replace("content.11", "content.8")), agent)
    await strategy._handle_after_model_call(second)

    assert second.retry is False, "one re-send per call: the second rejection is the failure"
    assert _kinds(agent.messages[7]) == ["reasoningContent", "toolUse"], "nothing more is dropped"
    phases = [e["phase"] for e in read_trace(ledger) if e.get("node") == "model"]
    assert phases == [PHASE_RESEND, PHASE_RESEND_RESULT, PHASE_EXHAUSTED]
    result = next(e for e in read_trace(ledger) if e.get("phase") == PHASE_RESEND_RESULT)
    assert result["result"] == "failed"
    assert "ValidationException" in result["error"]
    assert read_trace(ledger)[-1]["classification"] == "clear"


async def test_a_tool_block_is_never_dropped(tmp_path: Path) -> None:
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    for path in ("messages.1.content.2", "messages.1.content.3", "messages.9.content.1"):
        agent = _Agent(_conversation())
        before = copy.deepcopy(_tool_blocks(agent.messages))
        event = _event(_refusal(REFUSAL.replace("messages.1.content.11", path)), agent)
        await strategy._handle_after_model_call(event)
        assert _tool_blocks(agent.messages) == before, path
        strategy._reset_retry_state()
    # A refusal that names a tool block and says nothing of a reasoning block: no re-send at all.
    agent = _Agent(_conversation())
    kept = copy.deepcopy(agent.messages)
    resends = len([e for e in read_trace(ledger) if e.get("phase") == PHASE_RESEND])
    text = "messages.3.content.0: `tool_use` input does not match the tool's schema"
    event = _event(_refusal(text), agent)
    await strategy._handle_after_model_call(event)
    assert event.retry is False
    assert agent.messages == kept
    assert len([e for e in read_trace(ledger) if e.get("phase") == PHASE_RESEND]) == resends


async def test_other_validation_errors_are_not_resent(tmp_path: Path) -> None:
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    for text, code in (
        (
            'tool_choice: type "tool" and "any" are not supported for this model',
            "ValidationException",
        ),
        ("messages.4.content.0: text content blocks must be non-empty", "ValidationException"),
        ("Invalid `signature` in `thinking` block", "AccessDeniedException"),
        ("Input is too long for requested model.", "ValidationException"),
    ):
        agent = _Agent(_conversation())
        kept = copy.deepcopy(agent.messages)
        event = _event(_refusal(text, code), agent)
        await strategy._handle_after_model_call(event)
        assert event.retry is False, text
        assert agent.messages == kept, text
        strategy._reset_retry_state()
    assert not [e for e in read_trace(ledger) if e.get("phase") == PHASE_RESEND]


async def test_the_resend_is_outside_the_transient_budget_and_leaves_events(
    tmp_path: Path,
) -> None:
    # A ladder that would sleep for an hour: the re-send neither waits nor spends an attempt.
    strategy, ledger = _strategy(tmp_path, initial_delay=3600, max_delay=3600)
    agent = _Agent(_conversation())
    event = _event(_refusal(), agent)
    await asyncio.wait_for(strategy._handle_after_model_call(event), timeout=5)

    assert event.retry is True
    assert strategy._current_attempt == 0, "no attempt of the ladder is spent"
    assert strategy._fixes_applied == 0, "the orphan repair's budget is its own"
    assert "model_retries" not in ledger or not ledger["model_retries"]
    events = [e for e in read_trace(ledger) if e.get("node") == "model"]
    assert [e["phase"] for e in events] == [PHASE_RESEND]
    assert events[0]["role"] == "developer[test_preflight]"
    assert "Invalid `signature`" in events[0]["error"]


async def test_an_unlocated_block_drops_every_reasoning_block(tmp_path: Path) -> None:
    # The refusal is the reasoning one and its path reaches no reasoning block here: the form the
    # provider's documentation names for a changed prefix - no reasoning block is replayed.
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    agent = _Agent(_conversation())
    tools = copy.deepcopy(_tool_blocks(agent.messages))
    event = _event(_refusal(REFUSAL.replace("content.11", "content.40")), agent)
    await strategy._handle_after_model_call(event)
    assert event.retry is True
    assert all("reasoningContent" not in _kinds(m) for m in agent.messages)
    assert _tool_blocks(agent.messages) == tools
    resend = read_trace(ledger)[-1]
    assert (resend["located"], resend["dropped"]) == ("unresolved", 3)


async def test_a_conversation_without_reasoning_is_not_resent(tmp_path: Path) -> None:
    strategy, ledger = _strategy(tmp_path, initial_delay=0, max_delay=0)
    agent = _Agent([m for m in _conversation() if "reasoningContent" not in _kinds(m)][:1])
    event = _event(_refusal(), agent)
    await strategy._handle_after_model_call(event)
    assert event.retry is False
    assert read_trace(ledger)[-1]["phase"] == PHASE_EXHAUSTED

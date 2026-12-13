"""A forced output request replays no reasoning.

When a structured-output invocation ends a turn without its output tool, the SDK re-sends with
only the output tool offered (`roles/model.py`). The provider binds a reasoning block to
the tools list it was created with, so that request - the same conversation, a different tools
list - is refused (`Invalid signature in thinking block ... The tools list differs from the one
this block was created with`) when it replays one. The request the model class sends in that mode
carries no reasoning block; the conversation is left as it is. These drive the product's model
class under a real `Agent`, with the provider's stream replaced by a script.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import pytest
from pydantic import BaseModel, Field
from strands import Agent, tool
from strands.models import BedrockModel

from autonomous_agent.conversation import REASONING_OMITTED
from autonomous_agent.roles.model import CompatibleBedrockModel, without_bound_reasoning

REFUSAL = "Invalid signature in thinking block. The tools list differs from the one this block was created with"

USAGE = {
    "metadata": {
        "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
        "metrics": {"latencyMs": 1},
    }
}


class Verdict(BaseModel):
    """A synthetic answer."""

    word: str = Field(description="One word.")


@tool
def look_up(name: str) -> str:
    """Look a synthetic name up."""
    return f"{name}: found"


def _prose_with_reasoning() -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"reasoningContent": {"text": "weighing it"}}}},
        {"contentBlockDelta": {"delta": {"reasoningContent": {"signature": "sig-1"}}}},
        {"contentBlockStop": {}},
        {"contentBlockDelta": {"delta": {"text": "The answer is yes."}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "end_turn"}},
        USAGE,
    ]


def _answer() -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": "use-1", "name": "Verdict"}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps({"word": "yes"})}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
        USAGE,
    ]


def _has_reasoning(messages: Any) -> bool:
    return "reasoningContent" in json.dumps(messages)


def _provider(seen: list[dict[str, Any]]) -> Any:
    """`BedrockModel.stream`, scripted: prose first, then the answer - and the provider's refusal
    of a request that replays reasoning under a tools list other than the first request's."""

    async def stream(
        self: Any,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: Any = None,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        names = sorted(spec["name"] for spec in tool_specs or [])
        seen.append({"messages": copy.deepcopy(messages), "tools": names})
        if names != seen[0]["tools"] and _has_reasoning(messages):
            raise RuntimeError(REFUSAL)
        for chunk in _prose_with_reasoning() if len(seen) == 1 else _answer():
            yield chunk

    return stream


def _model() -> CompatibleBedrockModel:
    return CompatibleBedrockModel(
        model_id="us.anthropic.claude-fable-5-2", region_name="us-east-1", max_tokens=1_000
    )


def test_the_forced_request_of_a_real_loop_carries_no_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(BedrockModel, "stream", _provider(seen))
    agent = Agent(model=_model(), tools=[look_up], callback_handler=None)
    result = asyncio.run(agent.invoke_async("Decide.", structured_output_model=Verdict))
    assert result.structured_output == Verdict(word="yes")
    first, forced = seen
    # The SDK's contract the rule leans on: the forced request offers the output tool alone.
    assert first["tools"] == ["Verdict", "look_up"] and forced["tools"] == ["Verdict"]
    assert not _has_reasoning(forced["messages"])
    assert "The answer is yes." in json.dumps(forced["messages"]), "the prose is still there"
    # The conversation itself keeps what the model wrote.
    assert _has_reasoning(agent.messages)


def test_the_plain_parent_meets_the_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """The same script reached without the rule meets the provider's refusal."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(BedrockModel, "stream", _provider(seen))
    monkeypatch.setattr(
        "autonomous_agent.roles.model.without_bound_reasoning", lambda messages: messages
    )
    agent = Agent(model=_model(), tools=[look_up], callback_handler=None)
    with pytest.raises(Exception, match="tools list differs"):
        asyncio.run(agent.invoke_async("Decide.", structured_output_model=Verdict))


def test_an_ordinary_request_is_sent_as_given(monkeypatch: pytest.MonkeyPatch) -> None:
    handed: list[Any] = []

    async def stream(self: Any, messages: Any, *args: Any, **kwargs: Any) -> Any:
        handed.append(messages)
        yield {"messageStop": {"stopReason": "end_turn"}}

    monkeypatch.setattr(BedrockModel, "stream", stream)
    messages = [
        {"role": "user", "content": [{"text": "Decide."}]},
        {"role": "assistant", "content": [{"reasoningContent": {"reasoningText": {"text": "x"}}}]},
    ]
    held = copy.deepcopy(messages)

    async def drain(choice: Any) -> None:
        async for _ in _model().stream(messages, [], None, tool_choice=choice):
            pass

    asyncio.run(drain(None))
    asyncio.run(drain({"auto": {}}))
    assert handed[0] is messages and handed[1] is messages
    asyncio.run(drain({"any": {}}))
    assert handed[2] is not messages and not _has_reasoning(handed[2])
    assert handed[2][1]["content"] == [{"text": REASONING_OMITTED}], "the roles still alternate"
    assert messages == held, "the caller's conversation is not rewritten"


def test_the_rule_never_raises_and_copies_only_what_it_changes() -> None:
    plain = [{"role": "user", "content": [{"text": "a"}]}]
    assert without_bound_reasoning(plain) is plain
    assert without_bound_reasoning("not a conversation") == "not a conversation"
    assert without_bound_reasoning(None) is None

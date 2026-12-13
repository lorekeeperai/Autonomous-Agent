"""The Architect's scope / shape re-ask reaches the provider.

The provider refuses a request that replays a reasoning block whose conversation prefix is gone
(`Invalid signature in thinking block. The block is bound to a different conversation`).
`Agent._run_loop` ends every invocation with `conversation_manager.apply_management`, and the
default manager (a 40-message sliding window) cuts the sketch's conversation at its end; after a
*refused* re-ask it finds the re-ask prompt - the first plain user message - and cuts everything
before it. These tests drive a real `strands.Agent` with the default manager over a scripted
provider, so the conversation has the shape the SDK really leaves.
"""

from __future__ import annotations

import copy
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel
from strands import Agent

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    BINDING_BETA,
    DESIGN_SEGMENTS,
    DesignSketch,
    _reask,
    _whole_conversation,
    author_in_segments,
    new_attempt,
)
from autonomous_agent.shape import SHAPE

# The decision that cites its component - a bare `kept` is asked once more.
from tests.unit.test_aa640_scope_second_refusal import KEPT_BY_ID, REUSED, STASH, _sketch
from tests.unit.test_history import RecordingModel
from tests.unit.test_segments import StubAgent, _story_details
from tests.unit.test_shape_reask_and_truncation import _deep, _shallow
from tests.unit.test_task_gate import _ledger

REFUSAL = (
    "An error occurred (ValidationException) when calling the ConverseStream operation: "
    "messages.1.content.4: Invalid `signature` in `thinking` block. The block is bound to a "
    "different conversation. Remove the block, or set "
    '`thinking.block_binding.prefix_mismatch_behavior` to "drop_block".'
)
THINKING = {"thinking": {"type": "adaptive", "display": "summarized"}}


class Answer(BaseModel):
    """The output model of the scripted turns."""

    answer: str


def _reasoning_blocks(messages: Any) -> int:
    return sum(1 for m in messages for b in m["content"] if "reasoningContent" in b)


class BindingModel(RecordingModel):
    """A scripted provider that refuses a request replaying a reasoning block unless the request
    carries the provider's remedy, and records the additional request fields of every call."""

    def __init__(self, turns: int, *, fields: dict[str, Any] | None = None, binds: bool = True):
        step = {"tool_uses": [{"id": "out", "name": "Answer", "input": {"answer": "a"}}]}
        super().__init__([{**step, "stop": "tool_use"} for _ in range(turns)])
        self.config: dict[str, Any] = {"model_id": "recording-fake"}
        if fields is not None:
            self.config["additional_request_fields"] = fields
        self.binds = binds
        self.sent_fields: list[Any] = []
        self.refused = 0

    def get_config(self) -> dict[str, Any]:
        return self.config

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    async def stream(  # type: ignore[override]
        self, messages: Any, tool_specs: Any = None, system_prompt: str | None = None, **kw: Any
    ) -> AsyncIterable[dict[str, Any]]:
        fields = copy.deepcopy(self.config.get("additional_request_fields"))
        thinking = (fields or {}).get("thinking") or {}
        remedy = thinking.get("block_binding") == {"prefix_mismatch_behavior": "drop_block"}
        if self.binds and _reasoning_blocks(messages) and not remedy:
            self.sent_fields.append(fields)
            self.calls.append({"messages": copy.deepcopy(messages), "refused": True})
            self.refused += 1
            raise ValueError(REFUSAL)
        self.sent_fields.append(fields)
        async for chunk in super().stream(messages, tool_specs, system_prompt, **kw):
            yield chunk


def _researched(cycles: int) -> list[dict[str, Any]]:
    """The conversation a sketch leaves: the task, then `cycles` tool turns that each open with a
    reasoning block - one of them redacted, as the SDK stores it."""
    out: list[dict[str, Any]] = [{"role": "user", "content": [{"text": "the task"}]}]
    for i in range(cycles):
        reasoning: dict[str, Any] = (
            {"redactedContent": b"opaque"}
            if i == cycles - 2
            else {"reasoningText": {"text": f"thought {i}", "signature": f"sig-{i}"}}
        )
        out.append(
            {
                "role": "assistant",
                "content": [
                    {"reasoningContent": reasoning},
                    {"toolUse": {"toolUseId": f"u{i}", "name": "lookup", "input": {}}},
                ],
            }
        )
        out.append(
            {
                "role": "user",
                "content": [
                    {
                        "toolResult": {
                            "toolUseId": f"u{i}",
                            "status": "success",
                            "content": [{"text": "found"}],
                        }
                    }
                ],
            }
        )
    return out


def _trimmed_agent(model: BindingModel) -> Agent:
    """A real Agent whose conversation the default manager trimmed when the sketch ended."""
    agent = Agent(model=model, messages=_researched(30), callback_handler=None)
    agent.conversation_manager.apply_management(agent)
    assert agent.messages[0]["role"] == "assistant", "the task and the oldest turns are gone"
    assert agent.conversation_manager.removed_message_count > 0
    return agent


async def test_a_refused_reask_of_a_trimmed_conversation_is_repeated_without_any_reasoning() -> (
    None
):
    model = BindingModel(turns=1)
    agent = _trimmed_agent(model)
    held = len(agent.messages)
    bound = _reasoning_blocks(agent.messages)
    assert bound > 1
    attempt = new_attempt()
    result = await _reask(agent, "the re-ask", Answer, {}, attempt)
    assert isinstance(result.structured_output, Answer)
    assert model.refused == 1 and len(model.calls) == 2, "refused once, sent once more"
    assert attempt == {"retried": True, "reasoning_dropped": bound}
    retried = model.calls[1]["messages"]
    # Every reasoning block is gone - the redacted one too - and nothing else: the whole trimmed
    # conversation is there, each tool use with its result, and the prompt once.
    assert _reasoning_blocks(retried) == 0
    assert len(retried) == held + 1
    assert [b for m in retried for b in m["content"] if b.get("text") == "the re-ask"] == [
        {"text": "the re-ask"}
    ]
    uses = [b["toolUse"]["toolUseId"] for m in retried for b in m["content"] if "toolUse" in b]
    results = [
        b["toolResult"]["toolUseId"] for m in retried for b in m["content"] if "toolResult" in b
    ]
    assert uses == results and len(uses) == held // 2


async def test_a_second_refusal_is_raised_and_recorded() -> None:
    class Twice(BindingModel):
        async def stream(self, messages: Any, *a: Any, **kw: Any) -> AsyncIterable[dict[str, Any]]:  # type: ignore[override]
            if self.refused == 1:
                self.refused += 1
                raise RuntimeError("the provider said no again")
            async for chunk in super().stream(messages, *a, **kw):
                yield chunk

    agent = _trimmed_agent(Twice(turns=1))
    attempt = new_attempt()
    with pytest.raises(ValueError, match="thinking"):
        await _reask(agent, "the re-ask", Answer, {}, attempt)
    assert attempt["retried"] is True and attempt["reasoning_dropped"] > 0
    assert "the provider said no again" in attempt["retry_error"]


async def test_the_reask_of_a_trimmed_conversation_carries_the_providers_remedy() -> None:
    model = BindingModel(turns=1, fields=copy.deepcopy(THINKING))
    agent = _trimmed_agent(model)
    attempt = new_attempt()
    await _reask(agent, "the re-ask", Answer, {}, attempt)
    assert model.refused == 0 and attempt == {"retried": False, "reasoning_dropped": 0}
    [sent] = model.sent_fields
    assert sent == {
        "thinking": {
            "type": "adaptive",
            "display": "summarized",
            "block_binding": {"prefix_mismatch_behavior": "drop_block"},
        },
        "anthropic_beta": [BINDING_BETA],
    }
    assert BINDING_BETA == "thinking-binding-controls-2026-08-01"
    # Scoped to the call: the model is as it was. The request kept its reasoning for the provider
    # to drop.
    assert model.config["additional_request_fields"] == THINKING
    assert _reasoning_blocks(model.calls[0]["messages"]) > 0


async def test_a_provider_that_refuses_the_remedy_is_asked_once_more_without_it() -> None:
    class NoBeta(BindingModel):
        async def stream(self, messages: Any, *a: Any, **kw: Any) -> AsyncIterable[dict[str, Any]]:  # type: ignore[override]
            fields = self.config.get("additional_request_fields") or {}
            if "anthropic_beta" in fields:
                self.sent_fields.append(copy.deepcopy(fields))
                self.refused += 1
                raise ValueError("invalid beta flag")
            async for chunk in super().stream(messages, *a, **kw):
                yield chunk

    model = NoBeta(turns=1, fields=copy.deepcopy(THINKING))
    agent = _trimmed_agent(model)
    attempt = new_attempt()
    await _reask(agent, "the re-ask", Answer, {}, attempt)
    assert attempt["retried"] is True and attempt["reasoning_dropped"] > 0
    assert model.sent_fields[-1] == THINKING, "the repeated call carries no remedy"


async def test_a_whole_conversation_carries_no_remedy_and_keeps_its_reasoning() -> None:
    model = BindingModel(turns=1, fields=copy.deepcopy(THINKING), binds=False)
    agent = Agent(model=model, messages=_researched(5), callback_handler=None)
    attempt = new_attempt()
    await _reask(agent, "the re-ask", Answer, {}, attempt)
    assert model.sent_fields == [THINKING]
    assert _reasoning_blocks(model.calls[0]["messages"]) == 5
    assert attempt == {"retried": False, "reasoning_dropped": 0}


async def test_the_conversation_is_whole_until_the_sketch_and_its_reasks_are_over() -> None:
    # The default manager trims at the end of every invocation. Held off, the turn after the
    # sketch replays the conversation as the provider returned it - nothing to refuse.
    model = BindingModel(turns=2, binds=False)
    agent = Agent(model=model, messages=_researched(30)[:-2], callback_handler=None)
    manager = agent.conversation_manager
    with _whole_conversation(agent):
        await agent.invoke_async(
            [{"toolResult": {"toolUseId": "u29", "status": "success", "content": []}}],
            structured_output_model=Answer,
        )
        assert agent.messages[0]["content"] == [{"text": "the task"}]
        await _reask(agent, "the re-ask", Answer, {}, new_attempt())
        sent = model.calls[1]["messages"]
        assert sent[0]["content"] == [{"text": "the task"}] and len(sent) > 60
        assert manager.removed_message_count == 0
    # Afterwards the manager is the agent's again and has run once.
    assert agent.conversation_manager is manager
    assert manager.removed_message_count > 0 and len(agent.messages) <= 40


class _TrimmingStub(StubAgent):
    """A stub that ends every invocation the way `Agent._run_loop` does - also a failed one - with
    a manager that cuts at the newest plain user message."""

    def __init__(self, answers: list[Any], **kwargs: Any) -> None:
        super().__init__(answers, **kwargs)
        self.trims = 0
        stub = self

        class Manager:
            removed_message_count = 0

            def apply_management(self, agent: Any, **kw: Any) -> None:
                stub.trims += 1
                del agent.messages[:-1]

        self.conversation_manager: Any = Manager()

    async def invoke_async(self, prompt: Any = None, **kwargs: Any) -> Any:
        try:
            return await super().invoke_async(prompt, **kwargs)
        finally:
            self.conversation_manager.apply_management(self)


async def test_author_in_segments_holds_the_trim_off_across_the_sketch_and_the_reask(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    agent = _TrimmingStub([same, decided, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    reask = agent.calls[1]
    assert reask.output_model is DesignSketch
    assert reask.history[0]["content"] == [{"text": "brief"}], "the re-ask sees the whole sketch"
    assert agent.trims >= 1, "and the manager ran once the sketch was settled"


def _events(ledger: Any, phase: str) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == ARCHITECT_NODE and e.get("phase") == phase
    ]


class _Refusing(StubAgent):
    """A stub whose calls numbered in `refuses` fail with the provider's refusal, the conversation
    holding one reasoning block."""

    def __init__(self, answers: list[Any], *, refuses: set[int], error: str = REFUSAL) -> None:
        super().__init__(answers)
        self.refuses, self.error, self.asked = refuses, error, 0

    async def invoke_async(self, prompt: Any = None, **kwargs: Any) -> Any:
        self.asked += 1
        if self.asked in self.refuses:
            self.messages.append({"role": "user", "content": [{"text": str(prompt)}]})
            raise ValueError(self.error)
        result = await super().invoke_async(prompt, **kwargs)
        if self.asked == 1:
            self.messages[-1]["content"].insert(
                0, {"reasoningContent": {"reasoningText": {"text": "t", "signature": "s"}}}
            )
        return result


async def test_the_event_says_the_reask_was_repeated_and_what_was_dropped(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    agent = _Refusing([same, decided, _story_details("S1")], refuses={2})
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    [event] = _events(led, SCOPE_REASK_PHASE)
    assert event["taken"] is True
    assert event["retried"] is True and event["reasoning_dropped"] == 1
    assert "retry_error" not in event and "error" not in event


async def test_the_event_carries_the_second_error_when_the_repeat_failed(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    # The surfaces the failed re-ask never put are asked about once more (`round: 3`), so the
    # stub answers one further sketch - the same one.
    agent = _Refusing([same, same, _story_details("S1")], refuses={2, 3})
    made = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert made.scope_decisions == [], "the first sketch is kept"
    event, extra = _events(led, SCOPE_REASK_PHASE)
    assert extra["round"] == 3 and extra["taken"] is True
    assert event["taken"] is False and event["retried"] is True
    assert event["reasoning_dropped"] == 1
    assert "thinking" in event["error"] and "thinking" in event["retry_error"]


async def test_another_failure_keeps_the_first_sketch_and_says_it_was_not_repeated(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    # The failed re-ask itself is not repeated; what it never put is asked once (`round: 3`).
    agent = _Refusing([same, same, _story_details("S1")], refuses={2}, error="throttled")
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    # + the one follow-up ask for the surface left without a story.
    assert (
        agent.asked == 5
    ), "the sketch, the failed re-ask, the extra ask, the follow-up, the detail"
    event, extra = _events(led, SCOPE_REASK_PHASE)
    assert extra["round"] == 3
    assert event["taken"] is False and "throttled" in event["error"]
    assert event["retried"] is False and event["reasoning_dropped"] == 0
    assert "retry_error" not in event


async def test_an_accepted_reask_records_that_nothing_was_repeated(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    agent = _Refusing([same, decided, _story_details("S1")], refuses=set())
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    [event] = _events(led, SCOPE_REASK_PHASE)
    assert event["taken"] is True
    assert event["retried"] is False and event["reasoning_dropped"] == 0


async def test_the_refusal_of_the_second_sketch_records_its_own_attempt(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    agent = _Refusing([same, same, same, _story_details("S1")], refuses={3})
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    first, second = _events(led, SCOPE_REASK_PHASE)
    assert first["round"] == 1 and first["retried"] is False
    assert second["round"] == 2 and second["taken"] is True
    assert second["retried"] is True and second["reasoning_dropped"] == 1


async def test_the_shape_reask_shares_the_path_and_the_record(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    agent = _Refusing([_deep(), _shallow(), _story_details("S1", "S2", "S3", "S4")], refuses={2})
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=4, ledger=led)
    second = [e for e in _events(led, SHAPE) if e["round"] == 2]
    assert len(second) == 1 and second[0]["taken"] is True
    assert second[0]["retried"] is True and second[0]["reasoning_dropped"] == 1

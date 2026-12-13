"""Every role's re-ask runs on the conversation as it was returned.

`Agent._run_loop` ends every invocation with `conversation_manager.apply_management`, and the SDK's
default manager (a 40-message sliding window) then trims the conversation in place - so a second
invocation on the same Agent runs on a tail without the task. These tests drive a real
`strands.Agent` over a scripted provider: the control shows the trim the default manager does, the
rest assert that an Agent built with `whole_conversation()` keeps its conversation between
invocations, still reduces on a real overflow, and that every role Agent of `roles/factory.py` is
built with it. The second half asserts that tool-result clearing drops the reasoning blocks it
invalidates and counts them on its event.
"""

from __future__ import annotations

import ast
import copy
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

from strands import Agent
from strands.types.exceptions import ContextWindowOverflowException

from autonomous_agent import context_window
from autonomous_agent.context_window import ContextWindow, clear_old_tool_results
from autonomous_agent.conversation import (
    REASONING_OMITTED,
    WholeConversationManager,
    drop_reasoning,
    whole_conversation,
)
from autonomous_agent.roles import factory
from tests.unit.test_context_window import _after, _before, _cleared_events, _ledger, _usage
from tests.unit.test_history import RecordingModel

TASK = "the task"


def _reasoning(i: int) -> dict[str, Any]:
    return {"reasoningContent": {"reasoningText": {"text": f"thought {i}", "signature": f"s{i}"}}}


def _worked(cycles: int, *, chars: int = 5) -> list[dict[str, Any]]:
    """The conversation one invocation leaves: the task, then `cycles` tool turns that each open with
    a reasoning block, then the answer."""
    out: list[dict[str, Any]] = [{"role": "user", "content": [{"text": TASK}]}]
    for i in range(cycles):
        out.append(
            {
                "role": "assistant",
                "content": [
                    _reasoning(i),
                    {"toolUse": {"toolUseId": f"u{i}", "name": "run", "input": {"n": i}}},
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
                            "content": [{"text": "x" * chars}],
                        }
                    }
                ],
            }
        )
    out.append({"role": "assistant", "content": [_reasoning(cycles), {"text": "answer"}]})
    return out


def _reasoning_blocks(messages: Any) -> int:
    return sum(1 for m in messages for b in m["content"] if "reasoningContent" in b)


def _text_turns(n: int) -> list[dict[str, Any]]:
    return [{"text": f"reply {i}", "stop": "end_turn"} for i in range(n)]


def test_control_the_default_manager_trims_at_the_end_of_an_invocation() -> None:
    """The premise, on the pinned SDK: after one more invocation the task is gone."""
    model = RecordingModel(_text_turns(1))
    agent = Agent(model=model, messages=_worked(30), callback_handler=None)
    agent("a re-ask")
    assert len(agent.messages) <= 40
    assert agent.messages[0]["content"] != [{"text": TASK}]


def test_a_second_invocation_sees_the_conversation_the_first_one_left() -> None:
    model = RecordingModel(_text_turns(2))
    held = _worked(30)
    agent = Agent(
        model=model,
        messages=copy.deepcopy(held),
        callback_handler=None,
        conversation_manager=whole_conversation(),
    )
    agent("a re-ask")
    agent("a second re-ask")
    # Nothing was removed or edited: the first invocation's messages are a prefix of the history,
    # and the second re-ask's request replayed all of it, reasoning blocks included.
    # (The SDK adds a `tracking_id` beside role and content; those two are what the provider sees.)
    left = [{"role": m["role"], "content": m["content"]} for m in agent.messages]
    assert left[: len(held)] == held
    assert len(agent.messages) == len(held) + 4
    sent = model.calls[-1]["messages"]
    assert sent[0]["content"] == [{"text": TASK}]
    assert _reasoning_blocks(sent) == 31
    assert agent.conversation_manager.removed_message_count == 0


def test_each_agent_gets_its_own_manager() -> None:
    first, second = whole_conversation(), whole_conversation()
    assert first is not second
    assert isinstance(first, WholeConversationManager)


class OverflowOnce(RecordingModel):
    """A scripted provider whose first call overflows the context window."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        super().__init__(script)
        self.overflowed = False

    async def stream(  # type: ignore[override]
        self, messages: Any, tool_specs: Any = None, system_prompt: str | None = None, **kw: Any
    ) -> AsyncIterable[dict[str, Any]]:
        if not self.overflowed:
            self.overflowed = True
            raise ContextWindowOverflowException("too long")
        async for chunk in super().stream(messages, tool_specs, system_prompt, **kw):
            yield chunk


def test_a_real_overflow_is_still_reduced_and_drops_the_reasoning_it_invalidates() -> None:
    model = OverflowOnce(_text_turns(1))
    held = _worked(30, chars=5_000)
    agent = Agent(
        model=model,
        messages=copy.deepcopy(held),
        callback_handler=None,
        conversation_manager=whole_conversation(),
    )
    agent("go on")
    sent = model.calls[-1]["messages"]
    # The SDK's own reduction ran (the oldest tool result was truncated) ...
    assert len(str(sent)) < len(str(held))
    # ... and no reasoning block is replayed after the edit; roles still alternate.
    assert _reasoning_blocks(sent) == 0
    assert agent.conversation_manager.reasoning_dropped == 31
    assert [m["role"] for m in sent[:3]] == ["user", "assistant", "user"]


def test_drop_reasoning_keeps_a_block_in_a_message_it_empties_and_never_raises() -> None:
    messages: list[Any] = [
        {"role": "user", "content": [{"text": "t"}]},
        {"role": "assistant", "content": [_reasoning(0)]},
        {"role": "assistant", "content": [_reasoning(1), {"text": "kept"}]},
        "not a message",
        {"role": "assistant", "content": "not a list"},
    ]
    assert drop_reasoning(messages, start=2) == 1
    assert messages[1]["content"] == [_reasoning(0)]
    assert messages[2]["content"] == [{"text": "kept"}]
    assert drop_reasoning(messages) == 1
    assert messages[1]["content"] == [{"text": REASONING_OMITTED}]
    assert drop_reasoning(None) == 0
    assert drop_reasoning(messages) == 0


def test_every_role_agent_of_the_factory_is_built_with_the_manager() -> None:
    """One place: where the Agent is constructed. An `Agent(...)` built without it fails here."""
    tree = ast.parse(Path(factory.__file__).read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "Agent"
    ]
    assert len(calls) >= 5
    for call in calls:
        (manager,) = [k.value for k in call.keywords if k.arg == "conversation_manager"] or [None]
        assert manager is not None, f"factory.py:{call.lineno} builds an Agent without it"
        assert isinstance(manager, ast.Call) and isinstance(manager.func, ast.Name)
        assert manager.func.id == "whole_conversation", f"factory.py:{call.lineno}"
    assert factory.whole_conversation is whole_conversation


# --- Tool-result clearing drops the reasoning blocks it invalidates ---------------------------------


def test_clearing_drops_the_reasoning_blocks_after_the_first_message_it_edits() -> None:
    messages = _worked(6, chars=400)
    before = copy.deepcopy(messages)
    report = clear_old_tool_results(messages, keep_turns=2)
    # 7 assistant turns; the last two are kept, so the results of u0..u4 are old and cleared. The
    # first edited message is index 2 (the result of u0).
    assert report.results == 5
    assert messages[:2] == before[:2], "what precedes the first edit is untouched"
    assert "reasoningContent" in messages[1]["content"][0]
    for message in messages[3:]:
        assert not any("reasoningContent" in b for b in message["content"])
    assert report.reasoning_dropped == 6
    assert report.as_dict()["reasoning_dropped"] == 6
    # Tool uses and results keep their ids and places.
    assert [b for m in messages for b in m["content"] if "toolUse" in b] == [
        b for m in before for b in m["content"] if "toolUse" in b
    ]


def test_a_pass_that_clears_nothing_drops_nothing() -> None:
    messages = _worked(6, chars=400)
    before = copy.deepcopy(messages)
    report = clear_old_tool_results(messages, keep_turns=50)
    assert (report.results, report.reasoning_dropped) == (0, 0)
    assert messages == before
    # A second pass over a cleared history edits nothing, so it drops nothing either.
    clear_old_tool_results(messages, keep_turns=2)
    again = copy.deepcopy(messages)
    assert clear_old_tool_results(messages, keep_turns=2).reasoning_dropped == 0
    assert messages == again


def test_the_cleared_event_counts_the_reasoning_dropped(tmp_path: Any) -> None:
    ledger = _ledger(tmp_path)
    window = ContextWindow("developer[S1]", ledger, clear_at=100, keep_turns=2)
    messages = _worked(6, chars=400)
    window._after_model_call(_after(_usage(200)))
    window._before_model_call(_before(messages))
    (event,) = _cleared_events(ledger)
    assert event["results"] == 5
    assert event["reasoning_dropped"] == 6
    assert _reasoning_blocks(messages) == 1
    assert context_window.EMPTY_REPORT.reasoning_dropped == 0

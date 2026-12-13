"""The description cap is answered inside the conversation.

Inside a design segment a large overage is not refused in the segment's conversation - the answer
loads and the description is asked for again in a conversation of its own, where this mechanism
refuses a rewrite still over the cap once.

`authoring.AuthoredStory.description` is capped at 2,400 on `nodes/segments.StoryDetails`, the detail
call's output model. The refusal happens inside the SDK, not in this product's code: Strands'
`StructuredOutputTool.stream` turns the `ValidationError` into a tool result of `status: error` naming
the field and the cap, the event loop hands it back to the model as any tool result, and the model
answers again in the same conversation. None of the segment engine's three re-ask paths
(`MaxTokensReachedException`, `StructuredOutputException`, `MissingStructuredOutput`) is involved, so the
cost of one over-cap answer is exactly one extra model call for that batch and no `segment`/`retried`
event.

That claim cannot be made with `tests/unit/test_segments.py`'s `StubAgent`, which answers with a ready
instance and never validates anything. It is made here the way `tests/unit/test_history.py` makes its
claims: a scripted **provider** (`ScriptedModel`, the only stand-in) streams canned Bedrock chunks
through a **real** `strands.Agent` wired with the product's `RoleActivityRecorder`, so the
`StructuredOutputTool` the SDK injects validates each `toolUse` and the trace carries the real
`model`/`call` events. The engine is the product's `author_in_segments`.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Any

from strands import Agent
from strands.models.model import Model

from autonomous_agent.activity import RoleActivityRecorder
from autonomous_agent.authoring import DESCRIPTION_MAX_CHARS, DESCRIPTION_OVERAGE_ACCEPTED_CHARS
from autonomous_agent.contracts import Design
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SEGMENT_DONE,
    author_in_segments,
)
from tests.unit.test_segments import _segment_events, design_sketch, story
from tests.unit.test_task_gate import _ledger

#: The cap's error as `StructuredOutputTool.stream` words it: the validator's own refusal - the
#: length sent, the cap, the overage - not pydantic's `max_length` message; on the lone rewrite's
#: one field, in the lone conversation.
CAP_ERROR = (
    "Field 'description': Value error, this description is "
    f"{DESCRIPTION_MAX_CHARS + 1:,} characters; the cap is {DESCRIPTION_MAX_CHARS:,} characters; "
    "it is 1 character over"
)


class ScriptedModel(Model):
    """A provider that answers each model call with one scripted `toolUse` and records the request.

    `calls` holds, per model call, the deep-copied `messages` and the declared tool names - what a real
    provider would have received. The chunk shapes are `test_history._chunks`', trimmed to the one
    shape needed here: a single `toolUse` block under a `tool_use` stop reason, so the SDK dispatches
    the tool (the injected `StructuredOutputTool` for the forced model's name).
    """

    def __init__(self, script: list[tuple[str, dict[str, Any]]]) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted-fake", "max_tokens": 64_000}

    def update_config(self, **model_config: Any) -> None:
        return None

    async def structured_output(  # type: ignore[override]
        self, output_model: Any, prompt: Any, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncIterable[dict[str, Any]]:
        raise AssertionError(
            "the product's path is the injected tool, never Model.structured_output"
        )
        yield {}  # pragma: no cover - unreachable; keeps the async generator type

    async def stream(  # type: ignore[override]
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict[str, Any]]:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tool_specs": [s.get("name") for s in (tool_specs or [])],
            }
        )
        assert self.script, f"the loop made an unscripted model call number {len(self.calls)}"
        name, payload = self.script.pop(0)
        for chunk in _tool_use_chunks(f"tooluse_{len(self.calls):03d}", name, payload):
            yield chunk


def _tool_use_chunks(use_id: str, name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockStart": {"start": {"toolUse": {"toolUseId": use_id, "name": name}}}},
        {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(payload)}}}},
        {"contentBlockStop": {}},
        {"messageStop": {"stopReason": "tool_use"}},
        {
            "metadata": {
                "usage": {"inputTokens": 1_000, "outputTokens": 500, "totalTokens": 1_500},
                "metrics": {"latencyMs": 1},
            }
        },
    ]


def _story_payload(ident: str, description: str) -> dict[str, Any]:
    return {"stories": [{**story(ident).model_dump(), "description": description}]}


def _tool_results(message: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        block["toolResult"]
        for block in message.get("content", [])
        if isinstance(block, dict) and "toolResult" in block
    ]


async def test_an_over_cap_description_is_asked_again_in_a_conversation_of_its_own(
    tmp_path: Path,
) -> None:
    """One over-cap `StoryDetails` answer, then the description alone - refused once inside that
    small conversation, then valid: the segment completes with the valid text and no engine re-ask
    fired.
    """
    # Past the overage that is cut without a re-ask.
    over_cap = "x" * (DESCRIPTION_MAX_CHARS + DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 1)
    valid = "Edit `A.java`; export `price(quote)`; raise `FSPIOPError` on a duplicate."
    model = ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1").model_dump()),
            ("StoryDetails", _story_payload("S1", over_cap)),
            ("DescriptionRewrite", {"description": "x" * (DESCRIPTION_MAX_CHARS + 1)}),
            ("DescriptionRewrite", {"description": valid}),
        ]
    )
    led, _settings = _ledger(tmp_path)
    agent = Agent(
        name=ARCHITECT_NODE,
        model=model,
        system_prompt="stand-in architect prompt",
        tools=[],
        hooks=[RoleActivityRecorder(ARCHITECT_NODE, led)],
        callback_handler=None,
    )

    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)

    # The segment completed with the valid text: the over-cap ones never reached the artifact.
    assert isinstance(design, Design)
    assert [s.id for s in design.stories] == ["S1"]
    assert design.stories[0].description == valid
    assert not model.script, "every scripted answer was consumed"

    # Four model calls: the sketch, the one detail answer, and the two of the lone conversation.
    detail_calls = [c for c in model.calls if "StoryDetails" in c["tool_specs"]]
    lone_calls = [c for c in model.calls if "DescriptionRewrite" in c["tool_specs"]]
    assert len(model.calls) == 4 and len(detail_calls) == 1 and len(lone_calls) == 2
    model_events = [
        e for e in read_trace(led) if e.get("node") == "model" and e.get("phase") == "call"
    ]
    assert len(model_events) == 4, "the trace holds one `model`/`call` per model call"
    assert all(e["role"] == ARCHITECT_NODE for e in model_events)

    # The lone conversation starts fresh, and its one refusal is answered **inside it**: the second
    # request carries the SDK's error tool result naming the field and the figures.
    first, second = lone_calls
    assert len(first["messages"]) == 1, "not the segment's conversation"
    assert len(second["messages"]) == len(first["messages"]) + 2, "one assistant turn + one result"
    results = _tool_results(second["messages"][-1])
    assert len(results) == 1 and results[0]["status"] == "error"
    error_text = " ".join(block.get("text", "") for block in results[0]["content"])
    assert CAP_ERROR in error_text, error_text
    assert second["messages"][0] == first["messages"][0], "same conversation, same prompt"

    # None of the engine's re-ask paths fired: one `exit` for the one batch, no `retried`, no `failed`.
    events = _segment_events(led)
    # The refusal itself is recorded - `story_reask`, taken - before the `exit`.
    assert [(e["phase"], e["segment"]) for e in events] == [("story_reask", 1), (SEGMENT_DONE, 1)]
    assert events[0]["stories"] == [
        {"story": "S1", "field": "description", "taken": True, "alone": True}
    ]
    assert events[1]["items"] == ["S1"]
    assert events[1]["output_tokens"] == 1_500, "the batch's figures cover its three model calls"

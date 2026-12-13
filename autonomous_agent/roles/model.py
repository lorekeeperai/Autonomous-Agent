"""The product's Bedrock model: `BedrockModel`, minus the one request shape this provider refuses.

**Why this module exists.** When a structured-output invocation ends with
`end_turn` and no output tool, Strands 1.52 forces the tool: `StructuredOutputContext.set_forced_mode`
sets `tool_choice = {"any": {}}`, the event loop narrows the tool specs to the one output tool, appends
its nudge ("You must format the previous response as structured output.") and re-sends
(`event_loop.py:365-384`). `us.anthropic.claude-fable-5-1` on Bedrock refuses that request -
`ValidationException: tool_choice: type "tool" and "any" are not supported for this model` - a
non-retriable error that surfaces as `EventLoopException` and halts the run `pipeline_error`.

**What it does.** `CompatibleBedrockModel.stream` hands the parent `tool_choice=None` whenever it is
given a forcing choice. `BedrockModel.format_request` then sends `toolChoice: {"auto": {}}` - the value
this model accepts and what every ordinary call already sends - and `_get_additional_request_fields`
keeps thinking on (Bedrock disables it under a forced choice). The forced mode's other two effects still
reach the model: only the output tool is offered and the nudge is in the conversation, so the model is
asked as strongly as this provider allows. Should it *still* answer in prose, the SDK raises
`StructuredOutputException`, which `nodes/segments.py` re-asks once - the same one-retry shape
as a ceiling cut.

**Empty tool input.** A model that calls a tool with no argument streams the
tool-use block with no input text; the SDK's `handle_content_block_stop` gives that empty string to
`json.loads` and logs `failed to parse tool input json, defaulting to empty dict` - whatever the tool's
schema says. `complete_empty_tool_input` sits on the same seam and
gives such a block the input the SDK would default to, `{}`, as one delta before its stop: the SDK
parses it and has nothing to warn about. An input that arrived, whole or broken, is not touched, so a
malformed one still warns.

**Reasoning under the forced mode.** The provider binds a reasoning block to the
system prompt, the tools list and the messages before it, and refuses a request that replays one after
any of them changed. The forced request is the same conversation with a narrowed tools list, so it is
refused whenever a turn before it reasoned (`Invalid signature in thinking block ... The tools list
differs from the one this block was created with`). A request this class is handed with
a forcing choice is therefore sent without the conversation's reasoning blocks
(`without_bound_reasoning`, on a copy: the Agent's conversation keeps them), the form the provider's
documentation names for a changed prefix.

**Coupling.** This module leans on the pinned SDK: it depends on `Model.stream(..., tool_choice=)` being the one path every request
takes and on the forced mode's contract above. `BedrockModel.structured_output` (the SDK's own
convenience, hard-coded to `{"any": {}}`) is not on any product path and is left alone.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any

from strands.models import BedrockModel
from strands.types.tools import ToolChoice

from autonomous_agent.conversation import drop_reasoning

logger = logging.getLogger(__name__)

#: The `tool_choice` shapes this provider refuses for this model. `{"auto": {}}` - the default - is fine.
FORCING_TOOL_CHOICE_KEYS: tuple[str, ...] = ("any", "tool")


def compatible_tool_choice(choice: ToolChoice | None) -> ToolChoice | None:
    """The `tool_choice` to send: `None` for a forcing choice (the provider then applies `auto`), else as given."""
    if choice and any(key in choice for key in FORCING_TOOL_CHOICE_KEYS):
        return None
    return choice


def without_bound_reasoning(messages: Any) -> Any:
    """The conversation a forced output request sends: a copy without its reasoning blocks, or
    `messages` itself when it holds none (module docstring). The caller's
    conversation is never rewritten. Never raises."""
    try:
        if not isinstance(messages, list) or not any(
            isinstance(block, dict) and "reasoningContent" in block
            for message in messages
            if isinstance(message, dict) and isinstance(message.get("content"), list)
            for block in message["content"]
        ):
            return messages
        sent = copy.deepcopy(messages)
        drop_reasoning(sent)
        return sent
    except Exception:  # noqa: BLE001 - a request that cannot be rewritten is sent as it is
        return messages


#: The input a tool-use block that streamed none is given: the SDK's own default, as text.
EMPTY_TOOL_INPUT = "{}"


async def complete_empty_tool_input(events: AsyncIterable[Any]) -> AsyncGenerator[Any]:
    """`events`, with `EMPTY_TOOL_INPUT` as one delta before the stop of every tool-use block whose
    input deltas were absent or empty (module docstring). Everything else, in order,
    as given."""
    in_tool_use, received = False, ""
    for_block: dict[str, Any] = {}
    async for event in events:
        if isinstance(event, dict):
            if "contentBlockStart" in event:
                start = event["contentBlockStart"]
                in_tool_use, received = bool((start.get("start") or {}).get("toolUse")), ""
                for_block = (
                    {"contentBlockIndex": start["contentBlockIndex"]}
                    if "contentBlockIndex" in start
                    else {}
                )
            elif "contentBlockDelta" in event:
                tool_use = (event["contentBlockDelta"].get("delta") or {}).get("toolUse")
                if tool_use is not None:
                    # Some models name the tool in a delta rather than in the block's start.
                    in_tool_use = True
                    received += tool_use.get("input") or ""
            elif "contentBlockStop" in event:
                if in_tool_use and not received:
                    yield {
                        "contentBlockDelta": {
                            "delta": {"toolUse": {"input": EMPTY_TOOL_INPUT}},
                            **for_block,
                        }
                    }
                in_tool_use, received = False, ""
        yield event


class CompatibleBedrockModel(BedrockModel):
    """A `BedrockModel` that never sends a forcing `tool_choice` and completes an empty tool input.
    See the module docstring."""

    async def stream(  # type: ignore[override]
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: Any = None,
        *,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[Any]:
        choice = compatible_tool_choice(tool_choice)
        if choice is not tool_choice:
            logger.info(
                "tool_choice %s is not supported by %s; sending auto (the SDK's narrowed tool specs "
                "and nudge still apply)",
                tool_choice,
                self.get_config().get("model_id"),
            )
            # The forced request offers another tools list than the one the
            # conversation's reasoning blocks were created with; it replays none of them.
            messages = without_bound_reasoning(messages)
        async for event in complete_empty_tool_input(
            super().stream(messages, tool_specs, system_prompt, tool_choice=choice, **kwargs)
        ):
            yield event

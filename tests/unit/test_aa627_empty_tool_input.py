"""A tool called with no argument does not log Strands' parse warning.

The cause is not the tool's schema. A model that calls a tool with no argument streams the tool-use
block with no input text, the SDK's `handle_content_block_stop` hands that empty string to
`json.loads`, and the failure is logged as `failed to parse tool input json, defaulting to empty
dict` - for any tool, whatever its schema says. The product's model
(`roles/model.CompatibleBedrockModel`) completes such a block with `{}` before the SDK reads it, so
the SDK parses the input it would have defaulted to; an input that is malformed still warns.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest
from strands.event_loop.streaming import process_stream
from strands.models import BedrockModel

from autonomous_agent.roles.model import (
    EMPTY_TOOL_INPUT,
    CompatibleBedrockModel,
    complete_empty_tool_input,
)

WARNING = "failed to parse tool input json"
SDK_LOGGER = "strands.event_loop.streaming"


def _tool_block(*inputs: str, index: int = 0, name: str = "list_things") -> list[dict[str, Any]]:
    """One tool-use content block as the provider streams it: start, one delta per input, stop."""
    return [
        {
            "contentBlockStart": {
                "start": {"toolUse": {"toolUseId": f"t-{index}", "name": name}},
                "contentBlockIndex": index,
            }
        },
        *(
            {
                "contentBlockDelta": {
                    "delta": {"toolUse": {"input": text}},
                    "contentBlockIndex": index,
                }
            }
            for text in inputs
        ),
        {"contentBlockStop": {"contentBlockIndex": index}},
    ]


def _turn(*blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        *(event for block in blocks for event in block),
        {"messageStop": {"stopReason": "tool_use"}},
    ]


async def _aiter(events: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    for event in events:
        yield event


async def _collect(events: Any) -> list[Any]:
    return [event async for event in events]


def _tool_uses(chunks: Any) -> list[dict[str, Any]]:
    """The tool uses of the message the SDK builds from `chunks`."""
    events = asyncio.run(_collect(process_stream(chunks)))
    _stop_reason, message, *_ = events[-1]["stop"]
    return [block["toolUse"] for block in message["content"] if "toolUse" in block]


def test_the_sdk_warns_on_a_tool_called_with_no_argument(caplog: pytest.LogCaptureFixture) -> None:
    """The premise, pinned against the SDK: no input text is the whole cause."""
    with caplog.at_level(logging.WARNING, logger=SDK_LOGGER):
        uses = _tool_uses(_aiter(_turn(_tool_block())))

    assert [use["input"] for use in uses] == [{}]
    assert WARNING in caplog.text


@pytest.mark.parametrize("inputs", [(), ("",), ("", "")])
def test_an_empty_tool_input_is_completed_and_nothing_is_logged(
    inputs: tuple[str, ...], caplog: pytest.LogCaptureFixture
) -> None:
    assert EMPTY_TOOL_INPUT == "{}"
    with caplog.at_level(logging.WARNING, logger=SDK_LOGGER):
        uses = _tool_uses(complete_empty_tool_input(_aiter(_turn(_tool_block(*inputs)))))

    assert [(use["name"], use["input"]) for use in uses] == [("list_things", {})]
    assert WARNING not in caplog.text


def test_a_tool_input_that_arrived_is_passed_through_untouched() -> None:
    events = _turn(
        [
            {"contentBlockStart": {"start": {}, "contentBlockIndex": 0}},
            {"contentBlockDelta": {"delta": {"text": "looking"}, "contentBlockIndex": 0}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
        ],
        _tool_block('{"pre', 'fix": "a/"}', index=1),
    )

    assert asyncio.run(_collect(complete_empty_tool_input(_aiter(events)))) == events


def test_only_the_empty_block_of_a_turn_is_completed() -> None:
    events = _turn(_tool_block('{"prefix": "a/"}'), _tool_block(index=1, name="list_others"))

    completed = asyncio.run(_collect(complete_empty_tool_input(_aiter(events))))

    added = [event for event in completed if event not in events]
    assert added == [
        {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}, "contentBlockIndex": 1}}
    ]
    assert completed.index(added[0]) == len(completed) - 3, "just before that block's stop"
    assert [use["input"] for use in _tool_uses(_aiter(completed))] == [{"prefix": "a/"}, {}]


def test_a_malformed_tool_input_still_warns(caplog: pytest.LogCaptureFixture) -> None:
    """Only the empty input is completed: a cut or broken input is a fact the log keeps."""
    with caplog.at_level(logging.WARNING, logger=SDK_LOGGER):
        uses = _tool_uses(complete_empty_tool_input(_aiter(_turn(_tool_block('{"prefix": "a')))))

    assert [use["input"] for use in uses] == [{}]
    assert WARNING in caplog.text


def test_the_products_model_completes_the_stream(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    async def stream(self: Any, *args: Any, **kwargs: Any) -> Any:
        for event in _turn(_tool_block()):
            yield event

    monkeypatch.setattr(BedrockModel, "stream", stream)
    model = CompatibleBedrockModel(model_id="m", region_name="us-east-1", max_tokens=1_000)

    with caplog.at_level(logging.WARNING, logger=SDK_LOGGER):
        uses = _tool_uses(model.stream([{"role": "user", "content": [{"text": "go"}]}]))

    assert [use["input"] for use in uses] == [{}]
    assert WARNING not in caplog.text

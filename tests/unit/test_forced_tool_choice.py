"""Forced tool-choice compatibility.

Bedrock refuses a forcing `tool_choice` for the Fable models - `ValidationException: tool_choice:
type "tool" and "any" are not supported for this model` - a non-retriable error the event loop wraps
as `EventLoopException` and the graph as `pipeline_error`. Strands sends `tool_choice: {"any": {}}`
when a turn ends without calling the structured-output tool.

The product's `BedrockModel` subclass never sends a forcing
`tool_choice`. `format_request` then sends `toolChoice: {"auto": {}}`, and the forced mode's other two
effects - the tool specs narrowed to the one output tool and the SDK's nudge - still reach the model.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from strands import Agent
from strands.models import BedrockModel

from autonomous_agent.roles import factory
from autonomous_agent.roles.model import (
    FORCING_TOOL_CHOICE_KEYS,
    CompatibleBedrockModel,
    compatible_tool_choice,
)
from tests.unit.test_roles import _build

#: The provider's message, verbatim.
REFUSAL = (
    "An error occurred (ValidationException) when calling the ConverseStream operation: The model "
    'returned the following errors: tool_choice: type "tool" and "any" are not supported for this model.'
)


def test_the_rule_maps_a_forcing_choice_to_none_and_leaves_the_rest_alone() -> None:
    assert FORCING_TOOL_CHOICE_KEYS == ("any", "tool")
    assert compatible_tool_choice({"any": {}}) is None
    assert compatible_tool_choice({"tool": {"name": "StoryDetails"}}) is None
    auto = {"auto": {}}
    assert compatible_tool_choice(auto) is auto, "auto is what the provider already gets by default"
    assert compatible_tool_choice(None) is None


def _recording_stream(seen: list[Any], *, refuse_forcing: bool) -> Any:
    """A stand-in for `BedrockModel.stream` that records the `tool_choice` it was handed.

    With `refuse_forcing` it raises the provider's message on a forcing choice, at the line the
    subclass sits above.
    """

    async def stream(
        self: Any,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: Any = None,
        *,
        tool_choice: Any = None,
        **kwargs: Any,
    ) -> Any:
        seen.append(tool_choice)
        if refuse_forcing and tool_choice and set(tool_choice) & set(FORCING_TOOL_CHOICE_KEYS):
            raise RuntimeError(REFUSAL)
        yield {"messageStop": {"stopReason": "end_turn"}}

    return stream


async def _drain(events: Any) -> list[Any]:
    return [event async for event in events]


def _model() -> CompatibleBedrockModel:
    return CompatibleBedrockModel(
        model_id="us.anthropic.claude-fable-5-1", region_name="us-east-1", max_tokens=1_000
    )


def test_a_forcing_tool_choice_is_sent_as_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    """The parent is handed `None` for `any`/`tool` and the caller's value otherwise."""
    seen: list[Any] = []
    monkeypatch.setattr(BedrockModel, "stream", _recording_stream(seen, refuse_forcing=False))
    model = _model()
    for choice in ({"any": {}}, {"tool": {"name": "StoryDetails"}}, {"auto": {}}, None):
        events = asyncio.run(_drain(model.stream([], [], None, tool_choice=choice)))
        assert events == [
            {"messageStop": {"stopReason": "end_turn"}}
        ], "the parent's events pass through"
    assert seen == [None, None, {"auto": {}}, None]


def test_the_24_09_refusal_is_never_reached_through_the_subclass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(BedrockModel, "stream", _recording_stream(seen, refuse_forcing=True))
    model = _model()
    asyncio.run(_drain(model.stream([], [], None, tool_choice={"any": {}})))
    assert seen == [None]
    # The same stand-in, reached as the plain parent would reach it, raises the provider's refusal.
    plain = BedrockModel(model_id="us.anthropic.claude-fable-5-1", region_name="us-east-1")
    with pytest.raises(RuntimeError, match='type "tool" and "any" are not supported'):
        asyncio.run(_drain(plain.stream([], [], None, tool_choice={"any": {}})))


def test_every_role_is_built_with_the_compatible_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Business, Architect, Developer, a fan-out child, both researchers and the Executer."""
    captured: dict[str, Any] = {}
    real = factory.build_dispatch_research

    def capturing(build_researcher: Any, settings: Any, ledger: Any, *, role: str) -> Any:
        captured[role] = build_researcher
        return real(build_researcher, settings, ledger, role=role)

    monkeypatch.setattr(factory, "build_dispatch_research", capturing)
    built = _build(tmp_path, implement_code=True)
    roles = built.roles
    agents: dict[str, Any] = {
        "business": roles.business,
        "architect_design": roles.architect_design,
        "developer": roles.developer,
        "executer": roles.integration,
        "child": roles.developer_factory("S-1"),
    }
    for role, build_researcher in captured.items():
        agents[f"researcher[{role}]"] = build_researcher(1, 1)
    assert set(captured) == {"architect_design", "business"}
    for name, agent in agents.items():
        assert isinstance(agent, Agent), name
        assert isinstance(
            agent.model, CompatibleBedrockModel
        ), f"{name} is built with the plain model"
        assert isinstance(agent.model, BedrockModel), f"{name}: still a BedrockModel for every pin"

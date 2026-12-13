"""`role_settings.py`: one `role`/`settings` trace event per agent that **ran**.

Every role container runs `agent_main.run_agent`, which builds the whole role set through
`roles.factory.build_roles` and then runs one agent, so an event written at construction would
appear once per built role in every container. The event is written by `RoleSettingsRecorder`, a
hook on the agent's **first** `BeforeModelCallEvent`: a built but never run agent writes nothing,
and so does the ledger-less dry build.

Two tests: the hook alone (a fake event, as `test_context_window.py` and `test_history.py` drive theirs,
because a `BeforeModelCallEvent` needs a real `Agent` to construct) and the factory's wiring (the real
roles built over one ledger, one of them run through a scripted provider: exactly one event, under that
label only).
"""

from __future__ import annotations

from collections.abc import AsyncIterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from strands.hooks import BeforeModelCallEvent
from strands.models import Model

from autonomous_agent.config import ROLE_TIERS, Settings
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.retry_budget import RETRY_BACKOFF_RECORD
from autonomous_agent.role_settings import (
    FALLBACK_FIELDS,
    TOOL_FIELDS,
    RoleSettingsRecorder,
    role_settings_event,
)
from autonomous_agent.roles.factory import build_roles

#: The fields of the event; `effort_note` after `effort`,
#: `thinking_note` after `thinking_display`.
FIELDS = (
    "node",
    "phase",
    "role",
    "model_id",
    "effort",
    "effort_note",
    "max_tokens",
    "max_tokens_note",
    "read_timeout",
    "thinking_display",
    "thinking_note",
    "context_clear_at",
    "context_keep_turns",
    # The retry budgets and their waits, after the context bound.
    "retry_attempts",
    "service_retry_attempts",
    "retry_backoff",
)


def _settings(tmp_path: Path, **extra: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "us.anthropic.claude-fable-5-1",
            "AA_IMPLEMENTER_MODEL": "us.anthropic.claude-fable-5-1",
            "AA_FAN_OUT_DEVELOPERS": "0",
            **extra,
        }
    )


def settings_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == "role" and e.get("phase") == "settings"
    ]


class EndTurnModel(Model):
    """A provider that answers every call with one line of text under `end_turn`, and counts them."""

    def __init__(self) -> None:
        self.calls = 0

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "end-turn-fake"}

    def update_config(self, **model_config: Any) -> None:
        return None

    async def structured_output(  # type: ignore[override]
        self, output_model: Any, prompt: Any, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncIterable[dict[str, Any]]:
        raise AssertionError("never reached: the roles answer in text here")
        yield {}  # pragma: no cover - keeps the async generator type

    async def stream(  # type: ignore[override]
        self,
        messages: Any,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[dict[str, Any]]:
        self.calls += 1
        for chunk in (
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"delta": {"text": "Done."}}},
            {"contentBlockStop": {}},
            {"messageStop": {"stopReason": "end_turn"}},
            {
                "metadata": {
                    "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
                    "metrics": {"latencyMs": 1},
                }
            },
        ):
            yield chunk


def run_in_text(agent: Any, provider: Model) -> None:
    """Swap a factory-built agent's provider for `provider` and let it answer in text.

    Every role carries a `structured_output_model`, and the SDK forces its output tool on an `end_turn`
    answer, then raises when the model still does not call it (`event_loop.py`); the question here is
    whether the hook fires on a model call, not what the role answers, so the default output model is
    cleared for the test - the SDK's private `_default_structured_output_model` (strands 1.52).
    """
    agent.model = provider
    agent._default_structured_output_model = None


def _recorders(agent: Any) -> list[RoleSettingsRecorder]:
    return [
        provider
        for entry in agent.hooks._registered_callbacks.get(BeforeModelCallEvent, [])
        if isinstance(provider := getattr(entry.callback, "__self__", None), RoleSettingsRecorder)
    ]


async def test_one_settings_event_on_the_first_model_call_only(tmp_path: Path) -> None:
    """The hook writes the ten-field event once, on the first model call; the second writes none.

    Then the wiring: `build_roles` over a ledger writes **nothing** at construction,
    every agent carries one recorder, and running the Business role
    twice through a scripted provider leaves exactly one event, under `business` and no other label.
    """
    settings = _settings(tmp_path / "hook", AA_EFFORT_BUSINESS="medium")
    ledger = new_run(settings, "settings-hook")
    model = settings.built_model("business")
    hook = RoleSettingsRecorder("business", ledger, model, settings)
    hook._before_model_call(SimpleNamespace())
    hook._before_model_call(SimpleNamespace())
    (event,) = settings_events(ledger)
    # The written event ends with the four tool fields; the budget fields stand.
    assert tuple(event) == FIELDS + TOOL_FIELDS
    assert {k: event[k] for k in TOOL_FIELDS} == {
        "tools_held": None,
        "tool_definition_chars": None,
        "tools_withheld": [],
        "tools_withheld_chars": 0,
        "role_tools_chars": None,  # the tools without an output tool
    }
    event = {k: event[k] for k in FIELDS}
    assert event == role_settings_event("business", model, settings)
    assert event == {
        "node": "role",
        "phase": "settings",
        "role": "business",
        "model_id": model.id,
        "effort": "medium",
        "effort_note": "",
        "max_tokens": model.max_tokens,
        "max_tokens_note": model.max_tokens_note,
        "read_timeout": model.read_timeout,
        "thinking_display": model.thinking_display,
        "thinking_note": model.thinking_note,
        "context_clear_at": settings.child_context_clear_at,
        "context_keep_turns": settings.child_context_keep_turns,
        "retry_attempts": model.retry_attempts,
        "service_retry_attempts": model.service_retry_attempts,
        "retry_backoff": dict(RETRY_BACKOFF_RECORD),
    }

    # The factory: built, nothing written; run, one event under the label that ran.
    run_settings = _settings(tmp_path / "run")
    led = new_run(run_settings, "settings-run")
    roles = build_roles(run_settings, lorekeeper_tools=[], ledger=led, require_sandbox=False)
    child = roles.developer_factory("S-466")
    assert settings_events(led) == [], "construction writes no event (AA-466)"
    for agent in (roles.business, roles.architect_design, roles.developer, child):
        (recorder,) = _recorders(agent)
        assert recorder.role == agent.name and recorder.ledger is led

    provider = EndTurnModel()
    run_in_text(roles.business, provider)
    await roles.business.invoke_async("Write the requirements.")
    await roles.business.invoke_async("Again.")
    assert provider.calls == 2
    (ran,) = settings_events(led)
    # An authoring role's event ends with what its fallback guidelines left out.
    assert ran["role"] == "business" and tuple(ran) == FIELDS + TOOL_FIELDS + FALLBACK_FIELDS
    assert ran["tools_held"] == len(roles.business.tool_registry.get_all_tool_specs())
    assert ran["model_id"] == run_settings.built_model("business").id
    assert ran["effort"] == "medium"  # Business's role default


async def test_no_event_without_a_ledger_or_without_a_call(tmp_path: Path) -> None:
    """No ledger, no event (the dry build); no model call, no event (a built agent that never ran);
    a ledger-less recorder on a model call path never raises."""
    settings = _settings(tmp_path / "none")
    model = settings.built_model("developer")
    hook = RoleSettingsRecorder("developer", None, model, settings)
    hook._before_model_call(SimpleNamespace())  # nowhere to write: returns
    hook._before_model_call(None)

    ledger = new_run(settings, "settings-never-ran")
    idle = RoleSettingsRecorder("developer", ledger, model, settings)
    assert idle.role == "developer" and settings_events(ledger) == []

    roles = build_roles(settings, lorekeeper_tools=[], ledger=ledger, require_sandbox=False)
    for role in ROLE_TIERS:
        assert _recorders(getattr(roles, role)), role
    assert settings_events(ledger) == [], "built and not run: nothing"

    dry = build_roles(settings, lorekeeper_tools=[], ledger=None, require_sandbox=False)
    (recorder,) = _recorders(dry.business)
    assert recorder.ledger is None
    recorder._before_model_call(SimpleNamespace())
    assert settings_events(ledger) == []

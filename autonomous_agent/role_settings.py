"""`role_settings`: the `role`/`settings` trace event, written once per agent that **runs**.

**What the event is.** One line of
`trace.jsonl` per agent saying what budget it ran with: `model_id`, the reasoning `effort` (`""` =
unset, nothing sent) and its `effort_note`, the output ceiling `max_tokens`, the `read_timeout` the Bedrock client got and
the `thinking_display` and its `thinking_note`, plus the run-wide `context_clear_at` / `context_keep_turns` - recorded
on **every** role's event although only a fan-out child carries the `ContextWindow` that reads them,
so a reader of one run's record finds the threshold the children ran under without knowing which
label was a child. `nodes/terminal.py`'s `## Tokens per role` reads `model_id` off it to price each
role's row; `autonomous_agent/harness/flow_facts.py` copies the events into its facts.
The written event ends with `TOOL_FIELDS`: how many tool definitions the agent holds, their size,
and the names and size of what its builder withheld.

**A hook, not a line at construction.** On the role-container layout every container runs
`agent_main.run_agent`, which builds the whole role set through `build_roles` and then runs **one**
agent, so an event per built agent would repeat every role's event in every container. The event is
per agent that ran: `RoleSettingsRecorder` is attached to every agent the factory builds and writes the event
on the agent's **first** `BeforeModelCallEvent` only. A built-but-never-run agent writes nothing; the
ledger-less dry build (`build_roles(ledger=None)`) has nowhere to write and writes nothing.

**Never raises.** The callback sits on the path of a paid model call (`strands/hooks/registry.py`
catches only `InterruptException`), so it goes through `activity.log_audit_event`, which swallows a
failed write and does nothing for a `ledger` of `None` - the posture of `RoleHistoryRepair` and
`ContextWindow`, the two other hooks on the same event.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

from strands.hooks import BeforeModelCallEvent, HookProvider, HookRegistry

from autonomous_agent.activity import log_audit_event
from autonomous_agent.config import RoleModel, Settings
from autonomous_agent.ledger import RunLedger
from autonomous_agent.retry_budget import retry_budget_record

#: The `node` and `phase` of the event.
TRACE_NODE = "role"
PHASE_SETTINGS = "settings"
#: The fields the recorder appends to the event it writes: what the agent
#: holds at its first model call - `tools_held`, the number of tool definitions its requests carry,
#: and `tool_definition_chars`, their size as JSON (both `None` when the agent could not be read) -
#: and what its builder withheld from it: `tools_withheld`, the names in order, and
#: `tools_withheld_chars`, the size of those definitions. Read off the agent rather than a list,
#: so the tools the SDK vends from a sandbox and the definitions of another tool server (which are
#: on no other record) are counted.
#: And `role_tools_chars`, the held definitions without the output tool of
#: the agent's first call (`role_tools_chars`) - `tool_definition_chars` holds whichever output
#: tool that call was asked for, so only this figure is comparable across agents.
TOOL_FIELDS = (
    "tools_held",
    "tool_definition_chars",
    "tools_withheld",
    "tools_withheld_chars",
    "role_tools_chars",
)
#: The class of the library's tool for a call's structured output, by name: it registers one
#: per call among the registry's dynamic tools.
OUTPUT_TOOL_CLASS = "StructuredOutputTool"
#: And, on an authoring role's event, after those: what the fallback guidelines
#: its brief reproduces left out of the steering file (`roles.factory.fallback_facts`) - and
#: the sections it gives in other words, said for the run's toolchain.
FALLBACK_FIELDS = (
    "fallback_sections_dropped",
    "fallback_sections_rewritten",
    # The headings the fallback is made by that the steering file does not hold.
    "fallback_sections_missing",
    "fallback_toolchain",
    "fallback_chars",
    "fallback_chars_cut",
)


def _name_of(tool: Any) -> str:
    return str(getattr(tool, "tool_name", getattr(tool, "name", "")))


def definition_chars(tools: Sequence[Any]) -> int:
    """The size of `tools`' definitions as a request carries them: the JSON of each `tool_spec`.
    A tool with no readable definition counts nothing. Never raises."""
    total = 0
    for tool in tools:
        # A size on a record is never a reason to fail a build.
        with contextlib.suppress(Exception):
            total += len(json.dumps(tool.tool_spec))
    return total


def held_tool_fields(agent: Any) -> tuple[int | None, int | None]:
    """`(tools_held, tool_definition_chars)` of `agent`'s tool registry, or `(None, None)`.
    Never raises: it runs on the path of a paid model call."""
    try:
        specs = list(agent.tool_registry.get_all_tool_specs())
        return len(specs), sum(len(json.dumps(spec)) for spec in specs)
    except Exception:  # noqa: BLE001
        return None, None


def role_tools_chars(agent: Any) -> int | None:
    """The size of `agent`'s own tool definitions: what `held_tool_fields` sizes, without the
    output tool of the call in flight (a dynamic tool of the registry whose class is the
    library's output tool). An event key only - no request is built from it. `None` when the
    agent cannot be read. Never raises: it runs on the path of a paid model call."""
    try:
        registry = agent.tool_registry
        specs = list(registry.get_all_tool_specs())
        dynamic = getattr(registry, "dynamic_tools", None) or {}
        output = {
            str(name)
            for name, tool in dict(dynamic).items()
            if any(base.__name__ == OUTPUT_TOOL_CLASS for base in type(tool).__mro__)
        }
        return sum(len(json.dumps(spec)) for spec in specs if str(spec.get("name")) not in output)
    except Exception:  # noqa: BLE001
        return None


def role_settings_event(label: str, role_model: RoleModel, settings: Settings) -> dict[str, Any]:
    """The event as written, from the same `RoleModel` the agent's `BedrockModel` was constructed from
    (`Settings.built_model` - so `read_timeout` is the one the client got). Pure; the field order is
    fixed."""
    return {
        "node": TRACE_NODE,
        "phase": PHASE_SETTINGS,
        "role": label,
        "model_id": role_model.id,
        "effort": role_model.effort,
        # Why a global or default effort was dropped (`effort_unsupported: haiku`).
        "effort_note": role_model.effort_note,
        "max_tokens": role_model.max_tokens,
        "max_tokens_note": role_model.max_tokens_note,
        "read_timeout": role_model.read_timeout,
        "thinking_display": role_model.thinking_display,
        # Why a global or default display was dropped (`thinking_unsupported: haiku`).
        "thinking_note": role_model.thinking_note,
        "context_clear_at": settings.child_context_clear_at,
        "context_keep_turns": settings.child_context_keep_turns,
        # `retry_attempts`, `service_retry_attempts`, `retry_backoff`.
        **retry_budget_record(role_model.retry_attempts, role_model.service_retry_attempts),
    }


class RoleSettingsRecorder(HookProvider):
    """Writes the agent's `role`/`settings` event once, on its first model call.

    One instance per agent the factory builds - children, segment Architects, researchers, the
    integration pass and the preflight under their own labels - constructed
    `(label, ledger, role_model, settings)` and registered beside `RoleHistoryRepair`. Its place in the
    hook list is not load-bearing: it reads nothing off the event and mutates nothing.
    """

    def __init__(
        self,
        role: str,
        ledger: RunLedger | None,
        role_model: RoleModel,
        settings: Settings,
        withheld: Sequence[Any] = (),
        facts: Mapping[str, Any] | None = None,
    ) -> None:
        self.role = role
        self.ledger = ledger
        self.event = role_settings_event(role, role_model, settings)
        #: The tools the builder did not hand this agent (the tool objects), for the event.
        self.withheld_names = sorted({_name_of(tool) for tool in withheld})
        self.withheld_chars = definition_chars(withheld)
        #: The builder's own keys of the event - what the role's fallback guidelines left out.
        self.facts = dict(facts or {})
        #: True once the event was handed to the ledger; a second model call writes nothing more.
        self._written = False

    def register_hooks(self, registry: HookRegistry, **kwargs: Any) -> None:
        registry.add_callback(BeforeModelCallEvent, self._before_model_call)

    def _before_model_call(self, event: Any) -> None:
        """The first call writes the event; every later one returns at once. Never raises."""
        if self._written or self.ledger is None:
            return
        self._written = True
        held, chars = held_tool_fields(getattr(event, "agent", None))
        log_audit_event(
            self.ledger,
            {
                **self.event,
                "tools_held": held,
                "tool_definition_chars": chars,
                "tools_withheld": list(self.withheld_names),
                "tools_withheld_chars": self.withheld_chars,
                "role_tools_chars": role_tools_chars(getattr(event, "agent", None)),
                **self.facts,
            },
        )

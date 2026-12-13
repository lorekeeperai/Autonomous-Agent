"""A call to a tool that does not exist is answered, not counted.

A call to a name that is no tool could not have run anything, so it spends none of the stage's
allowance of soft refusals. The SDK hands the hook `selected_tool=None` for a name its registry does
not hold, so the guard answers "no such tool" with the role's tool list, records a
`guardrail`/`unknown_tool` event and leaves `soft_refusals` alone.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent import activity
from autonomous_agent.guardrails.hooks import Guardrail, GuardrailViolation
from autonomous_agent.ledger import read_trace

TOOLS = {"sandbox_shell", "sandbox_file_editor", "get_file_components"}
BLEND = "sandbox_file_components"


def _guard(ledger: dict[str, Any] | None = None, *, soft: bool = True) -> Guardrail:
    return Guardrail(
        role="developer[S-3]",
        allowed_tools=set(TOOLS),
        workspace=Path("/tmp/ws"),
        container_tools={"sandbox_shell", "sandbox_file_editor"},
        container_root="/workspace",
        soft=soft,
        max_soft_refusals=3 if soft else None,
        ledger=ledger,
    )


def _event(name: str, selected: Any, **arguments: Any) -> SimpleNamespace:
    return SimpleNamespace(
        tool_use={"name": name, "input": dict(arguments)}, selected_tool=selected, cancel_tool=False
    )


def _ledger(tmp_path: Path) -> dict[str, Any]:
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    return {
        "run_dir": str(run),
        activity.ACTIVITY_KEY: {"developer[S-3]": {activity.TOOL_CALLS_ATTEMPTED: 12}},
    }


def test_an_unknown_tool_is_answered_with_the_tool_list_and_not_counted(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    guard = _guard(ledger)
    for _ in range(5):  # more than the bound: none of them is a refusal
        event = _event(BLEND, None, file_path="alpha/src/A.java")
        guard._before_tool_call(event)
        assert isinstance(event.cancel_tool, str)
        assert event.cancel_tool.startswith(f"no such tool '{BLEND}'")
        assert "get_file_components, sandbox_file_editor, sandbox_shell" in event.cancel_tool
        assert "refusal" not in event.cancel_tool
    assert guard.soft_refusals == 0 and guard.refusals == []
    records = read_trace(ledger)
    assert len(records) == 5
    assert records[0] == {
        "node": activity.TRACE_NODE_GUARDRAIL,
        "phase": activity.PHASE_UNKNOWN_TOOL,
        "role": "developer[S-3]",
        "tool": BLEND,
        "tools": sorted(TOOLS),
        "seq": 12,
    }
    assert all(r["phase"] != activity.PHASE_REFUSED for r in records)


def test_a_real_refusal_after_it_is_the_first_of_the_allowance(tmp_path: Path) -> None:
    guard = _guard(_ledger(tmp_path))
    guard._before_tool_call(_event(BLEND, None))
    refused = _event("sandbox_shell", object(), command="git stash")
    guard._before_tool_call(refused)
    assert isinstance(refused.cancel_tool, str) and "refusal 1 of 3" in refused.cancel_tool
    assert guard.soft_refusals == 1


def test_a_registered_tool_outside_the_allowlist_is_still_a_counted_refusal(tmp_path: Path) -> None:
    """The allowlist is the boundary: a tool the agent *holds* and the role may not use is refused."""
    guard = _guard(_ledger(tmp_path))
    event = _event("bash", object(), command="ls")
    guard._before_tool_call(event)
    assert isinstance(event.cancel_tool, str)
    assert "is not permitted for role developer[S-3]" in event.cancel_tool
    assert "refusal 1 of 3" in event.cancel_tool and guard.soft_refusals == 1


def test_an_event_without_the_lookup_fact_keeps_the_old_shape(tmp_path: Path) -> None:
    guard = _guard(_ledger(tmp_path))
    event = SimpleNamespace(tool_use={"name": BLEND, "input": {}}, cancel_tool=False)
    guard._before_tool_call(event)
    assert "is not permitted" in event.cancel_tool and guard.soft_refusals == 1


def test_a_hard_guard_still_raises_and_check_call_is_unchanged() -> None:
    with pytest.raises(GuardrailViolation, match="is not permitted for role"):
        _guard(soft=False)._before_tool_call(_event(BLEND, None))
    with pytest.raises(GuardrailViolation, match="is not permitted for role"):
        _guard().check_call(BLEND, {})


def test_an_allowed_tool_is_untouched_whatever_the_lookup_says() -> None:
    """A structured-output tool is not in the registry either; it is the role's own and passes."""
    guard = _guard()
    event = _event("sandbox_shell", None, command="ls")
    guard._before_tool_call(event)
    assert event.cancel_tool is False and event.tool_use["input"] == {"command": "ls"}

"""Arm X's `server_status` from the roles' `agent/mcp` trace events.

`usage_from_trace` folds one event per role launch into `ToolUsage.server_status` (`connected` when
every role that named the server connected, else the first non-connected status), keeps the per-role
map on `by_role`, and records a granted server no role opened as `not opened (contained role)`:
contained roles hold the Lorekeeper client only. `server_cells` prints any status that is not
`connected` beside the count, so the tools table shows it without a column of its own.
"""

from __future__ import annotations

from typing import Any

from autonomous_agent.grounding.lorekeeper import LOREKEEPER_READ_TOOLS
from autonomous_agent.harness.tool_usage import (
    SERVER_NOT_OPENED,
    ToolUsage,
    server_cells,
    usage_from_trace,
)


def _mcp(role: str, status: str, tools: int, error: str | None = None) -> dict[str, Any]:
    return {
        "node": "agent",
        "phase": "mcp",
        "role": role,
        "servers": {"lorekeeper": {"status": status, "tools": tools, "error": error}},
    }


def _attempt(role: str, tool: str) -> dict[str, Any]:
    return {"node": "tool", "phase": "attempt", "role": role, "tool": tool}


def test_usage_from_trace_folds_the_events_into_server_status() -> None:
    events = [
        _mcp("business", "connected", 11),
        _attempt("business", "search_code"),
        _mcp("architect_design", "connected", 11),
        _attempt("architect_design", "trace_dependencies"),
    ]
    usage = usage_from_trace(
        events, lorekeeper_tools=LOREKEEPER_READ_TOOLS, other_servers=("aws-mcp",)
    )
    assert usage.server_status == {"lorekeeper": "connected", "aws-mcp": SERVER_NOT_OPENED}
    assert usage.by_role is not None
    assert usage.by_role["business"].server_status == {"lorekeeper": "connected"}
    assert usage.by_role["architect_design"].server_status == {"lorekeeper": "connected"}
    back = ToolUsage.from_dict(usage.as_dict())
    assert back.server_status == usage.server_status
    assert back.by_role is not None and back.by_role["business"].server_status == {
        "lorekeeper": "connected"
    }


def test_a_failed_role_marks_the_server_failed_and_the_cell_says_so() -> None:
    events = [
        _mcp("business", "connected", 11),
        _mcp("architect_design", "failed", 0, "MCPClientInitializationError: exited (code 13)"),
    ]
    usage = usage_from_trace(
        events, lorekeeper_tools=LOREKEEPER_READ_TOOLS, other_servers=("aws-mcp",)
    )
    assert usage.server_status == {"lorekeeper": "failed", "aws-mcp": SERVER_NOT_OPENED}
    assert usage.by_role is not None and usage.by_role["architect_design"].server_status == {
        "lorekeeper": "failed"
    }
    cells = server_cells(usage)
    assert "lorekeeper×0 (failed)" in cells
    assert f"aws-mcp×0 ({SERVER_NOT_OPENED})" in cells


def test_a_trace_without_the_events_records_no_status() -> None:
    """A trace without `agent/mcp` events: `None`, never a claimed value."""
    usage = usage_from_trace(
        [_attempt("business", "search_code")],
        lorekeeper_tools=LOREKEEPER_READ_TOOLS,
        other_servers=("aws-mcp",),
    )
    assert usage.server_status is None
    assert usage.by_role is not None and usage.by_role["business"].server_status is None


def test_exit_criteria_arm_x_server_status() -> None:
    """Arm X's server status: connected servers, a granted server no role opened, a failed one."""
    events = [_mcp("business", "connected", 11), _mcp("developer[S-1]", "connected", 11)]
    usage = usage_from_trace(
        events, lorekeeper_tools=LOREKEEPER_READ_TOOLS, other_servers=("aws-mcp",)
    )
    assert usage.server_status == {
        "lorekeeper": "connected",
        "aws-mcp": "not opened (contained role)",
    }
    assert usage.by_role is not None and set(usage.by_role) == {"business", "developer[S-1]"}
    assert "aws-mcp×0 (not opened (contained role))" in server_cells(usage)
    failed = usage_from_trace(
        [_mcp("business", "failed", 0, "x")], lorekeeper_tools=LOREKEEPER_READ_TOOLS
    )
    assert failed.server_status == {"lorekeeper": "failed"}

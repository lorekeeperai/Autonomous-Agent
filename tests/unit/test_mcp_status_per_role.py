"""MCP connect status per role in the trace.

`agent_main.run_agent`
writes one `{"node": "agent", "phase": "mcp", "role": <role>, "servers": {...}}` event per launch:
`lorekeeper` `connected` with the tool count it advertised, or `failed` with the failure text when the
client never listed tools - a contained role's counterpart of the `mcp_servers` status in an agent
arm's `system`/`init` line. Contained roles hold the Lorekeeper client only.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.agent_main import MCP_PHASE, run_agent
from autonomous_agent.agent_protocol import KIND_ROLE, TRACE_FILE, AgentSpec
from tests.unit.test_agent_main import FakeAgent, FakeClient, _launch, _requirement_set, _settings

ROOT = Path(__file__).resolve().parents[2]
OPERATOR_DOCS = ("docs/architecture.md", "docs/gotchas.md")


def _mcp_events(agent_dir: Path) -> list[dict[str, Any]]:
    out = []
    for line in (agent_dir / TRACE_FILE).read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("node") == "agent" and ev.get("phase") == MCP_PHASE:
            out.append(ev)
    return out


class FailingClient:
    """A client whose `__enter__` raises the way strands' `MCPClientInitializationError` does."""

    def __enter__(self) -> Any:
        raise RuntimeError("MCPClientInitializationError: the server process exited (code 13)")

    def __exit__(self, *exc: object) -> None:
        return None

    def list_tools_sync(self) -> list[Any]:  # pragma: no cover - never reached
        return []


def test_a_connected_client_is_recorded_with_its_tool_count(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    tools = [
        SimpleNamespace(tool_name=n) for n in ("search_code", "get_component", "trace_dependencies")
    ]
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            business=FakeAgent(_requirement_set()), developer_factory=None
        ),
        client_factory=lambda s, e: FakeClient(tools),
    )
    assert output.ok
    events = _mcp_events(agent_dir)
    assert len(events) == 1, "one event per launch"
    ev = events[0]
    assert ev["role"] == "business"
    assert ev["servers"] == {"lorekeeper": {"status": "connected", "tools": 3, "error": None}}


def test_a_client_that_fails_to_start_is_recorded_as_failed(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="architect_design", label="architect_design")
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(architect_design=FakeAgent(None)),
        client_factory=lambda s, e: FailingClient(),
    )
    assert not output.ok and output.failure and "MCPClientInitializationError" in output.failure
    (ev,) = _mcp_events(agent_dir)
    assert ev["role"] == "architect_design"
    server = ev["servers"]["lorekeeper"]
    assert server["status"] == "failed" and server["tools"] == 0
    assert "code 13" in server["error"]


def test_a_failure_after_the_listing_leaves_the_server_connected(tmp_path: Path) -> None:
    """The role failing later is not the server failing: the event says what the server did."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            business=FakeAgent(None, raises=RuntimeError("boom")), developer_factory=None
        ),
        client_factory=lambda s, e: FakeClient([SimpleNamespace(tool_name="search_code")]),
    )
    assert not output.ok
    (ev,) = _mcp_events(agent_dir)
    assert ev["servers"]["lorekeeper"] == {"status": "connected", "tools": 1, "error": None}


def test_exit_criteria_mcp_status_per_role(tmp_path: Path) -> None:
    """One `mcp` event per launch, for a connected and for a failed server."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    tools = [SimpleNamespace(tool_name="search_code"), SimpleNamespace(tool_name="get_component")]
    run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            business=FakeAgent(_requirement_set()), developer_factory=None
        ),
        client_factory=lambda s, e: FakeClient(tools),
    )
    (ev,) = _mcp_events(agent_dir)
    assert ev["servers"]["lorekeeper"]["status"] == "connected"
    assert ev["servers"]["lorekeeper"]["tools"] == len(tools)
    failed_dir = _launch(tmp_path / "f", spec, settings)
    out = run_agent(
        failed_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=FakeAgent(None)),
        client_factory=lambda s, e: FailingClient(),
    )
    (fev,) = _mcp_events(failed_dir)
    assert fev["servers"]["lorekeeper"]["status"] == "failed" and out.ok is False
    for name in OPERATOR_DOCS:
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "server_status" in text, f"{name} does not name the record"

"""Lorekeeper-like servers are not other servers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import pytest

from autonomous_agent.harness import arm_x_tools
from autonomous_agent.harness.abx_harness import (
    excluded_lorekeeper_like,
    mcp_surface,
    other_mcp_refusal,
    other_mcp_servers,
    other_servers_line,
)

ROOT = Path(__file__).resolve().parents[2]


def _project(tmp_path: Path, servers: dict[str, Any]) -> Path:
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return tmp_path


def test_exit_criteria_lorekeeper_like_servers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (1) the name test excludes and records
    project = _project(
        tmp_path,
        {
            "lorekeeper": {"command": "x"},
            "Lorekeeper-GW": {"command": "y"},
            "aws-mcp": {"command": "z"},
        },
    )
    assert set(other_mcp_servers(project)) == {"aws-mcp"}
    assert excluded_lorekeeper_like(project) == ["Lorekeeper-GW"]
    assert "excluded as Lorekeeper-like: Lorekeeper-GW" in other_servers_line(
        other_mcp_servers(project), excluded=excluded_lorekeeper_like(project)
    )
    assert mcp_surface(("a",), ["aws-mcp"], excluded=["Lorekeeper-GW"])["a"]["excluded"] == [
        "Lorekeeper-GW"
    ]

    # (2) a started other server advertising a Lorekeeper tool is a refusal naming it
    class _Proxy:
        made: ClassVar[list[Any]] = []

        def __init__(self, transport: Any, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc: object) -> Literal[False]:
            return False

        def list_tools_sync(self) -> list[Any]:
            prefix = self.kwargs.get("prefix") or ""
            return [type("T", (), {"tool_name": f"{prefix}_get_component"})()]

    monkeypatch.setattr(arm_x_tools, "MCPClient", _Proxy)
    monkeypatch.setattr(arm_x_tools, "stdio_client", lambda params: "t")
    line = other_mcp_refusal({"graph": {"command": "g"}}, env={}, arms=("a",))
    assert "graph" in line and "get_component" in line

    # (3) the operator document names the feature
    assert "Lorekeeper-like" in (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")

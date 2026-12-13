"""The Lorekeeper server's environment.

`lorekeeper_client` spawns the server with the MCP SDK's *default* environment (HOME/PATH/USER/...) plus
every `LOREKEEPER_*` and `AWS_*` variable of the process, and nothing else - so an exported
`LOREKEEPER_S3_KB_BUCKET` reaches it, and the server has its knowledge store from a cwd without `.env`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp import StdioServerParameters
from strands.tools.mcp import MCPClient

from autonomous_agent.grounding.lorekeeper import (
    SERVER_ENV_PREFIXES,
    lorekeeper_client,
    lorekeeper_server_parameters,
    server_environment,
)
from autonomous_agent.harness import arm_x_tools
from autonomous_agent.harness.abx_harness import preflight_fallback_parameters
from autonomous_agent.harness.arm_x_tools import expanded_server, other_mcp_clients

PROJECT = Path(__file__).resolve().parents[2]
SETTINGS = SimpleNamespace(
    lorekeeper_python="/venv/bin/python3", lorekeeper_module="lorekeeper.cli"
)
SHELL = {
    "LOREKEEPER_S3_KB_BUCKET": "kb",
    "LOREKEEPER_AWS_PROFILE": "lorekeeper",
    "AWS_REGION": "us-east-1",
    "AWS_PROFILE": "p",
    "ANTHROPIC_API_KEY": "secret",
    "CLAUDE_CODE_USE_BEDROCK": "1",
    "ROVO_TOKEN": "secret",
}


def test_server_environment_is_prefix_scoped_and_declared_wins() -> None:
    assert SERVER_ENV_PREFIXES == ("LOREKEEPER_", "AWS_")
    env = server_environment(SHELL, declared={"AWS_REGION": "eu-west-1", "EXTRA": "x"})
    assert env["LOREKEEPER_S3_KB_BUCKET"] == "kb" and env["LOREKEEPER_AWS_PROFILE"] == "lorekeeper"
    assert env["AWS_PROFILE"] == "p"
    assert env["AWS_REGION"] == "eu-west-1", "a declared key wins over the pass-through"
    assert env["EXTRA"] == "x"
    assert "PATH" in env, "the SDK's default environment is kept"
    for secret in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "ROVO_TOKEN"):
        assert secret not in env, secret
    assert server_environment({}) == server_environment({}, declared=None)


def test_exit_criteria_lorekeeper_server_env(monkeypatch: pytest.MonkeyPatch) -> None:
    params = lorekeeper_server_parameters(SETTINGS, env=SHELL)
    assert isinstance(params, StdioServerParameters)
    assert params.command == "/venv/bin/python3" and params.args == [
        "-m",
        "lorekeeper.cli",
        "serve",
    ]
    assert params.env is not None
    for key in (
        "LOREKEEPER_S3_KB_BUCKET",
        "LOREKEEPER_AWS_PROFILE",
        "AWS_REGION",
        "AWS_PROFILE",
        "PATH",
    ):
        assert key in params.env, key
    for key in ("ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK", "ROVO_TOKEN"):
        assert key not in params.env, key
    assert isinstance(lorekeeper_client(SETTINGS), MCPClient)
    # `env` defaults to the process environment.
    monkeypatch.setenv("LOREKEEPER_FROM_PROCESS", "yes")
    assert lorekeeper_server_parameters(SETTINGS).env["LOREKEEPER_FROM_PROCESS"] == "yes"

    # Arm X's other servers: the same pass-through beneath the declared env.
    captured: list[StdioServerParameters] = []

    class _Recorder:
        def __init__(self, transport: object, **kwargs: object) -> None:
            self.transport = transport

    monkeypatch.setattr(arm_x_tools, "MCPClient", _Recorder)
    monkeypatch.setattr(arm_x_tools, "stdio_client", lambda p: captured.append(p) or "t")
    (client,) = other_mcp_clients(
        {"demo": {"command": "demo", "env": {"DEMO_KEY": "k", "AWS_REGION": "declared"}}}, SHELL
    )
    client.transport()
    assert captured, "the transport was built"
    other = captured[0].env
    assert other is not None
    assert other["DEMO_KEY"] == "k" and other["AWS_REGION"] == "declared"
    assert other["LOREKEEPER_S3_KB_BUCKET"] == "kb" and "ANTHROPIC_API_KEY" not in other

    # The agent-arms-only preflight fallback expands `.mcp.json`'s declarations.
    declared = {
        "command": "${LOREKEEPER_PYTHON:-python3}",
        "args": ["-m", "lorekeeper.cli", "serve"],
        "env": {"LOREKEEPER_AWS_REGION": "${LOREKEEPER_AWS_REGION:-us-east-1}"},
    }
    fb = preflight_fallback_parameters(declared, {**SHELL, "LOREKEEPER_PYTHON": "/lk/python3"})
    assert fb.command == "/lk/python3" and fb.args == ["-m", "lorekeeper.cli", "serve"]
    assert fb.env is not None and fb.env["LOREKEEPER_AWS_REGION"] == "us-east-1"
    assert fb.env["LOREKEEPER_S3_KB_BUCKET"] == "kb" and "ANTHROPIC_API_KEY" not in fb.env
    assert preflight_fallback_parameters(declared, {}).command == "python3"
    assert expanded_server(declared, {})["command"] == "python3"
    assert "_expanded_server" not in dir(arm_x_tools)

    # Documentation states the rule.
    gotchas = (PROJECT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    bullet = next((b for b in gotchas.split("\n- ") if "server_environment" in b), "")
    assert "LOREKEEPER_*" in bullet and "AWS_*" in bullet

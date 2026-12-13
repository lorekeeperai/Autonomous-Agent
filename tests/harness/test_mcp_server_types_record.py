"""Run-meta's `mcp_server_types`: the transport and target of Lorekeeper and of every other
granted server, and two reads that follow the run's backend - the Lorekeeper-like names left out
and the server the agent arms' pre-run check opens on a machine without the pipeline's settings.

The operator file is a temporary one named by `AA_CONFIG`, `.mcp.json` a temporary project's. No
container is started and no server is opened.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper, mcp_servers
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    excluded_lorekeeper_like,
    mcp_server_types,
    other_mcp_servers,
    preflight_fallback_server,
)

LOREKEEPER = {"command": "python3", "args": ["-m", "lorekeeper.cli", "serve"]}
DEMO = {"command": "demo-server", "args": ["--stdio"]}
DOCS = {"type": "http", "url": "https://mcp.example.test/mcp"}
PLAIN_URL = {"url": "https://mcp.example.test/sse"}
GATEWAY_URL = "https://lk-gw-abc123.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
RUNTIME_ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/tickets-AbC123"
RUNTIME_URL = (
    "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
    f"{quote(RUNTIME_ARN, safe='')}/invocations?qualifier=DEFAULT"
)
HOSTED_LOREKEEPER = (
    "[mcp_servers.lorekeeper]\n"
    'transport = "http"\n'
    f'url = "{GATEWAY_URL}"\n'
    'tool_prefixes = ["lorekeeper-mcp___"]\n'
)
TICKETS = f'[mcp_servers.tickets]\ntransport = "http"\nurl = "{RUNTIME_URL}"\n'
NOTES = '[mcp_servers.notes]\ncommand = "notes-server"\n'
STDIO = {"transport": "stdio", "target": ""}


def _project(tmp_path: Path, servers: dict[str, Any]) -> Path:
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    (project / ".mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return project


def _operator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str) -> None:
    path = tmp_path / "operator.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(path))
    monkeypatch.delenv(project_config.BACKEND_ENV, raising=False)


def test_types_record_lorekeeper_and_other_servers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, HOSTED_LOREKEEPER + TICKETS + NOTES)
    project = _project(
        tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO, "docs": DOCS, "feed": PLAIN_URL}
    )
    servers = other_mcp_servers(project)

    record = mcp_server_types(servers)

    assert record == {
        "lorekeeper": {"transport": "http", "target": "gateway"},
        "demo": STDIO,
        "docs": {"transport": "http", "target": ""},
        "feed": {"transport": "http", "target": ""},
        "tickets": {"transport": "http", "target": "runtime"},
        "notes": STDIO,
    }
    assert next(iter(record)) == "lorekeeper"
    assert json.loads(json.dumps(record)) == record

    # A declaration under a backend's scope table counts for that backend alone.
    scoped = "[agentcore.mcp_servers.lorekeeper]\n" + HOSTED_LOREKEEPER.split("\n", 1)[1]
    _operator(monkeypatch, tmp_path, scoped)
    assert mcp_server_types({})["lorekeeper"] == STDIO
    assert mcp_server_types({}, backend="docker")["lorekeeper"] == STDIO
    hosted = {"transport": "http", "target": "gateway"}
    assert mcp_server_types({}, backend="agentcore")["lorekeeper"] == hosted
    env = {
        project_config.CONFIG_PATH_ENV: str(tmp_path / "operator.toml"),
        project_config.BACKEND_ENV: "agentcore",
    }
    assert mcp_server_types({}, env)["lorekeeper"] == hosted


def test_types_record_defaults_to_stdio(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _operator(monkeypatch, tmp_path, "")
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO})

    assert mcp_server_types({}) == {"lorekeeper": STDIO}
    assert mcp_server_types(other_mcp_servers(project)) == {"lorekeeper": STDIO, "demo": STDIO}


def test_run_meta_carries_the_types_beside_the_surface() -> None:
    for module in ("abx_harness.py", "arm_run.py"):
        source = (Path(abx_harness.__file__).parent / module).read_text(encoding="utf-8")
        assert '"mcp_server_types": ' in source, module
    assert "mcp_server_types=mcp_server_types(others)" in (
        Path(abx_harness.__file__).parent / "arm_run.py"
    ).read_text(encoding="utf-8")


def test_excluded_names_follow_the_backend_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    text = f'[agentcore.mcp_servers.lorekeeper-gw]\ntransport = "http"\nurl = "{GATEWAY_URL}"\n'
    _operator(monkeypatch, tmp_path, text)
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "lorekeeper-proxy": DEMO})

    assert excluded_lorekeeper_like(project) == ["lorekeeper-proxy"]
    monkeypatch.setenv(project_config.BACKEND_ENV, "agentcore")
    assert excluded_lorekeeper_like(project) == ["lorekeeper-gw", "lorekeeper-proxy"]


def test_fallback_opens_the_declared_hosted_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, HOSTED_LOREKEEPER)
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER})
    env = {
        project_config.CONFIG_PATH_ENV: str(tmp_path / "operator.toml"),
        "LOREKEEPER_AWS_PROFILE": "store",
        "AWS_REGION": "eu-west-1",
        "ANTHROPIC_API_KEY": "not-the-server's",
    }

    params = preflight_fallback_server(project, env)

    declared = mcp_servers.load(env, "docker")["lorekeeper"]
    assert params.command == sys.executable
    assert params.args == [
        "-m",
        mcp_servers.BRIDGE_MODULE,
        *mcp_servers.bridge_args(declared),
        "--profile-env",
        "LOREKEEPER_AWS_PROFILE",
    ]
    assert params.args[params.args.index("--url") + 1] == GATEWAY_URL
    assert params.env == lorekeeper.server_environment(env)
    assert params.env is not None and "ANTHROPIC_API_KEY" not in params.env


def test_fallback_keeps_the_mcp_json_server_for_stdio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, "")
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER})
    env = {project_config.CONFIG_PATH_ENV: str(tmp_path / "operator.toml"), "LOREKEEPER_X": "1"}

    params = preflight_fallback_server(project, env)

    assert params == abx_harness.preflight_fallback_parameters(LOREKEEPER, env)
    assert (params.command, params.args) == ("python3", ["-m", "lorekeeper.cli", "serve"])


def test_agent_arms_client_is_built_from_the_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, HOSTED_LOREKEEPER)
    asked: list[Any] = []

    def no_settings(env: Any) -> Settings:
        raise ValueError("LOREKEEPER_PYTHON is not set")

    def fallback(project: Any, env: Any) -> Any:
        asked.append(env)
        return preflight_fallback_server(_project(tmp_path, {"lorekeeper": LOREKEEPER}), env)

    monkeypatch.setattr(Settings, "from_env", staticmethod(no_settings))
    monkeypatch.setattr(abx_harness, "preflight_fallback_server", fallback)

    assert abx_harness._preflight_mcp_client(False) is not None
    assert len(asked) == 1
    with pytest.raises(ValueError, match="LOREKEEPER_PYTHON"):
        abx_harness._preflight_mcp_client(True)
    assert len(asked) == 1

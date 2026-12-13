"""The pipeline's Lorekeeper client follows `[mcp_servers.lorekeeper]`: the direct server by
default, the signing bridge for a hosted one.

The hosted server is a `http.server` on `127.0.0.1`, port 0; the credentials are fakes, so a
signature is computed and never verified by AWS.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper, mcp_servers

PREFIX = "lorekeeper-mcp___"
PROFILE_VARIABLE = "LOREKEEPER_AWS_PROFILE"


def tool(name: str) -> dict[str, Any]:
    return {"name": name, "description": name, "inputSchema": {"type": "object"}}


class Hosted:
    """A hosted Lorekeeper: the read tools under a prefix, and the calls it received."""

    def __init__(self) -> None:
        self.tools = [tool(PREFIX + name) for name in sorted(lorekeeper.LOREKEEPER_READ_TOOLS)]
        self.calls: list[str] = []
        self.signed: list[str] = []
        self.url = ""

    def answer(self, body: dict[str, Any]) -> dict[str, Any] | None:
        if "id" not in body:
            return None
        method = body.get("method")
        result: dict[str, Any] = {}
        if method == "initialize":
            result = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": self.tools}
        elif method == "tools/call":
            self.calls.append(body["params"]["name"])
            spaces = [{"space": "demo", "repository": "demo"}]
            result = {"content": [{"type": "text", "text": json.dumps(spaces)}]}
        return {"jsonrpc": "2.0", "id": body["id"], "result": result}


def handler_of(hosted: Hosted) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            hosted.signed.append(self.headers.get("Authorization", ""))
            answer = hosted.answer(body)
            payload = b"" if answer is None else json.dumps(answer).encode("utf-8")
            self.send_response(202 if answer is None else 200)
            if payload:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            if body.get("method") == "initialize":
                self.send_header("Mcp-Session-Id", "session-1")
            self.end_headers()
            self.wfile.write(payload)

    return Handler


@pytest.fixture
def hosted() -> Iterator[Hosted]:
    served = Hosted()
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_of(served))
    served.url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield served
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
        }
    )


def _hosted_table(url: str) -> str:
    return (
        "[mcp_servers.lorekeeper]\n"
        'transport = "http"\n'
        f'url = "{url}"\n'
        'region = "us-west-2"\n'
        f'tool_prefixes = ["{PREFIX}"]\n'
    )


def _environment(tmp_path: Path, table: str = "") -> dict[str, str]:
    """The mapping a caller passes: the operator's file, fake credentials and no ambient identity."""
    path = tmp_path / "operator.toml"
    if table:
        path.write_text(table, encoding="utf-8")
    return {
        "AA_CONFIG": str(path),
        "LOREKEEPER_X": "1",
        "AWS_ACCESS_KEY_ID": "AKIDEXAMPLE",
        "AWS_SECRET_ACCESS_KEY": "secret-example",
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_CONFIG_FILE": str(tmp_path / "no-config"),
        "HTTP_PROXY": "http://proxy.invalid:1",
    }


def _value(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


def test_default_parameters_are_unchanged(tmp_path: Path) -> None:
    settings, env = _settings(tmp_path), _environment(tmp_path)
    for transport in (None, "stdio"):
        params = lorekeeper.lorekeeper_server_parameters(settings, env, transport=transport)
        assert params.command == "/x"
        assert params.args == ["-m", "lorekeeper.cli", "serve"]
        assert params.env == lorekeeper.server_environment(env)
    assert lorekeeper.lorekeeper_server_parameters(settings, env).env is not None
    assert "HTTP_PROXY" not in lorekeeper.server_environment(env)


def test_http_declaration_starts_the_bridge(tmp_path: Path) -> None:
    url = "https://gw-1.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
    table = (
        "[mcp_servers.lorekeeper]\n"
        'transport = "http"\n'
        f'url = "{url}"\n'
        f'tool_prefixes = ["{PREFIX}", "other___"]\n'
        'env_prefixes = ["LOREKEEPER_", "AWS_", "STORE_"]\n'
        "[agentcore.deploy]\n"
        'account = "123456789012"\n'
    )
    env = {**_environment(tmp_path, table), "STORE_Y": "2"}
    params = lorekeeper.lorekeeper_server_parameters(_settings(tmp_path), env)

    assert params.command == sys.executable
    assert params.args[:2] == ["-m", mcp_servers.BRIDGE_MODULE]
    assert _value(params.args, "--url") == url
    assert _value(params.args, "--name") == "lorekeeper"
    assert _value(params.args, "--region") == "eu-west-1"
    assert _value(params.args, "--service") == "bedrock-agentcore"
    prefixes = [
        b for a, b in zip(params.args, params.args[1:], strict=False) if a == "--tool-prefix"
    ]
    assert prefixes == [PREFIX, "other___"]
    assert "--tool" not in params.args
    assert _value(params.args, "--action") == "bedrock-agentcore:InvokeGateway"
    assert _value(params.args, "--resource") == (
        "arn:aws:bedrock-agentcore:eu-west-1:123456789012:gateway/gw-1"
    )
    assert params.args[-2:] == ["--profile-env", PROFILE_VARIABLE]
    assert params.env == lorekeeper.server_environment(
        env, prefixes=("LOREKEEPER_", "AWS_", "STORE_")
    )
    assert params.env is not None and params.env["STORE_Y"] == "2"


def test_forced_stdio_ignores_an_http_declaration(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    env = _environment(tmp_path, _hosted_table("http://127.0.0.1:9/mcp"))
    forced = lorekeeper.lorekeeper_server_parameters(settings, env, transport="stdio")
    assert forced.command == "/x"
    assert forced.args == ["-m", "lorekeeper.cli", "serve"]
    assert forced.env == lorekeeper.server_environment(env)
    declared = lorekeeper.lorekeeper_server_parameters(settings, env)
    assert declared.command == sys.executable


def test_client_lists_bare_names_and_passes_preflight(tmp_path: Path, hosted: Hosted) -> None:
    env = _environment(tmp_path, _hosted_table(hosted.url))
    with lorekeeper.lorekeeper_client(_settings(tmp_path), env) as client:
        tools = client.list_tools_sync()
        names = {lorekeeper.tool_name_of(listed) for listed in tools}
        assert names == set(lorekeeper.LOREKEEPER_READ_TOOLS)
        lorekeeper.preflight(tools, lambda: lorekeeper.list_repositories_via(client))
    assert hosted.calls == [PREFIX + "list_repositories"]
    assert hosted.signed and all(value.startswith("AWS4-HMAC-SHA256") for value in hosted.signed)


def test_missing_tool_through_the_bridge_fails_preflight(tmp_path: Path, hosted: Hosted) -> None:
    hosted.tools = [served for served in hosted.tools if not served["name"].endswith("search_code")]
    env = _environment(tmp_path, _hosted_table(hosted.url))
    with lorekeeper.lorekeeper_client(_settings(tmp_path), env) as client:
        tools = client.list_tools_sync()
        with pytest.raises(lorekeeper.CorpusNotIngested, match="search_code"):
            lorekeeper.preflight(tools, lambda: lorekeeper.list_repositories_via(client))
    assert hosted.calls == []

"""Exit criteria of hosted MCP servers: one declaration serves both grounded arms, the defaults
are the stdio server, one function computes every grant, and another server reaches the arms it
lists.

The hosted server is a `http.server` on `127.0.0.1`, port 0; the credentials are fakes, so a
signature is computed and never verified by AWS. The AgentCore account is the fake one of the
deploy command tests.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from autonomous_agent import mcp_access, project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper, mcp_servers
from autonomous_agent.grounding.hosted_mcp_bridge import BridgeError
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.arm_mcp import (
    bridge_file_name,
    is_bridge_entry,
    lorekeeper_server_document,
    write_container_mcp_configs,
)
from extensions.agentcore.builders_runtime import hosted_statements
from extensions.agentcore.constants import RUNTIMES
from extensions.agentcore.deploy_state import DeploymentState
from tests.unit.test_agentcore_deploy_commands import ACCOUNT, REGION, Harness
from tests.unit.test_agentcore_hosted_access import (
    PolicyAccount,
    _deployed,
    _deployer,
    _mcp,
    _policy,
)

PREFIX = "lorekeeper-mcp___"
GATEWAY_URL = f"https://lk-gw-abc123.gateway.bedrock-agentcore.{REGION}.amazonaws.com/mcp"
SERVED_ARN = f"arn:aws:bedrock-agentcore:{REGION}:{ACCOUNT}:runtime/docs_server-0123456789"
SERVED_URL = (
    f"https://bedrock-agentcore.{REGION}.amazonaws.com/runtimes/{quote(SERVED_ARN, safe='')}"
    "/invocations?qualifier=DEFAULT"
)
GATEWAY_TABLE = f'[mcp_servers.lorekeeper]\ntransport = "http"\nurl = "{GATEWAY_URL}"\n'
RUNTIME_TABLE = f'[mcp_servers.team-docs]\ntransport = "http"\nurl = "{SERVED_URL}"\n'
USER_ARN = f"arn:aws:iam::{ACCOUNT}:user/operator"
LOREKEEPER_ENTRY = {"command": "python3", "args": ["-m", "lorekeeper.cli", "serve"]}
DEMO_ENTRY = {"command": "demo-server", "args": ["--stdio"]}


class Hosted:
    """A hosted Lorekeeper: the read tools under a prefix, the calls and the signatures it got."""

    def __init__(self) -> None:
        self.tools = [
            {"name": PREFIX + name, "description": name, "inputSchema": {"type": "object"}}
            for name in sorted(lorekeeper.LOREKEEPER_READ_TOOLS)
        ]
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


def _handler(hosted: Hosted) -> type[BaseHTTPRequestHandler]:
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
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(served))
    served.url = f"http://127.0.0.1:{server.server_address[1]}/mcp"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield served
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _environment(tmp_path: Path, table: str) -> dict[str, str]:
    """A caller's mapping: an operator file holding `table`, fake credentials, no ambient
    identity."""
    path = tmp_path / "operator.toml"
    path.write_text(table, encoding="utf-8")
    return {
        project_config.CONFIG_PATH_ENV: str(path),
        "LOREKEEPER_PYTHON": "/store/python3",
        "AWS_ACCESS_KEY_ID": "AKIDEXAMPLE",
        "AWS_SECRET_ACCESS_KEY": "secret-example",
        "AWS_EC2_METADATA_DISABLED": "true",
        "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "no-credentials"),
        "AWS_CONFIG_FILE": str(tmp_path / "no-config"),
    }


def _settings(tmp_path: Path, env: dict[str, str]) -> Settings:
    return Settings.from_env(
        {
            project_config.CONFIG_PATH_ENV: env[project_config.CONFIG_PATH_ENV],
            "LOREKEEPER_PYTHON": env["LOREKEEPER_PYTHON"],
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
        }
    )


def _access(env: dict[str, str], refused: bool) -> tuple[int, list[str]]:
    """`mcp-access --dry-run` over `env` with the local identity answered or refused and no
    deployment recorded: its exit code and its lines."""
    lines: list[str] = []

    def prober(decl: mcp_servers.ServerDeclaration, profile: str | None) -> list[str]:
        if refused:
            raise BridgeError("HTTP 403: not authorized", 403)
        return ["search_code"]

    def deploy_access(
        env: Any, dry_run: bool, out: Callable[[str], object], state_path: Any
    ) -> int:
        return mcp_access.EXIT_NOT_DEPLOYED

    code = mcp_access.run(
        argparse.Namespace(command="mcp-access", dry_run=True, state=None),
        env=env,
        out=lines.append,
        prober=prober,
        identity=lambda profile: (USER_ARN, ACCOUNT),
        deploy_access=deploy_access,
    )
    return code, lines


def test_exit_criteria_hosted_lorekeeper_serves_both_arms(tmp_path: Path, hosted: Hosted) -> None:
    table = (
        "[mcp_servers.lorekeeper]\n"
        'transport = "http"\n'
        f'url = "{hosted.url}"\n'
        'region = "us-west-2"\n'
        f'tool_prefixes = ["{PREFIX}"]\n'
    )
    env = _environment(tmp_path, table)
    settings = _settings(tmp_path, env)
    declared = mcp_servers.load(env)[mcp_servers.LOREKEEPER]
    assert declared.hosted

    # Arm X: the pipeline's client reads the hosted server through the bridge.
    with lorekeeper.lorekeeper_client(settings, env) as client:
        tools = client.list_tools_sync()
        names = sorted(lorekeeper.tool_name_of(listed) for listed in tools)
        assert names == sorted(lorekeeper.LOREKEEPER_READ_TOOLS) and len(names) == 9
        lorekeeper.preflight(tools, lambda: lorekeeper.list_repositories_via(client))
    assert hosted.calls == [PREFIX + "list_repositories"]
    assert hosted.signed and all(value.startswith("AWS4-HMAC-SHA256") for value in hosted.signed)

    # Arm B: the per-trial document starts the bridge copy with the same arguments.
    run_dir = tmp_path / "run"
    (document,) = write_container_mcp_configs(
        run_dir,
        "b",
        1,
        lorekeeper=True,
        other={},
        hosted_lorekeeper=mcp_servers.bridge_args(declared),
    )
    copy = run_dir / bridge_file_name("b", 1)
    server = json.loads(document.read_text(encoding="utf-8"))["mcpServers"]["lorekeeper"]
    params = lorekeeper.lorekeeper_server_parameters(settings, env)
    assert params.args[:2] == ["-m", mcp_servers.BRIDGE_MODULE]
    assert params.args[-2:] == ["--profile-env", "LOREKEEPER_AWS_PROFILE"]
    assert server["command"] == "python3"
    assert server["args"] == [str(copy), *params.args[2:-2]]
    assert "--profile-env" not in server["args"]
    assert copy.read_bytes() == mcp_servers.BRIDGE_FILE.read_bytes()


def test_exit_criteria_defaults_unchanged(tmp_path: Path) -> None:
    env = _environment(tmp_path, "")
    settings = _settings(tmp_path, env)
    declared = mcp_servers.load(env)
    assert not any(decl.hosted for decl in declared.values())

    # Arm X: the store server as a child process of the configured interpreter.
    params = lorekeeper.lorekeeper_server_parameters(settings, env)
    assert params.command == "/store/python3"
    assert params.args == ["-m", settings.lorekeeper_module, "serve"]
    assert params.args == ["-m", "lorekeeper.cli", "serve"]
    assert params.env == lorekeeper.server_environment(env)

    # Arm B: the in-image server, and no bridge beside its document.
    server = lorekeeper_server_document({"LOREKEEPER_S3_KB_BUCKET": "kb"})["mcpServers"][
        "lorekeeper"
    ]
    assert [server["command"], *server["args"]] == ["python3", "-m", "lorekeeper.cli", "serve"]
    assert not is_bridge_entry(server)
    assert mcp_servers.BRIDGE_MODULE not in json.dumps(server)
    run_dir = tmp_path / "run"
    written = write_container_mcp_configs(
        run_dir, "b", 1, lorekeeper=True, other={"demo": DEMO_ENTRY}
    )
    assert [path.name for path in written] == ["mcp-b-1.json", "mcp-other-b-1.json"]
    assert sorted(path.name for path in run_dir.iterdir()) == ["mcp-b-1.json", "mcp-other-b-1.json"]
    assert json.loads(written[0].read_text(encoding="utf-8")) == lorekeeper_server_document({})

    # The execution roles hold no server grant, and the access command has nothing to do.
    for runtime in RUNTIMES:
        statements = hosted_statements(runtime, declared, ACCOUNT)
        assert statements == []
        assert _mcp(_policy(runtime, statements)) == []
    assert _access(env, refused=False) == (
        0,
        ["mcp-access: no hosted server is declared - nothing to do"],
    )


@pytest.mark.parametrize(
    ("table", "name", "target"),
    [(GATEWAY_TABLE, "lorekeeper", "gateway"), (RUNTIME_TABLE, "team-docs", "runtime")],
)
def test_exit_criteria_one_policy_function(
    tmp_path: Path, table: str, name: str, target: str
) -> None:
    env = _environment(tmp_path, table)
    servers = mcp_servers.load(env)
    decl = servers[name]
    statement = mcp_servers.iam_statement(decl, ACCOUNT)
    assert mcp_servers.target_of(decl) == target
    assert statement and statement["Action"] == [mcp_servers.ACTIONS[target]]
    action, resources = statement["Action"][0], ", ".join(statement["Resource"])

    # The policy every execution role is given.
    for runtime in RUNTIMES:
        assert _mcp(_policy(runtime, hosted_statements(runtime, servers, ACCOUNT))) == [statement]

    # The plan's line.
    harness = Harness(PolicyAccount(), tmp_path)
    _deployer(harness, DeploymentState.empty(), servers).plan()
    (planned,) = [line for line in harness.lines if line.startswith(f"plan: mcp server {name}: ")]
    assert planned.startswith(f"plan: mcp server {name}: {action} on {resources} -> ")

    # The access command's line for a deployment that holds no grant yet.
    (tmp_path / "deployed").mkdir()
    _account, deployed, state = _deployed(tmp_path / "deployed", {})
    assert _deployer(deployed, state, servers).access(dry_run=True) is True
    added = [line for line in deployed.lines if ": add " in line]
    assert added == [
        f"access: aa-agentcore-{runtime}: add {statement['Sid']} {action} on {resources}"
        for runtime in RUNTIMES
    ]

    # The statement a refused local identity is told to grant.
    code, lines = _access(env, refused=True)
    assert code == 1
    assert f"mcp-access: {name} ({target}) needs {action} on {resources}" in lines
    grant = lines[lines.index(next(line for line in lines if line.endswith(" - grant:"))) + 1]
    assert json.loads(textwrap.dedent(grant)) == statement


def test_exit_criteria_declared_server_per_arm(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = _environment(tmp_path, RUNTIME_TABLE + 'arms = ["a"]\n')
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, env[project_config.CONFIG_PATH_ENV])
    monkeypatch.delenv(project_config.BACKEND_ENV, raising=False)
    project = tmp_path / "project"
    project.mkdir()
    declared_file = project / ".mcp.json"
    declared_file.write_text(
        json.dumps({"mcpServers": {"lorekeeper": LOREKEEPER_ENTRY, "demo": DEMO_ENTRY}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(abx_harness, "declared_mcp_file", lambda project=None: declared_file)
    arms = ["a", "b", "x"]

    others = abx_harness.other_mcp_servers()
    assert sorted(others) == ["demo", "team-docs"]
    surface = abx_harness.mcp_surface(
        arms,
        sorted(others),
        other_by_arm={arm: sorted(abx_harness.servers_of_arm(others, arm)) for arm in arms},
    )
    assert surface["a"]["granted"] == ["demo", "team-docs"]
    assert surface["b"]["granted"] == ["lorekeeper", "demo"]
    assert surface["x"]["granted"] == ["lorekeeper", "demo"]

    run_dir = tmp_path / "run"
    for arm in arms:
        written = abx_harness.write_arm_other_mcp_config(run_dir, arm)
        assert written is not None
        listed = json.loads(written.read_text(encoding="utf-8"))["mcpServers"]
        assert sorted(listed) == surface[arm]["granted"][0 if arm == "a" else 1 :]
        assert ("team-docs" in listed) is (arm == "a")
        if arm == "a":
            assert listed["team-docs"]["command"] == sys.executable
            assert is_bridge_entry(listed["team-docs"])

    servers = mcp_servers.load(env)
    statement = mcp_servers.iam_statement(servers["team-docs"], ACCOUNT)
    granted = {r: hosted_statements(r, servers, ACCOUNT) for r in RUNTIMES}
    assert {r for r, statements in granted.items() if statements} == {"arm", "orchestrator"}
    assert granted["arm"] == granted["orchestrator"] == [statement]

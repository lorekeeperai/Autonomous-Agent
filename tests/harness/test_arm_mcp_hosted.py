"""Arm B's per-trial MCP document with a hosted Lorekeeper server: the document starts the signing
bridge from a per-trial copy the container or the session can read.

The hosted server is a `http.server` on `127.0.0.1`, port 0; the credentials are fakes, so a
signature is computed and never verified by AWS. No container is started: `run_agent_arm` is
driven through its `runner` seam.
"""

from __future__ import annotations

import json
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from autonomous_agent import processes, project_config
from autonomous_agent.grounding import mcp_servers
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import run_agent_arm
from autonomous_agent.harness.arm_container import CONTAINER_ETC
from autonomous_agent.harness.arm_mcp import (
    BRIDGE_INTERPRETER,
    SERVER_CREDENTIAL_EXPANSIONS,
    bridge_file_name,
    lorekeeper_server_document,
    write_container_mcp_configs,
)
from autonomous_agent.harness.task import Task

PREFIX = "lorekeeper-mcp___"
GATEWAY_URL = "https://lk-gw-abc123.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
RUNTIME = "/usr/bin/docker"
IMAGE = "aa-arm:test"
CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIAEXAMPLE",
    "AWS_SECRET_ACCESS_KEY": "secret",
    "AWS_SESSION_TOKEN": "token",
}
STORE = {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket", "LOREKEEPER_AWS_REGION": "us-east-1"}
STORE_CREDS = {
    "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREKEY",
    "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
    "LOREKEEPER_AWS_SESSION_TOKEN": "store-token",
}
TASK = Task(id="t", title="t", prompt="do the thing", hypothesis="h")
PROXY_VARIABLES = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)
CREDENTIAL_VARIABLES = (
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
)


def _operator(tmp_path: Path, url: str | None, *, region: str = "") -> dict[str, str]:
    """An environment naming a temporary operator file: a hosted Lorekeeper at `url`, or the
    defaults when `url` is `None`."""
    text = ""
    if url is not None:
        text = (
            "[mcp_servers.lorekeeper]\n"
            'transport = "http"\n'
            f'url = "{url}"\n'
            f'tool_prefixes = ["{PREFIX}"]\n'
        )
        if region:
            text += f'region = "{region}"\n'
    path = tmp_path / "operator.toml"
    path.write_text(text, encoding="utf-8")
    return {project_config.CONFIG_PATH_ENV: str(path)}


def _hosted_args(env: dict[str, str], backend: str = "docker") -> list[str]:
    declared = mcp_servers.load(env, backend)[mcp_servers.LOREKEEPER]
    assert declared.hosted
    return mcp_servers.bridge_args(declared)


class _Runner:
    """A `subprocess.run` stand-in: records every call and answers with an empty stream."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        self.calls.append((argv, dict(kwargs)))
        return processes.completed(list(argv), 0, stdout="", stderr="")


class _Session(NamedTuple):
    status: str
    returncode: int
    stderr_tail: str


class _Launcher:
    """A stand-in for the AgentCore arm launcher: records the launch."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def launch(self, **kw: Any) -> _Session:
        self.calls.append(kw)
        Path(kw["stream_path"]).write_text("", encoding="utf-8")
        return _Session("exited", 0, "")


def _launch(run_dir: Path, env: dict[str, str], runner: _Runner, **kw: Any) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    worktree = run_dir / "wt-b-1"
    worktree.mkdir(exist_ok=True)
    kw.setdefault("runtime", RUNTIME)
    run_agent_arm(
        TASK,
        worktree,
        run_dir / "stream-b-1.jsonl",
        run_dir / "mcp.json",
        "us.anthropic.claude-fable-5-1",
        5,
        image=IMAGE,
        runner=runner,
        credentials=CREDS,
        store_credentials=STORE_CREDS,
        env={**STORE, "AWS_REGION": "eu-west-1", **env},
        **kw,
    )


def _server(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text(encoding="utf-8"))
    assert list(document["mcpServers"]) == ["lorekeeper"]
    server: dict[str, Any] = document["mcpServers"]["lorekeeper"]
    return server


def tool(name: str) -> dict[str, Any]:
    return {"name": name, "description": name, "inputSchema": {"type": "object"}}


class Hosted:
    """A hosted MCP server that prefixes its tools: what it serves and what it received."""

    def __init__(self) -> None:
        self.tools = [tool(PREFIX + "search_code"), tool(PREFIX + "get_document")]
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        self.url = ""

    def answer(self, body: dict[str, Any]) -> dict[str, Any] | None:
        if "id" not in body:
            return None
        method = body.get("method")
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2025-03-26",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fake", "version": "1"},
            }
        elif method == "tools/list":
            result = {"tools": self.tools}
        else:
            result = {}
        return {"jsonrpc": "2.0", "id": body["id"], "result": result}


def handler_of(hosted: Hosted) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, payload: bytes, session: bool) -> None:
            self.send_response(status)
            if payload:
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            if session:
                self.send_header("Mcp-Session-Id", "session-1")
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            hosted.requests.append(({k.lower(): v for k, v in self.headers.items()}, body))
            answer = hosted.answer(body)
            if answer is None:
                self._send(202, b"", False)
                return
            payload = json.dumps(answer).encode("utf-8")
            self._send(200, payload, body.get("method") == "initialize")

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


def test_default_documents_are_unchanged(tmp_path: Path) -> None:
    today = {
        "mcpServers": {
            "lorekeeper": {
                "command": "python3",
                "args": ["-m", "lorekeeper.cli", "serve"],
                "env": {**dict(sorted(STORE.items())), **SERVER_CREDENTIAL_EXPANSIONS},
            }
        }
    }
    assert lorekeeper_server_document(STORE) == today
    assert lorekeeper_server_document(STORE, hosted=None) == today
    ambient = lorekeeper_server_document(STORE, ambient_identity=True, hosted=None)
    assert ambient == lorekeeper_server_document(STORE, ambient_identity=True)
    assert ambient["mcpServers"]["lorekeeper"]["env"] == {
        **STORE,
        "AWS_REGION": SERVER_CREDENTIAL_EXPANSIONS["AWS_REGION"],
    }

    plain = write_container_mcp_configs(
        tmp_path / "plain", "b", 1, lorekeeper=True, other={}, lorekeeper_env=STORE
    )
    explicit = write_container_mcp_configs(
        tmp_path / "explicit",
        "b",
        1,
        lorekeeper=True,
        other={},
        lorekeeper_env=STORE,
        hosted_lorekeeper=None,
        bridge_location=None,
    )
    assert [p.name for p in plain] == [p.name for p in explicit] == ["mcp-b-1.json"]
    assert plain[0].read_bytes() == explicit[0].read_bytes()
    assert plain[0].read_text(encoding="utf-8") == json.dumps(today, indent=2)

    stdio = _operator(tmp_path, None)
    assert not mcp_servers.load(stdio, "docker")[mcp_servers.LOREKEEPER].hosted
    runner = _Runner()
    _launch(tmp_path / "run", stdio, runner)
    assert (tmp_path / "run" / "mcp-b-1.json").read_bytes() == plain[0].read_bytes()


def test_hosted_document_runs_the_mounted_bridge(tmp_path: Path) -> None:
    args = _hosted_args(_operator(tmp_path, GATEWAY_URL))
    assert args[:2] == ["--url", GATEWAY_URL]
    assert args[args.index("--tool-prefix") + 1] == PREFIX
    location = f"{CONTAINER_ETC}/{bridge_file_name('b', 1)}"
    assert location == "/etc/arm/mcp-bridge-b-1.py"
    assert BRIDGE_INTERPRETER == "python3"

    document = lorekeeper_server_document(STORE, hosted=[location, *args])

    assert document == {
        "mcpServers": {
            "lorekeeper": {
                "command": "python3",
                "args": ["/etc/arm/mcp-bridge-b-1.py", *args],
                "env": dict(SERVER_CREDENTIAL_EXPANSIONS),
            }
        }
    }
    text = json.dumps(document)
    assert "LOREKEEPER_S3_" not in text
    assert "--profile-env" not in text

    (path,) = write_container_mcp_configs(
        tmp_path / "run",
        "b",
        1,
        lorekeeper=True,
        other={},
        lorekeeper_env=STORE,
        hosted_lorekeeper=args,
        bridge_location=location,
    )
    assert json.loads(path.read_text(encoding="utf-8")) == document


def test_hosted_document_under_ambient_identity_names_no_credential(tmp_path: Path) -> None:
    args = _hosted_args(_operator(tmp_path, GATEWAY_URL), "agentcore")
    location = str(tmp_path / "run" / bridge_file_name("b", 1))

    document = lorekeeper_server_document(STORE, ambient_identity=True, hosted=[location, *args])

    server = document["mcpServers"]["lorekeeper"]
    assert server["command"] == "python3"
    assert server["args"] == [location, *args]
    assert server["env"] == {"AWS_REGION": SERVER_CREDENTIAL_EXPANSIONS["AWS_REGION"]}
    text = json.dumps(document)
    assert "ACCESS_KEY" not in text and "SESSION_TOKEN" not in text
    assert "LOREKEEPER_S3_" not in text


def test_bridge_copy_is_written_beside_the_document_and_equals_the_source(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    args = _hosted_args(_operator(tmp_path, GATEWAY_URL))

    configs = write_container_mcp_configs(
        run_dir,
        "b",
        2,
        lorekeeper=True,
        other={"demo": {"command": "demo-server"}},
        lorekeeper_env=STORE,
        hosted_lorekeeper=args,
        bridge_location=f"{CONTAINER_ETC}/{bridge_file_name('b', 2)}",
    )

    assert configs == (run_dir / "mcp-b-2.json", run_dir / "mcp-other-b-2.json")
    copy = run_dir / "mcp-bridge-b-2.py"
    assert copy.parent == configs[0].parent
    assert copy.read_bytes() == mcp_servers.BRIDGE_FILE.read_bytes()


def test_no_bridge_copy_without_a_hosted_server(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    args = _hosted_args(_operator(tmp_path, GATEWAY_URL))

    write_container_mcp_configs(run_dir, "b", 1, lorekeeper=True, other={}, lorekeeper_env=STORE)
    write_container_mcp_configs(
        run_dir,
        "a",
        1,
        lorekeeper=False,
        other={"demo": {"command": "demo-server"}},
        hosted_lorekeeper=args,
        bridge_location=f"{CONTAINER_ETC}/{bridge_file_name('a', 1)}",
    )

    assert sorted(p.name for p in run_dir.iterdir()) == ["mcp-b-1.json", "mcp-other-a-1.json"]

    stdio_run = tmp_path / "stdio-run"
    _launch(stdio_run, _operator(tmp_path, None), _Runner())
    assert not list(stdio_run.glob("mcp-bridge-*"))


def test_run_agent_arm_mounts_the_bridge_copy(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    env = _operator(tmp_path, GATEWAY_URL)
    runner = _Runner()

    _launch(run_dir, env, runner)

    copy = run_dir / "mcp-bridge-b-1.py"
    assert copy.read_bytes() == mcp_servers.BRIDGE_FILE.read_bytes()
    ((argv, _),) = runner.calls
    binds = [argv[i + 1] for i, word in enumerate(argv) if word == "-v"]
    assert f"{copy}:/etc/arm/mcp-bridge-b-1.py:ro" in binds
    assert f"{run_dir / 'mcp-b-1.json'}:/etc/arm/mcp-b-1.json:ro" in binds
    inside = argv[argv.index(IMAGE) + 1 :]
    assert inside[inside.index("--mcp-config") + 1] == "/etc/arm/mcp-b-1.json"
    assert not any("mcp-bridge" in word for word in inside)
    server = _server(run_dir / "mcp-b-1.json")
    assert server == {
        "command": "python3",
        "args": ["/etc/arm/mcp-bridge-b-1.py", *_hosted_args(env)],
        "env": dict(SERVER_CREDENTIAL_EXPANSIONS),
    }


def test_launcher_document_names_the_run_directory_path(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    env = _operator(tmp_path, GATEWAY_URL)
    launcher = _Launcher()

    _launch(run_dir, env, _Runner(), runtime=None, launcher=launcher)

    copy = run_dir / "mcp-bridge-b-1.py"
    assert copy.read_bytes() == mcp_servers.BRIDGE_FILE.read_bytes()
    server = _server(run_dir / "mcp-b-1.json")
    assert server == {
        "command": "python3",
        "args": [str(copy), *_hosted_args(env, "agentcore")],
        "env": {"AWS_REGION": SERVER_CREDENTIAL_EXPANSIONS["AWS_REGION"]},
    }
    (call,) = launcher.calls
    argv = list(call["argv"])
    assert argv[argv.index("--mcp-config") + 1] == str(run_dir / "mcp-b-1.json")
    assert not any("mcp-bridge" in str(word) for word in argv)


def test_mounted_bridge_answers_over_stdio(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in (*PROXY_VARIABLES, *CREDENTIAL_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example")
    run_dir = tmp_path / "run"
    runner = _Runner()
    _launch(run_dir, _operator(tmp_path, hosted.url, region="us-west-2"), runner)
    ((argv, _),) = runner.calls
    volumes = [argv[i + 1].split(":") for i, word in enumerate(argv) if word == "-v"]
    binds = {volume[1]: volume[0] for volume in volumes}
    server = _server(run_dir / "mcp-b-1.json")
    mounted, *arguments = server["args"]
    lines = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]

    done = processes.run(
        [sys.executable, binds[mounted], *arguments, "--timeout", "10"],
        input="".join(json.dumps(line) + "\n" for line in lines),
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        check=False,
    )

    assert done.returncode == 0, done.stderr
    answers = [json.loads(line) for line in done.stdout.splitlines()]
    assert [answer["id"] for answer in answers] == [1, 2]
    assert [entry["name"] for entry in answers[1]["result"]["tools"]] == [
        "search_code",
        "get_document",
    ]
    headers = next(h for h, body in hosted.requests if body.get("method") == "tools/list")
    assert "AWS4-HMAC-SHA256" in headers["authorization"]


def test_host_record_is_the_in_process_bridge_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    env = _operator(tmp_path, GATEWAY_URL)
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, env[project_config.CONFIG_PATH_ENV])

    path = abx_harness.write_mcp_config(tmp_path / "run" / "mcp.json", project=project)

    assert json.loads(path.read_text(encoding="utf-8")) == {
        "mcpServers": {
            "lorekeeper": {
                "command": sys.executable,
                "args": ["-m", mcp_servers.BRIDGE_MODULE, *_hosted_args(env)],
                "env": {},
            }
        }
    }

    _operator(tmp_path, None)
    stdio = abx_harness.write_mcp_config(tmp_path / "stdio" / "mcp.json", project=project)
    assert json.loads(stdio.read_text(encoding="utf-8")) == lorekeeper_server_document({})

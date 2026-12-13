"""The signing bridge between a stdio MCP client and a hosted MCP server.

The hosted server is a `http.server` on `127.0.0.1`, port 0, that records every request it
receives; the credentials are fakes, so a signature is computed and never verified by AWS.
"""

from __future__ import annotations

import ast
import json
import socket
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from botocore.credentials import Credentials

from autonomous_agent import processes
from autonomous_agent.grounding import hosted_mcp_bridge as bridge_module
from autonomous_agent.grounding.hosted_mcp_bridge import (
    Bridge,
    BridgeError,
    main,
    probe,
    region_of,
    strip_prefix,
)

BRIDGE_FILE = Path(bridge_module.__file__).resolve()
PREFIX = "lorekeeper-mcp___"
CREDENTIALS = Credentials("AKIDEXAMPLE", "secret-example")
PROXY_VARIABLES = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)
CREDENTIAL_VARIABLES = (
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_PROFILE",
    "AWS_DEFAULT_PROFILE",
    "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_WEB_IDENTITY_TOKEN_FILE",
    "AWS_ROLE_ARN",
)


def tool(name: str) -> dict[str, Any]:
    return {"name": name, "description": name, "inputSchema": {"type": "object"}}


class Hosted:
    """A hosted MCP server: what it serves and what it received."""

    def __init__(self) -> None:
        self.tools: list[dict[str, Any]] = [tool(PREFIX + "search_code"), tool("plain_tool")]
        self.status = 200
        self.stream: set[str] = set()
        self.session_id = "session-1"
        self.requests: list[tuple[dict[str, str], dict[str, Any]]] = []
        self.url = ""

    def bodies(self, method: str) -> list[dict[str, Any]]:
        return [body for _, body in self.requests if body.get("method") == method]

    def headers(self, method: str) -> dict[str, str]:
        return next(headers for headers, body in self.requests if body.get("method") == method)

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
        elif method == "tools/call":
            name = body["params"]["name"]
            result = {"content": [{"type": "text", "text": f"called {name}"}]}
        else:
            result = {}
        return {"jsonrpc": "2.0", "id": body["id"], "result": result}


def handler_of(hosted: Hosted) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, status: int, content_type: str, payload: bytes, session: bool) -> None:
            self.send_response(status)
            if payload:
                self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            if session:
                self.send_header("Mcp-Session-Id", hosted.session_id)
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            hosted.requests.append(({k.lower(): v for k, v in self.headers.items()}, body))
            if hosted.status != 200:
                self._send(hosted.status, "application/json", b'{"message": "refused"}', False)
                return
            answer = hosted.answer(body)
            if answer is None:
                self._send(202, "", b"", False)
                return
            session = body.get("method") == "initialize"
            if body.get("method") in hosted.stream:
                progress = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}
                text = "".join(
                    f"event: message\ndata: {json.dumps(message)}\n\n"
                    for message in (progress, answer)
                )
                self._send(200, "text/event-stream", text.encode("utf-8"), session)
                return
            self._send(200, "application/json", json.dumps(answer).encode("utf-8"), session)

    return Handler


@pytest.fixture(autouse=True)
def no_proxy_and_no_ambient_identity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in (*PROXY_VARIABLES, *CREDENTIAL_VARIABLES):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))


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


def bridge_to(hosted: Hosted, **options: Any) -> Bridge:
    options.setdefault("region", "us-west-2")
    options.setdefault("credentials", CREDENTIALS)
    options.setdefault("prefixes", [PREFIX])
    options.setdefault("timeout", 10.0)
    return Bridge(hosted.url, **options)


def request(method: str, identifier: int = 1, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": identifier, "method": method, "params": params}


def closed_port() -> int:
    with socket.socket() as probe_socket:
        probe_socket.bind(("127.0.0.1", 0))
        return int(probe_socket.getsockname()[1])


def test_request_is_signed_and_forwarded(hosted: Hosted) -> None:
    bridge = bridge_to(hosted, service="bedrock-agentcore", region="eu-west-1")
    message = request("initialize", protocolVersion="2025-03-26")

    answers = bridge.handle(message)

    headers, body = hosted.requests[0]
    assert body == message
    assert answers[0]["id"] == 1 and "result" in answers[0]
    authorization = headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/")
    assert "/eu-west-1/bedrock-agentcore/aws4_request" in authorization
    assert "SignedHeaders=" in authorization and "host" in authorization
    assert "Signature=" in authorization
    assert headers["content-type"] == "application/json"
    assert headers["accept"] == "application/json, text/event-stream"
    assert "x-amz-date" in headers


def test_tools_list_strips_listed_prefixes(hosted: Hosted) -> None:
    answers = bridge_to(hosted).handle(request("tools/list"))

    assert [entry["name"] for entry in answers[0]["result"]["tools"]] == [
        "search_code",
        "plain_tool",
    ]
    assert strip_prefix(PREFIX + "search_code", [PREFIX]) == "search_code"
    assert strip_prefix("plain_tool", [PREFIX]) == "plain_tool"
    assert strip_prefix(PREFIX + "search_code", []) == PREFIX + "search_code"


def test_tools_call_maps_the_bare_name_back(hosted: Hosted) -> None:
    bridge = bridge_to(hosted)
    bridge.handle(request("tools/list"))

    answers = bridge.handle(request("tools/call", 2, name="search_code", arguments={"q": "x"}))
    bridge.handle(request("tools/call", 3, name="plain_tool", arguments={}))
    bridge.handle(request("tools/call", 4, name="unknown_tool", arguments={}))

    assert [body["params"]["name"] for body in hosted.bodies("tools/call")] == [
        PREFIX + "search_code",
        "plain_tool",
        "unknown_tool",
    ]
    assert hosted.bodies("tools/call")[0]["params"]["arguments"] == {"q": "x"}
    assert answers[0]["result"]["content"][0]["text"] == f"called {PREFIX}search_code"


def test_tools_call_before_any_listing_lists_first(hosted: Hosted) -> None:
    bridge_to(hosted).handle(request("tools/call", 7, name="search_code", arguments={}))

    assert len(hosted.bodies("tools/list")) == 1
    assert hosted.bodies("tools/call")[0]["params"]["name"] == PREFIX + "search_code"


def test_allow_list_hides_other_tools(hosted: Hosted) -> None:
    hosted.tools.append(tool(PREFIX + "get_document"))
    bridge = bridge_to(hosted, allowed=["search_code"])

    answers = bridge.handle(request("tools/list"))
    refused = bridge.handle(request("tools/call", 2, name="get_document", arguments={}))

    assert [entry["name"] for entry in answers[0]["result"]["tools"]] == ["search_code"]
    assert "get_document" in refused[0]["error"]["message"]
    assert hosted.bodies("tools/call") == []


def test_prefix_clash_is_a_json_rpc_error(hosted: Hosted) -> None:
    hosted.tools = [tool("one___search_code"), tool("two___search_code")]
    bridge = bridge_to(hosted, prefixes=["one___", "two___"], name="lorekeeper")

    answers = bridge.handle(request("tools/list", 5))

    assert answers[0]["id"] == 5 and "result" not in answers[0]
    message = answers[0]["error"]["message"]
    assert "search_code" in message and "one___" in message and "two___" in message
    assert "[mcp_servers.lorekeeper]" in message


def test_event_stream_answer_is_forwarded(hosted: Hosted) -> None:
    hosted.stream.add("tools/list")

    answers = bridge_to(hosted).handle(request("tools/list", 9))

    assert len(answers) == 2
    assert answers[0]["method"] == "notifications/progress"
    assert answers[1]["id"] == 9
    assert [entry["name"] for entry in answers[1]["result"]["tools"]] == [
        "search_code",
        "plain_tool",
    ]


def test_session_and_protocol_headers_ride_after_initialize(hosted: Hosted) -> None:
    bridge = bridge_to(hosted)

    bridge.handle(request("initialize", protocolVersion="2025-06-18"))
    silent = bridge.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    bridge.handle(request("tools/list", 2))

    first = hosted.headers("initialize")
    assert "mcp-session-id" not in first and "mcp-protocol-version" not in first
    assert silent == []
    for method in ("notifications/initialized", "tools/list"):
        headers = hosted.headers(method)
        assert headers["mcp-session-id"] == "session-1"
        assert headers["mcp-protocol-version"] == "2025-03-26"
        assert "mcp-session-id" in headers["authorization"]


def test_forbidden_names_the_action_resource_and_command(hosted: Hosted) -> None:
    hosted.status = 403
    resource = "arn:aws:bedrock-agentcore:us-west-2:111122223333:gateway/gw-1"
    bridge = bridge_to(
        hosted, name="lorekeeper", action="bedrock-agentcore:InvokeGateway", resource=resource
    )

    answers = bridge.handle(request("initialize", 3))

    error = answers[0]["error"]
    assert answers[0]["id"] == 3 and error["code"] == -32000
    assert "403" in error["message"]
    assert "bedrock-agentcore:InvokeGateway" in error["message"]
    assert resource in error["message"]
    assert "autonomous-agent mcp-access" in error["message"]
    with pytest.raises(BridgeError) as refused:
        probe(bridge)
    assert refused.value.status == 403 and resource in str(refused.value)


def test_unreachable_host_names_the_host_and_the_egress() -> None:
    port = closed_port()
    bridge = Bridge(
        f"http://127.0.0.1:{port}/mcp", region="us-west-2", credentials=CREDENTIALS, timeout=5.0
    )

    answers = bridge.handle(request("initialize", 4))

    error = answers[0]["error"]
    assert answers[0]["id"] == 4 and error["code"] == -32000
    assert "127.0.0.1" in error["message"]
    assert "VPC endpoint or NAT egress" in error["message"]


def test_not_found_names_the_url_key(hosted: Hosted) -> None:
    hosted.status = 404

    answers = bridge_to(hosted, name="docs").handle(request("initialize", 6))

    error = answers[0]["error"]
    assert error["code"] == -32000 and "404" in error["message"]
    assert "`url`" in error["message"] and "[mcp_servers.docs]" in error["message"]


def test_failed_notification_is_one_stderr_line(
    hosted: Hosted, capsys: pytest.CaptureFixture[str]
) -> None:
    hosted.status = 404

    answers = bridge_to(hosted).handle({"jsonrpc": "2.0", "method": "notifications/initialized"})

    assert answers == []
    assert len(capsys.readouterr().err.splitlines()) == 1


def test_no_credentials_is_an_initialize_error(hosted: Hosted) -> None:
    bridge = Bridge(hosted.url, region="us-west-2", prefixes=[PREFIX], timeout=5.0)

    answers = bridge.handle(request("initialize", 8))

    error = answers[0]["error"]
    assert answers[0]["id"] == 8 and error["code"] == -32000
    assert "no AWS credentials were found" in error["message"]
    assert hosted.requests == []


def test_region_defaults_to_the_url(monkeypatch: pytest.MonkeyPatch) -> None:
    gateway = "https://gw-abc123.gateway.bedrock-agentcore.eu-central-1.amazonaws.com/mcp"
    runtime = (
        "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
        "arn%3Aaws%3Abedrock-agentcore%3Aus-east-1%3A111122223333%3Aruntime%2Fr-1/invocations"
        "?qualifier=DEFAULT"
    )
    assert region_of(gateway) == "eu-central-1"
    assert region_of(runtime) == "us-east-1"
    assert region_of("http://127.0.0.1:8080/mcp") == ""
    assert Bridge(gateway, credentials=CREDENTIALS).region == "eu-central-1"
    assert Bridge(gateway, region="us-west-2", credentials=CREDENTIALS).region == "us-west-2"
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ap-south-1")
    assert Bridge("http://127.0.0.1:1/mcp", credentials=CREDENTIALS).region == "ap-south-1"
    monkeypatch.setenv("AWS_REGION", "ap-south-2")
    assert Bridge("http://127.0.0.1:1/mcp", credentials=CREDENTIALS).region == "ap-south-2"


def test_probe_lists_the_bare_names(hosted: Hosted) -> None:
    assert probe(bridge_to(hosted)) == ["search_code", "plain_tool"]
    assert [body["method"] for _, body in hosted.requests] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
    ]


def test_runs_as_a_plain_file_over_stdio(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example")
    lines = [
        request("initialize", 1, protocolVersion="2025-03-26"),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        request("tools/list", 2),
    ]

    done = processes.run(
        [
            sys.executable,
            str(BRIDGE_FILE),
            "--url",
            hosted.url,
            "--region",
            "us-west-2",
            "--tool-prefix",
            PREFIX,
            "--tool",
            "search_code",
            "--timeout",
            "10",
        ],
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
    assert answers[0]["result"]["protocolVersion"] == "2025-03-26"
    assert [entry["name"] for entry in answers[1]["result"]["tools"]] == ["search_code"]
    assert "AWS4-HMAC-SHA256" in hosted.headers("tools/list")["authorization"]


def test_main_needs_a_url(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([])
    assert stopped.value.code == 2
    assert "--url" in capsys.readouterr().err


def test_imports_nothing_of_the_project() -> None:
    tree = ast.parse(BRIDGE_FILE.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import reads the project"
            roots.add((node.module or "").split(".")[0])
    foreign = sorted(root for root in roots if root not in sys.stdlib_module_names)
    assert foreign == ["botocore"]

"""The pre-run MCP checks refuse a run before any trial is paid for: a wrong declaration, a
hosted server that refuses the caller, cannot be reached or lists one tool twice, and a hosted
Lorekeeper that does not serve the store the environment names.

The hosted server is a `http.server` on `127.0.0.1`, port 0; the credentials are fakes, so a
signature is computed and never verified by AWS. The only processes are the signing bridges the
MCP client starts.
"""

from __future__ import annotations

import inspect
import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import pytest

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    declared_servers,
    hosted_store_check,
    hosted_store_refusal,
    lorekeeper_health_check,
    mcp_config_refusal,
    mcp_preflight_refusal,
    other_mcp_refusal,
    other_mcp_servers,
    run_backend,
    write_mcp_config,
)

PREFIX = "lorekeeper-mcp___"
ACTION = "bedrock-agentcore:InvokeGateway"
ARN = "arn:aws:bedrock-agentcore:us-west-2:123456789012:gateway/gw-1"
GATEWAY_URL = "https://gw-1.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
GROUNDED = ("b", "x")


def tool(name: str) -> dict[str, Any]:
    return {"name": name, "description": name, "inputSchema": {"type": "object"}}


class Hosted:
    """A hosted server: its tools, the spaces it lists, and the HTTP status it answers with."""

    def __init__(self) -> None:
        self.tools = [tool(PREFIX + name) for name in sorted(lorekeeper.LOREKEEPER_READ_TOOLS)]
        self.spaces = ["s1", "s2"]
        self.status = 200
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
            rows = [{"space_id": space, "last_commit_sha": "c0ffee"} for space in self.spaces]
            result = {"content": [{"type": "text", "text": json.dumps(rows)}]}
        return {"jsonrpc": "2.0", "id": body["id"], "result": result}


def handler_of(hosted: Hosted) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            if hosted.status != 200:
                payload = b'{"message": "not authorized"}'
                self.send_response(hosted.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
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


def closed_url() -> str:
    """The address of a port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return f"http://127.0.0.1:{port}/mcp"


def hosted_table(url: str, name: str = "lorekeeper", prefixes: tuple[str, ...] = (PREFIX,)) -> str:
    listed = ", ".join(f'"{prefix}"' for prefix in prefixes)
    return (
        f"[mcp_servers.{name}]\n"
        'transport = "http"\n'
        f'url = "{url}"\n'
        'region = "us-west-2"\n'
        'target = "gateway"\n'
        f'arn = "{ARN}"\n'
        f"tool_prefixes = [{listed}]\n"
    )


def operator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, table: str) -> None:
    """The operator's file and an identity made of fake keys, in the process environment."""
    path = tmp_path / "operator.toml"
    path.write_text(table, encoding="utf-8")
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(path))
    for name in ("AWS_PROFILE", "AWS_SESSION_TOKEN", "LOREKEEPER_AWS_PROFILE", "AA_AGENT_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret-example")
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "no-credentials"))
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "no-config"))


def settings(tmp_path: Path) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "operator.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
        }
    )


def lorekeeper_refusal(tmp_path: Path) -> str:
    """The refusal of a grounded selection, through a real client of the declared server."""
    client = lorekeeper.lorekeeper_client(settings(tmp_path))
    return mcp_preflight_refusal(GROUNDED, client=client)


def store_env() -> dict[str, str]:
    """The process environment, naming a store."""
    return {**abx_harness.os.environ, "LOREKEEPER_S3_KB_BUCKET": "kb-bucket"}


class Listing:
    """A client whose `list_repositories` answers `spaces`, or raises `error`."""

    def __init__(self, spaces: list[str] | None = None, error: Exception | None = None) -> None:
        self.spaces = spaces or []
        self.error = error
        self.opened = 0

    def __enter__(self) -> Self:
        self.opened += 1
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def call_tool_sync(self, tool_use_id: str, name: str, arguments: Any) -> dict[str, Any]:
        if self.error is not None:
            raise self.error
        rows = [{"space_id": space} for space in self.spaces]
        return {"content": [{"text": json.dumps(rows)}]}


def test_config_finding_is_refused_first(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    operator(
        monkeypatch,
        tmp_path,
        '[mcp_servers.lorekeeper]\ntransport = "http"\n'
        '[mcp_servers.tickets]\ntransport = "carrier"\ncommand = "x"\n',
    )

    refusal = mcp_config_refusal()

    assert '[mcp_servers.lorekeeper] `url` is not set and `transport` is "http"' in refusal
    assert '[mcp_servers.tickets] `transport` is "carrier"' in refusal
    assert "refused before any trial was paid for" in refusal
    assert "autonomous_agent.toml" in refusal
    assert refusal == mcp_config_refusal(dict(abx_harness.os.environ))

    for entry, check in (
        (abx_harness.main, '_refused("mcp-config", mcp_config_refusal())'),
        (abx_benchmark._run_task, "mcp_config_refusal()"),
    ):
        source = inspect.getsource(entry)
        assert check in source
        assert source.index(check) < source.index("lorekeeper_health_check(")
        assert source.index("lorekeeper_health_check(") < source.index("hosted_store_check(")


def test_no_findings_no_refusal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    operator(monkeypatch, tmp_path, "")
    assert mcp_config_refusal() == ""
    operator(monkeypatch, tmp_path, hosted_table(GATEWAY_URL))
    assert mcp_config_refusal() == ""


def test_forbidden_caller_refusal_names_action_resource_and_command(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hosted.status = 403
    operator(
        monkeypatch,
        tmp_path,
        hosted_table(hosted.url) + hosted_table(hosted.url, "tickets", ("tickets___",)),
    )

    refusal = lorekeeper_refusal(tmp_path)

    assert refusal.startswith("the Lorekeeper MCP server could not answer the pre-spend handshake")
    for said in ("HTTP 403", ACTION, ARN, "autonomous-agent mcp-access"):
        assert said in refusal

    other = other_mcp_refusal(other_mcp_servers(tmp_path), env=abx_harness.os.environ)

    assert other.startswith("other MCP server 'tickets' could not answer the pre-spend handshake")
    for said in ("HTTP 403", ACTION, ARN, "autonomous-agent mcp-access", "[mcp_servers.tickets]"):
        assert said in other


def test_unreachable_server_refusal_names_the_host(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    url = closed_url()
    operator(monkeypatch, tmp_path, hosted_table(url) + hosted_table(url, "tickets", ()))

    refusal = lorekeeper_refusal(tmp_path)
    other = other_mcp_refusal(other_mcp_servers(tmp_path), env=abx_harness.os.environ)

    for text in (refusal, other):
        assert "cannot be reached at 127.0.0.1" in text
        assert "VPC endpoint or NAT egress to 127.0.0.1" in text
        assert "pre-spend handshake" in text


def test_prefix_clash_is_refused(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hosted.tools = [tool("one___search_code"), tool("two___search_code")]
    prefixes = ("one___", "two___")
    operator(
        monkeypatch,
        tmp_path,
        hosted_table(hosted.url, prefixes=prefixes) + hosted_table(hosted.url, "tickets", prefixes),
    )

    refusal = lorekeeper_refusal(tmp_path)
    other = other_mcp_refusal(other_mcp_servers(tmp_path), env=abx_harness.os.environ)

    for text, table in ((refusal, "[mcp_servers.lorekeeper]"), (other, "[mcp_servers.tickets]")):
        assert "serves the tool 'search_code' under two listed prefixes" in text
        assert "'one___' and 'two___'" in text
        assert f"`tool_prefixes` of {table}" in text


def test_hosted_store_missing_spaces_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    direct = [f"s{number}" for number in range(1, 9)]

    refusal = hosted_store_refusal(["s1", "other"], direct)

    assert "7 of the 8 spaces" in refusal
    assert "s2, s3, s4, s5, s6, ..." in refusal
    assert "s7" not in refusal
    assert "does not serve the store named in the environment" in refusal
    assert "another corpus than the one registered" in refusal
    assert "refused before any trial was paid for" in refusal
    assert 'transport = "stdio"' in refusal
    assert "1 of the 2 spaces (s2)" in hosted_store_refusal(["s1"], ["s1", "s2"])

    operator(monkeypatch, tmp_path, hosted_table(GATEWAY_URL))
    checked, verdict = hosted_store_check(
        GROUNDED, ["s1"], env=store_env(), direct_client=Listing(["s1", "s2"])
    )
    assert checked == hosted_store_refusal(["s1"], ["s1", "s2"])
    assert verdict == "would-refuse"


def test_hosted_store_serving_more_spaces_passes(
    hosted: Hosted, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert hosted_store_refusal(["s1", "s2", "s3"], ["s2", "s1"]) == ""
    operator(monkeypatch, tmp_path, hosted_table(GATEWAY_URL))

    passed = hosted_store_check(
        GROUNDED, ["s1", "s2", "s3"], env=store_env(), direct_client=Listing(["s1", "s2"])
    )
    assert passed == ("", "ok: 2 spaces")

    hosted.spaces = ["s1", "s2", "s3"]
    operator(monkeypatch, tmp_path, hosted_table(hosted.url))
    listed = hosted_store_check(
        GROUNDED,
        env=store_env(),
        hosted_client=lorekeeper.lorekeeper_client(settings(tmp_path)),
        direct_client=Listing(["s3"]),
    )
    assert listed == ("", "ok: 1 spaces")


def test_store_not_compared_when_the_direct_store_cannot_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    operator(monkeypatch, tmp_path, hosted_table(GATEWAY_URL))
    for name in ("LOREKEEPER_S3_KB_BUCKET", abx_harness.LOREKEEPER_LOCAL_STORE_KEY):
        monkeypatch.delenv(name, raising=False)

    unnamed = Listing(["s1"])
    refusal, verdict = hosted_store_check(GROUNDED, ["s1"], direct_client=unnamed)
    assert refusal == ""
    assert verdict == "not compared: no store is named in the environment"
    assert unnamed.opened == 0

    failing = Listing(error=RuntimeError("no knowledge store is configured"))
    refusal, verdict = hosted_store_check(GROUNDED, ["s1"], env=store_env(), direct_client=failing)
    assert refusal == ""
    assert verdict == (
        "not compared: the direct server failed " "(RuntimeError: no knowledge store is configured)"
    )

    refusal, verdict = hosted_store_check(
        GROUNDED, ["s1"], env=store_env(), direct_client=Listing()
    )
    assert (refusal, verdict) == ("", "not compared: the direct server lists no space")

    unset = {k: v for k, v in store_env().items() if k != "LOREKEEPER_PYTHON"}
    refusal, verdict = hosted_store_check(GROUNDED, ["s1"], env=unset)
    assert refusal == ""
    assert verdict.startswith("not compared: the direct server cannot be started (")


def test_stdio_declaration_skips_the_store_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    operator(monkeypatch, tmp_path, "")
    unopened = Listing(["s9"])

    assert hosted_store_check(GROUNDED, ["s1"], env=store_env(), direct_client=unopened) == (
        "",
        "not applicable: stdio",
    )

    operator(monkeypatch, tmp_path, hosted_table(GATEWAY_URL))
    assert hosted_store_check(("a",), ["s1"], env=store_env(), direct_client=unopened) == (
        "",
        "not applicable: no grounded arm",
    )
    assert unopened.opened == 0


def test_declarations_follow_the_backend_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    table = hosted_table(GATEWAY_URL).replace("[mcp_servers.", "[agentcore.mcp_servers.")
    table += hosted_table(GATEWAY_URL, "tickets").replace(
        "[mcp_servers.", "[agentcore.mcp_servers."
    )
    operator(monkeypatch, tmp_path, table)
    project = tmp_path / "project"
    project.mkdir()

    assert run_backend() == "docker"
    assert not declared_servers()["lorekeeper"].hosted
    assert "tickets" not in declared_servers()
    assert other_mcp_servers(project) == {}
    assert hosted_store_check(GROUNDED, ["s1"], env=store_env())[1] == "not applicable: stdio"

    monkeypatch.setenv("AA_AGENT_BACKEND", "agentcore")
    for name in ("LOREKEEPER_S3_KB_BUCKET", abx_harness.LOREKEEPER_LOCAL_STORE_KEY):
        monkeypatch.delenv(name, raising=False)

    assert run_backend() == "agentcore"
    assert declared_servers()["lorekeeper"].hosted
    assert declared_servers(backend="docker")["lorekeeper"].hosted is False
    assert list(other_mcp_servers(project)) == ["tickets"]
    document = json.loads(write_mcp_config(tmp_path / "run" / "mcp.json", project).read_text())
    assert "--url" in document["mcpServers"]["lorekeeper"]["args"]
    assert hosted_store_check(GROUNDED, ["s1"])[1].startswith("not compared: no store")
    assert hosted_store_check(GROUNDED, ["s1"], backend="docker")[1] == "not applicable: stdio"

    monkeypatch.setenv("AA_AGENT_BACKEND", "lambda")
    assert run_backend() == "docker"
    monkeypatch.delenv("AA_AGENT_BACKEND")
    (tmp_path / "operator.toml").write_text('agent_backend = "agentcore"\n' + table, "utf-8")
    assert run_backend() == "agentcore"
    assert run_backend({"AA_AGENT_BACKEND": "docker"}) == "docker"


def test_health_check_digs_the_cause_out_of_a_group() -> None:
    class Unopenable:
        def __enter__(self) -> Self:
            cause = ExceptionGroup("unhandled errors", [ValueError("the bridge said why")])
            raise RuntimeError("client failed to initialize") from cause

        def __exit__(self, *exc: object) -> None:
            return None

    health = lorekeeper_health_check(GROUNDED, client=Unopenable())

    assert health.detail.startswith("handshake: RuntimeError: client failed to initialize")
    assert "the bridge said why" in health.detail

"""The `[mcp_servers.<name>]` declarations: target, ARN, IAM statement, bridge arguments, findings."""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import quote

import pytest

from autonomous_agent import project_config as pc
from autonomous_agent.grounding import mcp_servers as ms

ACCOUNT = "123456789012"
GATEWAY_URL = "https://lk-gw-abc123.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
GATEWAY_ARN = f"arn:aws:bedrock-agentcore:eu-west-1:{ACCOUNT}:gateway/lk-gw-abc123"
RUNTIME_ARN = f"arn:aws:bedrock-agentcore:us-east-1:{ACCOUNT}:runtime/my_server-AbC123"
RUNTIME_URL = (
    "https://bedrock-agentcore.us-east-1.amazonaws.com/runtimes/"
    f"{quote(RUNTIME_ARN, safe='')}/invocations?qualifier=DEFAULT"
)
CUSTOM_URL = "https://mcp.example.com/mcp"
NEW_KEYS = ("transport", "url", "region", "service", "target", "arn", "tool_prefixes")


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _env(tmp_path: Path, text: str) -> dict[str, str]:
    return {pc.CONFIG_PATH_ENV: str(_write(tmp_path / "operator.toml", text))}


def _document(name: str = "lorekeeper", **table: object) -> dict[str, object]:
    return {"mcp_servers": {name: table}}


def test_defaults_declare_a_stdio_lorekeeper(tmp_path: Path) -> None:
    servers = ms.load(_env(tmp_path, ""))
    lorekeeper = servers[ms.LOREKEEPER]
    assert lorekeeper.name == "lorekeeper"
    assert lorekeeper.transport == "stdio"
    assert lorekeeper.tool_prefixes == ()
    assert not lorekeeper.hosted
    assert lorekeeper.service == ms.DEFAULT_SERVICE == "bedrock-agentcore"
    assert (lorekeeper.url, lorekeeper.region, lorekeeper.target, lorekeeper.arn) == ("",) * 4
    assert lorekeeper.arms == ("b", "x")
    assert lorekeeper.args == ("-m", "lorekeeper.cli", "serve")
    assert "search_code" in lorekeeper.tools
    assert ms.findings(pc.load_defaults()) == []
    assert ms.resource_arn(lorekeeper, ACCOUNT) == ""
    assert ms.iam_action(lorekeeper) == ""
    assert ms.iam_statement(lorekeeper, ACCOUNT) == {}


def test_gateway_url_gives_target_region_and_arn(tmp_path: Path) -> None:
    assert ms.url_target(GATEWAY_URL) == ("gateway", "eu-west-1", "lk-gw-abc123")
    decl = ms.declaration("lorekeeper", {"transport": "http", "url": GATEWAY_URL})
    assert decl.hosted
    assert ms.target_of(decl) == "gateway"
    assert ms.region_of(decl) == "eu-west-1"
    assert ms.resource_arn(decl, ACCOUNT) == GATEWAY_ARN
    assert ms.resource_arn(decl) == ""
    assert ms.findings(_document(transport="http", url=GATEWAY_URL)) == []
    # The account of the deploy table is kept on the declaration, in either scope shape.
    operator = (
        f'[mcp_servers.lorekeeper]\ntransport = "http"\nurl = "{GATEWAY_URL}"\n'
        f'[agentcore.deploy]\naccount = "{ACCOUNT}"\n'
    )
    for backend in (None, "docker", "agentcore"):
        loaded = ms.load(_env(tmp_path, operator), backend)[ms.LOREKEEPER]
        assert loaded.account == ACCOUNT, backend
        assert ms.resource_arn(loaded) == GATEWAY_ARN, backend
    assert ms.resource_arn(loaded, "999999999999").split(":")[4] == "999999999999"


def test_runtime_url_gives_target_region_and_arn() -> None:
    assert ms.url_target(RUNTIME_URL) == ("runtime", "us-east-1", RUNTIME_ARN)
    decl = ms.declaration("docs", {"transport": "http", "url": RUNTIME_URL})
    assert ms.target_of(decl) == "runtime"
    assert ms.region_of(decl) == "us-east-1"
    assert ms.resource_arn(decl) == RUNTIME_ARN
    assert ms.resource_arn(decl, "999999999999") == RUNTIME_ARN
    assert ms.findings(_document("docs", transport="http", url=RUNTIME_URL)) == []
    assert ms.url_target(CUSTOM_URL) == ("", "", "")
    assert ms.url_target("") == ("", "", "")


def test_explicit_target_and_arn_win_for_a_custom_domain() -> None:
    table = {
        "transport": "http",
        "url": CUSTOM_URL,
        "target": "gateway",
        "arn": GATEWAY_ARN,
        "region": "eu-west-1",
    }
    decl = ms.declaration("lorekeeper", table)
    assert ms.target_of(decl) == "gateway"
    assert ms.region_of(decl) == "eu-west-1"
    assert ms.resource_arn(decl) == GATEWAY_ARN
    assert ms.iam_action(decl) == "bedrock-agentcore:InvokeGateway"
    assert ms.findings({"mcp_servers": {"lorekeeper": table}}) == []
    # An explicit ARN wins over the one the URL gives.
    other = GATEWAY_ARN.replace("lk-gw-abc123", "other")
    explicit = ms.declaration("lorekeeper", {"transport": "http", "url": GATEWAY_URL, "arn": other})
    assert ms.resource_arn(explicit, ACCOUNT) == other
    # Neither shape, and not both keys: one finding naming them.
    for partial in ({}, {"target": "gateway"}, {"arn": GATEWAY_ARN}):
        found = ms.findings(_document(transport="http", url=CUSTOM_URL, **partial))
        assert len(found) == 1, partial
        assert "[mcp_servers.lorekeeper]" in found[0]
        assert "`target`" in found[0] and "`arn`" in found[0]


def test_target_contradicting_the_url_is_a_finding() -> None:
    found = ms.findings(_document(transport="http", url=GATEWAY_URL, target="runtime"))
    assert len(found) == 1
    assert "[mcp_servers.lorekeeper]" in found[0] and "`target`" in found[0]
    assert '"runtime"' in found[0] and '"gateway"' in found[0]
    assert ms.findings(_document(transport="http", url=GATEWAY_URL, target="gateway")) == []


def test_http_without_url_is_a_finding() -> None:
    found = ms.findings(_document("docs", transport="http"))
    assert len(found) == 1
    assert "[mcp_servers.docs]" in found[0] and "`url`" in found[0]
    assert ms.findings(_document("docs", transport="stdio", command="docs-server")) == []


def test_unknown_transport_and_target_are_findings() -> None:
    found = ms.findings(_document(transport="sse", url=GATEWAY_URL, target="lambda"))
    assert len(found) == 2
    assert "`transport`" in found[0] and '"sse"' in found[0]
    assert '"stdio"' in found[0] and '"http"' in found[0]
    assert "`target`" in found[1] and '"lambda"' in found[1]
    assert '"gateway"' in found[1] and '"runtime"' in found[1]
    # The lists: a list of strings, a known arm, no empty prefix.
    shapes = ms.findings(
        {
            "mcp_servers": {
                "docs": {"tool_prefixes": "docs___", "tools": [1], "arms": ["a", "z"]},
                "wiki": {"tool_prefixes": ["wiki___", ""], "arms": "b"},
            }
        }
    )
    text = "\n".join(shapes)
    assert len(shapes) == 5
    assert "[mcp_servers.docs] `tool_prefixes`" in text
    assert "[mcp_servers.docs] `tools`" in text
    assert "[mcp_servers.docs] `arms`" in text and '"z"' in text
    assert "[mcp_servers.wiki] `tool_prefixes`" in text and "empty" in text
    assert "[mcp_servers.wiki] `arms`" in text
    # A finding of a scope table is found too, once.
    scoped = {"agentcore": _document(transport="sse"), "mcp_servers": {"lorekeeper": {}}}
    assert len(ms.findings(scoped)) == 1


def test_lorekeeper_like_server_listing_arm_a_is_a_finding() -> None:
    assert ms.is_lorekeeper_like("lorekeeper")
    assert ms.is_lorekeeper_like("Lorekeeper-GW")
    assert not ms.is_lorekeeper_like("docs")
    for name in ("lorekeeper", "lorekeeper-gw"):
        found = ms.findings(_document(name, arms=["a", "b"]))
        assert len(found) == 1, name
        assert f"[mcp_servers.{name}]" in found[0] and "`arms`" in found[0] and '"a"' in found[0]
        assert ms.findings(_document(name, arms=["b", "x"])) == []
    # Lorekeeper's arms are fixed; a Lorekeeper-like server never defaults to arm A.
    assert ms.declaration("lorekeeper", {"arms": ["a"]}).arms == ("b", "x")
    assert ms.declaration("lorekeeper-gw", {}).arms == ("b", "x")
    assert ms.declaration("lorekeeper-gw", {"arms": ["x"]}).arms == ("x",)


def test_other_server_defaults_to_every_arm() -> None:
    assert ms.ARMS == ("a", "b", "x")
    table = {"command": "docs-server", "args": ["--stdio"], "env": {"DOCS_HOME": "/srv/docs"}}
    servers = ms.declarations({"mcp_servers": {"lorekeeper": {}, "docs": table}})
    assert list(servers) == ["lorekeeper", "docs"]
    docs = servers["docs"]
    assert docs.arms == ("a", "b", "x")
    assert (docs.transport, docs.command, docs.args) == ("stdio", "docs-server", ("--stdio",))
    assert dict(docs.env) == {"DOCS_HOME": "/srv/docs"}
    assert not docs.hosted
    assert ms.declaration("docs", {"arms": ["x"]}).arms == ("x",)
    assert ms.declarations({}) == {}


def test_iam_statement_for_a_gateway() -> None:
    decl = ms.declaration("lorekeeper", {"transport": "http", "url": GATEWAY_URL})
    assert ms.iam_action(decl) == "bedrock-agentcore:InvokeGateway"
    assert ms.iam_resources(decl, ACCOUNT) == [GATEWAY_ARN]
    assert ms.iam_statement(decl, ACCOUNT) == {
        "Sid": "McpLorekeeper",
        "Effect": "Allow",
        "Action": ["bedrock-agentcore:InvokeGateway"],
        "Resource": [GATEWAY_ARN],
    }
    assert ms.iam_resources(decl) == []
    assert ms.iam_statement(decl) == {}


def test_iam_statement_for_a_runtime() -> None:
    decl = ms.declaration("team-docs_v2", {"transport": "http", "url": RUNTIME_URL})
    assert ms.iam_action(decl) == "bedrock-agentcore:InvokeAgentRuntime"
    assert ms.iam_statement(decl) == {
        "Sid": "McpTeamDocsV2",
        "Effect": "Allow",
        "Action": ["bedrock-agentcore:InvokeAgentRuntime"],
        "Resource": [RUNTIME_ARN, f"{RUNTIME_ARN}/runtime-endpoint/*"],
    }


def test_bridge_args_carry_url_region_service_prefixes_and_grant() -> None:
    table = {
        "transport": "http",
        "url": GATEWAY_URL,
        "tool_prefixes": ["lorekeeper-mcp___", "lk___"],
        "tools": ["search_code"],
    }
    decl = ms.declaration("lorekeeper", table)
    assert ms.bridge_args(decl, ACCOUNT) == [
        "--url",
        GATEWAY_URL,
        "--name",
        "lorekeeper",
        "--region",
        "eu-west-1",
        "--service",
        "bedrock-agentcore",
        "--tool-prefix",
        "lorekeeper-mcp___",
        "--tool-prefix",
        "lk___",
        "--action",
        "bedrock-agentcore:InvokeGateway",
        "--resource",
        GATEWAY_ARN,
    ]
    # Without an account the gateway ARN is unknown: no grant is named.
    unknown = ms.bridge_args(decl)
    assert "--action" not in unknown and "--resource" not in unknown
    # The declared region and service win over the URL's.
    declared = ms.declaration("lorekeeper", {**table, "region": "us-west-2", "service": "custom"})
    args = ms.bridge_args(declared, ACCOUNT)
    assert args[args.index("--region") + 1] == "us-west-2"
    assert args[args.index("--service") + 1] == "custom"
    # A runtime's resource is the runtime ARN itself.
    runtime = ms.bridge_args(
        ms.declaration("lorekeeper", {"transport": "http", "url": RUNTIME_URL})
    )
    assert runtime[-4:] == [
        "--action",
        "bedrock-agentcore:InvokeAgentRuntime",
        "--resource",
        RUNTIME_ARN,
    ]
    assert ms.bridge_command() == [sys.executable, "-m", ms.BRIDGE_MODULE]
    assert ms.BRIDGE_MODULE == "autonomous_agent.grounding.hosted_mcp_bridge"
    assert ms.BRIDGE_FILE == Path(ms.__file__).with_name("hosted_mcp_bridge.py")


def test_bridge_args_carry_the_tool_list_for_another_server_only() -> None:
    table = {
        "transport": "http",
        "url": RUNTIME_URL,
        "tool_prefixes": ["docs___"],
        "tools": ["search", "fetch"],
    }
    other = ms.bridge_args(ms.declaration("docs", table))
    assert other == [
        "--url",
        RUNTIME_URL,
        "--name",
        "docs",
        "--region",
        "us-east-1",
        "--service",
        "bedrock-agentcore",
        "--tool-prefix",
        "docs___",
        "--tool",
        "search",
        "--tool",
        "fetch",
        "--action",
        "bedrock-agentcore:InvokeAgentRuntime",
        "--resource",
        RUNTIME_ARN,
    ]
    assert "--tool" not in ms.bridge_args(ms.declaration("lorekeeper", table))


def test_every_new_default_key_has_a_reader() -> None:
    table = pc.load_defaults()["mcp_servers"]["lorekeeper"]
    assert {key: table[key] for key in NEW_KEYS} == {
        "transport": "stdio",
        "url": "",
        "region": "",
        "service": "bedrock-agentcore",
        "target": "",
        "arn": "",
        "tool_prefixes": [],
    }
    unread = pc.unread_keys()
    assert [key for key in unread if key.startswith("mcp_servers.")] == []
    reads = pc.literal_reads()
    for key in NEW_KEYS:
        reader = pc.reader_of(("mcp_servers", "lorekeeper", key), reads)
        assert reader == "autonomous_agent/grounding/mcp_servers.py:declaration", key


def test_check_command_prints_the_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    text = (
        "# The Lorekeeper server.\n[mcp_servers.lorekeeper]\n"
        '# Transport.\ntransport = "http"\n'
        f'# Address.\nurl = "{GATEWAY_URL}"\n'
        '# Kind.\ntarget = "runtime"\n'
    )
    broken = _write(tmp_path / "broken.toml", text)
    assert pc.main(["check", "--file", str(broken)]) == 1
    captured = capsys.readouterr()
    assert f"{broken}: [mcp_servers.lorekeeper] `target`" in captured.err
    assert "ok" not in captured.out
    sound = _write(tmp_path / "sound.toml", text.replace('"runtime"', '"gateway"'))
    assert pc.main(["check", "--file", str(sound)]) == 0
    assert "ok" in capsys.readouterr().out
    # The operator's overlay is checked with the project file.
    monkeypatch.setenv(pc.CONFIG_PATH_ENV, str(_write(tmp_path / "operator.toml", text)))
    assert pc.main(["check"]) == 1
    assert "[mcp_servers.lorekeeper] `target`" in capsys.readouterr().err
    monkeypatch.setenv(pc.CONFIG_PATH_ENV, str(_write(tmp_path / "empty.toml", "")))
    assert pc.main(["check"]) == 0

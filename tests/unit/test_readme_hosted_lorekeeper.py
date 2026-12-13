"""Under *Deploy to AgentCore* the README says how to use a Lorekeeper MCP server that is already
deployed there: the entry of the MCP configuration, with placeholders only, and what each one is."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
SECTION = "### Deploy to AgentCore"
SUBSECTION = "#### Use a Lorekeeper MCP server already deployed to AgentCore"
#: The placeholders of the entry: each stands for a value of the operator's own deployment.
PLACEHOLDERS = ("<gateway-id>", "<region>", "<aws-profile>")
#: The shapes a real deployment's values have: a gateway host, an account id.
REAL_GATEWAY = re.compile(
    r"https://[a-z0-9-]+\.gateway\.bedrock-agentcore\.[a-z0-9-]+\.amazonaws\.com"
)
ACCOUNT_ID = re.compile(r"(?<!\d)\d{12}(?!\d)")


def subsection() -> str:
    text = README.read_text(encoding="utf-8")
    assert SUBSECTION in text, "README.md holds no subsection on a hosted Lorekeeper server"
    return text.split(SUBSECTION, 1)[1].split("\n### ", 1)[0].split("\n#### ", 1)[0]


def entry() -> dict[str, object]:
    """The one JSON block of the subsection, as the object it is."""
    block = subsection().split("```json\n", 1)[1].split("\n```", 1)[0]
    return dict(json.loads("{" + block.strip().rstrip(",") + "}"))


def test_the_subsection_sits_under_deploy_to_agentcore() -> None:
    text = README.read_text(encoding="utf-8")
    deploy = text.split(SECTION, 1)[1].split("\n### ", 1)[0]
    assert SUBSECTION in deploy
    assert "recommended" in subsection().split("```json", 1)[0]


def test_the_entry_holds_placeholders_only() -> None:
    servers = entry()
    assert len(servers) == 1
    server = next(iter(servers.values()))
    assert isinstance(server, dict)
    assert server["command"] == "uvx"
    arguments = list(server["args"])
    assert arguments[0].startswith("mcp-proxy-for-aws")
    assert (
        arguments[1] == "https://<gateway-id>.gateway.bedrock-agentcore.<region>.amazonaws.com/mcp"
    )
    assert arguments[2:] == ["--service", "bedrock-agentcore", "--region", "<region>"]
    assert server["env"] == {"AWS_PROFILE": "<aws-profile>"}
    body = subsection()
    assert not REAL_GATEWAY.search(body), "a gateway address of a real deployment"
    assert not ACCOUNT_ID.search(body), "an account id"


def test_every_placeholder_is_explained() -> None:
    rows = [line for line in subsection().split("\n") if line.startswith("| `")]
    for placeholder in PLACEHOLDERS:
        row = next((line for line in rows if line.startswith(f"| `{placeholder}`")), "")
        assert row, f"no row explains {placeholder}"
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert len(cells) == 3 and all(cells), f"{placeholder}: what it is and where to get it"
    body = subsection()
    assert "[mcp_servers.lorekeeper]" in body and "mcp-access" in body
    assert "docs/operator-guide.md" in body


def test_exit_criteria_readme_names_a_hosted_lorekeeper_server() -> None:
    test_the_subsection_sits_under_deploy_to_agentcore()
    test_the_entry_holds_placeholders_only()
    test_every_placeholder_is_explained()

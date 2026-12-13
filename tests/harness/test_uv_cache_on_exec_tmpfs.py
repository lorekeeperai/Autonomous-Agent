"""*uv cache on the exec tmpfs*, the agent-arm side: every stdio server in the
per-trial `mcp-other-<arm>-<n>.json` carries `env.UV_CACHE_DIR = /tmp/uv-cache`, so a `uvx`-launched
server (the granted `aws-mcp`, `uvx mcp-proxy-for-aws-cli@latest`) installs onto the per-container
tmpfs that has `exec` instead of the `noexec` `~/.cache`, where the install fails with
`Permission denied`. The arm's **container environment does not change** — `container_env` stays
the allow-list — and the operator's `.mcp.json` is
never edited: the variable rides in the server document, the mechanism `.mcp.json` already uses for
`AWS_REGION`.
"""

from __future__ import annotations

import json
from pathlib import Path

from autonomous_agent.harness.arm_container import (
    CONTAINER_UV_CACHE_DIR,
    TOOL_CACHE_ENV,
    container_env,
)
from autonomous_agent.harness.arm_mcp import with_tool_cache_env, write_container_mcp_configs

UVX = {
    "type": "stdio",
    "command": "uvx",
    "args": [
        "mcp-proxy-for-aws-cli@latest",
        "https://aws-mcp.us-east-1.api.aws/mcp",
        "--skip-auth",
    ],
    "env": {"AWS_REGION": "us-east-1"},
}
HTTP = {"type": "http", "url": "https://example.invalid/mcp"}


def test_a_stdio_server_gains_the_uv_cache_and_keeps_its_own_env() -> None:
    servers = {
        "aws-mcp": UVX,
        "http-one": HTTP,
        "pinned": {**UVX, "env": {"UV_CACHE_DIR": "/tmp/own"}},
        "bare": {"command": "npx", "args": ["some-server"]},
    }
    out = with_tool_cache_env(servers)
    assert out["aws-mcp"]["env"] == {"AWS_REGION": "us-east-1", "UV_CACHE_DIR": "/tmp/uv-cache"}
    assert out["aws-mcp"]["command"] == "uvx" and out["aws-mcp"]["args"] == UVX["args"]
    assert out["http-one"] == HTTP, "a server without a command is written unchanged"
    assert out["pinned"]["env"] == {"UV_CACHE_DIR": "/tmp/own"}, "the server's own key wins"
    assert out["bare"]["env"] == {"UV_CACHE_DIR": "/tmp/uv-cache"}
    assert UVX["env"] == {"AWS_REGION": "us-east-1"}, "pure: the input is not mutated"
    assert with_tool_cache_env({}) == {}


def test_exit_criteria_arm_servers_get_the_uv_cache(tmp_path: Path) -> None:
    run = tmp_path / "run"
    written = write_container_mcp_configs(
        run, "a", 1, lorekeeper=False, other={"aws-mcp": UVX, "http-one": HTTP}
    )
    assert [p.name for p in written] == ["mcp-other-a-1.json"]
    text = written[0].read_text(encoding="utf-8")
    doc = json.loads(text)
    assert doc["mcpServers"]["aws-mcp"]["env"] == {
        "AWS_REGION": "us-east-1",
        "UV_CACHE_DIR": CONTAINER_UV_CACHE_DIR,
    }
    assert doc["mcpServers"]["aws-mcp"]["args"] == UVX["args"]
    assert doc["mcpServers"]["http-one"] == HTTP
    assert str(tmp_path) not in text, "no host path in the file"
    # The container environment is untouched: the allow-list, and nothing else.
    env = container_env(credentials=None, region="us-east-1", model_id="m")
    assert "UV_CACHE_DIR" not in env
    assert set(env) == {
        "HOME",
        "PATH",
        "LANG",
        "JAVA_HOME",
        "CLAUDE_CONFIG_DIR",
        "CLAUDE_CODE_USE_BEDROCK",
        "AWS_REGION",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
    }
    assert TOOL_CACHE_ENV == {"UV_CACHE_DIR": "/tmp/uv-cache"}
    assert CONTAINER_UV_CACHE_DIR.startswith("/tmp/")

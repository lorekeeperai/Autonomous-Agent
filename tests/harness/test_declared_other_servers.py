"""Other MCP servers declared in the project file, per arm.

A `[mcp_servers.<name>]` table whose name is not Lorekeeper-like is an *other* server granted to
the arms it lists; `.mcp.json`'s other servers still go to every arm, and a name in both comes
from the project file. The operator file is a temporary one named by `AA_CONFIG`, `.mcp.json` a
temporary project's. No container is started and no server is opened.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.grounding import mcp_servers
from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    OTHER_MCP_CONFIG_NAME,
    excluded_lorekeeper_like,
    granted_line,
    mcp_surface,
    other_mcp_refusal,
    other_mcp_servers,
    other_servers_line,
    write_other_mcp_config,
)
from autonomous_agent.harness.arm_mcp import write_container_mcp_configs
from tests.harness.test_arm_mcp_hosted import _launch, _Runner

LOREKEEPER = {"command": "python3", "args": ["-m", "lorekeeper.cli", "serve"]}
DEMO = {"command": "demo-server", "args": ["--stdio"], "env": {"DEMO_KEY": "${DEMO_KEY}"}}
DOCS = {"type": "http", "url": "https://mcp.example.test/mcp"}
GATEWAY_URL = "https://tools-gw-abc123.gateway.bedrock-agentcore.eu-west-1.amazonaws.com/mcp"
STDIO_TABLE = '[mcp_servers.notes]\ncommand = "notes-server"\nargs = ["--stdio"]\n'
HOSTED_TABLE = (
    "[mcp_servers.tickets]\n"
    'transport = "http"\n'
    f'url = "{GATEWAY_URL}"\n'
    'tool_prefixes = ["tickets___"]\n'
    'tools = ["find_ticket", "read_ticket"]\n'
)


def _project(tmp_path: Path, servers: dict[str, Any]) -> Path:
    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    (project / ".mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return project


def _operator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, text: str) -> None:
    path = tmp_path / "operator.toml"
    path.write_text(text, encoding="utf-8")
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(path))


def test_without_declarations_the_set_is_mcp_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, "")
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO, "docs": DOCS})

    assert other_mcp_servers(project) == {"demo": DEMO, "docs": DOCS}
    for arm in ("a", "b", "x"):
        assert other_mcp_servers(project, arm=arm) == {"demo": DEMO, "docs": DOCS}
    assert excluded_lorekeeper_like(project) == []
    assert other_servers_line(other_mcp_servers(project)) == (
        "other MCP servers: demo, docs (granted to every arm; arm A is not granted lorekeeper)"
    )
    written = write_other_mcp_config(tmp_path / "run" / OTHER_MCP_CONFIG_NAME, project=project)
    assert written is not None
    assert json.loads(written.read_text(encoding="utf-8")) == {
        "mcpServers": {"demo": DEMO, "docs": DOCS}
    }
    assert mcp_surface(["a", "b"], ["demo", "docs"]) == {
        "a": {"granted": ["demo", "docs"], "not_granted": ["lorekeeper"]},
        "b": {"granted": ["lorekeeper", "demo", "docs"], "not_granted": []},
    }


def test_declared_stdio_server_joins_every_arm_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, STDIO_TABLE)
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO})
    notes = {"command": "notes-server", "args": ["--stdio"]}

    assert other_mcp_servers(project) == {"demo": DEMO, "notes": notes}
    for arm in ("a", "b", "x"):
        assert other_mcp_servers(project, arm=arm) == {"demo": DEMO, "notes": notes}
    assert other_servers_line(other_mcp_servers(project)) == (
        "other MCP servers: demo, notes (granted to every arm; arm A is not granted lorekeeper)"
    )


def test_arms_filter(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _operator(monkeypatch, tmp_path, STDIO_TABLE + 'arms = ["a"]\n')
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO})

    assert set(other_mcp_servers(project)) == {"demo", "notes"}
    assert set(other_mcp_servers(project, arm="a")) == {"demo", "notes"}
    assert set(other_mcp_servers(project, arm="b")) == {"demo"}
    assert set(other_mcp_servers(project, arm="x")) == {"demo"}
    line = other_servers_line(other_mcp_servers(project))
    assert "demo, notes (arms a)" in line
    assert "arm A is not granted lorekeeper" in line
    assert granted_line("t", "b", 1, sorted(other_mcp_servers(project, arm="b"))) == (
        "[t] arm b trial 1: mcp servers granted: lorekeeper, demo; not granted: none"
    )

    def unopened(servers: Any, env: Any) -> list[Any]:
        raise OSError("no such server")

    monkeypatch.setattr(abx_harness, "other_mcp_clients", unopened)
    dead = {"notes": {"command": "notes-server"}}
    refusal = other_mcp_refusal(dead, env={}, arms=["a", "b", "x"])
    assert "'notes' could not answer" in refusal
    assert "granted to arm a through [mcp_servers.notes]" in refusal


def test_toml_wins_over_mcp_json_for_one_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(
        monkeypatch,
        tmp_path,
        '[mcp_servers.demo]\ncommand = "other-demo"\nenv = { DEMO_KEY = "k" }\narms = ["b", "x"]\n',
    )
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO, "docs": DOCS})

    assert other_mcp_servers(project) == {
        "demo": {"command": "other-demo", "args": [], "env": {"DEMO_KEY": "k"}},
        "docs": DOCS,
    }
    assert other_mcp_servers(project, arm="a") == {"docs": DOCS}


def test_hosted_declaration_is_a_bridge_entry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, HOSTED_TABLE)
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER})

    (entry,) = other_mcp_servers(project).values()

    assert list(other_mcp_servers(project)) == ["tickets"]
    assert entry["command"] == sys.executable
    assert entry["env"] == {}
    args = entry["args"]
    assert args[:2] == ["-m", mcp_servers.BRIDGE_MODULE]
    assert args[2:] == mcp_servers.bridge_args(mcp_servers.load()["tickets"])
    assert args[args.index("--url") + 1] == GATEWAY_URL
    assert args[args.index("--name") + 1] == "tickets"
    assert args[args.index("--tool-prefix") + 1] == "tickets___"
    tools = [args[i + 1] for i, word in enumerate(args) if word == "--tool"]
    assert tools == ["find_ticket", "read_ticket"]


def test_lorekeeper_like_declaration_is_excluded_and_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(
        monkeypatch,
        tmp_path,
        '[mcp_servers.lorekeeper-gw]\ntransport = "http"\n' f'url = "{GATEWAY_URL}"\n',
    )
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "Lorekeeper-proxy": DEMO, "demo": DEMO})

    assert other_mcp_servers(project) == {"demo": DEMO}
    assert other_mcp_servers(project, arm="b") == {"demo": DEMO}
    assert excluded_lorekeeper_like(project) == ["Lorekeeper-proxy", "lorekeeper-gw"]
    line = other_servers_line(other_mcp_servers(project), excluded_lorekeeper_like(project))
    assert line.endswith("; excluded as Lorekeeper-like: Lorekeeper-proxy, lorekeeper-gw")


def test_surface_is_per_arm() -> None:
    by_arm = {"a": ["demo", "notes"], "b": ["demo"], "x": ["demo"]}

    surface = mcp_surface(
        ["a", "b", "x"], ["demo", "notes"], ["lorekeeper-gw"], other_by_arm=by_arm
    )

    assert surface == {
        "a": {
            "granted": ["demo", "notes"],
            "not_granted": ["lorekeeper"],
            "excluded": ["lorekeeper-gw"],
        },
        "b": {"granted": ["lorekeeper", "demo"], "not_granted": [], "excluded": ["lorekeeper-gw"]},
        "x": {"granted": ["lorekeeper", "demo"], "not_granted": [], "excluded": ["lorekeeper-gw"]},
    }
    assert mcp_surface(["a", "x"], ["demo"], other_by_arm={"a": []}) == {
        "a": {"granted": [], "not_granted": ["lorekeeper"]},
        "x": {"granted": ["lorekeeper", "demo"], "not_granted": []},
    }


def test_arm_document_runs_the_mounted_bridge_for_a_hosted_other_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(monkeypatch, tmp_path, HOSTED_TABLE)
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO})
    other = other_mcp_servers(project, arm="b")
    bridge_args = mcp_servers.bridge_args(mcp_servers.load()["tickets"])

    configs = write_container_mcp_configs(
        tmp_path / "leaf",
        "a",
        3,
        lorekeeper=False,
        other=other,
        bridge_location="/etc/arm/mcp-bridge-a-3.py",
    )

    assert [p.name for p in configs] == ["mcp-other-a-3.json"]
    servers = json.loads(configs[0].read_text(encoding="utf-8"))["mcpServers"]
    assert servers["tickets"] == {
        "command": "python3",
        "args": ["/etc/arm/mcp-bridge-a-3.py", *bridge_args],
        "env": {},
    }
    assert servers["demo"]["command"] == "demo-server"
    assert servers["demo"]["env"]["DEMO_KEY"] == "${DEMO_KEY}"
    assert "UV_CACHE_DIR" in servers["demo"]["env"]
    assert sys.executable not in configs[0].read_text(encoding="utf-8")
    copy = tmp_path / "leaf" / "mcp-bridge-a-3.py"
    assert copy.read_bytes() == mcp_servers.BRIDGE_FILE.read_bytes()

    run_dir = tmp_path / "run"
    host_file = write_other_mcp_config(run_dir / OTHER_MCP_CONFIG_NAME, project=project, arm="b")
    runner = _Runner()
    _launch(run_dir, {}, runner, other_mcp_config=host_file)

    ((argv, _),) = runner.calls
    binds = [argv[i + 1] for i, word in enumerate(argv) if word == "-v"]
    assert f"{run_dir / 'mcp-bridge-b-1.py'}:/etc/arm/mcp-bridge-b-1.py:ro" in binds
    assert f"{run_dir / 'mcp-other-b-1.json'}:/etc/arm/mcp-other-b-1.json:ro" in binds
    assert (run_dir / "mcp-bridge-b-1.py").read_bytes() == mcp_servers.BRIDGE_FILE.read_bytes()
    written = json.loads((run_dir / "mcp-other-b-1.json").read_text(encoding="utf-8"))
    assert written["mcpServers"]["tickets"] == {
        "command": "python3",
        "args": ["/etc/arm/mcp-bridge-b-1.py", *bridge_args],
        "env": {},
    }
    lorekeeper = json.loads((run_dir / "mcp-b-1.json").read_text(encoding="utf-8"))
    assert lorekeeper["mcpServers"]["lorekeeper"]["args"] == ["-m", "lorekeeper.cli", "serve"]


def test_arm_a_document_holds_only_its_servers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _operator(
        monkeypatch,
        tmp_path,
        STDIO_TABLE + 'arms = ["b", "x"]\n' + HOSTED_TABLE + 'arms = ["a"]\n',
    )
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO})
    run_dir = tmp_path / "run"

    written = write_other_mcp_config(run_dir / "mcp-other-arm-a.json", project=project, arm="a")

    assert written == run_dir / "mcp-other-arm-a.json"
    servers = json.loads(written.read_text(encoding="utf-8"))["mcpServers"]
    assert sorted(servers) == ["demo", "tickets"]
    assert servers == other_mcp_servers(project, arm="a")
    union = write_other_mcp_config(run_dir / OTHER_MCP_CONFIG_NAME, project=project)
    assert union is not None
    assert sorted(json.loads(union.read_text(encoding="utf-8"))["mcpServers"]) == [
        "demo",
        "notes",
        "tickets",
    ]

    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {"demo": {}})
    monkeypatch.setattr(
        abx_harness, "write_other_mcp_config", lambda path, project=None, arm=None: (path, arm)
    )
    assert abx_harness.write_arm_other_mcp_config(run_dir, "b") == (
        run_dir / OTHER_MCP_CONFIG_NAME,
        None,
    )
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {"notes": {}})
    assert abx_harness.write_arm_other_mcp_config(run_dir, "a") == (
        run_dir / "mcp-other-arm-a.json",
        "a",
    )
    assert abx_harness.write_arm_other_mcp_config(run_dir, "x") == (
        run_dir / OTHER_MCP_CONFIG_NAME,
        None,
    )

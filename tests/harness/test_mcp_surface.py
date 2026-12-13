"""The MCP surface per arm.

*Other* MCP servers are every server in this project's `.mcp.json` except `lorekeeper`. They
are written to `<run_dir>/mcp-other.json` and given to all three arms alike: arm A gets them
and a `mcp__lorekeeper` deny rule (it may use any tool or server *other than* Lorekeeper); arm
B gets them beside the Lorekeeper config; arm X opens one Strands `MCPClient` per server and
hands their tools to every role. `--strict-mcp-config` stays on both agent arms, so the surface
is exactly what run-meta records (`mcp_surface`). A server that will not start is a pre-spend
refusal for every selection - the operator configured it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import pytest

from autonomous_agent.harness import abx_harness, arm_x_tools
from autonomous_agent.harness.abx_harness import (
    OTHER_MCP_CONFIG_NAME,
    agent_arm_argv,
    mcp_surface,
    other_mcp_refusal,
    other_mcp_servers,
    write_other_mcp_config,
)
from autonomous_agent.harness.arm_x_tools import (
    expand_mcp_env,
    other_mcp_clients,
    other_server_tools,
)
from tests.harness.arm_x_pipeline_support import (  # noqa: F401 - a fixture
    stubbed_pipeline,
)
from tests.harness.launch_support import SAMPLE_CORPUS

LOREKEEPER = {
    "command": "${LOREKEEPER_PYTHON:-python3}",
    "args": ["-m", "lorekeeper.cli", "serve"],
    "env": {"LOREKEEPER_AWS_REGION": "${LOREKEEPER_AWS_REGION:-us-east-1}"},
}
DEMO = {
    "command": "${DEMO_BIN:-demo-server}",
    "args": ["--stdio"],
    "env": {"DEMO_KEY": "${DEMO_KEY}"},
}
HTTP = {
    "type": "http",
    "url": "https://mcp.example.test/mcp",
    "headers": {"Authorization": "${TOKEN:-none}"},
}


def _project(tmp_path: Path, servers: dict[str, Any]) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / ".mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    return tmp_path


def test_other_servers_are_every_non_lorekeeper_server(tmp_path: Path) -> None:
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "demo": DEMO, "docs": HTTP})
    assert other_mcp_servers(project) == {"demo": DEMO, "docs": HTTP}
    written = write_other_mcp_config(tmp_path / "run" / OTHER_MCP_CONFIG_NAME, project=project)
    assert written == tmp_path / "run" / OTHER_MCP_CONFIG_NAME
    assert json.loads(written.read_text(encoding="utf-8")) == {
        "mcpServers": {"demo": DEMO, "docs": HTTP}
    }
    # Lorekeeper only: no other servers, no file - an arm-A run reads nothing it was not granted.
    only = _project(tmp_path / "only", {"lorekeeper": LOREKEEPER})
    assert other_mcp_servers(only) == {}
    assert write_other_mcp_config(tmp_path / "run2" / OTHER_MCP_CONFIG_NAME, project=only) is None
    assert not (tmp_path / "run2" / OTHER_MCP_CONFIG_NAME).exists()


def _argv(mcp_config: Path | None, other: Path | None) -> list[str]:
    return agent_arm_argv(
        prompt="do the thing",
        worktree=Path("/tmp/wt"),
        mcp_config=mcp_config,
        model="m",
        other_mcp_config=other,
    )


def test_arm_a_is_not_granted_lorekeeper_and_granted_the_others() -> None:
    other = Path("/tmp/run/mcp-other.json")
    argv = _argv(None, other)
    disallowed = argv[argv.index("--disallowedTools") + 1 :]
    disallowed = disallowed[: disallowed.index("--permission-mode")]
    assert disallowed == ["Skill", "Task", "mcp__lorekeeper"]
    assert "--strict-mcp-config" in argv
    i = argv.index("--mcp-config")
    assert argv[i + 1] == str(other) and argv[i + 2] == "--model", "the other file, and only it"
    assert "/tmp/mcp.json" not in argv
    # Without other servers arm A has no `--mcp-config` and keeps the deny rule.
    alone = _argv(None, None)
    assert "--mcp-config" not in alone
    assert "mcp__lorekeeper" in alone[alone.index("--disallowedTools") + 1 :]


def test_arm_b_gets_both_config_files_in_one_flag() -> None:
    lk, other = Path("/tmp/run/mcp.json"), Path("/tmp/run/mcp-other.json")
    argv = _argv(lk, other)
    i = argv.index("--mcp-config")
    assert argv[i + 1 : i + 4] == [str(lk), str(other), "--model"]
    disallowed = argv[argv.index("--disallowedTools") + 1 :]
    assert disallowed[: disallowed.index("--permission-mode")] == [
        "Skill",
        "Task",
    ], "arm B keeps Lorekeeper"
    # Without other servers: the Lorekeeper config alone.
    assert _argv(lk, None)[i + 1 : i + 3] == [str(lk), "--model"]


def test_env_expansion_matches_the_cli() -> None:
    env = {"LOREKEEPER_PYTHON": "/venv/bin/python3", "EMPTY": ""}
    assert expand_mcp_env("${LOREKEEPER_PYTHON:-python3}", env) == "/venv/bin/python3"
    assert expand_mcp_env("${MISSING:-python3}", env) == "python3"
    assert (
        expand_mcp_env("${EMPTY:-fallback}", env) == "fallback"
    ), "empty counts as unset, as in the shell"
    assert expand_mcp_env("${MISSING}", env) == ""
    assert expand_mcp_env("plain", env) == "plain"
    assert (
        expand_mcp_env("${LOREKEEPER_PYTHON:-x}/bin:${MISSING:-y}", env)
        == "/venv/bin/python3/bin:y"
    )


class _RecordingClient:
    """Stands in for `strands.tools.mcp.MCPClient`: records how it was built, lists one tool."""

    made: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, transport: Any, **kwargs: Any) -> None:
        self.transport = transport
        self.kwargs = kwargs
        self.entered = False
        _RecordingClient.made.append({"transport": transport, **kwargs})

    def __enter__(self) -> Self:
        self.entered = True
        return self

    def __exit__(self, *exc: object) -> Literal[False]:
        self.entered = False
        return False

    def list_tools_sync(self) -> list[Any]:
        prefix = self.kwargs.get("prefix") or ""
        return [type("T", (), {"tool_name": f"{prefix}_search"})()]


def test_other_clients_prefix_tools_as_the_cli_names_them(monkeypatch: pytest.MonkeyPatch) -> None:
    _RecordingClient.made.clear()
    monkeypatch.setattr(arm_x_tools, "MCPClient", _RecordingClient)
    seen: list[Any] = []

    def fake_stdio(params: Any) -> str:
        seen.append(params)
        return "stdio-transport"

    def fake_http(url: str, headers: Any = None, **kwargs: Any) -> str:
        seen.append((url, headers))
        return "http-transport"

    monkeypatch.setattr(arm_x_tools, "stdio_client", fake_stdio)
    monkeypatch.setattr(arm_x_tools, "streamablehttp_client", fake_http)
    env = {"DEMO_BIN": "/opt/demo", "DEMO_KEY": "k", "TOKEN": "t"}

    clients = other_mcp_clients({"demo": DEMO, "docs": HTTP}, env)

    assert [c.kwargs["prefix"] for c in clients] == ["mcp__demo_", "mcp__docs_"]
    # Strands renames `f"{prefix}_{tool}"`, so the trailing underscore yields the CLI's spelling.
    tools = other_server_tools(clients)
    assert [t.tool_name for t in tools] == ["mcp__demo__search", "mcp__docs__search"]
    # The transports were built lazily, with the expansion applied to command, args and env.
    for c in clients:
        c.transport()
    params = seen[0]
    assert params.command == "/opt/demo" and params.args == ["--stdio"]
    assert params.env is not None and params.env["DEMO_KEY"] == "k"
    assert seen[1] == ("https://mcp.example.test/mcp", {"Authorization": "t"})
    with pytest.raises(ValueError, match="unsupported MCP server"):
        other_mcp_clients({"odd": {"type": "sse"}}, env)


def test_a_dead_other_server_is_a_pre_spend_refusal_for_every_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Dead(_RecordingClient):
        def __enter__(self) -> Self:
            raise OSError("demo-server: not found")

    monkeypatch.setattr(arm_x_tools, "MCPClient", _Dead)
    monkeypatch.setattr(arm_x_tools, "stdio_client", lambda params: "t")
    for arms in (("a",), ("b", "x"), ("a", "b", "x")):
        line = other_mcp_refusal({"demo": DEMO}, env={}, arms=arms)
        assert "demo" in line and "not found" in line, arms
    assert other_mcp_refusal({}, env={}, arms=("a",)) == ""
    monkeypatch.setattr(arm_x_tools, "MCPClient", _RecordingClient)
    assert other_mcp_refusal({"demo": DEMO}, env={}, arms=("b",)) == ""


def test_run_meta_records_the_surface_per_arm() -> None:
    assert mcp_surface(("a", "b", "x"), ["demo", "docs"]) == {
        "a": {"granted": ["demo", "docs"], "not_granted": ["lorekeeper"]},
        "b": {"granted": ["lorekeeper", "demo", "docs"], "not_granted": []},
        "x": {"granted": ["lorekeeper", "demo", "docs"], "not_granted": []},
    }
    assert mcp_surface(("a",), []) == {"a": {"granted": [], "not_granted": ["lorekeeper"]}}
    import ast
    import inspect

    from autonomous_agent.harness import arm_run as abx_benchmark

    # The per-run function: `main` in `abx` and `abx_harness`; `_run_task` in `abx_benchmark`,
    # where `main` is the loop over the selected tasks.
    for module, function in ((abx_harness, "main"), (abx_benchmark, "_run_task")):
        src = inspect.getsource(module)
        assert '"mcp_surface"' in src, module.__name__
        tree = ast.parse(src)
        main = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function
        )
        names = [
            (n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", ""))
            for n in ast.walk(main)
            if isinstance(n, ast.Call)
        ]
        assert names.count("other_mcp_refusal") == 1, module.__name__


def test_run_trial_writes_the_other_config_beside_the_lorekeeper_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both agent arms get `mcp-other.json` once per run; arm A still gets no `mcp.json`."""
    from autonomous_agent.harness.accounting import Metrics
    from autonomous_agent.harness.task import Task

    project_dir = _project(tmp_path / "proj", {"lorekeeper": LOREKEEPER, "demo": DEMO})
    monkeypatch.setattr(
        abx_harness, "other_mcp_servers", lambda project=None: other_mcp_servers(project_dir)
    )
    monkeypatch.setattr(
        abx_harness, "write_mcp_config", lambda path: (path.write_text("{}"), path)[1]
    )
    seen: list[dict[str, Any]] = []

    def fake_agent(
        task: Any,
        worktree: Path,
        stream: Path,
        mcp_config: Any,
        model: Any,
        timeout: Any,
        **kw: Any,
    ) -> Any:
        seen.append({"mcp_config": mcp_config, **kw})
        stream.write_text("")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_agent)
    # The mono dispatcher clones (`make_clone`/`remove_clone`).
    monkeypatch.setattr(
        abx_harness,
        "make_clone",
        lambda root, dest, sha, overlay=None: dest.mkdir(parents=True) or dest,
    )
    monkeypatch.setattr(abx_harness, "remove_clone", lambda dest: None)
    monkeypatch.setattr(abx_harness, "capture_diff", lambda *a, **k: "")
    monkeypatch.setattr(abx_harness, "touched_services", lambda *a, **k: [])
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    gate = abx_harness.Gate(enabled=False)
    for arm in ("a", "b"):
        abx_harness.run_trial(
            task,
            arm,
            1,
            run_dir,
            SAMPLE_CORPUS,
            tmp_path / "corpus",
            gate,
            None,
            1,
            artifacts_dir=tmp_path / "art",
        )
    other = run_dir / OTHER_MCP_CONFIG_NAME
    assert other.exists()
    assert seen[0]["mcp_config"] is None and seen[0]["other_mcp_config"] == other
    assert seen[1]["mcp_config"] == run_dir / "mcp.json" and seen[1]["other_mcp_config"] == other


def test_arm_x_hands_other_server_tools_to_every_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubbed_pipeline: Any  # noqa: F811
) -> None:
    """Every role receives the other servers' (prefixed) tools through the parity seam, and their
    names are classed read-only for the path jail - remote lookups, like Lorekeeper's."""
    from tests.harness.arm_x_pipeline_support import _one_arm_x

    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {"demo": DEMO})
    monkeypatch.setattr(arm_x_tools, "MCPClient", _RecordingClient)
    monkeypatch.setattr(arm_x_tools, "stdio_client", lambda params: "t")

    _one_arm_x(tmp_path, stubbed_pipeline, require_sandbox=False)

    kwargs = stubbed_pipeline.build_roles[-1]
    injected = [getattr(t, "tool_name", "") for t in kwargs["extra_role_tools"]]
    assert "mcp__demo__search" in injected
    assert kwargs["extra_read_only_tools"] == ["mcp__demo__search"]


def test_other_servers_receive_the_lorekeeper_and_aws_pass_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stdio other server gets the SDK default environment plus every
    `LOREKEEPER_*`/`AWS_*` variable of the shell beneath its declared `env` - so a proxy such as
    `aws-mcp` signs with the shell's credentials under arm X as it does under the CLI."""
    seen: list[Any] = []

    def capture(params: Any) -> str:
        seen.append(params)
        return "t"

    monkeypatch.setattr(arm_x_tools, "MCPClient", _RecordingClient)
    monkeypatch.setattr(arm_x_tools, "stdio_client", capture)
    env = {"AWS_REGION": "shell", "LOREKEEPER_Y": "2", "SECRET": "s", "DEMO_BIN": "/opt/demo"}
    (client,) = other_mcp_clients({"demo": {**DEMO, "env": {"AWS_REGION": "declared"}}}, env)
    client.transport()
    params = seen[0]
    assert params.env["AWS_REGION"] == "declared" and params.env["LOREKEEPER_Y"] == "2"
    assert "SECRET" not in params.env and "PATH" in params.env
    # A server that declares no env still gets the pass-through.
    (bare,) = other_mcp_clients({"demo": {k: v for k, v in DEMO.items() if k != "env"}}, env)
    bare.transport()
    assert seen[1].env is not None and seen[1].env["LOREKEEPER_Y"] == "2"


def test_surface_sentences_read_not_granted_and_the_legacy_denied_key() -> None:
    """The run-meta key is `not_granted` (a server the arm was not given is not
    a refused call); a run written with the `denied` key
    renders the same sentence."""
    from autonomous_agent.harness.abx_sections import _surface_sentences

    new = _surface_sentences(
        {"mcp_surface": {"a": {"granted": ["aws-mcp"], "not_granted": ["lorekeeper"]}}}
    )
    legacy = _surface_sentences(
        {"mcp_surface": {"a": {"granted": ["aws-mcp"], "denied": ["lorekeeper"]}}}
    )
    assert new == legacy == (("a", "arm A: granted aws-mcp; not granted lorekeeper"),)


# --- Lorekeeper-like servers are not other servers ----------------------------------------------


def test_lorekeeper_like_servers_are_excluded_and_recorded(tmp_path: Path) -> None:
    """A server named `lorekeeper-gw` (any case) is Lorekeeper reached another way: arm A, the
    no-Lorekeeper control, must not be granted it, and the run must say it was excluded."""
    from autonomous_agent.harness.abx_harness import (
        excluded_lorekeeper_like,
        is_lorekeeper_like,
        other_servers_line,
    )

    assert is_lorekeeper_like("lorekeeper-gw") and is_lorekeeper_like("Lorekeeper-GW")
    assert is_lorekeeper_like("lorekeeper") and not is_lorekeeper_like("aws-mcp")
    project = _project(tmp_path, {"lorekeeper": LOREKEEPER, "Lorekeeper-GW": HTTP, "aws-mcp": DEMO})
    assert other_mcp_servers(project) == {"aws-mcp": DEMO}
    assert excluded_lorekeeper_like(project) == ["Lorekeeper-GW"]
    line = other_servers_line({"aws-mcp": DEMO}, excluded=["Lorekeeper-GW"])
    assert "aws-mcp" in line and "excluded as Lorekeeper-like: Lorekeeper-GW" in line
    assert "excluded" not in other_servers_line({"aws-mcp": DEMO})
    surface = mcp_surface(("a", "b"), ["aws-mcp"], excluded=["Lorekeeper-GW"])
    assert surface["a"] == {
        "granted": ["aws-mcp"],
        "not_granted": ["lorekeeper"],
        "excluded": ["Lorekeeper-GW"],
    }
    assert surface["b"]["excluded"] == ["Lorekeeper-GW"]
    assert "excluded" not in mcp_surface(("a",), ["aws-mcp"])["a"], "the key appears only when set"
    from autonomous_agent.harness.abx_sections import _surface_sentences

    sentences = dict(_surface_sentences({"mcp_surface": surface}))
    assert "excluded Lorekeeper-GW" in sentences["a"]


def test_a_started_other_server_advertising_a_lorekeeper_tool_is_a_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The name test catches the operator's entry; a proxy under any name is caught by its tools
    when the pre-spend check starts it."""

    class _Proxy(_RecordingClient):
        def list_tools_sync(self) -> list[Any]:
            prefix = self.kwargs.get("prefix") or ""
            return [
                type("T", (), {"tool_name": f"{prefix}_trace_dependencies"})(),
                type("T", (), {"tool_name": f"{prefix}_search_code"})(),
            ]

    monkeypatch.setattr(arm_x_tools, "MCPClient", _Proxy)
    monkeypatch.setattr(arm_x_tools, "stdio_client", lambda params: "t")
    line = other_mcp_refusal({"graph": DEMO}, env={}, arms=("a", "b", "x"))
    assert "graph" in line and "trace_dependencies" in line and "search_code" in line
    assert "arm A" in line or "no-Lorekeeper" in line
    monkeypatch.setattr(arm_x_tools, "MCPClient", _RecordingClient)
    assert other_mcp_refusal({"graph": DEMO}, env={}, arms=("a",)) == ""

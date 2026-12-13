"""The AgentCore backend switch
and the package scaffold.

`AA_AGENT_BACKEND` / `agent_backend` names the process boundary the contained roles run behind -
`docker` (the container dispatcher, the default) or `agentcore` (a session per agent). The one seam is where
`roles/factory.build_roles` constructs the dispatcher; nothing under `autonomous_agent/` imports
`extensions/` at module level, so the host suite needs no `bedrock-agentcore`.
"""

from __future__ import annotations

import ast
import dataclasses
import re
import sys
import tomllib
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.agent_protocol import settings_from_json, settings_to_json
from autonomous_agent.config import (
    AGENT_BACKEND_ENV,
    AGENT_BACKENDS,
    BACKEND_AGENTCORE,
    BACKEND_DOCKER,
    DEFAULT_AGENT_BACKEND,
    Settings,
)
from autonomous_agent.dispatcher import ContainerDispatcher
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.ledger import new_run
from autonomous_agent.nodes.base import FunctionNode
from autonomous_agent.roles import factory

ROOT = Path(__file__).resolve().parents[2]
FAKE_MODULE = "extensions.agentcore.dispatcher"
RUNTIME_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,47}$")


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_CONFIG": str(tmp_path / "absent.toml"),
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a",
            "AA_IMPLEMENTER_MODEL": "i",
            **env,
        }
    )


def _with_toml(tmp_path: Path, body: str, **env: str) -> Settings:
    toml = tmp_path / "agent.toml"
    toml.write_text(body, encoding="utf-8")
    return _settings(tmp_path, AA_CONFIG=str(toml), **env)


def test_agent_backend_defaults_to_docker_and_parses_both_sources(tmp_path: Path) -> None:
    assert DEFAULT_AGENT_BACKEND == BACKEND_DOCKER == "docker"
    assert AGENT_BACKENDS == (BACKEND_DOCKER, BACKEND_AGENTCORE) == ("docker", "agentcore")
    assert AGENT_BACKEND_ENV == "AA_AGENT_BACKEND"
    assert _settings(tmp_path).agent_backend == "docker"
    assert _settings(tmp_path, AA_AGENT_BACKEND="agentcore").agent_backend == "agentcore"
    # The word is read like `AA_THINKING_DISPLAY`: case and surrounding space do not matter.
    assert _settings(tmp_path, AA_AGENT_BACKEND=" AgentCore ").agent_backend == "agentcore"
    # An empty value is unset, the repository's convention.
    assert _settings(tmp_path, AA_AGENT_BACKEND="").agent_backend == "docker"
    # The config file is the second source; the environment wins over it.
    assert _with_toml(tmp_path, 'agent_backend = "agentcore"\n').agent_backend == "agentcore"
    assert (
        _with_toml(
            tmp_path, 'agent_backend = "agentcore"\n', AA_AGENT_BACKEND="docker"
        ).agent_backend
        == "docker"
    )
    # A third word raises, naming its source - never a silent fall-through to docker.
    with pytest.raises(ValueError, match="AA_AGENT_BACKEND"):
        _settings(tmp_path, AA_AGENT_BACKEND="lambda")
    with pytest.raises(ValueError, match="agent_backend in the config file"):
        _with_toml(tmp_path, 'agent_backend = "ecs"\n')
    with pytest.raises(ValueError, match="agent_backend in the config file"):
        _with_toml(tmp_path, "agent_backend = 3\n")


def test_settings_json_round_trips_agent_backend(tmp_path: Path) -> None:
    settings = _settings(tmp_path, AA_AGENT_BACKEND="agentcore")
    data = settings_to_json(settings)
    assert data["agent_backend"] == "agentcore"
    assert settings_from_json(data) == settings
    assert settings_to_json(_settings(tmp_path))["agent_backend"] == "docker"


def _fake_dispatcher_module(calls: list[tuple[Any, Any]]) -> types.ModuleType:
    module = types.ModuleType(FAKE_MODULE)

    class AgentCoreDispatcher:
        def __init__(self, settings: Settings, ledger: Any) -> None:
            calls.append((settings, ledger))

    module.AgentCoreDispatcher = AgentCoreDispatcher  # type: ignore[attr-defined]
    return module


def test_build_roles_constructs_the_dispatcher_from_the_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, Any]] = []
    module = _fake_dispatcher_module(calls)
    monkeypatch.setitem(sys.modules, FAKE_MODULE, module)

    agentcore = _settings(tmp_path / "ac", AA_AGENT_BACKEND="agentcore")
    ledger = new_run(agentcore, "ac")
    roles = factory.build_roles(
        agentcore, lorekeeper_tools=[], ledger=ledger, require_sandbox=False
    )
    assert type(roles.dispatcher) is module.AgentCoreDispatcher  # type: ignore[attr-defined]
    assert calls == [(agentcore, ledger)]

    docker = _settings(tmp_path / "dk")
    roles_docker = factory.build_roles(
        docker, lorekeeper_tools=[], ledger=new_run(docker, "dk"), require_sandbox=False
    )
    assert type(roles_docker.dispatcher) is ContainerDispatcher
    assert calls == [(agentcore, ledger)], "the docker backend never touches the extension"

    # The extension is not imported when no dispatcher is built: the switch off, or no ledger.
    monkeypatch.setitem(sys.modules, FAKE_MODULE, None)  # an import attempt would raise ImportError
    off = dataclasses.replace(agentcore, contained_roles=False)
    assert (
        factory.build_roles(
            off, lorekeeper_tools=[], ledger=new_run(off, "off"), require_sandbox=False
        ).dispatcher
        is None
    )
    assert (
        factory.build_roles(agentcore, lorekeeper_tools=[], require_sandbox=False).dispatcher
        is None
    )
    # An explicit dispatcher is kept whatever the backend says.
    given = SimpleNamespace(given=True)
    kept = factory.build_roles(
        agentcore, lorekeeper_tools=[], ledger=new_run(agentcore, "kept"), dispatcher=given
    )
    assert kept.dispatcher is given


def _stub(name: str) -> FunctionNode:
    return FunctionNode(lambda task, state: {"node": name}, name=name)


def _roles(dispatcher: Any) -> RoleNodes:
    return RoleNodes(
        business=_stub("business"),
        architect_design=_stub("architect_design"),
        developer=_stub("developer"),
        integration=_stub("integration"),
        developer_factory=lambda s, **_: _stub(s),
        dispatcher=dispatcher,
    )


def test_default_graph_is_byte_identical(tmp_path: Path) -> None:
    """The backend changes which dispatcher is built, never
    the graph - same node ids, same edges, same executor classes."""
    fake = SimpleNamespace(
        role_agent=lambda role: SimpleNamespace(contained=True, role=role),
        build_child=lambda s, **_: None,
        integration_agent=lambda: SimpleNamespace(contained=True, role="developer[integration]"),
    )
    docker = _settings(tmp_path / "d", AA_IMPLEMENT_CODE="1", AA_FAN_OUT_DEVELOPERS="0")
    agentcore = dataclasses.replace(docker, agent_backend="agentcore")
    g_docker = build_graph(_roles(fake), new_run(docker, "d"), docker)
    g_agentcore = build_graph(_roles(fake), new_run(agentcore, "a"), agentcore)

    def shape(g: Any) -> tuple[set[str], set[tuple[str, str]], dict[str, str]]:
        return (
            set(g.nodes),
            {(e.from_node.node_id, e.to_node.node_id) for e in g.edges},
            {name: type(node.executor).__name__ for name, node in g.nodes.items()},
        )

    assert shape(g_docker) == shape(g_agentcore)


def _module_level_extension_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: list[str] = []
    for node in tree.body:  # module level only: a function-local import is the permitted seam
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.split(".")[0] == "extensions"]
        elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "extensions":
            found.append(node.module or "")
    return found


def module_level_extension_imports_under(base: str) -> dict[str, list[str]]:
    """The modules under `base` that import `extensions` at module level, each with what it
    imports; suites and recorded runs are not read."""
    offenders: dict[str, list[str]] = {}
    for path in sorted((ROOT / base).rglob("*.py")):
        if "runs" in path.relative_to(ROOT).parts or "tests" in path.relative_to(ROOT).parts:
            continue
        found = _module_level_extension_imports(path)
        if found:
            offenders[str(path.relative_to(ROOT))] = found
    return offenders


def test_no_product_module_imports_extensions_at_module_level() -> None:
    assert module_level_extension_imports_under("autonomous_agent") == {}
    # The one seam exists and is a function-local import.
    source = (ROOT / "autonomous_agent" / "roles" / "factory.py").read_text(encoding="utf-8")
    assert "from extensions.agentcore.dispatcher import AgentCoreDispatcher" in source


def test_packaging_carries_the_extension() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    find = pyproject["tool"]["setuptools"]["packages"]["find"]
    assert set(find["include"]) == {"autonomous_agent*", "extensions*"}
    extras = pyproject["project"]["optional-dependencies"]["agentcore"]
    assert any(e.startswith("bedrock-agentcore") for e in extras)
    assert any(e.startswith("aws-opentelemetry-distro") for e in extras)
    assert "extensions" in pyproject["tool"]["mypy"]["packages"]
    overrides = [m for o in pyproject["tool"]["mypy"]["overrides"] for m in o["module"]]
    assert "bedrock_agentcore.*" in overrides and "boto3" in overrides
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "extensions/agentcore/agentcore.toml" in ignored
    assert "extensions/agentcore/deployment.json" in ignored
    assert "agent_backend" in (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert AGENT_BACKEND_ENV in (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")

    from extensions.agentcore import constants

    assert constants.RUNTIMES == ("business", "architect", "developer", "arm", "orchestrator")
    assert set(constants.RUNTIME_NAMES) == set(constants.RUNTIMES)
    assert all(RUNTIME_NAME.match(name) for name in constants.RUNTIME_NAMES.values())
    assert set(constants.SERVER_COMMANDS) == set(constants.PARENT_IMAGES) == set(constants.RUNTIMES)
    assert all(
        cmd[0].endswith("opentelemetry-instrument") for cmd in constants.SERVER_COMMANDS.values()
    )
    assert constants.SERVER_COMMANDS["arm"][1] == "/usr/bin/python3.12"
    assert constants.RUNTIME_FOR_ROLE == {
        "business": "business",
        "architect_design": "architect",
        "developer": "developer",
    }
    assert constants.IMAGE_SIZE_LIMIT_BYTES == 2_000_000_000
    assert constants.MAX_LIFETIME_S == 28_800 and constants.SYNC_CAP_S == 900
    assert constants.SESSION_ID_MIN == 33
    assert constants.OTEL_ENV["AGENT_OBSERVABILITY_ENABLED"] == "true"
    assert set(constants.TERMINAL_STATES) == {"completed", "failed", "cancelled"}
    assert (
        constants.BACKEND_DOCKER == BACKEND_DOCKER
        and constants.BACKEND_AGENTCORE == BACKEND_AGENTCORE
    )
    for module in ("constants.py", "__init__.py"):
        source = (ROOT / "extensions" / "agentcore" / module).read_text(encoding="utf-8")
        ast.parse(source, feature_version=(3, 12))
    ast.parse(
        (ROOT / "extensions" / "__init__.py").read_text(encoding="utf-8"), feature_version=(3, 12)
    )

"""The project configuration file, end to end.

One committed file, `autonomous_agent/defaults.toml`, holds every default of the pipeline, its
agents, the harness and the AgentCore extension; `[local]` and `[agentcore]` replace a global key in
their environment only; the operator's file is a sparse overlay; host-only keys never travel.

Hermetic: every operator file is a temporary one named through `AA_CONFIG` - in an environment
mapping where the reader takes one, through `monkeypatch` where it reads the process environment.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from autonomous_agent import project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding import lorekeeper
from autonomous_agent.roles import factory

ROOT = Path(__file__).resolve().parents[2]

AGENTS = (
    "business",
    "architect_design",
    "developer",
    "developer_story",
    "developer_integration",
    "developer_test_preflight",
    "business_research",
    "architect_research",
)

#: One alias per wired module group: none of them may be a literal.
ALIASES = (
    ("autonomous_agent/config.py", "DEFAULT_RESEARCH_TIMEOUT_S"),
    ("autonomous_agent/guardrails/hooks.py", "TREE_MUTATING_GIT"),
    ("autonomous_agent/containers.py", "PIDS_LIMIT"),
    ("autonomous_agent/roles/sandbox.py", "COMMAND_TIMEOUT_S"),
    ("autonomous_agent/harness/abx_harness.py", "DEFAULT_AGENT_TIMEOUT_S"),
    ("autonomous_agent/harness/maven.py", "DEFAULT_MAVEN_TIMEOUT_S"),
    ("extensions/agentcore/constants.py", "MAX_LIFETIME_S"),
    ("extensions/agentcore/arm_launch.py", "SETTLE_S"),
)

OPERATOR = """
lorekeeper_python = "/operator/venv/bin/python"
aws_profile = "operator-profile"
aws_region = "eu-west-1"
research_retries = 2

[local]
research_timeout = 600

[agentcore]
research_timeout = 300
max_concurrent_developers = 6

[agentcore.deploy]
image_tag = "tag"
"""


def _env(tmp_path: Path, body: str | None = None, **extra: str) -> dict[str, str]:
    path = tmp_path / ("operator.toml" if body is not None else "absent.toml")
    if body is not None:
        path.write_text(body, encoding="utf-8")
    return {"LOREKEEPER_PYTHON": "/tmp/py", project_config.CONFIG_PATH_ENV: str(path), **extra}


def _assigned(file: str, name: str) -> ast.expr:
    tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
    for node in tree.body:
        targets = (
            [node.target]
            if isinstance(node, ast.AnnAssign)
            else node.targets if isinstance(node, ast.Assign) else []
        )
        value = getattr(node, "value", None)
        if value is not None and any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return value
    raise AssertionError(f"{file}: {name} is not assigned at module level")


def test_exit_criteria_project_configuration_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. The project file passes its own check: comments, no duplicated scope value, no unread key.
    text = project_config.DEFAULTS_PATH.read_text(encoding="utf-8")
    assert project_config.check_document(text) == []
    assert project_config.unread_keys() == []
    defaults = project_config.load_defaults()
    assert set(project_config.SCOPE_TABLES) <= set(defaults)
    assert "task" not in defaults["harness"] and "tasks" not in defaults["harness"]

    # 2. The defaults, from the file, under both environments.
    docker = Settings.from_env(_env(tmp_path))
    hosted = Settings.from_env(_env(tmp_path, AA_AGENT_BACKEND="agentcore"))
    for settings in (docker, hosted):
        assert settings.implement_code is False and settings.fan_out_developers is True
        assert settings.mode == "autonomous" and settings.execution_timeout_seconds == 3600
        assert settings.research_timeout == 900 and settings.research_retries == 1
        for role in ("business", "architect_design", "developer"):
            model = settings.model_for(role)
            assert model.id == defaults["models"]["default"]
            assert (model.max_tokens, model.retry_attempts, model.prompt_cache) == (80000, 2, True)
    assert (docker.agent_backend, hosted.agent_backend) == ("docker", "agentcore")
    assert (docker.max_concurrent_developers, docker.developer_concurrency) == (10, 10)
    assert (hosted.max_concurrent_developers, hosted.developer_concurrency) == (0, None)
    assert (docker.researcher_concurrency, hosted.researcher_concurrency) == (10, 8)
    assert str(docker.runs_dir) == "runs" and str(hosted.runs_dir) == "/mnt/aa/runs"

    # 3. The harness's differences between the environments are scope keys, read by its helpers.
    from autonomous_agent.harness import abx_harness, multirepo

    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(tmp_path / "absent.toml"))
    monkeypatch.delenv("AA_AGENT_BACKEND", raising=False)
    assert abx_harness.default_timeout_s("a", backend="docker") == 5400
    assert abx_harness.default_timeout_s("b", backend="agentcore") == 9000
    assert abx_harness.default_timeout_s("x", {}) == 12_900
    assert multirepo.estate_transport("docker") == "daemon"
    assert multirepo.estate_transport("agentcore") == "file"
    assert project_config.default("harness.agent_arm_timeout_s", "local") == 5400
    assert project_config.default("harness.agent_arm_timeout_s", "agentcore") == 9000

    # 4. An operator's scope key wins in its environment only; a global key applies in both.
    local = Settings.from_env(_env(tmp_path, OPERATOR))
    remote = Settings.from_env(_env(tmp_path, OPERATOR, AA_AGENT_BACKEND="agentcore"))
    assert (local.research_timeout, remote.research_timeout) == (600, 300)
    assert (local.research_retries, remote.research_retries) == (2, 2)
    assert (local.max_concurrent_developers, remote.max_concurrent_developers) == (10, 6)
    assert (local.aws_region, remote.aws_region) == ("eu-west-1", "eu-west-1")
    won = Settings.from_env(_env(tmp_path, OPERATOR, AA_RESEARCH_TIMEOUT="120"))
    assert won.research_timeout == 120, "an environment variable wins over every file layer"

    # 5. Every agent is a table: a prompt, approved tools, withheld lists - what the factory builds.
    tables = defaults["agents"]
    assert sorted(tables) == sorted(AGENTS)
    for name in AGENTS:
        table = tables[name]
        assert (project_config.PACKAGE_DIR / table["system_prompt_file"]).is_file(), name
        assert factory.agent_prompt(name, document={}), name
        assert table["tools"] and isinstance(table["withheld_tools"], list), name
        assert factory.agent_table(name, {}) == table, name
    assert factory.CHILD_WITHHELD_TOOLS == frozenset(tables["developer_story"]["withheld_tools"])
    assert factory.CHILD_WITHHELD_PREFIXES == tuple(tables["developer_story"]["withheld_prefixes"])
    assert factory.ROLE_WITHHELD_TOOLS[factory.INTEGRATION_LABEL] == frozenset(
        tables["developer_integration"]["withheld_tools"]
    )
    server = defaults["mcp_servers"]["lorekeeper"]
    assert lorekeeper.LOREKEEPER_READ_TOOLS == frozenset(server["tools"])
    assert lorekeeper.IMPLEMENTER_TOOLS == frozenset(server["business_tools"])
    overlay = {"agents": {"business": {"system_prompt": "inline wins"}}}
    assert factory.agent_prompt("business", document=overlay) == "inline wins"

    # 6. The wired modules' defaults are aliases that read the file, not literals.
    for file, name in ALIASES:
        value = _assigned(file, name)
        assert isinstance(value, ast.Call), f"{file}: {name} is a literal again"

    # 7. What travels: the operator's keys for the environment, never the host-only ones.
    operator = project_config.load_operator(_env(tmp_path, OPERATOR))
    sent = project_config.forwardable(operator, "agentcore")
    assert sent["research_timeout"] == 300 and sent["research_retries"] == 2
    assert sent["max_concurrent_developers"] == 6 and sent["aws_region"] == "eu-west-1"
    assert not {"lorekeeper_python", "aws_profile", "local"} & set(sent)
    assert "deploy" not in sent and "deploy" not in sent.get("agentcore", {})
    assert project_config.host_only_paths(sent) == []
    assert project_config.forwardable(operator, "local")["research_timeout"] == 600

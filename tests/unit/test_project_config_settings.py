"""The product's settings read the project file (`autonomous_agent/defaults.toml`).

`config.py` holds no default literal for a setting: its `DEFAULT_*` names are aliases reading
`project_config.default`. `Settings.from_env` resolves the environment (`AA_AGENT_BACKEND`, then the
operator file's `agent_backend`, then the project file's), lays the operator's `[local]` /
`[agentcore]` table over the operator's global keys, and lets a scope key of the project file stand
in that environment. Environment variables still win over every file layer.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest

from autonomous_agent import config, project_config
from autonomous_agent.config import Settings

AGENTCORE = {"AA_AGENT_BACKEND": "agentcore"}


def _base(tmp_path: Path, **env: str) -> dict[str, str]:
    """Both sources pinned: no operator file, the interpreter from the environment."""
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(tmp_path / "no-such.toml"), **env}


def _toml(tmp_path: Path, body: str, **env: str) -> dict[str, str]:
    cfg = tmp_path / "operator.toml"
    cfg.write_text(body + "\n", encoding="utf-8")
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(cfg), **env}


#: Today's defaults, written out: the project file must not move one of them.
TODAY = {
    "implement_code": False,
    "fan_out_developers": True,
    "max_concurrent_developers": 10,
    "developer_retries": 2,
    "distributed_research": True,
    "max_concurrent_researchers": 10,
    "research_retries": 1,
    "research_timeout": 900,
    "max_soft_refusals": 3,
    "bound_context": True,
    "child_context_clear_at": 0,
    "child_context_keep_turns": 8,
    "integration_shell_timeout_s": 3600,
    "integration_call_max_s": 1200,
    "repeat_call_multiple": 4,
    "repeat_call_floor_s": 300,
    "segment_authoring": True,
    "segment_batch": 3,
    "emits_lookup_max": 24,
    "emits_lookup_design_max": 48,
    "blast_radius_prefetch_max": 8,
    "segment_width": 10,
    "shape_max_depth": 3,
    "shape_max_p0": 1,
    "shape_p0_max_files": 5,
    "shape_p0_max_tasks": 6,
    "shape_max_tasks": 12,
    "research_max_jobs": 8,
    "research_max_dispatches": 1,
    "story_floor_s": 1200,
    "integration_floor_s": 900,
    "execution_timeout_seconds": 3600,
    "execution_ceiling_seconds": None,
    "aws_region": "us-east-1",
    "sandbox_container": None,
    "sandbox_image": None,
    "sandbox_cache_mount": None,
    "contained_roles": True,
    "test_preflight": True,
    "maven_cache_dir": None,
    "toolchain": "maven",
    "npm_cache_dir": None,
    "estate_source": None,
    "estate_names_file": None,
    "agent_timeout_s": None,
    "observability_detail": "detailed",
    "mode": "autonomous",
    "role_images": {
        "business": "aa-business:2026-09",
        "architect_design": "aa-architect:2026-09",
        "developer": "aa-developer:2026-09",
    },
}


def _assert_today(settings: Settings, **scoped: int) -> None:
    for name, value in {**TODAY, **scoped}.items():
        assert getattr(settings, name) == value, name
    assert settings.max_concurrent_builds == config.default_max_concurrent_builds()
    # The suite's conftest points the alias outside the checkout; the project file holds the value.
    # A scope of the project file that names a directory (the hosted one) decides there.
    environment = project_config.environment_for(settings.agent_backend)
    hosted = project_config.default("artifacts_dir", environment)
    assert settings.artifacts_dir == Path(hosted or config.AA_ARTIFACTS_DIR)
    # It holds none: the directory is this machine's, a must-have.
    assert project_config.default("artifacts_dir") == ""
    for role in ("business", "architect_design", "developer"):
        model = settings.models[role]
        assert model.id == "us.anthropic.claude-fable-5-2"
        assert model.max_tokens == 80000
        assert model.temperature is None
        assert model.prompt_cache is True
        assert model.thinking_display == "summarized"
        assert model.effort == "medium"
        assert model.retry_attempts == 2
        assert model.service_retry_attempts == 6
        # 80,000 tokens at 60 tokens/s plus 120 s covers both the 600 and the 900 default.
        assert model.read_timeout == 1454


def test_defaults_unchanged_under_docker_and_agentcore(tmp_path: Path) -> None:
    docker = Settings.from_env(_base(tmp_path))
    _assert_today(docker)
    assert docker.agent_backend == "docker"
    assert docker.runs_dir == Path("runs")
    assert docker.lorekeeper_python == Path("/tmp/py")
    assert docker.developer_concurrency == 10
    assert docker.researcher_concurrency == 10

    agentcore = Settings.from_env(_base(tmp_path, **AGENTCORE))
    # The two widths are scoped settings - 0 (unbounded) and 8 there.
    scoped = {"max_concurrent_developers": 0, "max_concurrent_researchers": 8}
    _assert_today(agentcore, **scoped)
    assert agentcore.agent_backend == "agentcore"
    # The scope keys of the project file: the run directory on the shared file system, the widths.
    assert agentcore.runs_dir == Path(project_config.default("runs_dir", "agentcore"))
    assert agentcore.runs_dir == Path("/mnt/aa/runs")
    # The hosted artifacts root is the deployment's, on the shared mount.
    assert agentcore.artifacts_dir == Path("/mnt/aa/artifacts")
    assert agentcore.developer_concurrency is None
    assert agentcore.researcher_concurrency == 8

    # Smaller ceilings show the two read-timeout defaults: 600, and 900 for the Architect.
    small = Settings.from_env(_base(tmp_path, AA_MAX_TOKENS="6000"))
    assert small.models["developer"].read_timeout == 600
    assert small.models["architect_design"].read_timeout == 900
    # The Architect's 900 is a default: the global variable still sits above it.
    ordered = Settings.from_env(_base(tmp_path, AA_MAX_TOKENS="6000", AA_READ_TIMEOUT="700"))
    assert ordered.models["architect_design"].read_timeout == 700


def test_lorekeeper_interpreter_per_scope(tmp_path: Path) -> None:
    missing = {"AA_CONFIG": str(tmp_path / "no-such.toml")}
    with pytest.raises(ValueError, match="LOREKEEPER_PYTHON"):
        Settings.from_env(missing)
    # On AgentCore the project file names the interpreter of the image.
    hosted = Settings.from_env({**missing, **AGENTCORE})
    assert hosted.lorekeeper_python == Path("/usr/bin/python3.12")
    # The variable wins everywhere; the operator's global key is the docker value.
    assert Settings.from_env(_base(tmp_path, **AGENTCORE)).lorekeeper_python == Path("/tmp/py")
    env = _toml(tmp_path, 'lorekeeper_python = "/operator/py"')
    del env["LOREKEEPER_PYTHON"]
    assert Settings.from_env(env).lorekeeper_python == Path("/operator/py")


OPERATOR = """
research_timeout = 700
runs_dir = "operator-runs"

[models.developer]
retry_attempts = 4

[local]
segment_batch = 5

[agentcore]
research_timeout = 500

[agentcore.models.developer]
max_tokens = 50000

[agentcore.design.shape]
max_tasks = 20
"""


def test_operator_scope_key_wins_in_its_environment_only(tmp_path: Path) -> None:
    docker = Settings.from_env(_toml(tmp_path, OPERATOR))
    assert docker.research_timeout == 700, "the operator's global key"
    assert docker.segment_batch == 5, "the operator's [local] key"
    assert docker.models["developer"].max_tokens == 80000
    assert docker.models["developer"].retry_attempts == 4
    assert docker.shape_max_tasks == 12
    assert docker.runs_dir == Path("operator-runs")

    agentcore = Settings.from_env(_toml(tmp_path, OPERATOR, **AGENTCORE))
    assert agentcore.research_timeout == 500, "the operator's [agentcore] key replaces the global"
    assert agentcore.segment_batch == 3, "[local] is not read on AgentCore"
    assert agentcore.models["developer"].max_tokens == 50000
    assert agentcore.models["developer"].retry_attempts == 4, "a global key applies in both"
    assert agentcore.models["business"].max_tokens == 80000
    assert agentcore.shape_max_tasks == 20
    # A scope key of the project file stands against the operator's global key in its environment.
    assert agentcore.runs_dir == Path("/mnt/aa/runs")

    # The backend may come from the operator's file too.
    named = Settings.from_env(_toml(tmp_path, 'agent_backend = "agentcore"\n' + OPERATOR))
    assert named.agent_backend == "agentcore"
    assert named.research_timeout == 500

    with pytest.raises(ValueError, match=r"\[agentcore\]"):
        Settings.from_env(_toml(tmp_path, "agentcore = 3", **AGENTCORE))


def test_env_var_still_wins_over_every_file_layer(tmp_path: Path) -> None:
    env = _toml(
        tmp_path,
        OPERATOR,
        AA_RESEARCH_TIMEOUT="100",
        AA_RUNS_DIR="/env/runs",
        AA_MAX_TOKENS_DEVELOPER="40000",
        AA_SHAPE_MAX_TASKS="30",
        **AGENTCORE,
    )
    settings = Settings.from_env(env)
    assert settings.research_timeout == 100
    assert settings.runs_dir == Path("/env/runs")
    assert settings.models["developer"].max_tokens == 40000
    assert settings.shape_max_tasks == 30
    docker = Settings.from_env({**env, "AA_AGENT_BACKEND": "docker"})
    assert docker.research_timeout == 100
    assert docker.agent_backend == "docker"


def _with_scope(monkeypatch: pytest.MonkeyPatch, **agentcore: object) -> None:
    """The project file with other `[agentcore]` width keys (`None` removes the key)."""
    document = project_config.load_defaults()
    for key, value in agentcore.items():
        if value is None:
            document["agentcore"].pop(key, None)
        else:
            document["agentcore"][key] = value
    monkeypatch.setattr(project_config, "_defaults_cache", copy.deepcopy(document))
    monkeypatch.setattr(project_config, "_resolved_cache", {})


def test_agentcore_widths_come_from_scope_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert project_config.default("max_concurrent_developers", "agentcore") == 0
    assert project_config.default("max_concurrent_researchers", "agentcore") == 8
    assert project_config.default("max_concurrent_developers", "local") == 10
    caps = {"AA_MAX_CONCURRENT_DEVELOPERS": "2", "AA_MAX_CONCURRENT_RESEARCHERS": "3"}

    # The fields carry the resolved setting - the scope keys by default, a cap
    # the operator names otherwise - and the properties read the fields.
    agentcore = Settings.from_env(_base(tmp_path, **AGENTCORE))
    assert (agentcore.max_concurrent_developers, agentcore.max_concurrent_researchers) == (0, 8)
    assert agentcore.developer_concurrency is None
    assert agentcore.researcher_concurrency == 8
    capped = Settings.from_env(_base(tmp_path, **AGENTCORE, **caps))
    assert (capped.developer_concurrency, capped.researcher_concurrency) == (2, 3)
    docker = Settings.from_env(_base(tmp_path, **caps))
    assert (docker.developer_concurrency, docker.researcher_concurrency) == (2, 3)

    # Another scope value is another default width.
    _with_scope(monkeypatch, max_concurrent_developers=4, max_concurrent_researchers=5)
    scoped = Settings.from_env(_base(tmp_path, **AGENTCORE))
    assert (scoped.developer_concurrency, scoped.researcher_concurrency) == (4, 5)
    # No scope key: AgentCore reads the global value like any backend.
    _with_scope(monkeypatch, max_concurrent_developers=None, max_concurrent_researchers=None)
    unscoped = Settings.from_env(_base(tmp_path, **AGENTCORE))
    assert (unscoped.developer_concurrency, unscoped.researcher_concurrency) == (10, 10)


ENV_ONLY = """
mode = "interactive"
runs_dir = "file-runs"
execution_timeout = 1234
execution_ceiling = 2000
aws_region = "eu-west-1"
"""


def test_env_only_settings_have_file_keys(tmp_path: Path) -> None:
    for key in ("mode", "runs_dir", "execution_timeout", "execution_ceiling", "aws_region"):
        assert key in project_config.load_defaults(), key
    settings = Settings.from_env(_toml(tmp_path, ENV_ONLY))
    assert settings.mode == "interactive"
    assert settings.runs_dir == Path("file-runs")
    assert settings.execution_timeout_seconds == 1234
    assert settings.execution_ceiling_seconds == 2000
    assert settings.aws_region == "eu-west-1"

    env = _toml(
        tmp_path,
        ENV_ONLY,
        AA_MODE="autonomous",
        AA_RUNS_DIR="env-runs",
        AA_EXECUTION_TIMEOUT="50",
        AA_EXECUTION_CEILING="60",
        AWS_REGION="us-west-2",
    )
    settings = Settings.from_env(env)
    assert settings.mode == "autonomous"
    assert settings.runs_dir == Path("env-runs")
    assert settings.execution_timeout_seconds == 50
    assert settings.execution_ceiling_seconds == 60
    assert settings.aws_region == "us-west-2"

    with pytest.raises(ValueError, match="mode"):
        Settings.from_env(_toml(tmp_path, 'mode = "sometimes"'))
    with pytest.raises(ValueError, match="execution_timeout"):
        Settings.from_env(_toml(tmp_path, "execution_timeout = 0"))


#: The names of `config.py` that carry a setting's default: none may be a literal.
ALIASES = (
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MAX_TOKENS_BY_ROLE",
    "ROLE_MODEL_DEFAULTS",
    "DEFAULT_PROMPT_CACHE",
    "DEFAULT_IMPLEMENT_CODE",
    "DEFAULT_FAN_OUT_DEVELOPERS",
    "DEFAULT_CONTAINED_ROLES",
    "DEFAULT_ROLE_IMAGES",
    "DEFAULT_AGENT_BACKEND",
    "DEFAULT_MAX_CONCURRENT_DEVELOPERS",
    "DEFAULT_DEVELOPER_RETRIES",
    "DEFAULT_DISTRIBUTED_RESEARCH",
    "DEFAULT_MAX_CONCURRENT_RESEARCHERS",
    "DEFAULT_RESEARCH_RETRIES",
    "DEFAULT_RESEARCH_TIMEOUT_S",
    "DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY",
    "DEFAULT_RESEARCH_MAX_JOBS",
    "DEFAULT_RESEARCH_MAX_DISPATCHES",
    "DEFAULT_SHAPE_MAX_DEPTH",
    "DEFAULT_SHAPE_MAX_P0",
    "DEFAULT_SHAPE_P0_MAX_FILES",
    "DEFAULT_SHAPE_P0_MAX_TASKS",
    "DEFAULT_SHAPE_MAX_TASKS",
    "DEFAULT_STORY_FLOOR_S",
    "DEFAULT_INTEGRATION_FLOOR_S",
    "DEFAULT_MAX_SOFT_REFUSALS",
    "DEFAULT_BOUND_CONTEXT",
    "DEFAULT_CHILD_CONTEXT_CLEAR_AT",
    "DEFAULT_CHILD_CONTEXT_KEEP_TURNS",
    "DEFAULT_INTEGRATION_SHELL_TIMEOUT_S",
    "DEFAULT_CHILD_SHELL_TIMEOUT_S",
    "DEFAULT_INTEGRATION_CALL_MAX_S",
    "DEFAULT_REPEAT_CALL_MULTIPLE",
    "DEFAULT_REPEAT_CALL_FLOOR_S",
    "DEFAULT_SEGMENT_AUTHORING",
    "DEFAULT_SEGMENT_BATCH",
    "DEFAULT_EMITS_LOOKUP_MAX",
    "DEFAULT_EMITS_LOOKUP_DESIGN_MAX",
    "DEFAULT_BLAST_RADIUS_PREFETCH_MAX",
    "DEFAULT_SEGMENT_WIDTH",
    "DEFAULT_TEST_PREFLIGHT",
    "DEFAULT_TOOLCHAIN",
    "DEFAULT_SEGMENT_MAX_TOKENS",
    "DEFAULT_SKETCH_MAX_TOKENS",
    "DEFAULT_READ_TIMEOUT_BY_ROLE",
    "DEFAULT_THINKING_DISPLAY",
    "ROLE_EFFORT_DEFAULTS",
    "EFFORT_CAPABLE",
    "ADAPTIVE_THINKING_CAPABLE",
    "MAX_OUTPUT_TOKENS",
    "MIN_OUTPUT_TOKENS_PER_S",
    "READ_TIMEOUT_PREFILL_HEADROOM_S",
    "DEFAULT_MODEL_RETRY_ATTEMPTS",
    "MIN_MODEL_RETRY_ATTEMPTS",
    "DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS",
    "DEFAULT_READ_TIMEOUT_S",
    "AA_ARTIFACTS_DIR",
    "DEFAULT_OBSERVABILITY_DETAIL",
    "DEFAULT_MODE",
    "DEFAULT_RUNS_DIR",
    "DEFAULT_EXECUTION_TIMEOUT_S",
    "DEFAULT_AWS_REGION",
)

#: The functions of `config.py` that read the project file.
READERS = {"_default", "_role_default", "_family_table", "default"}


def _reads_the_project_file(node: ast.AST) -> bool:
    for inner in ast.walk(node):
        if isinstance(inner, ast.Call):
            func = inner.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if name in READERS:
                return True
    return False


def test_config_defaults_are_not_literals() -> None:
    source = Path(config.__file__).read_text(encoding="utf-8")
    assigned: dict[str, ast.AST] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            assigned[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            assigned[node.target.id] = node.value
    for name in ALIASES:
        assert name in assigned, f"{name} is not assigned at module level"
        assert _reads_the_project_file(assigned[name]), f"{name} is a literal in config.py"
    # The Settings fields with a plain default read the same aliases.
    fields = Settings.__dataclass_fields__
    assert fields["execution_timeout_seconds"].default == config.DEFAULT_EXECUTION_TIMEOUT_S == 3600
    # The region is a must-have - the project file holds none, the field reads
    # the alias when a Settings is built (the suite's session value here), never a literal.
    assert project_config.default("aws_region") == ""
    assert fields["aws_region"].default_factory() == config.DEFAULT_AWS_REGION  # type: ignore[misc]
    assert fields["mode"].default == config.DEFAULT_MODE == "autonomous"
    assert Settings(lorekeeper_python=Path("/x")).runs_dir == Path(config.DEFAULT_RUNS_DIR)

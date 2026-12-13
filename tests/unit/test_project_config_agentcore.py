"""The AgentCore extension's tunables are aliases reading the `agentcore` scope of the project
file, and the deploy input is the `[agentcore.deploy]` table - the operator's
`autonomous_agent.toml` over the defaults from the project file.
"""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config
from extensions.agentcore import deploy_config
from extensions.agentcore.deploy_config import DeployConfig

ROOT = Path(__file__).resolve().parents[2]
AGENTCORE = ROOT / "extensions" / "agentcore"

#: (module, constant, path in the `agentcore` scope of the project file).
TUNABLES: tuple[tuple[str, str, str], ...] = (
    ("constants", "IMAGE_SIZE_LIMIT_BYTES", "image_size_limit_bytes"),
    ("constants", "MAX_LIFETIME_S", "max_lifetime_s"),
    ("constants", "SYNC_CAP_S", "sync_cap_s"),
    ("constants", "LIFETIME_MARGIN_S", "lifetime_margin_s"),
    ("constants", "STATUS_PROBE_S", "status_probe_s"),
    ("constants", "WORKSPACE_LINK_TARGET", "workspace_link_target"),
    ("constants", "EFS_ROOT", "efs_root"),
    ("constants", "CONFIG_ROOT", "config_root"),
    ("constants", "CONFIG_ADMIN_ROOT", "config_admin_root"),
    ("constants", "ENDPOINT_NAME", "endpoint_name"),
    ("constants", "PORT", "port"),
    ("constants", "WORK_MIN_FREE_BYTES", "work_min_free_bytes"),
    ("constants", "MAX_NEW_FILE_BYTES", "max_new_file_bytes"),
    ("constants", "ARM_CLI_VERSION_TIMEOUT_S", "arm_cli_version_timeout_s"),
    ("constants", "ARM_TERM_GRACE_S", "arm_term_grace_s"),
    ("constants", "ARM_STREAM_POLL_S", "arm_stream_poll_s"),
    ("efs", "EFS_ROOT", "efs_root"),
    ("efs", "CONFIG_ROOT", "config_root"),
    ("efs", "CONFIG_ADMIN_ROOT", "config_admin_root"),
    ("runtime_app", "DEFAULT_PORT", "port"),
    ("local_tree", "WORK_MIN_FREE_BYTES", "work_min_free_bytes"),
    ("local_tree", "MAX_NEW_FILE_BYTES", "max_new_file_bytes"),
    ("arm_server", "CLI_VERSION_TIMEOUT_S", "arm_cli_version_timeout_s"),
    ("arm_server", "TERM_GRACE_S", "arm_term_grace_s"),
    ("arm_server", "STREAM_POLL_S", "arm_stream_poll_s"),
    ("arm_launch", "DEFAULT_GRACE_S", "arm_grace_s"),
    ("arm_launch", "SETTLE_S", "arm_exit_settle_s"),
    ("arm_launch", "DEFAULT_POLL_S", "arm_poll_s"),
    ("dispatcher", "QUALIFIER_LIVE", "endpoint_name"),
    ("dispatcher", "DEAD_AFTER_NONE", "dead_after_none"),
    ("dispatcher", "SETTLE_S", "dispatcher.exit_settle_s"),
    ("agent_server", "FORK_COMPILER_FD_LIMIT", "fork_compiler_fd_limit"),
    ("orchestrator_server", "CANCEL_JOIN_S", "cancel_join_s"),
    ("preflight", "ENDPOINT_NAME", "endpoint_name"),
    ("m2_snapshot", "CHUNK_BYTES", "m2_chunk_bytes"),
    ("deploy", "WAIT_INTERVAL_S", "deploy_wait_interval_s"),
    ("deploy", "MAX_WAIT_POLLS", "deploy_max_wait_polls"),
    ("deploy", "IAM_PROPAGATION_S", "iam_propagation_s"),
    ("deploy", "ENDPOINT_NAME", "endpoint_name"),
    ("deploy", "DATA_PLANE_READ_TIMEOUT_S", "data_plane_read_timeout_s"),
    ("deploy", "DATA_PLANE_CONNECT_TIMEOUT_S", "data_plane_connect_timeout_s"),
    ("deploy", "DATA_PLANE_MAX_ATTEMPTS", "data_plane_max_attempts"),
    ("builders_runtime", "DEFAULT_ENDPOINT_NAME", "endpoint_name"),
    ("client", "DEFAULT_POLL_S", "client_poll_s"),
    ("client", "DEFAULT_QUALIFIER", "endpoint_name"),
    ("client", "LOGS_WINDOW_PAD_S", "logs_window_pad_s"),
    ("deploy_config", "DEFAULT_IDLE_TIMEOUT_S", "deploy.lifecycle.idle_timeout_s"),
    ("deploy_config", "DEFAULT_MAX_LIFETIME_S", "deploy.lifecycle.max_lifetime_s"),
    ("deploy_config", "DEFAULT_MEMORY_EXPIRY_DAYS", "deploy.memory_expiry_days"),
    ("deploy_config", "DEFAULT_NAME_PREFIX", "deploy.name_prefix"),
)


def _module(name: str) -> Any:
    return importlib.import_module(f"extensions.agentcore.{name}")


@pytest.mark.parametrize(("module", "constant", "path"), TUNABLES)
def test_tunables_equal_the_agentcore_scope(module: str, constant: str, path: str) -> None:
    value = getattr(_module(module), constant)
    expected = project_config.default(path, "agentcore")
    assert value == expected, (module, constant, path)
    assert type(value) is type(expected), (module, constant, type(value), type(expected))


def test_work_roots_are_the_project_files() -> None:
    from extensions.agentcore import constants, local_tree

    roots = tuple(project_config.default("work_roots", "agentcore"))
    assert constants.WORK_ROOTS == roots
    assert local_tree.DEFAULT_WORK_ROOTS == roots
    assert isinstance(local_tree.DEFAULT_WORK_ROOTS, tuple)


def _literal_assignments(module: str) -> dict[str, ast.expr]:
    tree = ast.parse((AGENTCORE / f"{module}.py").read_text(encoding="utf-8"))
    out: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                out[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value:
            out[node.target.id] = node.value
    return out


def _is_literal(node: ast.expr) -> bool:
    """A number, a string, arithmetic over numbers, or a tuple/list of those."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.BinOp):
        return _is_literal(node.left) and _is_literal(node.right)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_literal(item) for item in node.elts)
    return False


def test_tunables_are_not_literals() -> None:
    """The value is written once, in the project file: no listed name is assigned a literal."""
    for module, constant, _path in TUNABLES:
        assigned = _literal_assignments(module)
        assert constant in assigned, (module, constant, "a module-level name")
        assert not _is_literal(assigned[constant]), (module, constant, "is still a literal")
    assert not _is_literal(_literal_assignments("local_tree")["DEFAULT_WORK_ROOTS"])


# --- the deploy input ---------------------------------------------------------------------------

DEPLOY_TABLE = """
region = "us-east-1"
account = "123456789012"
vpc_id = "vpc-0123456789abcdef0"
subnets = ["subnet-0123456789abcdef0", "subnet-0123456789abcdef1"]
ecr_prefix = "aa"
image_tag = "2026-11-abc1234"
model_ids = ["model-one"]
"""
STORE_TABLE = 'LOREKEEPER_S3_KB_BUCKET = "synthetic-kb"\n'


def _operator(tmp_path: Path, text: str) -> dict[str, str]:
    path = tmp_path / "autonomous_agent.toml"
    path.write_text(text, encoding="utf-8")
    return {"AA_CONFIG": str(path)}


def _nested(body: str, store: str = STORE_TABLE) -> str:
    return f"[agentcore.deploy]\n{body}\n[agentcore.deploy.store]\n{store}"


def test_deploy_config_from_operator_table(tmp_path: Path) -> None:
    env = _operator(tmp_path, 'lorekeeper_python = "/x"\n' + _nested(DEPLOY_TABLE))
    config = DeployConfig.load(env=env)
    assert config.account == "123456789012"
    assert config.subnets == ("subnet-0123456789abcdef0", "subnet-0123456789abcdef1")
    assert dict(config.store) == {"LOREKEEPER_S3_KB_BUCKET": "synthetic-kb"}
    assert config.kms_key_arn is None
    # A refusal names the key and the operator's file.
    bad = _operator(tmp_path, _nested(DEPLOY_TABLE.replace("123456789012", "12")))
    with pytest.raises(ValueError, match="account must be exactly 12 digits") as caught:
        DeployConfig.load(env=bad)
    assert "autonomous_agent.toml" in str(caught.value)
    unknown = _operator(tmp_path, _nested(DEPLOY_TABLE + 'colour = "red"\n'))
    with pytest.raises(ValueError, match="unknown key 'colour'"):
        DeployConfig.load(env=unknown)


def test_the_operator_table_is_the_only_operator_layer(tmp_path: Path) -> None:
    """A deploy-only file named as the operator file
    carries no `[agentcore.deploy]` table, so nothing of it is read as deploy input."""
    old_shape = tmp_path / "old-shape.toml"
    old_shape.write_text(f"{DEPLOY_TABLE}\n[store]\n{STORE_TABLE}", encoding="utf-8")
    # The first required key is named (`region`).
    with pytest.raises(ValueError, match=r"\[agentcore\.deploy\] region is missing"):
        DeployConfig.load(old_shape, env={})
    # An operator file with no deploy table is the same refusal, naming the example.
    plain = _operator(tmp_path, 'lorekeeper_python = "/x"\n[agentcore]\nmax_lifetime_s = 600\n')
    with pytest.raises(ValueError, match="region is missing") as caught:
        DeployConfig.load(env=plain)
    assert deploy_config.EXAMPLE_NAME in str(caught.value)
    # The operator's table wins key by key over the project file's defaults.
    over = _operator(
        tmp_path,
        _nested(DEPLOY_TABLE.replace('ecr_prefix = "aa"\n', ""))
        + "[agentcore.deploy.lifecycle]\nidle_timeout_s = 600\n",
    )
    config = DeployConfig.load(env=over)
    assert config.ecr_prefix == "aa"
    assert config.lifecycle.idle_timeout_s == 600
    assert config.lifecycle.max_lifetime_s == 28_800


def test_deploy_defaults_come_from_the_project_file(tmp_path: Path) -> None:
    config = DeployConfig.load(env=_operator(tmp_path, _nested(DEPLOY_TABLE)))
    scope = project_config.default("deploy", "agentcore")
    assert config.name_prefix == scope["name_prefix"] == "aa"
    assert config.memory_expiry_days == scope["memory_expiry_days"] == 30
    assert config.lifecycle.idle_timeout_s == scope["lifecycle"]["idle_timeout_s"] == 900
    assert config.lifecycle.max_lifetime_s == scope["lifecycle"]["max_lifetime_s"] == 28_800
    assert config.kms_key_arn is None and scope["kms_key_arn"] == ""
    # The project file hosts every default the keys can have ...
    # (but the region: a must-have of the account).
    assert scope["region"] == "" and scope["ecr_prefix"] == "aa"
    assert config.region == "us-east-1", "the operator's"
    assert scope["model_ids"] == [], "empty = the default model of [models]"
    # ... and the keys with no sensible default are empty: empty is "missing", never a value.
    for key in ("region", "account", "vpc_id", "image_tag"):
        assert scope[key] == "", key
    assert scope["subnets"] == []
    assert set(scope) == set(deploy_config.TOP_LEVEL_KEYS)
    assert set(scope["lifecycle"]) == set(deploy_config.LIFECYCLE_KEYS)
    assert set(scope["store"]) == set(deploy_config.STORE_CONFIG_KEYS)


def test_deploy_command_reads_through_load() -> None:
    source = (AGENTCORE / "deploy.py").read_text(encoding="utf-8")
    assert "DeployConfig.load(env=environ)" in source
    assert "from_toml" not in source


# --- the arm image ------------------------------------------------------------------------------


def test_arm_image_has_what_the_arm_server_imports() -> None:
    """The arm image runs `/usr/bin/python3.12` with `PYTHONPATH=/opt/aa` and holds `extensions/`
    plus the loader and the project file: `constants` is the one arm-side importer of
    `autonomous_agent.project_config`, a standard-library-only leaf that parses under 3.12."""
    dockerfile = (AGENTCORE / "images" / "arm.Dockerfile").read_text(encoding="utf-8")
    copy = next(
        line for line in dockerfile.splitlines() if line.startswith("COPY aa/autonomous_agent/")
    )
    for name in ("__init__.py", "processes.py", "project_config.py", "defaults.toml"):
        assert f"aa/autonomous_agent/{name}" in copy, name
    assert copy.rstrip().endswith(" /opt/aa/autonomous_agent/")
    assert dockerfile.index(copy) < dockerfile.index("import extensions.agentcore.arm_server")
    # The build context carries the package the copy reads from.
    build = (AGENTCORE / "images" / "build.sh").read_text(encoding="utf-8")
    assert "-cf - autonomous_agent extensions \\\n" in build
    # The loader on the arm side: Python 3.12 syntax, the standard library only.
    loader = ROOT / "autonomous_agent" / "project_config.py"
    tree = ast.parse(loader.read_text(encoding="utf-8"), feature_version=(3, 12))
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            names = [node.module or ""]
        for name in names:
            assert name.split(".")[0] in sys.stdlib_module_names, name
    assert (ROOT / "autonomous_agent" / "__init__.py").read_text(encoding="utf-8").strip() == ""
    # Only `constants` reaches outside `extensions/` on the arm side, and the arm server for
    # the process launcher.
    for module in ("efs", "runtime_app", "arm_observability", "nofile", "local_tree", "arm_server"):
        source = (AGENTCORE / f"{module}.py").read_text(encoding="utf-8")
        reaching = [
            line
            for line in source.splitlines()
            if line.startswith(("import ", "from ")) and "autonomous_agent" in line
        ]
        expected = ["from autonomous_agent import processes"] if module == "arm_server" else []
        assert reaching == expected, module
    constants = (AGENTCORE / "constants.py").read_text(encoding="utf-8")
    assert "from autonomous_agent.project_config import default as project_default" in constants

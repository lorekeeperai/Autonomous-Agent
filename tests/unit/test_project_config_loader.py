"""The project configuration file and its loader.

`autonomous_agent/defaults.toml` holds every default; `autonomous_agent.project_config` loads it,
overlays the operator's file and resolves the `[local]` / `[agentcore]` scope tables. The values in the
project file are the code defaults - `test_project_file_values_equal_todays_code_defaults` reads
both.
"""

from __future__ import annotations

import ast
import importlib
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import package_data
from autonomous_agent import project_config as pc

ROOT = Path(__file__).resolve().parents[2]


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def _env(tmp_path: Path, text: str) -> dict[str, str]:
    return {pc.CONFIG_PATH_ENV: str(_write(tmp_path / "operator.toml", text))}


# --- scopes -------------------------------------------------------------------------------------


def test_resolve_scope_key_replaces_global_in_its_environment_only() -> None:
    document = {
        "a": 1,
        "t": {"x": 1, "y": 2},
        "local": {"a": 2, "t": {"x": 9}, "only": 5},
        "agentcore": {"t": {"y": 7}},
    }
    before = repr(document)
    assert pc.resolve(document, "local") == {"a": 2, "t": {"x": 9, "y": 2}, "only": 5}
    assert pc.resolve(document, "agentcore") == {"a": 1, "t": {"x": 1, "y": 7}}
    assert pc.resolve(document, None) == {"a": 1, "t": {"x": 1, "y": 2}}
    assert repr(document) == before, "resolve never mutates its input"
    with pytest.raises(ValueError, match="staging"):
        pc.resolve(document, "staging")


def test_environment_follows_the_backend() -> None:
    assert pc.ENVIRONMENTS == ("local", "agentcore") == pc.SCOPE_TABLES
    assert pc.environment_for("docker") == "local"
    assert pc.environment_for("agentcore") == "agentcore"
    with pytest.raises(ValueError, match="podman"):
        pc.environment_for("podman")


def test_default_reads_the_project_file_per_scope() -> None:
    assert pc.default("harness.agent_arm_timeout_s") == 5400
    assert pc.default("harness.agent_arm_timeout_s", "local") == 5400
    assert pc.default("harness.agent_arm_timeout_s", "agentcore") == 9000
    assert pc.default("max_concurrent_developers", "agentcore") == 0
    assert pc.default(("pricing", "claude-fable-5-2", "input")) == 8.8
    assert pc.default("deploy.name_prefix", "agentcore") == "aa"
    with pytest.raises(KeyError, match="no_such.key"):
        pc.default("no_such.key")
    tools = pc.default("agents.business.tools")
    tools.append("x")
    assert "x" not in pc.default("agents.business.tools"), "a caller gets its own copy"


# --- the operator's file ------------------------------------------------------------------------


def test_operator_file_deep_merges_over_defaults_and_unknown_keys_are_named_not_refused(
    tmp_path: Path,
) -> None:
    env = _env(
        tmp_path,
        'max_soft_refusals = 5\ns3_kb_bucket = "b"\n'
        '[models.developer]\nid = "m"\nmax_tokens = 1\nwrong = 1\n'
        "[agentcore]\nresearch_timeout = 5\n",
    )
    merged = pc.merged(env)
    assert merged["max_soft_refusals"] == 5
    assert merged["models"]["default"] == pc.default("models.default")
    assert merged["models"]["developer"] == {"id": "m", "max_tokens": 1, "wrong": 1}
    assert pc.resolve(merged, "agentcore")["research_timeout"] == 5
    assert pc.resolve(merged, "local")["research_timeout"] == pc.default("research_timeout")
    assert pc.unknown_keys(pc.load_operator(env)) == ["models.developer.wrong", "s3_kb_bucket"]
    assert pc.load_operator({pc.CONFIG_PATH_ENV: str(tmp_path / "absent.toml")}) == {}
    bad = {pc.CONFIG_PATH_ENV: str(_write(tmp_path / "bad.toml", "a = [1,\n"))}
    with pytest.raises(ValueError, match="bad.toml is not valid TOML"):
        pc.load_operator(bad)


def test_project_scope_key_beats_an_operator_global_key_in_its_environment(tmp_path: Path) -> None:
    env = _env(tmp_path, "max_concurrent_developers = 4\n")
    merged = pc.merged(env)
    assert pc.resolve(merged, "local")["max_concurrent_developers"] == 4
    assert pc.resolve(merged, "agentcore")["max_concurrent_developers"] == 0
    assert pc.origin("max_concurrent_developers", "local", env) == "operator"
    assert pc.origin("max_concurrent_developers", "agentcore", env) == "defaults[agentcore]"
    assert pc.origin("segment_batch", "local", env) == "defaults"


def test_the_deploy_table_has_two_layers_and_no_deploy_only_file(tmp_path: Path) -> None:
    """`[agentcore.deploy]` is the project file's defaults under the operator's table; a
    deploy-only file beside the operator file is no layer of the loader (it is not read)."""
    _write(tmp_path / "agentcore.toml", 'region = "eu-west-1"\naccount = "123456789012"\n')
    env = _env(
        tmp_path,
        '[agentcore.deploy]\nimage_tag = "t2"\n[agentcore.deploy.lifecycle]\nidle_timeout_s = 120\n',
    )
    deploy = pc.resolve(pc.merged(env), "agentcore")["deploy"]
    assert deploy["image_tag"] == "t2"
    # The region is a must-have, empty in the project file.
    assert deploy["region"] == "" and deploy["account"] == ""
    assert deploy["lifecycle"] == {"idle_timeout_s": 120, "max_lifetime_s": 28800}
    assert deploy["name_prefix"] == "aa", "what the operator omits is the project file's"
    assert pc.origin("deploy.image_tag", "agentcore", env) == "operator[agentcore]"
    assert pc.origin("deploy.region", "agentcore", env) == "defaults[agentcore]"
    assert "deploy" not in pc.resolve(pc.merged(env), "local")
    assert not hasattr(pc, "load_legacy_agentcore")


def test_host_only_keys_name_paths_and_identities() -> None:
    assert {
        "lorekeeper_python",
        "aws_profile",
        "artifacts_dir",
        "agent_backend",
    } <= pc.HOST_ONLY_KEYS
    document = pc.resolve(pc.load_defaults(), None)
    for path in pc.HOST_ONLY_KEYS:
        pc.lookup(document, path)  # every host-only key is a key of the project file


# --- the project file's own rules ---------------------------------------------------------------


def test_project_file_has_a_comment_of_at_most_ten_words_above_every_key() -> None:
    text = pc.DEFAULTS_PATH.read_text(encoding="utf-8")
    assert pc.check_document(text) == []
    document = tomllib.loads(text)
    assert len(pc.leaf_paths(document)) > 400, "the project file is the complete one"
    findings = pc.check_document(
        "# fine\na = 1\nb = 2\n"
        "# one two three four five six seven eight nine ten eleven\nc = 3\n"
        '# a list\nd = [\n    "x = 1",\n    "[y]",\n]\n'
        "[t]\n# ok\ne = 1\n"
    )
    assert findings == [
        "line 3: `b` has no comment line directly above it",
        "line 5: the comment above `c` has 11 words (at most 10)",
        "line 11: `[t]` has no comment line directly above it",
    ]


def test_project_file_scope_tables_never_repeat_a_global_value() -> None:
    assert pc.check_document(
        "# a\na = 1\n# t\n[t]\n# x\nx = 1\n# l\n[local]\n# a\na = 1\n# lt\n[local.t]\n# x\nx = 2\n"
    ) == ["`local.a` repeats the global value of `a`"]
    assert pc.check_document("# l\n[local]\n# k\nk = 1\n# g\n[agentcore]\n# k\nk = 1\n") == [
        "`k` has the same value in [local] and [agentcore] and no global: write it once, globally"
    ]
    assert pc.check_document('# a\na = 1\n# g\n[agentcore]\n# a\na = "1"\n') == [
        "`agentcore.a` is a str where the global `a` is an int"
    ]
    document = pc.load_defaults()
    assert set(document) >= {"local", "agentcore"}
    assert document["agentcore"]["harness"]["agent_arm_timeout_s"] == 9000
    assert "default_task" not in pc.DEFAULTS_PATH.read_text(encoding="utf-8")


# --- today's values -----------------------------------------------------------------------------

A = "autonomous_agent."
C = A + "config"
H = "autonomous_agent.harness.abx_harness"
B = "autonomous_agent.harness.arm_run"
X = "extensions.agentcore."

#: (path, scope, module, constant[, key]) - the project file's value equals the code's constant.
EQUAL: tuple[tuple[Any, ...], ...] = (
    ("agent_backend", None, C, "DEFAULT_AGENT_BACKEND"),
    ("implement_code", None, C, "DEFAULT_IMPLEMENT_CODE"),
    ("contained_roles", None, C, "DEFAULT_CONTAINED_ROLES"),
    ("fan_out_developers", None, C, "DEFAULT_FAN_OUT_DEVELOPERS"),
    ("max_concurrent_developers", None, C, "DEFAULT_MAX_CONCURRENT_DEVELOPERS"),
    ("developer_retries", None, C, "DEFAULT_DEVELOPER_RETRIES"),
    ("test_preflight", None, C, "DEFAULT_TEST_PREFLIGHT"),
    ("distributed_research", None, C, "DEFAULT_DISTRIBUTED_RESEARCH"),
    ("max_concurrent_researchers", None, C, "DEFAULT_MAX_CONCURRENT_RESEARCHERS"),
    ("max_concurrent_researchers", "agentcore", C, "DEFAULT_AGENTCORE_RESEARCHER_CONCURRENCY"),
    ("research_retries", None, C, "DEFAULT_RESEARCH_RETRIES"),
    ("research_timeout", None, C, "DEFAULT_RESEARCH_TIMEOUT_S"),
    ("research_max_jobs", None, C, "DEFAULT_RESEARCH_MAX_JOBS"),
    ("research_max_dispatches", None, C, "DEFAULT_RESEARCH_MAX_DISPATCHES"),
    ("research_business_digests", None, C, "DEFAULT_RESEARCH_BUSINESS_DIGESTS"),
    ("research_jobs_per_repository", None, C, "DEFAULT_RESEARCH_JOBS_PER_REPOSITORY"),
    ("design_source_read", None, C, "DEFAULT_DESIGN_SOURCE_READ"),
    ("merge_module_chain_max", None, C, "DEFAULT_MERGE_MODULE_CHAIN_MAX"),
    ("criteria_per_clause_max", None, C, "DEFAULT_CRITERIA_PER_CLAUSE_MAX"),
    ("description_budget_reask", None, C, "DEFAULT_DESCRIPTION_BUDGET_REASK"),
    ("tool_failure_limit", None, C, "DEFAULT_TOOL_FAILURE_LIMIT"),
    ("held_request_seconds", None, C, "DEFAULT_HELD_REQUEST_SECONDS"),
    ("build_recipe", None, C, "DEFAULT_BUILD_RECIPE"),
    ("emits_lookup_max", None, C, "DEFAULT_EMITS_LOOKUP_MAX"),
    ("emits_lookup_design_max", None, C, "DEFAULT_EMITS_LOOKUP_DESIGN_MAX"),
    ("blast_radius_prefetch_max", None, C, "DEFAULT_BLAST_RADIUS_PREFETCH_MAX"),
    ("segment_authoring", None, C, "DEFAULT_SEGMENT_AUTHORING"),
    ("segment_batch", None, C, "DEFAULT_SEGMENT_BATCH"),
    ("segment_width", None, C, "DEFAULT_SEGMENT_WIDTH"),
    ("segment_max_tokens", None, C, "DEFAULT_SEGMENT_MAX_TOKENS"),
    ("sketch_max_tokens", None, C, "DEFAULT_SKETCH_MAX_TOKENS"),
    ("bound_context", None, C, "DEFAULT_BOUND_CONTEXT"),
    ("child_context_clear_at", None, C, "DEFAULT_CHILD_CONTEXT_CLEAR_AT"),
    ("child_context_keep_turns", None, C, "DEFAULT_CHILD_CONTEXT_KEEP_TURNS"),
    ("story_floor_s", None, C, "DEFAULT_STORY_FLOOR_S"),
    ("integration_floor_s", None, C, "DEFAULT_INTEGRATION_FLOOR_S"),
    ("integration_shell_timeout", None, C, "DEFAULT_INTEGRATION_SHELL_TIMEOUT_S"),
    ("integration_call_max_s", None, C, "DEFAULT_INTEGRATION_CALL_MAX_S"),
    ("repeat_call_multiple", None, C, "DEFAULT_REPEAT_CALL_MULTIPLE"),
    ("repeat_call_floor_s", None, C, "DEFAULT_REPEAT_CALL_FLOOR_S"),
    ("child_shell_timeout_s", None, C, "DEFAULT_CHILD_SHELL_TIMEOUT_S"),
    ("max_soft_refusals", None, C, "DEFAULT_MAX_SOFT_REFUSALS"),
    ("toolchain", None, C, "DEFAULT_TOOLCHAIN"),
    ("observability_detail", None, C, "DEFAULT_OBSERVABILITY_DETAIL"),
    ("models.unlisted_role_max_tokens", None, C, "DEFAULT_MAX_TOKENS"),
    ("models.cache", None, C, "DEFAULT_PROMPT_CACHE"),
    ("models.thinking_display", None, C, "DEFAULT_THINKING_DISPLAY"),
    ("models.read_timeout", None, C, "DEFAULT_READ_TIMEOUT_S"),
    ("models.retry_attempts", None, C, "DEFAULT_MODEL_RETRY_ATTEMPTS"),
    ("models.min_retry_attempts", None, C, "MIN_MODEL_RETRY_ATTEMPTS"),
    ("models.service_retry_attempts", None, C, "DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS"),
    ("models.min_output_tokens_per_s", None, C, "MIN_OUTPUT_TOKENS_PER_S"),
    ("models.read_timeout_headroom_s", None, C, "READ_TIMEOUT_PREFILL_HEADROOM_S"),
    (
        "models.architect_design.read_timeout",
        None,
        C,
        "DEFAULT_READ_TIMEOUT_BY_ROLE",
        "architect_design",
    ),
    ("models.default", None, A + "arm_provider", "DEFAULT_MODEL_ID"),
    ("role_images", None, C, "DEFAULT_ROLE_IMAGES"),
    ("design.shape.max_depth", None, C, "DEFAULT_SHAPE_MAX_DEPTH"),
    ("design.shape.max_p0", None, C, "DEFAULT_SHAPE_MAX_P0"),
    ("design.shape.p0_max_files", None, C, "DEFAULT_SHAPE_P0_MAX_FILES"),
    ("design.shape.p0_max_tasks", None, C, "DEFAULT_SHAPE_P0_MAX_TASKS"),
    ("design.shape.max_tasks", None, C, "DEFAULT_SHAPE_MAX_TASKS"),
    ("containers.base_image", None, A + "containers", "BASE_IMAGE"),
    ("containers.user", None, A + "containers", "CONTAINER_USER"),
    ("containers.pids_limit", None, A + "containers", "PIDS_LIMIT"),
    ("containers.tmp_tmpfs_options", None, A + "containers", "TMP_TMPFS_OPTIONS"),
    ("containers.cache_tmpfs_options", None, A + "containers", "CACHE_TMPFS_OPTIONS"),
    ("containers.path", None, A + "containers", "CONTAINER_PATH"),
    ("containers.java_home", None, A + "containers", "CONTAINER_JAVA_HOME"),
    ("containers.lorekeeper_python", None, A + "containers", "CONTAINER_LOREKEEPER_PYTHON"),
    ("lorekeeper_python", "agentcore", A + "containers", "CONTAINER_LOREKEEPER_PYTHON"),
    ("sandbox.runtime_candidates", None, A + "roles.sandbox", "RUNTIME_CANDIDATES"),
    ("sandbox.command_timeout_s", None, A + "roles.sandbox", "COMMAND_TIMEOUT_S"),
    ("sandbox.shell_default_timeout_s", None, A + "roles.sandbox", "SHELL_DEFAULT_TIMEOUT_S"),
    (
        "sandbox.test_preflight_timeout_s",
        None,
        A + "nodes.test_preflight",
        "TEST_PREFLIGHT_TIMEOUT_S",
    ),
    ("dispatcher.poll_s", None, A + "dispatcher", "DEFAULT_POLL_S"),
    ("context.shell_max_chars", None, A + "context_bounds", "SHELL_MAX_CHARS"),
    ("context.document_max_chars", None, A + "context_bounds", "DOCUMENT_MAX_CHARS"),
    ("context.shared_read_max_chars", None, A + "context_bounds", "SHARED_READ_MAX_CHARS"),
    ("retry.initial_delay_s", None, A + "retry_budget", "MODEL_RETRY_INITIAL_DELAY"),
    ("retry.max_delay_s", None, A + "retry_budget", "MODEL_RETRY_MAX_DELAY"),
    ("retry.service_initial_delay_s", None, A + "retry_budget", "SERVICE_RETRY_INITIAL_DELAY"),
    ("retry.service_max_delay_s", None, A + "retry_budget", "SERVICE_RETRY_MAX_DELAY"),
    ("retry.service_jitter", None, A + "retry_budget", "SERVICE_RETRY_JITTER"),
    ("retry.service_max_wait_s", None, A + "retry_budget", "SERVICE_RETRY_MAX_WAIT_S"),
    ("models.retry_attempts", None, A + "retry_budget", "MODEL_RETRY_ATTEMPTS"),
    ("models.service_retry_attempts", None, A + "retry_budget", "SERVICE_RETRY_ATTEMPTS"),
    ("retry.stage_attempts", None, A + "nodes.stage_retry", "STAGE_ATTEMPTS"),
    ("retry.max_reasks", None, A + "agent_main", "MAX_REASKS"),
    ("research.notes_budget_tokens", None, A + "grounding.research", "NOTES_BUDGET_TOKENS"),
    ("observability.service_name", None, A + "observability", "DEFAULT_SERVICE_NAME"),
    ("arm_provider.min_cli_version", None, A + "arm_provider", "MIN_CLI_FOR_DEFAULT_MODEL"),
    (
        "mcp_servers.lorekeeper.env_prefixes",
        None,
        A + "grounding.lorekeeper",
        "SERVER_ENV_PREFIXES",
    ),
    ("mcp_servers.lorekeeper.tools", None, A + "grounding.lorekeeper", "LOREKEEPER_READ_TOOLS"),
    (
        "mcp_servers.lorekeeper.business_tools",
        None,
        A + "grounding.lorekeeper",
        "IMPLEMENTER_TOOLS",
    ),
    ("mcp_servers.lorekeeper.store_keys", None, A + "credentials", "STORE_KEYS"),
    ("agents.developer_story.withheld_tools", None, A + "roles.factory", "CHILD_WITHHELD_TOOLS"),
    (
        "agents.developer_story.withheld_prefixes",
        None,
        A + "roles.factory",
        "CHILD_WITHHELD_PREFIXES",
    ),
    (
        "agents.developer_integration.withheld_tools",
        None,
        A + "roles.factory",
        "ROLE_WITHHELD_TOOLS",
        "developer[integration]",
    ),
    (
        "agents.business.withheld_prefixes",
        None,
        A + "roles.factory",
        "ROLE_WITHHELD_PREFIXES",
        "business",
    ),
    ("guardrails.tree_mutating_git", None, A + "guardrails.hooks", "TREE_MUTATING_GIT"),
    ("guardrails.newly_read_rules", None, A + "guardrails.hooks", "NEWLY_READ_RULES"),
    ("guardrails.efs_root", "agentcore", A + "guardrails.hooks", "DEFAULT_EFS_ROOT"),
    ("guardrails.temporary_roots", None, A + "guardrails.answers", "TEMPORARY_ROOTS"),
    ("guardrails.shell_tools", None, A + "guardrails.answers", "SHELL_TOOLS"),
    ("guardrails.commands.maven_words", None, A + "build_commands", "MAVEN_WORDS"),
    ("guardrails.commands.wrapper_words", None, A + "build_commands", "_WRAPPER_WORDS"),
    (
        "guardrails.commands.node_own_subcommands",
        None,
        A + "build_commands",
        "_NODE_OWN_SUBCOMMANDS",
    ),
    ("guardrails.commands.maven_value_options", None, A + "build_commands", "VALUE_OPTIONS"),
    ("harness.run_id_prefix", None, B, "RUN_ID_PREFIX"),
    ("harness.report_name", None, B, "REPORT_NAME"),
    ("harness.agent_arm_timeout_s", None, H, "DEFAULT_AGENT_TIMEOUT_S"),
    ("harness.agent_arm_timeout_s", "local", H, "DEFAULT_AGENT_TIMEOUT_S"),
    ("harness.agent_arm_timeout_s", "agentcore", H, "DEFAULT_AGENT_TIMEOUT_AGENTCORE_S"),
    ("harness.arm_x_budget_s", None, H, "ARM_X_EXECUTION_BUDGET_S"),
    ("harness.arm_x_ceiling_s", None, H, "ARM_X_EXECUTION_CEILING_S"),
    ("harness.arm_x_overhead_s", None, H, "ARM_X_OVERHEAD_ALLOWANCE_S"),
    (
        "harness.context_bound",
        None,
        "autonomous_agent.harness.arm_container",
        "DEFAULT_CONTEXT_BOUND",
    ),
    ("harness.images.arm", None, "autonomous_agent.harness.arm_container", "DEFAULT_ARM_IMAGE"),
    ("harness.gate.width", None, "autonomous_agent.harness.gate_slots", "DEFAULT_GATE_WIDTH"),
    (
        "harness.gate.maven_timeout_s",
        None,
        "autonomous_agent.harness.maven",
        "DEFAULT_MAVEN_TIMEOUT_S",
    ),
    (
        "harness.gate.node_timeout_s",
        None,
        "autonomous_agent.harness.node_gate",
        "DEFAULT_NODE_TIMEOUT_S",
    ),
    ("harness.gate.runtime", "agentcore", "autonomous_agent.harness.maven", "LOCAL_RUNTIME"),
    ("harness.stop_settle_s", None, "autonomous_agent.harness.run_stopped", "SETTLE_S"),
    ("harness.corpus_dir", None, "autonomous_agent.harness.corpus", "DEFAULT_CORPUS_DIR"),
    (
        "harness.pricing_cache_max_age_days",
        None,
        "autonomous_agent.harness.bedrock_pricing",
        "DEFAULT_MAX_AGE_DAYS",
    ),
    (
        "harness.min_free_disk_gb",
        "local",
        "autonomous_agent.harness.disk_space",
        "DEFAULT_MIN_FREE_DISK_GB",
    ),
    ("harness.runtime_candidates", "local", "autonomous_agent.harness.maven", "RUNTIME_CANDIDATES"),
    (
        "harness.canary_timeout_s",
        "local",
        "autonomous_agent.harness.arm_canary",
        "CANARY_TIMEOUT_S",
    ),
    (
        "harness.gate_scratch_min_free_bytes",
        "agentcore",
        "autonomous_agent.harness.gate_scratch",
        "GATE_SCRATCH_MIN_FREE_BYTES",
    ),
    ("efs_root", "agentcore", X + "efs", "EFS_ROOT"),
    ("config_root", "agentcore", X + "efs", "CONFIG_ROOT"),
    ("config_admin_root", "agentcore", X + "efs", "CONFIG_ADMIN_ROOT"),
    ("max_lifetime_s", "agentcore", X + "constants", "MAX_LIFETIME_S"),
    ("lifetime_margin_s", "agentcore", X + "constants", "LIFETIME_MARGIN_S"),
    ("sync_cap_s", "agentcore", X + "constants", "SYNC_CAP_S"),
    ("status_probe_s", "agentcore", X + "constants", "STATUS_PROBE_S"),
    ("image_size_limit_bytes", "agentcore", X + "constants", "IMAGE_SIZE_LIMIT_BYTES"),
    ("workspace_link_target", "agentcore", X + "constants", "WORKSPACE_LINK_TARGET"),
    ("dead_after_none", "agentcore", X + "dispatcher", "DEAD_AFTER_NONE"),
    ("dispatcher.exit_settle_s", "agentcore", X + "dispatcher", "SETTLE_S"),
    ("arm_exit_settle_s", "agentcore", X + "arm_launch", "SETTLE_S"),
    ("arm_grace_s", "agentcore", X + "arm_launch", "DEFAULT_GRACE_S"),
    ("work_roots", "agentcore", X + "local_tree", "DEFAULT_WORK_ROOTS"),
    ("work_min_free_bytes", "agentcore", X + "local_tree", "WORK_MIN_FREE_BYTES"),
    ("m2_chunk_bytes", "agentcore", X + "m2_snapshot", "CHUNK_BYTES"),
    ("client_poll_s", "agentcore", X + "client", "DEFAULT_POLL_S"),
    ("deploy_wait_interval_s", "agentcore", X + "deploy", "WAIT_INTERVAL_S"),
    ("deploy_max_wait_polls", "agentcore", X + "deploy", "MAX_WAIT_POLLS"),
    ("data_plane_read_timeout_s", "agentcore", X + "deploy", "DATA_PLANE_READ_TIMEOUT_S"),
    ("deploy.memory_expiry_days", "agentcore", X + "deploy_config", "DEFAULT_MEMORY_EXPIRY_DAYS"),
    ("deploy.name_prefix", "agentcore", X + "deploy_config", "DEFAULT_NAME_PREFIX"),
    ("deploy.lifecycle.idle_timeout_s", "agentcore", X + "deploy_config", "DEFAULT_IDLE_TIMEOUT_S"),
    ("deploy.lifecycle.max_lifetime_s", "agentcore", X + "deploy_config", "DEFAULT_MAX_LIFETIME_S"),
)


def _plain(value: Any) -> Any:
    """A constant in the shape TOML holds: sets sorted, tuples as lists, paths as text."""
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    return value


@pytest.mark.parametrize("row", EQUAL, ids=lambda row: f"{row[0]}@{row[1] or 'global'}")
def test_project_file_values_equal_todays_code_defaults(row: tuple[Any, ...]) -> None:
    path, scope, module, name = row[:4]
    constant = getattr(importlib.import_module(module), name)
    if len(row) == 5:
        constant = constant[row[4]]
    ours = pc.default(path, scope)
    expected = _plain(constant)
    if isinstance(constant, (set, frozenset)):
        ours = sorted(ours)
    elif module.endswith("corpus") and name == "DEFAULT_CORPUS_DIR":
        ours, expected = str(Path(ours).expanduser()), str(Path(expected).expanduser())
    assert ours == expected


def test_project_file_holds_every_settings_field_and_model_ladder() -> None:
    import dataclasses

    from autonomous_agent import config, pricing, toolchain
    from autonomous_agent.roles import factory

    document = pc.resolve(pc.load_defaults(), None)
    renamed = {
        "integration_shell_timeout_s": "integration_shell_timeout",
        "execution_timeout_seconds": "execution_timeout",
        "execution_ceiling_seconds": "execution_ceiling",
        "shape_max_depth": "design.shape.max_depth",
        "shape_max_p0": "design.shape.max_p0",
        "shape_p0_max_files": "design.shape.p0_max_files",
        "shape_p0_max_tasks": "design.shape.p0_max_tasks",
        "shape_max_tasks": "design.shape.max_tasks",
        "lorekeeper_module": "mcp_servers.lorekeeper.args",
        "maven_overrides": None,  # harness-set per trial, never a default
    }
    for field in dataclasses.fields(config.Settings):
        path = renamed.get(field.name, field.name)
        if path is not None:
            pc.lookup(document, path)  # KeyError names a Settings field the file lacks
    assert (
        pc.default("mcp_servers.lorekeeper.args")[1]
        == config.Settings.__dataclass_fields__["lorekeeper_module"].default
    )
    assert pc.default("execution_timeout") == 3600 and pc.default("runs_dir") == "runs"
    # The suite's conftest redirects `config.AA_ARTIFACTS_DIR`, so the literal is read from the source.
    source = Path(config.__file__).read_text(encoding="utf-8")
    # The name is an alias reading the project file, not a literal.
    assert '\nAA_ARTIFACTS_DIR = _default("artifacts_dir")\n' in source
    assert pc.default("mode") == "autonomous"
    # Machine- and account-specific keys hold no value in the project file.
    assert pc.default("aws_region") == "" and pc.default("artifacts_dir") == ""
    models = pc.default("models")
    for role in config.ROLE_TIERS:
        assert models["default"] == config.ROLE_MODEL_DEFAULTS[role]
        assert models["max_tokens"] == config.DEFAULT_MAX_TOKENS_BY_ROLE[role]
        assert models["effort"] == config.ROLE_EFFORT_DEFAULTS[role]
    families = pc.default("model_families")
    assert {k: v["effort"] for k, v in families.items()} == config.EFFORT_CAPABLE
    assert {
        k: v["adaptive_thinking"] for k, v in families.items()
    } == config.ADAPTIVE_THINKING_CAPABLE
    assert {k: v["max_output_tokens"] for k, v in families.items() if v["max_output_tokens"]} == (
        config.MAX_OUTPUT_TOKENS
    )
    assert {name: dataclasses.asdict(card) for name, card in pricing.CARDS.items()} == {
        name: {f"{k}_usd_per_mtok": v for k, v in card.items()}
        for name, card in pc.default("pricing").items()
    }
    for record in (toolchain.MAVEN, toolchain.NODE):
        table = pc.default(f"toolchains.{record.name}")
        assert table["test_literal"] == record.test_literal
        assert table["whole_literal"] == record.whole_literal
        assert table["report_globs"] == list(record.report_globs)
        assert table["sandbox_image"] == record.default_sandbox_image
        assert table["build_output_dirs"] == list(record.build_output_dirs)
        assert table["path_prefix"] == record.path_prefix
    agents = pc.default("agents")
    assert set(agents) == {
        "business",
        "architect_design",
        "developer",
        "developer_story",
        "developer_integration",
        "developer_test_preflight",
        "business_research",
        "architect_research",
    }
    # The two dispatching roles name their research section's file, the preflight its
    # Node prompt file.
    more = {
        "business": {"research_section_file"},
        "architect_design": {"research_section_file"},
        "developer_test_preflight": {"system_prompt_file_node"},
    }
    for name, table in agents.items():
        assert set(table) == {
            "system_prompt_file",
            "tools",
            "withheld_tools",
            "withheld_prefixes",
            "soft_guardrails",
        } | more.get(name, set()), name
    assert set(agents["developer_test_preflight"]["tools"]) == set(factory.SANDBOX_TOOLS)
    for family, (label, scope) in factory.RESEARCH_FAMILIES.items():
        assert set(scope) < set(agents[label]["tools"]), family


# --- CLI and packaging --------------------------------------------------------------------------


def test_show_and_check_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pc.main(["check"]) == 0
    assert "ok" in capsys.readouterr().out
    assert pc.main(["show", "--env", "agentcore", "--origin"]) == 0
    out = capsys.readouterr().out
    assert "harness.agent_arm_timeout_s = 9000  # defaults[agentcore]" in out
    assert "\nsegment_batch = 3  # defaults\n" in out
    assert "[local" not in out and "local." not in out
    assert pc.main(["show"]) == 0
    assert "harness.agent_arm_timeout_s = 5400\n" in capsys.readouterr().out
    broken = _write(tmp_path / "broken.toml", "a = 1\n")
    assert pc.main(["check", "--file", str(broken)]) == 1
    assert "`a` has no comment line directly above it" in capsys.readouterr().err


def test_check_names_unknown_operator_keys_without_refusing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(pc.CONFIG_PATH_ENV, str(_write(tmp_path / "op.toml", "tpyo = 1\n")))
    assert pc.main(["check"]) == 0
    assert "unknown key in" in capsys.readouterr().out


def test_defaults_file_is_package_data() -> None:
    assert pc.DEFAULTS_PATH == package_data.PACKAGE_DIR / "defaults.toml"
    assert pc.DEFAULTS_PATH in package_data.runtime_data_files()
    with (ROOT / "pyproject.toml").open("rb") as fh:
        patterns = tomllib.load(fh)["tool"]["setuptools"]["package-data"]["autonomous_agent"]
    assert "*.toml" in patterns


def test_loader_is_a_stdlib_only_leaf_that_parses_under_python_3_12() -> None:
    source = Path(pc.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 12))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative import"
            imported.add((node.module or "").split(".")[0])
    assert imported <= set(sys.stdlib_module_names), sorted(imported - set(sys.stdlib_module_names))

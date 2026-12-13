"""The product's tunables outside `config.py` read the project file.

Each constant below is an alias of one key of `autonomous_agent/defaults.toml`: the value and its
type are the constant's, the literal is written once, and a default two modules share is one key.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import project_config as pc

PACKAGE = Path(pc.__file__).resolve().parent
A = "autonomous_agent."

# (module, constant, path in the project file, the type the constant keeps)
TUNABLES: list[tuple[str, str, str, type]] = [
    ("containers", "CONTAINER_WORKSPACE", "containers.workspace", str),
    ("containers", "CONTAINER_AGENT_DIR", "containers.agent_dir", str),
    ("containers", "CONTAINER_SHARED", "containers.shared", str),
    ("containers", "CONTAINER_HOME", "containers.home", str),
    ("containers", "CONTAINER_M2", "containers.m2", str),
    ("containers", "CONTAINER_NPM", "containers.npm", str),
    ("containers", "CONTAINER_CONFIG_DIR", "containers.config_dir", str),
    ("containers", "CONTAINER_ETC", "containers.etc", str),
    ("containers", "TMP_TMPFS_OPTIONS", "containers.tmp_tmpfs_options", str),
    ("containers", "CACHE_TMPFS_OPTIONS", "containers.cache_tmpfs_options", str),
    ("containers", "CONTAINER_TMP", "containers.tmp", str),
    ("containers", "CONTAINER_UV_CACHE_DIR", "containers.uv_cache_dir", str),
    ("containers", "CONTAINER_USER", "containers.user", str),
    ("containers", "PIDS_LIMIT", "containers.pids_limit", int),
    ("containers", "KEEP_ALIVE_COMMAND", "containers.keep_alive_command", tuple),
    ("containers", "CONTAINER_JAVA_HOME", "containers.java_home", str),
    ("containers", "CONTAINER_PATH", "containers.path", str),
    ("containers", "CONTAINER_LANG", "containers.lang", str),
    ("containers", "CONTAINER_LOREKEEPER_PYTHON", "containers.lorekeeper_python", str),
    ("containers", "AGENT_PYTHON", "containers.agent_python", str),
    ("containers", "BASE_IMAGE", "containers.base_image", str),
    ("containers", "RUN_LABEL", "containers.run_label", str),
    ("roles.sandbox", "SANDBOX_WORKING_DIR", "sandbox.working_dir", str),
    ("roles.sandbox", "CONTAINER_NAME_PREFIX", "containers.name_prefix", str),
    ("roles.sandbox", "RUNTIME_CANDIDATES", "sandbox.runtime_candidates", tuple),
    ("roles.sandbox", "COMMAND_TIMEOUT_S", "sandbox.command_timeout_s", int),
    ("roles.sandbox", "WRITE_CHUNK_CHARS", "sandbox.write_chunk_chars", int),
    ("roles.sandbox", "CONTAINER_TIMEOUT_GRACE_S", "sandbox.timeout_grace_s", int),
    ("roles.sandbox", "SHELL_DEFAULT_TIMEOUT_S", "sandbox.shell_default_timeout_s", int),
    ("roles.sandbox", "SLOT_POLL_S", "sandbox.slot_poll_s", float),
    ("dispatcher", "DEFAULT_POLL_S", "dispatcher.poll_s", float),
    ("dispatcher", "EXIT_SETTLE_S", "dispatcher.exit_settle_s", float),
    ("dispatcher", "STDERR_TAIL_CHARS", "dispatcher.stderr_tail_chars", int),
    ("context_bounds", "SHELL_HEAD_LINES", "context.shell_head_lines", int),
    ("context_bounds", "SHELL_TAIL_LINES", "context.shell_tail_lines", int),
    ("context_bounds", "SHELL_MAX_CHARS", "context.shell_max_chars", int),
    ("context_bounds", "SHELL_CONTEXT_LINES", "context.shell_context_lines", int),
    ("context_bounds", "SHELL_MAX_TRACE_FRAMES", "context.shell_max_trace_frames", int),
    ("context_bounds", "SHELL_STDERR_MAX_CHARS", "context.shell_stderr_max_chars", int),
    ("context_bounds", "DOCUMENT_MAX_CHARS", "context.document_max_chars", int),
    ("context_bounds", "SHARED_READ_MAX_CHARS", "context.shared_read_max_chars", int),
    ("context_bounds", "SUMMARY_MAX_CHARS", "context.summary_max_chars", int),
    ("shared_workspace", "SHARED_PAGE_HEAD_CHARS", "context.shared_page_head_chars", int),
    ("retry_budget", "MODEL_RETRY_ATTEMPTS", "models.retry_attempts", int),
    ("retry_budget", "MODEL_RETRY_INITIAL_DELAY", "retry.initial_delay_s", int),
    ("retry_budget", "MODEL_RETRY_MAX_DELAY", "retry.max_delay_s", int),
    ("retry_budget", "SERVICE_RETRY_ATTEMPTS", "models.service_retry_attempts", int),
    ("retry_budget", "SERVICE_RETRY_INITIAL_DELAY", "retry.service_initial_delay_s", int),
    ("retry_budget", "SERVICE_RETRY_MAX_DELAY", "retry.service_max_delay_s", int),
    ("retry_budget", "SERVICE_RETRY_JITTER", "retry.service_jitter", float),
    ("retry_budget", "SERVICE_RETRY_MAX_WAIT_S", "retry.service_max_wait_s", int),
    ("roles.retry", "MAX_REQUEST_FIXES", "retry.max_request_fixes", int),
    ("nodes.stage_retry", "STAGE_ATTEMPTS", "retry.stage_attempts", int),
    ("agent_main", "MAX_REASKS", "retry.max_reasks", int),
    ("grounding.research", "NOTES_BUDGET_TOKENS", "research.notes_budget_tokens", int),
    (
        "grounding.research_dispatch",
        "DISPATCH_EVENT_QUERIES",
        "research.dispatch_event_queries",
        int,
    ),
    ("grounding.research_dispatch", "BROKER_POLL_S", "research.broker_poll_s", float),
    ("grounding.research_dispatch", "BROKER_SLACK_S", "research.broker_slack_s", float),
    ("grounding.space_blast_radius", "DEFAULT_WIDTH", "research.blast_radius_width", int),
    ("grounding.space_blast_radius", "POLL_S", "research.blast_radius_poll_s", float),
    ("grounding.space_blast_radius", "WAIT_S", "research.blast_radius_wait_s", float),
    ("observability", "DEFAULT_SERVICE_NAME", "observability.service_name", str),
    ("observability", "EXPORTERS", "observability.exporters", tuple),
    ("arm_provider", "DEFAULT_MODEL_ID", "models.default", str),
    ("arm_provider", "MIN_CLI_FOR_DEFAULT_MODEL", "arm_provider.min_cli_version", str),
    ("arm_provider", "ARM_CLI_NOT_JUDGED_REFUSES", "arm_provider.cli_not_judged_refuses", bool),
]

#: Names whose value is assembled from the file (a dataclass, a mapping), not one key.
ASSEMBLED: list[tuple[str, str]] = [
    ("arm_provider", "ARM_PROVIDER_ENV"),
    ("pricing", "CARDS"),
    ("pricing", "FABLE_5_2_BEDROCK_CARD"),
    ("pricing", "FABLE_5_1_BEDROCK_CARD"),
    ("pricing", "OPUS_5_5_BEDROCK_CARD"),
    ("pricing", "SONNET_5_BEDROCK_CARD"),
    ("pricing", "HAIKU_4_5_BEDROCK_CARD"),
]


def _module(name: str) -> Any:
    return importlib.import_module(A + name)


@pytest.mark.parametrize(("module", "constant", "path", "kind"), TUNABLES)
def test_tunables_equal_the_project_file(module: str, constant: str, path: str, kind: type) -> None:
    value = getattr(_module(module), constant)
    expected = pc.default(path)
    assert type(value) is kind
    assert value == (tuple(expected) if kind is tuple else expected)
    assert type(expected) is (list if kind is tuple else kind)


def _assigned(module: str, constant: str) -> ast.expr:
    path = PACKAGE / (module.replace(".", "/") + ".py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == constant for t in targets):
            assert node.value is not None  # type: ignore[union-attr]
            return node.value  # type: ignore[union-attr,return-value]
    raise AssertionError(f"{module}.{constant} is not assigned at module level")


def _reads_the_file(value: ast.expr) -> bool:
    return any(
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "default")
            or (isinstance(node.func, ast.Name) and node.func.id in {"_default", "_card"})
        )
        for node in ast.walk(value)
    )


@pytest.mark.parametrize(("module", "constant"), [(m, c) for m, c, _, _ in TUNABLES] + ASSEMBLED)
def test_tunables_are_not_literals(module: str, constant: str) -> None:
    assert _reads_the_file(_assigned(module, constant)), f"{module}.{constant} is a literal"


def test_duplicated_defaults_share_one_key() -> None:
    from autonomous_agent import arm_provider, config, pricing, retry_budget

    # the retry counts: `retry_budget` and `config` name the same two keys
    assert retry_budget.MODEL_RETRY_ATTEMPTS == config.DEFAULT_MODEL_RETRY_ATTEMPTS
    assert retry_budget.SERVICE_RETRY_ATTEMPTS == config.DEFAULT_MODEL_SERVICE_RETRY_ATTEMPTS
    # the model id and the region of the agent arms are the product's
    assert arm_provider.DEFAULT_MODEL_ID == pc.default("models.default")
    # The region is a must-have, empty in the project file; the alias holds
    # the suite's session value here, the same one the product's alias holds.
    assert pc.default("aws_region") == ""
    assert arm_provider.ARM_PROVIDER_ENV == {
        "CLAUDE_CODE_USE_BEDROCK": pc.default("arm_provider.use_bedrock"),
        "AWS_REGION": config.DEFAULT_AWS_REGION,
        "ANTHROPIC_DEFAULT_FABLE_MODEL": pc.default("models.default"),
    }
    # one key per waits record entry
    assert retry_budget.RETRY_BACKOFF_RECORD == {
        "initial_s": pc.default("retry.initial_delay_s"),
        "ceiling_s": pc.default("retry.max_delay_s"),
        "service_initial_s": pc.default("retry.service_initial_delay_s"),
        "service_ceiling_s": pc.default("retry.service_max_delay_s"),
        "service_jitter": pc.default("retry.service_jitter"),
        "service_max_wait_s": pc.default("retry.service_max_wait_s"),
    }
    # the price cards are the file's tables, one card per table
    table = pc.default("pricing")
    assert set(pricing.CARDS) == set(table)
    for name, card in pricing.CARDS.items():
        assert (
            card.input_usd_per_mtok,
            card.output_usd_per_mtok,
            card.cache_read_usd_per_mtok,
            card.cache_write_usd_per_mtok,
        ) == (
            table[name]["input"],
            table[name]["output"],
            table[name]["cache_read"],
            table[name]["cache_write"],
        )
    assert pricing.FABLE_5_2_BEDROCK_CARD is pricing.CARDS["claude-fable-5-2"]


def test_derived_container_names_still_follow_their_parts() -> None:
    from autonomous_agent import containers

    assert containers.AGENT_COMMAND == (
        containers.AGENT_PYTHON,
        "-m",
        "autonomous_agent.agent_main",
        "--agent-dir",
        containers.CONTAINER_AGENT_DIR,
    )
    assert containers.CONTAINER_TMPFS == (
        containers.CONTAINER_TMP,
        f"{containers.CONTAINER_HOME}/.cache",
    )


def test_sandbox_runtime_key_names_a_preferred_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    """`sandbox.runtime` is the file's side of `AA_SANDBOX_RUNTIME`: empty = no preference."""
    from autonomous_agent.roles import sandbox

    assert pc.default("sandbox.runtime") == ""
    monkeypatch.delenv(sandbox.RUNTIME_ENV, raising=False)
    assert sandbox.preferred_runtime() == ""
    monkeypatch.setenv(sandbox.RUNTIME_ENV, "podman")
    assert sandbox.preferred_runtime() == "podman"

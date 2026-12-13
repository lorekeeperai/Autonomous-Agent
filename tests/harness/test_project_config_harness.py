"""The harness's defaults,
the agent arms' tools, prompts and settings come from the project file's `[harness]` tables, with the
`[local]` / `[agentcore]` scope; an operator key moves a default, a flag still wins; the assembled
prompts, argv and settings documents are byte-identical to the golden."""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from autonomous_agent import project_config
from autonomous_agent.harness import (
    abx_harness,
    arm_cache,
    arm_canary,
    arm_container,
    arm_mcp,
    arm_store_probe,
    arm_x_tools,
    bedrock_pricing,
    corpus,
    disk_space,
    gate_scratch,
    gate_slots,
    harness_config,
    maven,
    multirepo,
    node_gate,
    run_stopped,
)
from autonomous_agent.harness import (
    arm_run as abx_benchmark,
)

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden" / "project_config_arm_prompts.json"


@pytest.fixture
def operator_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[str], Path]:
    """Write an operator overlay and point `AA_CONFIG` at it."""

    def write(text: str) -> Path:
        path = tmp_path / "operator.toml"
        path.write_text(text, encoding="utf-8")
        monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(path))
        return path

    return write


@pytest.fixture
def no_operator_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(project_config.CONFIG_PATH_ENV, str(tmp_path / "absent.toml"))


def _current() -> dict[str, Any]:
    h = abx_harness
    out: dict[str, Any] = {"system_prompt": {}, "argv": {}, "settings": {}}
    for arm in ("a", "b"):
        for toolchain in ("maven", "node"):
            out["system_prompt"][f"{arm}-{toolchain}"] = h.arm_system_prompt(arm, toolchain)
    common: dict[str, Any] = {
        "prompt": "P",
        "worktree": Path("/w"),
        "model": "m",
        "settings_document": "{}",
        "extra_dirs": (Path("/e"),),
        "context_bound": 200000,
    }
    out["argv"]["a"] = h.agent_arm_argv(
        mcp_config=None,
        other_mcp_config=Path("/o.json"),
        system_prompt=h.arm_system_prompt("a", "maven"),
        **common,
    )
    out["argv"]["b"] = h.agent_arm_argv(
        mcp_config=Path("/m.json"),
        other_mcp_config=Path("/o.json"),
        system_prompt=h.arm_system_prompt("b", "maven"),
        **common,
    )
    out["settings"]["base"] = h.arm_settings_document({})
    out["settings"]["contained"] = h.contained_arm_settings(
        {}, inner_sandbox=True, read_boundary="container"
    )
    out["settings"]["contained_cli"] = h.contained_arm_settings(
        {}, inner_sandbox=True, read_boundary="cli"
    )
    out["settings"]["no_inner"] = h.contained_arm_settings(
        {}, inner_sandbox=False, read_boundary="container"
    )
    out["preamble"] = h.arm_x_preamble()
    return out


def test_arm_argv_and_system_prompts_are_byte_identical_to_the_golden(
    no_operator_file: None,
) -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert _current() == golden


def test_parser_defaults_equal_the_project_file(
    no_operator_file: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AA_AGENT_BACKEND", raising=False)
    args = abx_benchmark.build_parser().parse_args([])
    cfg = harness_config.default
    assert args.arm == abx_benchmark.parse_arms(cfg("arm"))
    assert args.trials == cfg("trials") == 1
    assert args.sequential is cfg("sequential")
    assert args.maven_timeout == cfg("gate.maven_timeout_s") == 2400
    assert args.skip_maven is cfg("gate.skip")
    assert args.early_baselines is cfg("gate.early_baselines")
    assert args.defer_gates is cfg("gate.defer")
    assert args.remove_worktrees is cfg("remove_worktrees")
    assert args.no_sandbox is cfg("no_sandbox")
    assert args.probe_requests is cfg("probe_requests")
    assert args.stop_on_arm_api_error is cfg("stop_on_arm_api_error")
    assert args.backend == project_config.default("agent_backend") == "docker"


ALIASES: list[tuple[ModuleType, str, str, str | None]] = [
    (abx_harness, "ARM_X_EXECUTION_BUDGET_S", "arm_x_budget_s", None),
    (abx_harness, "ARM_X_EXECUTION_CEILING_S", "arm_x_ceiling_s", None),
    (abx_harness, "ARM_X_OVERHEAD_ALLOWANCE_S", "arm_x_overhead_s", None),
    (abx_harness, "DEFAULT_AGENT_TIMEOUT_S", "agent_arm_timeout_s", "docker"),
    (abx_harness, "DEFAULT_AGENT_TIMEOUT_AGENTCORE_S", "agent_arm_timeout_s", "agentcore"),
    (abx_harness, "LOREKEEPER_SERVER_NAME", "mcp.lorekeeper_server_name", None),
    (abx_benchmark, "REPORT_NAME", "report_name", None),
    (abx_benchmark, "RUN_ID_PREFIX", "run_id_prefix", None),
    (abx_benchmark, "LOW_COST_THRESHOLD_USD", "low_cost_threshold_usd", None),
    (abx_benchmark, "IMDS_ADDRESS", "imds_address", "docker"),
    (abx_benchmark, "IMDS_PROBE_TIMEOUT_S", "imds_probe_timeout_s", "docker"),
    (arm_container, "DEFAULT_ARM_IMAGE", "images.arm", None),
    (arm_container, "DEFAULT_CONTEXT_BOUND", "context_bound", None),
    (arm_container, "CONTEXT_BOUND_MIN", "context_bound_min", None),
    (arm_container, "CONTEXT_BOUND_MAX", "context_bound_max", None),
    (arm_mcp, "LOREKEEPER_SERVER_NAME", "mcp.lorekeeper_server_name", None),
    (arm_canary, "CANARY_TIMEOUT_S", "canary_timeout_s", "docker"),
    (arm_store_probe, "STORE_PROBE_TIMEOUT_S", "store_probe_timeout_s", None),
    (arm_store_probe, "HANDSHAKE_TIMEOUT_S", "store_handshake_timeout_s", None),
    (arm_store_probe, "RETRY_DELAY_S", "store_retry_delay_s", None),
    (arm_x_tools, "BASH_TIMEOUT_S", "bash_timeout_s", None),
    (arm_x_tools, "_GIT_FETCH_TIMEOUT_S", "git_fetch_timeout_s", None),
    (maven, "DEFAULT_MAVEN_TIMEOUT_S", "gate.maven_timeout_s", None),
    (node_gate, "DEFAULT_NODE_TIMEOUT_S", "gate.node_timeout_s", None),
    (node_gate, "NPM_MAXSOCKETS", "npm_maxsockets", None),
    (gate_slots, "DEFAULT_GATE_WIDTH", "gate.width", None),
    (gate_scratch, "GATE_SCRATCH_MIN_FREE_BYTES", "gate_scratch_min_free_bytes", "agentcore"),
    (disk_space, "DEFAULT_MIN_FREE_DISK_GB", "min_free_disk_gb", "docker"),
    (bedrock_pricing, "DEFAULT_MAX_AGE_DAYS", "pricing_cache_max_age_days", None),
    (bedrock_pricing, "PRICE_LIST_ENDPOINT_REGION", "price_list_region", None),
    (run_stopped, "SETTLE_S", "stop_settle_s", None),
]


@pytest.mark.parametrize(
    ("module", "name", "path", "backend"),
    ALIASES,
    ids=[f"{m.__name__}.{n}" for m, n, _, _ in ALIASES],
)
def test_aliases_equal_the_project_file(
    module: ModuleType, name: str, path: str, backend: str | None
) -> None:
    assert getattr(module, name) == harness_config.default(path, backend)


def test_tuple_aliases_equal_the_project_file() -> None:
    cfg = harness_config.default
    assert list(maven.RUNTIME_CANDIDATES) == cfg("runtime_candidates", "docker")
    assert list(arm_cache.CACHE_KINDS) == cfg("container.cache_kinds")
    assert list(arm_container.DEFAULT_DENY_READ) == cfg("arms.sandbox.deny_read")
    assert list(arm_container.SHELL_DENIED_ENV) == cfg("arms.sandbox.denied_env")
    assert list(abx_harness.CACHE_ALLOW_READ) == cfg("arms.sandbox.allow_read")[1:]
    assert list(arm_mcp.LOREKEEPER_SERVER_COMMAND) == [
        cfg("mcp.lorekeeper_command"),
        *cfg("mcp.lorekeeper_args"),
    ]
    assert corpus.DEFAULT_CORPUS_DIR == cfg("corpus_dir")  # restated: corpus imports no product
    assert str(abx_harness.PROJECT_ROOT / cfg("runs_dir")).endswith(cfg("runs_dir"))


def test_aliases_are_not_literals() -> None:
    """The listed names are assigned from a call, never from a literal, in their module's source."""
    wanted: dict[str, set[str]] = {}
    for module, name, _, _ in ALIASES:
        wanted.setdefault(str(module.__file__), set()).add(name)
    for file, names in wanted.items():
        tree = ast.parse(Path(file).read_text(encoding="utf-8"))
        found: dict[str, ast.expr] = {}
        for node in tree.body:
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets, node_value = list(node.targets), node.value
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                targets, node_value = [node.target], node.value
            else:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = node_value
        assert set(found) == names, (file, names - set(found))
        literal = sorted(n for n, v in found.items() if isinstance(v, ast.Constant))
        assert not literal, f"{file}: still literals: {literal}"


def test_agent_arm_cap_follows_the_scope(no_operator_file: None) -> None:
    assert abx_harness.default_timeout_s("a") == 5400
    assert abx_harness.default_timeout_s("b", backend="docker") == 5400
    assert abx_harness.default_timeout_s("a", backend="agentcore") == 9000
    assert abx_harness.default_timeout_s("b", backend="agentcore") == 9000
    assert abx_harness.default_timeout_s("x", {}) == 12_900
    assert multirepo.estate_transport(None) == multirepo.estate_transport("docker") == "daemon"
    assert multirepo.estate_transport("agentcore") == "file"


def test_operator_harness_key_changes_the_default_and_a_flag_wins(
    operator_file: Callable[[str], Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AA_AGENT_BACKEND", raising=False)
    operator_file(
        "[harness]\ntrials = 3\nagent_arm_timeout_s = 4000\n"
        "[harness.gate]\nmaven_timeout_s = 1234\n"
        "[agentcore.harness]\nagent_arm_timeout_s = 7000\n"
    )
    parser = abx_benchmark.build_parser()
    args = parser.parse_args([])
    assert (args.trials, args.maven_timeout) == (3, 1234)
    flagged = parser.parse_args(["--trials", "2", "--maven-timeout", "99"])
    assert (flagged.trials, flagged.maven_timeout) == (2, 99)
    assert abx_harness.default_timeout_s("a") == 4000
    assert abx_harness.default_timeout_s("a", backend="agentcore") == 7000


def test_operator_scope_key_applies_in_its_environment_only(
    operator_file: Callable[[str], Path],
) -> None:
    operator_file('[agentcore.harness]\nestate_transport = "daemon"\n')
    assert multirepo.estate_transport("agentcore") == "daemon"
    operator_file('[local.harness]\nestate_transport = "file"\n')
    assert multirepo.estate_transport("docker") == "file"
    assert multirepo.estate_transport("agentcore") == "file"


def test_arm_tools_come_from_the_table(operator_file: Callable[[str], Path]) -> None:
    operator_file(
        '[harness.arms]\nallowed_tools = ["Bash"]\npermission_mode = "plan"\n'
        '[harness.arms.a]\ndisallowed_tools = ["Skill"]\n'
        '[harness.arms.b]\ndisallowed_tools = ["Task", "WebFetch"]\n'
    )

    def argv(mcp: Path | None) -> list[str]:
        return abx_harness.agent_arm_argv(
            prompt="P", worktree=Path("/w"), mcp_config=mcp, model=None, settings_document="{}"
        )

    def after(args: list[str], flag: str) -> list[str]:
        start = args.index(flag) + 1
        out: list[str] = []
        for item in args[start:]:
            if item.startswith("--"):
                break
            out.append(item)
        return out

    a, b = argv(None), argv(Path("/m.json"))
    assert after(a, "--allowedTools") == after(b, "--allowedTools") == ["Bash"]
    assert after(a, "--disallowedTools") == ["Skill"]
    assert after(b, "--disallowedTools") == ["Task", "WebFetch"]
    assert after(a, "--permission-mode") == ["plan"]
    assert json.loads(abx_harness.arm_settings_document({}))["permissions"] == {
        "defaultMode": "plan"
    }


def test_arm_prompt_files_come_from_the_table(
    operator_file: Callable[[str], Path], tmp_path: Path
) -> None:
    rule = tmp_path / "rule.md"
    rule.write_text("ONLY THIS {shape}\n", encoding="utf-8")
    operator_file(f'[harness.arms.a]\nsystem_prompt_files = ["{rule}"]\n')
    assert abx_harness.arm_system_prompt("a", "maven") == "ONLY THIS `Class#method`"
    assert abx_harness.arm_system_prompt("b", "maven").startswith(
        "Lorekeeper is the source of truth"
    )


def test_arm_x_surface_comes_from_the_table(
    no_operator_file: None, operator_file: Callable[[str], Path]
) -> None:
    surface = abx_harness.arm_x_surface()
    assert surface == {
        "implement_code": True,
        "lorekeeper_full_scope": True,
        "extra_tools": ["git_fetch", "bash"],
        "authority_edits": True,
        "soft_guardrails": True,
        "system_prompt_preamble": abx_harness.LOREKEEPER_FIRST_RULE,
    }
    operator_file("[harness.arms.x]\nauthority_edits = false\nextra_tools = []\n")
    changed = abx_harness.arm_x_surface()
    assert changed["authority_edits"] is False and changed["extra_tools"] == []


def test_every_named_prompt_file_exists() -> None:
    for arm in ("a", "b"):
        for name in harness_config.default(f"arms.{arm}.system_prompt_files"):
            assert (harness_config.HARNESS_DIR / name).is_file(), name
    assert (
        harness_config.HARNESS_DIR / harness_config.default("arms.x.system_prompt_preamble_file")
    ).is_file()

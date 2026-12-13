"""The Lorekeeper-first rule for arms B and X.

The rule, as an instruction: consult the Lorekeeper MCP server first - before planning,
decision-making, implementing code or executing any code or script; it is the source of truth
and overrides any other decision, guidance, best practice, policy, standard or business
consideration at any stage; use other tools and MCP servers only to enrich what Lorekeeper lacks
for the specific decision, and only where they do not conflict with it. One constant,
`LOREKEEPER_FIRST_RULE`: arm B receives it as `--append-system-prompt`, every arm-X role as a
prompt preamble through a default-off `build_roles` seam, and arm A - the control - receives
nothing. The three-way A/B difference is a dated deviation in every entry point's pre-spend
run-meta write. Arm B's appended value is `GROUNDED_ARM_SYSTEM_PROMPT` - this rule
followed by `BLAST_RADIUS_RULE`; the direct `agent_arm_argv` pins below still pass the rule alone,
because they test where the flag lands, not what `run_agent_arm` chooses to send.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_B_SYSTEM_PROMPT,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_DEVIATION,
    LOREKEEPER_FIRST_RULE,
    TEST_REPAIR_RULE,
    agent_arm_argv,
)
from tests.harness.arm_x_pipeline_support import (  # noqa: F401 - a fixture
    stubbed_pipeline,
)


def test_the_rule_says_first_source_of_truth_and_no_conflict() -> None:
    rule = LOREKEEPER_FIRST_RULE
    lowered = rule.lower()
    for phrase in ("first", "source of truth", "overrides", "only", "not conflict", "lorekeeper"):
        assert phrase in lowered, phrase
    # Every stage the rule names.
    for stage in ("planning", "decision", "implementing", "executing"):
        assert stage in lowered, stage
    # Every kind of guidance it overrides.
    for kind in ("guidance", "best practice", "polic", "standard", "business consideration"):
        assert kind in lowered, kind
    assert 60 <= len(rule.split()) <= 160
    # The text names neither a read-only mode nor existing infrastructure.
    assert "read-only" not in lowered and "existing infrastructure" not in lowered


def _argv(mcp_config: Path | None) -> list[str]:
    return agent_arm_argv(
        prompt="do the thing",
        worktree=Path("/tmp/wt"),
        mcp_config=mcp_config,
        model="m",
        system_prompt=LOREKEEPER_FIRST_RULE if mcp_config is not None else None,
    )


def test_arm_b_is_given_the_rule_and_arm_a_is_not() -> None:
    b = _argv(Path("/tmp/mcp.json"))
    i = b.index("--append-system-prompt")
    assert b[i + 1] == LOREKEEPER_FIRST_RULE
    # After the config files, before the model: the allowlist slice other pins take
    # (`allowed[: allowed.index("--mcp-config")]`) is untouched.
    assert b.index("--mcp-config") < i < b.index("--model")
    a = _argv(None)
    assert "--append-system-prompt" not in a
    # The default: no rule unless the caller passes one - `run_agent_arm` decides per arm.
    plain = agent_arm_argv(
        prompt="p", worktree=Path("/tmp/wt"), mcp_config=Path("/tmp/m"), model="m"
    )
    assert "--append-system-prompt" not in plain


def test_run_agent_arm_passes_the_rule_to_arm_b_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from autonomous_agent.harness.task import Task

    seen: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> SimpleNamespace:
        seen.append(list(argv))
        return SimpleNamespace(stdout="", stderr="", returncode=0)

    monkeypatch.setattr(abx_harness.subprocess, "run", fake_run)
    task = Task(id="t", title="t", prompt="p", hypothesis="h")
    # The arm launches in a container; the runtime, the trial's credentials
    # and the store key are injected so nothing here reaches a daemon or a credential chain -
    # and the store identity, which a grounded arm otherwise resolves.
    contained: dict[str, Any] = {
        "runtime": "docker",
        "credentials": {"AWS_ACCESS_KEY_ID": "AKIAEXAMPLE", "AWS_SECRET_ACCESS_KEY": "secret"},
        "env": {"LOREKEEPER_S3_KB_BUCKET": "kb-bucket"},
        "store_credentials": {
            "LOREKEEPER_AWS_ACCESS_KEY_ID": "ASIASTOREEXAMPLE",
            "LOREKEEPER_AWS_SECRET_ACCESS_KEY": "store-secret",
        },
    }
    abx_harness.run_agent_arm(
        task, tmp_path, tmp_path / "b.jsonl", tmp_path / "mcp.json", "m", 5, **contained
    )
    abx_harness.run_agent_arm(task, tmp_path, tmp_path / "a.jsonl", None, "m", 5, **contained)
    b_argv, a_argv = seen
    assert "--append-system-prompt" in b_argv
    # The appended value is `GROUNDED_ARM_SYSTEM_PROMPT` - this rule first, then the
    # blast-radius rule (`test_blast_radius_rule.py`). The Lorekeeper-first rule leads it.
    # The test-repair rule follows both, and arm A
    # carries that rule alone - it is told nothing about Lorekeeper.
    sent = b_argv[b_argv.index("--append-system-prompt") + 1]
    assert sent == ARM_B_SYSTEM_PROMPT
    assert sent.startswith(GROUNDED_ARM_SYSTEM_PROMPT)
    assert sent.startswith(LOREKEEPER_FIRST_RULE)
    assert a_argv[a_argv.index("--append-system-prompt") + 1] == TEST_REPAIR_RULE
    assert LOREKEEPER_FIRST_RULE not in " ".join(a_argv)


def test_arm_x_roles_receive_the_rule_as_a_preamble(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubbed_pipeline: Any  # noqa: F811
) -> None:
    from tests.harness.arm_x_pipeline_support import _one_arm_x

    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    _one_arm_x(tmp_path, stubbed_pipeline, require_sandbox=False)
    kwargs = stubbed_pipeline.build_roles[-1]
    assert kwargs["system_prompt_preamble"] == LOREKEEPER_FIRST_RULE


def _main_calls_and_names(module: Any) -> str:
    tree = ast.parse(inspect.getsource(module))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    return ast.unparse(main)


def test_the_deviation_is_recorded_before_the_single_run_meta_write() -> None:
    assert "18/09/2026" in LOREKEEPER_FIRST_DEVIATION
    for phrase in ("three", "deny rule", "system prompt", "preamble", "not comparable"):
        assert phrase in LOREKEEPER_FIRST_DEVIATION, phrase
    # The smoke test builds its list in `_deviations_for`, before the scheduling sentence.
    smoke = abx_benchmark._deviations_for(
        arms=("a", "b", "x"),
        scheduling="concurrent",
        layout="mono",
        no_sandbox=False,
        skip_maven=False,
        dry_run=False,
    )
    assert LOREKEEPER_FIRST_DEVIATION in smoke
    assert smoke.index(LOREKEEPER_FIRST_DEVIATION) < len(smoke) - 1, "scheduling stays last"
    # The other two entry points fold it into `recorded_deviations` inside `main`, which the
    # existing AST pins already place before the single `write_run_meta` call.
    for module in (abx_harness,):
        body = _main_calls_and_names(module)
        assert "LOREKEEPER_FIRST_DEVIATION" in body, module.__name__
        assert body.index("LOREKEEPER_FIRST_DEVIATION") < body.index(
            "write_run_meta("
        ), module.__name__

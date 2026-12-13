"""The blast-radius rule for arm B.

The product's Solutions-Architect and Developer carry a mandatory `## Blast radius` step in their
role prompts. Arm B, the single grounded agent of the benchmark, carries the same requirement: one
harness constant, `BLAST_RADIUS_RULE`, re-states the step for one agent that designs, plans and
implements in a single session; it rides behind `LOREKEEPER_FIRST_RULE` in
`GROUNDED_ARM_SYSTEM_PROMPT`, the one value arm B receives as `--append-system-prompt`. Arm A - the
control, with no Lorekeeper - is told nothing, and arm X's preamble stays the Lorekeeper-first rule
alone because its roles already carry the product's step. The rule is a deviation in every entry
point's pre-spend run-meta write.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_A_SYSTEM_PROMPT,
    ARM_B_SYSTEM_PROMPT,
    BLAST_RADIUS_DEVIATION,
    BLAST_RADIUS_RULE,
    GROUNDED_ARM_SYSTEM_PROMPT,
    LOREKEEPER_FIRST_DEVIATION,
    LOREKEEPER_FIRST_RULE,
    PATHWAY_RULE,
    SEARCH_SCOPE_RULE,
)
from tests.harness.arm_prompt_support import _argvs_seen
from tests.harness.arm_x_pipeline_support import (  # noqa: F401 - a fixture
    stubbed_pipeline,
)

CLOSING = "You may change any existing code. You may not leave what depends on it broken."


def test_the_rule_is_the_mandatory_step_for_one_agent() -> None:
    rule = BLAST_RADIUS_RULE
    lowered = rule.lower()
    for tool in ("search_code", "trace_dependencies", "find_call_chain", "get_file_components"):
        assert tool in rule, tool
    for phrase in ("blast radius", "mandatory", "final message", "purely additive", "lorekeeper"):
        assert phrase in lowered, phrase
    assert rule.rstrip().endswith(CLOSING), "the closing sentence is the product's"
    assert 100 <= len(rule.split()) <= 220, len(rule.split())
    # The text holds no read-only or existing-infrastructure wording.
    assert "read-only" not in lowered and "existing infrastructure" not in lowered


def test_the_grounded_arm_prompt_is_the_two_rules_in_order() -> None:
    """The Lorekeeper-first rule and the blast-radius rule come first, in that order, byte for byte;
    the pathway rule and the search-scope rule ride after them, the search-scope rule last."""
    assert GROUNDED_ARM_SYSTEM_PROMPT.startswith(LOREKEEPER_FIRST_RULE)
    assert GROUNDED_ARM_SYSTEM_PROMPT.startswith(f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}")
    # The search-scope rule rides after the pathway rule, last.
    assert GROUNDED_ARM_SYSTEM_PROMPT.endswith(f"{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}")
    assert (
        GROUNDED_ARM_SYSTEM_PROMPT
        == f"{LOREKEEPER_FIRST_RULE}\n\n{BLAST_RADIUS_RULE}\n\n{PATHWAY_RULE}\n\n{SEARCH_SCOPE_RULE}"
    )


def test_run_agent_arm_sends_the_composed_prompt_to_arm_b_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b_argv, a_argv = _argvs_seen(tmp_path, monkeypatch)
    # The composed prompt is followed by the test-repair rule, and arm A carries that rule alone -
    # nothing about Lorekeeper, which is what this pins.
    sent = b_argv[b_argv.index("--append-system-prompt") + 1]
    assert sent.startswith(GROUNDED_ARM_SYSTEM_PROMPT) and sent == ARM_B_SYSTEM_PROMPT
    assert a_argv[a_argv.index("--append-system-prompt") + 1] == ARM_A_SYSTEM_PROMPT
    joined = " ".join(a_argv)
    assert LOREKEEPER_FIRST_RULE not in joined and BLAST_RADIUS_RULE not in joined


def test_arm_x_keeps_the_lorekeeper_first_preamble_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stubbed_pipeline: Any  # noqa: F811
) -> None:
    """Arm X's roles carry the product's own `## Blast radius — a mandatory step`; a second copy in
    the preamble would restate their prompts and widen the variant."""
    from tests.harness.arm_x_pipeline_support import _one_arm_x

    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    _one_arm_x(tmp_path, stubbed_pipeline, require_sandbox=False)
    preamble = stubbed_pipeline.build_roles[-1]["system_prompt_preamble"]
    assert preamble == LOREKEEPER_FIRST_RULE
    assert BLAST_RADIUS_RULE not in preamble


def _main_body(module: Any) -> str:
    tree = ast.parse(inspect.getsource(module))
    main = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "main")
    return ast.unparse(main)


def test_the_deviation_is_dated_and_recorded_by_the_harness_main() -> None:
    assert "19/09/2026" in BLAST_RADIUS_DEVIATION
    lowered = BLAST_RADIUS_DEVIATION.lower()
    for phrase in ("arm b", "arm x", "arm a", "blast", "not comparable"):
        assert phrase in lowered, phrase
    assert BLAST_RADIUS_DEVIATION != LOREKEEPER_FIRST_DEVIATION
    body = _main_body(abx_harness)
    assert "BLAST_RADIUS_DEVIATION" in body
    assert body.index("LOREKEEPER_FIRST_DEVIATION") < body.index("BLAST_RADIUS_DEVIATION")
    assert body.index("BLAST_RADIUS_DEVIATION") < body.index("write_run_meta(")


def test_both_reports_record_the_deviation_before_scheduling() -> None:
    """The benchmark builds its list in `_deviations_for` before its single `write_run_meta` call, so
    the report renders the deviation from run-meta rather than from a fresh sentence."""
    from autonomous_agent.harness import arm_run as abx_benchmark

    smoke = abx_benchmark._deviations_for(
        arms=("a", "b", "x"),
        scheduling="concurrent",
        layout="mono",
        no_sandbox=False,
        skip_maven=False,
        dry_run=False,
    )
    assert BLAST_RADIUS_DEVIATION in smoke
    i = smoke.index(BLAST_RADIUS_DEVIATION)
    assert smoke[i - 1] == LOREKEEPER_FIRST_DEVIATION, "right after the Lorekeeper-first sentence"
    assert i < len(smoke) - 1, "scheduling stays last"

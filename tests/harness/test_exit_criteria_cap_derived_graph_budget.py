"""The cap-derived graph budget, end to end.

With an explicit `--agent-timeout` and no `AA_EXECUTION_TIMEOUT`, a graph that kept the harness's
default 8,700 s budget would halt `graph_not_completed` long before the trial's cap. The graph's clock
fires 300 s before the cap for every cap: the budget follows the cap in both directions.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import (
    ARM_X_EXECUTION_BUDGET_S,
    ARM_X_OVERHEAD_ALLOWANCE_S,
    EXECUTION_TIMEOUT_ENV,
    arm_x_settings,
    declared_execution_budget_s,
    default_timeout_s,
)

ROOT = Path(__file__).resolve().parents[2]
NEEDLE = "sets arm X's graph budget too"

# The interpreter is named here, so these tests never take it from the `autonomous_agent.toml` of
# the working directory.
_MIN_ENV = {
    "AWS_REGION": "us-east-1",
    "AA_MODEL_ID": "test-model",
    "LOREKEEPER_PYTHON": "/nonexistent/python",
}


def test_exit_criteria_cap_derived_graph_budget() -> None:
    # (1) an explicit cap derives the budget: the cap minus the overhead allowance, both directions
    assert declared_execution_budget_s({}, cap_s=28_800) == 28_500
    assert declared_execution_budget_s({}, cap_s=5_400) == 5_100
    assert declared_execution_budget_s({}, cap_s=28_800) == 28_800 - ARM_X_OVERHEAD_ALLOWANCE_S
    assert (
        declared_execution_budget_s({}, cap_s=100) == 1
    ), "a cap under the allowance floors at 1 s"

    # (2) the operator's own variable still wins over the cap
    assert declared_execution_budget_s({EXECUTION_TIMEOUT_ENV: "7200"}, cap_s=28_800) == 7200

    # (3) no cap: the default constants apply
    assert declared_execution_budget_s({}) == ARM_X_EXECUTION_BUDGET_S == 8_700
    assert default_timeout_s("x", {}) == 12_900  # ceiling + allowance

    # (4) the trial's Settings carry the derived figure - what the graph runs under and HALT.md prints
    with_cap = arm_x_settings(
        Path("/tmp/runs"), Path("/tmp/artifacts"), dict(_MIN_ENV), cap_s=28_800
    )
    assert with_cap.execution_timeout_seconds == 28_500
    without = arm_x_settings(Path("/tmp/runs"), Path("/tmp/artifacts"), dict(_MIN_ENV))
    assert without.execution_timeout_seconds == 8_700

    # (5) run_arm_x hands its own cap over, so both entry points are covered without exporting anything
    source = inspect.getsource(abx_harness.run_arm_x)
    assert "cap_s=timeout_s" in source

    # (6) the help sentence and the product's gotchas state the derivation
    harness_source = (ROOT / "autonomous_agent" / "harness" / "abx_harness.py").read_text(
        encoding="utf-8"
    )
    help_block = harness_source[harness_source.index('"--agent-timeout"') :]
    assert NEEDLE in help_block[: help_block.index("One shared value used to be")]
    assert NEEDLE in (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")

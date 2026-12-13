"""Arm X's execution ceiling.

The default arm-X trial cap is the ceiling plus the overhead allowance (12,900 s); the initial graph
budget stays 8,700 s; the harness writes `AA_EXECUTION_CEILING = cap - allowance`, so the phase-aware
extension has room and the graph's clock still fires before the cap. An explicit `--agent-timeout`
sets budget and ceiling together.
"""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.harness.abx_harness import (
    ARM_X_EXECUTION_BUDGET_S,
    ARM_X_EXECUTION_CEILING_S,
    ARM_X_OVERHEAD_ALLOWANCE_S,
    EXECUTION_TIMEOUT_ENV,
    arm_x_settings,
    declared_execution_budget_s,
    declared_execution_ceiling_s,
    default_timeout_s,
)

# The interpreter is named here, so these tests never take it from the `autonomous_agent.toml` of
# the working directory.
_MIN_ENV = {
    "AWS_REGION": "us-east-1",
    "AA_MODEL_ID": "test-model",
    "LOREKEEPER_PYTHON": "/nonexistent/python",
}


def test_arm_x_writes_the_ceiling_and_the_default_cap(tmp_path: Path) -> None:
    assert ARM_X_EXECUTION_CEILING_S == 12_600 and ARM_X_EXECUTION_BUDGET_S == 8_700
    cap = default_timeout_s("x", {})
    assert cap == ARM_X_EXECUTION_CEILING_S + ARM_X_OVERHEAD_ALLOWANCE_S == 12_900
    assert declared_execution_budget_s({}) == 8_700
    # The default cap is *named* default (`explicit_cap=False`), not compared.
    default = {"explicit_cap": False}
    assert (
        declared_execution_budget_s({}, cap_s=cap, **default) == 8_700
    ), "the default keeps 8,700 s"
    assert declared_execution_ceiling_s({}, cap_s=cap, **default) == 12_600
    assert declared_execution_ceiling_s({}) == 12_600
    settings = arm_x_settings(
        tmp_path / "runs", tmp_path / "artifacts", dict(_MIN_ENV), cap_s=cap, explicit_cap=False
    )
    assert settings.execution_timeout_seconds == 8_700
    assert settings.execution_ceiling_seconds == 12_600
    # An operator's budget above the default ceiling moves the default cap with it.
    raised = {EXECUTION_TIMEOUT_ENV: "14000"}
    assert default_timeout_s("x", raised) == 14_000 + ARM_X_OVERHEAD_ALLOWANCE_S


def test_explicit_cap_sets_budget_and_ceiling_together(tmp_path: Path) -> None:
    for cap in (5_400, 28_800):
        settings = arm_x_settings(
            tmp_path / "runs", tmp_path / "artifacts", dict(_MIN_ENV), cap_s=cap
        )
        assert settings.execution_timeout_seconds == cap - ARM_X_OVERHEAD_ALLOWANCE_S
        assert settings.execution_ceiling_seconds == cap - ARM_X_OVERHEAD_ALLOWANCE_S
    # The operator's budget wins; the ceiling stays the cap's (never below the budget).
    env = {**_MIN_ENV, EXECUTION_TIMEOUT_ENV: "7200"}
    settings = arm_x_settings(tmp_path / "runs", tmp_path / "artifacts", env, cap_s=28_800)
    assert settings.execution_timeout_seconds == 7_200
    assert settings.execution_ceiling_seconds == 28_500

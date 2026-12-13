"""An explicit arm-X cap is explicit.

An operator who types `--agent-timeout 12900` (the default cap's value) gets budget = ceiling =
cap - allowance, not the default's 8,700 s initial budget plus extension room. "Explicit" comes
from the parser (`args.agent_timeout is not None`), never from comparing values.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_X_EXECUTION_BUDGET_S,
    ARM_X_EXECUTION_CEILING_S,
    ARM_X_OVERHEAD_ALLOWANCE_S,
    EXECUTION_TIMEOUT_ENV,
    PIPELINE_ARM,
    arm_x_settings,
    declared_execution_budget_s,
    declared_execution_ceiling_s,
    default_timeout_s,
    explicit_cap_keyword,
)
from autonomous_agent.harness.arm_run import credential_demands

# The interpreter is named here, not read from the working directory's `autonomous_agent.toml`.
_MIN_ENV = {
    "AWS_REGION": "us-east-1",
    "AA_MODEL_ID": "test-model",
    "LOREKEEPER_PYTHON": "/nonexistent/python",
}
_DEFAULT_CAP = ARM_X_EXECUTION_CEILING_S + ARM_X_OVERHEAD_ALLOWANCE_S


def test_explicit_12900_sets_budget_and_ceiling_together(tmp_path: Path) -> None:
    assert _DEFAULT_CAP == 12_900 == default_timeout_s(PIPELINE_ARM, {})
    assert declared_execution_budget_s({}, cap_s=12_900, explicit_cap=True) == 12_600
    assert declared_execution_ceiling_s({}, cap_s=12_900, explicit_cap=True) == 12_600
    settings = arm_x_settings(
        tmp_path / "runs", tmp_path / "artifacts", dict(_MIN_ENV), cap_s=12_900, explicit_cap=True
    )
    assert settings.execution_timeout_seconds == 12_600
    assert settings.execution_ceiling_seconds == 12_600
    # a cap handed over without saying otherwise is the operator's, whatever its value
    assert declared_execution_budget_s({}, cap_s=12_900) == 12_600
    # the operator's variable still wins over the cap
    env = {EXECUTION_TIMEOUT_ENV: "7200"}
    assert declared_execution_budget_s(env, cap_s=12_900, explicit_cap=True) == 7_200
    # the credential horizon reads the same budget
    demands = credential_demands(
        [PIPELINE_ARM], {PIPELINE_ARM: 12_900}, {}, contained_arm_x=True, explicit_cap=True
    )
    assert max(demands.values()) == 12_600


def test_default_cap_keeps_the_initial_budget(tmp_path: Path) -> None:
    cap = default_timeout_s(PIPELINE_ARM, {})
    assert (
        declared_execution_budget_s({}, cap_s=cap, explicit_cap=False) == ARM_X_EXECUTION_BUDGET_S
    )
    assert declared_execution_ceiling_s({}, cap_s=cap, explicit_cap=False) == 12_600
    assert declared_execution_budget_s({}) == 8_700 and declared_execution_ceiling_s({}) == 12_600
    settings = arm_x_settings(
        tmp_path / "runs", tmp_path / "artifacts", dict(_MIN_ENV), cap_s=cap, explicit_cap=False
    )
    assert settings.execution_timeout_seconds == 8_700
    assert settings.execution_ceiling_seconds == 12_600
    demands = credential_demands(
        [PIPELINE_ARM], {PIPELINE_ARM: cap}, {}, contained_arm_x=True, explicit_cap=False
    )
    assert max(demands.values()) == 8_700


def test_exit_criteria_explicit_arm_x_cap() -> None:
    # (1) the parser's fact, not the value: None -> the default cap, any number -> explicit
    assert explicit_cap_keyword(None) == {"explicit_cap": False}
    assert explicit_cap_keyword(12_900) == {}
    assert explicit_cap_keyword(28_800) == {}
    # (2) no value comparison is left in the budget
    budget_source = inspect.getsource(abx_harness.declared_execution_budget_s)
    assert "ARM_X_EXECUTION_CEILING_S + ARM_X_OVERHEAD_ALLOWANCE_S" not in budget_source
    # (3) the fact travels from both entry points to the trial's Settings
    assert "explicit_cap_keyword(args.agent_timeout)" in inspect.getsource(abx_harness.main)
    benchmark_source = inspect.getsource(abx_benchmark)
    assert benchmark_source.count("explicit_cap_keyword(args.agent_timeout)") >= 2
    assert "explicit_cap" in inspect.getsource(abx_benchmark._one_trial)
    # The two trial bodies carry it on (`run_trial` and its twin drive them).
    for seam in (
        abx_harness.run_trial,
        abx_harness._mono_trial_phases,
        abx_harness._multirepo_trial_phases,
        abx_harness.run_arm_x,
    ):
        assert "explicit_cap" in inspect.signature(seam).parameters, seam.__name__
        assert "explicit_cap_forward(explicit_cap)" in inspect.getsource(seam), seam.__name__

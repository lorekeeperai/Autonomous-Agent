"""Tests for the per-arm timeout defaults.

A harness cap below the budget of the thing it measures kills paid arm-X trials with gate-clean
work already on disk, and a timed-out trial records zero tokens, because
no `GraphResult` survives a timeout. Arm X runs under the harness's own
budget, `ARM_X_EXECUTION_BUDGET_S`; the relationship between the harness's cap and
that budget is what these tests hold in place.
"""

from __future__ import annotations

import dataclasses

from autonomous_agent.harness.abx_harness import (
    ARM_X_EXECUTION_BUDGET_S,
    ARM_X_OVERHEAD_ALLOWANCE_S,
    DEFAULT_AGENT_TIMEOUT_S,
    EXECUTION_TIMEOUT_ENV,
    declared_execution_budget_s,
    declared_execution_ceiling_s,
    default_timeout_s,
)


def test_arm_x_is_never_capped_below_what_the_pipeline_declares() -> None:
    """The invariant, stated as an inequality rather than a number.

    Asserted as `>=` against the live value rather than `== 3900` so the test survives someone
    raising the pipeline's own budget: the harness must never cap arm X
    below the product's declaration, whatever that declaration becomes.
    """
    assert (
        default_timeout_s("x") >= declared_execution_budget_s()
    ), "the harness would kill arm X before the pipeline's own timeout could fire"
    # The cap is the execution ceiling's, which is never below the budget.
    assert default_timeout_s("x") == declared_execution_ceiling_s() + ARM_X_OVERHEAD_ALLOWANCE_S


def test_arm_x_default_is_the_harness_budget_plus_overhead() -> None:
    """Arm X's default budget is the harness's own, not the product's field default.

    The product's own default is deliberately untouched - a plain `autonomous-agent run` is not the
    benchmark - so the two numbers are different instruments and this test pins both.
    """
    from autonomous_agent.config import Settings

    field_default = next(
        f.default for f in dataclasses.fields(Settings) if f.name == "execution_timeout_seconds"
    )
    assert field_default == 3600, "the product's own default moved; re-read the 17/09/2026 decision"
    assert declared_execution_budget_s({}) == ARM_X_EXECUTION_BUDGET_S == 8700
    assert default_timeout_s("x", {}) == 12_900  # ceiling 12,600 + 300


def test_the_environment_the_pipeline_reads_is_the_one_the_harness_reads() -> None:
    """A benchmark run and the run it measures must agree on the budget.

    `AA_EXECUTION_TIMEOUT` is what `Settings.from_env` reads, so if an operator raises it for a run,
    the harness must not still be enforcing the old number.
    """
    assert declared_execution_budget_s({EXECUTION_TIMEOUT_ENV: "5400"}) == 5400
    # A raised budget above the ceiling moves the cap with it.
    assert default_timeout_s("x", {EXECUTION_TIMEOUT_ENV: "14000"}) == (
        14000 + ARM_X_OVERHEAD_ALLOWANCE_S
    )


def test_an_unparseable_budget_falls_back_rather_than_crashing() -> None:
    """A malformed env var must not take the whole harness down before a trial starts."""
    assert declared_execution_budget_s({EXECUTION_TIMEOUT_ENV: "not-a-number"}) == (
        ARM_X_EXECUTION_BUDGET_S
    )
    assert declared_execution_budget_s({EXECUTION_TIMEOUT_ENV: ""}) == ARM_X_EXECUTION_BUDGET_S


def test_arm_b_keeps_its_own_cap_and_does_not_inherit_arm_xs() -> None:
    """The two arms are capped separately on purpose, and the reason is asymmetric.

    Arm B is not the product and declares no budget, so its cap is empirical
    (see `DEFAULT_AGENT_TIMEOUT_S`); arm X's is derived from
    the budget the pipeline declares. No ordering between the two is promised - the
    two are independent instruments, which is what the assertions below hold in place.
    """
    assert default_timeout_s("b") == DEFAULT_AGENT_TIMEOUT_S
    assert default_timeout_s("x") == declared_execution_ceiling_s() + ARM_X_OVERHEAD_ALLOWANCE_S
    # Not env-dependent: raising the *pipeline's* budget must not move arm B's clock ...
    assert default_timeout_s("b", {EXECUTION_TIMEOUT_ENV: "14000"}) == DEFAULT_AGENT_TIMEOUT_S
    # ... and does move arm X's past the ceiling, by the declared amount.
    assert (
        default_timeout_s("x", {EXECUTION_TIMEOUT_ENV: "14000"})
        == 14000 + ARM_X_OVERHEAD_ALLOWANCE_S
    )


def test_agent_arms_default_to_5400_s_and_share_the_constant() -> None:
    """Both agent arms share one cap, 5,400 s: a twelve-service task needs more than 1,800 s.
    Arm X's derived default is not part of this constant (see the independence test)."""
    assert DEFAULT_AGENT_TIMEOUT_S == 5400
    assert default_timeout_s("a") == 5400
    assert default_timeout_s("b") == 5400


def test_an_explicit_cap_derives_the_budget_in_both_directions() -> None:
    """`--agent-timeout` moves the budget with the cap, not only the default.

    The relationship these tests hold - the graph's clock fires 300 s before
    the cap - must hold for the operator's cap too, and a cap *below* the default must lower the
    budget the same way, or the harness kills a trial inside its budget.
    """
    assert declared_execution_budget_s({}, cap_s=28_800) == 28_800 - ARM_X_OVERHEAD_ALLOWANCE_S
    assert declared_execution_budget_s({}, cap_s=5_400) == 5_400 - ARM_X_OVERHEAD_ALLOWANCE_S
    # the operator's explicit variable is still the one thing that overrides the derivation
    assert declared_execution_budget_s({EXECUTION_TIMEOUT_ENV: "5400"}, cap_s=28_800) == 5400
    # and without a cap the budget is the default one
    assert declared_execution_budget_s({}, cap_s=None) == ARM_X_EXECUTION_BUDGET_S

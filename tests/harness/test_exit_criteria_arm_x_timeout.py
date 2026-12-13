"""Exit-criteria test for arm X's default per-trial cap.

Arm X's default cap is 12,900 s: the execution ceiling plus the 300 s allowance, so the product's
clock still fires first; the harness's own arm-X graph budget is `ARM_X_EXECUTION_BUDGET_S`
(8,700 s - set into the trial's `Settings` by `arm_x_settings`). An explicit
`AA_EXECUTION_TIMEOUT` wins for both the graph and the cap; `--agent-timeout` overrides every
arm; the product's own `Settings` default (3,600 s) and the agent arms' 5,400 s are independent of it.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from pathlib import Path

from autonomous_agent import processes
from autonomous_agent.harness.abx_harness import (
    ARM_X_EXECUTION_BUDGET_S,
    ARM_X_EXECUTION_CEILING_S,
    ARM_X_OVERHEAD_ALLOWANCE_S,
    DEFAULT_AGENT_TIMEOUT_S,
    EXECUTION_TIMEOUT_ENV,
    arm_x_settings,
    declared_execution_budget_s,
    default_timeout_s,
)

ROOT = Path(__file__).resolve().parents[2]
MIN_ENV = {"LOREKEEPER_PYTHON": sys.executable, "AA_SANDBOX_IMAGE": "example/image:1"}


def _help(module: str) -> str:
    out = processes.run(
        [sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=True
    )
    return re.sub(r"\s+", " ", out.stdout)


def test_exit_criteria_arm_x_timeout(tmp_path: Path) -> None:
    # --- the constant, the default cap and the derivation --------------------------------------
    assert ARM_X_EXECUTION_BUDGET_S == 8700
    assert declared_execution_budget_s({}) == ARM_X_EXECUTION_BUDGET_S
    #: The default cap is the execution ceiling plus the allowance.
    assert default_timeout_s("x", {}) == 12_900
    assert default_timeout_s("x", {}) == ARM_X_EXECUTION_CEILING_S + ARM_X_OVERHEAD_ALLOWANCE_S

    # --- an explicit budget wins, for the cap and for the graph -----------------------------------
    assert default_timeout_s("x", {EXECUTION_TIMEOUT_ENV: "14000"}) == 14300
    runs, artifacts = tmp_path / "runs", tmp_path / "artifacts"
    assert arm_x_settings(runs, artifacts, MIN_ENV).execution_timeout_seconds == 8700
    assert (
        arm_x_settings(
            runs, artifacts, {**MIN_ENV, EXECUTION_TIMEOUT_ENV: "7200"}
        ).execution_timeout_seconds
        == 7200
    )

    # --- independent of it: the product's default and the agent arms' cap -------------------------
    from autonomous_agent.config import Settings

    field_default = next(
        f.default for f in dataclasses.fields(Settings) if f.name == "execution_timeout_seconds"
    )
    assert field_default == 3600
    assert DEFAULT_AGENT_TIMEOUT_S == 5400
    assert default_timeout_s("a", {}) == default_timeout_s("b", {}) == 5400

    # --- the help text prints the live default --------------------------------------------------
    assert "arm X 12900 s" in _help("autonomous_agent.harness.abx_harness")

    # --- the operator docs state 12,900 s --------------------------------------------------------
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert "12,900 s" in gotchas, "docs/gotchas.md does not state arm X's current default cap"
    assert "12,600 s" in gotchas, "docs/gotchas.md does not state arm X's execution ceiling"

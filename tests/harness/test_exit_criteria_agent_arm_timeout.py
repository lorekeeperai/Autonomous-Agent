"""Exit-criteria test for *Feature: Agent-arm timeout: 5,400 s default for arms A and B*.

- `DEFAULT_AGENT_TIMEOUT_S` is 5400 and both agent arms return it from `default_timeout_s`;
- arm X's default is `declared_execution_budget_s(env) + ARM_X_OVERHEAD_ALLOWANCE_S` whatever the
  agent arms' constant is, and the agent arms' default does not move with the pipeline's budget -
  two independent instruments, no ordering promised between them;
- the `abx_harness` help text prints 5400 for the agent arms (it reads the constant);
- `docs/gotchas.md` states 5,400 s and does not say the agent arms "keep 1,800 s".
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from autonomous_agent import processes
from autonomous_agent.harness.abx_harness import (
    ARM_X_OVERHEAD_ALLOWANCE_S,
    DEFAULT_AGENT_TIMEOUT_S,
    EXECUTION_TIMEOUT_ENV,
    declared_execution_ceiling_s,
    default_timeout_s,
)

ROOT = Path(__file__).resolve().parents[2]


def _help(module: str) -> str:
    out = processes.run(
        [sys.executable, "-m", module, "--help"], capture_output=True, text=True, check=True
    )
    return re.sub(r"\s+", " ", out.stdout)


def test_exit_criteria_agent_arm_timeout() -> None:
    # --- the constant and the two agent arms ------------------------------------------------
    assert DEFAULT_AGENT_TIMEOUT_S == 5400
    assert default_timeout_s("a") == DEFAULT_AGENT_TIMEOUT_S
    assert default_timeout_s("b") == DEFAULT_AGENT_TIMEOUT_S

    # --- independence: arm X derives from the pipeline's budget, the agent arms do not ----------
    #: The cap is the execution ceiling's (or a larger declared budget's).
    assert default_timeout_s("x") == declared_execution_ceiling_s() + ARM_X_OVERHEAD_ALLOWANCE_S
    raised = {EXECUTION_TIMEOUT_ENV: "14000"}
    assert default_timeout_s("x", raised) == 14000 + ARM_X_OVERHEAD_ALLOWANCE_S
    assert default_timeout_s("a", raised) == DEFAULT_AGENT_TIMEOUT_S
    assert default_timeout_s("b", raised) == DEFAULT_AGENT_TIMEOUT_S

    # --- the help text prints the constant ----------------------------------------------------
    assert "arm B 5400 s" in _help("autonomous_agent.harness.abx_harness")

    # --- the operator docs ----------------------------------------------------------------------
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    assert (
        "agent arms keep 1,800 s" not in gotchas
    ), "docs/gotchas.md still states the retired default"
    assert "5,400 s" in gotchas, "docs/gotchas.md does not state the current agent-arm default"

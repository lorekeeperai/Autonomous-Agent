"""Multirepo agent arms receive the inner-sandbox measurement.

Where the canary measures bubblewrap unavailable at preflight, every `Bash` call of an arm whose CLI
sandbox stays on fails `bwrap: No permissions to creating new namespace`. The mono path hands that
measurement down (`run_trial(inner_sandbox=)`); the multirepo trial hands it to `run_agent_arm` the
same way, so the CLI sandbox follows the measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness import abx_harness
from autonomous_agent.harness.abx_harness import trial_read_boundary
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.task import Task
from tests.harness.contained_arms_support import _Daemon, _run
from tests.harness.launch_support import SAMPLE_NODE_CORPUS


def _trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **extra: Any
) -> tuple[abx_harness.Trial, dict[str, Any]]:
    run_dir = _run(tmp_path)
    bare = tmp_path / "bare"
    bare.mkdir()
    estate = abx_harness.Estate(
        bare=bare, services=["quote-api", "ledger-api"], daemon=_Daemon(bare)
    )
    task = Task(
        id="t",
        title="t",
        prompt="do the thing",
        hypothesis="h",
        start_repo="quote-api",
        expect_touched=("quote-api",),
        corpus=SAMPLE_NODE_CORPUS.name,
    )
    seen: dict[str, Any] = {}

    def fake_arm(*args: Any, **kwargs: Any) -> tuple[Metrics, str, str]:
        seen.update(kwargs)
        Path(args[2]).write_text("", encoding="utf-8")
        return Metrics(), "ok", ""

    monkeypatch.setattr(abx_harness, "run_agent_arm", fake_arm)
    monkeypatch.setattr(abx_harness, "other_mcp_servers", lambda project=None: {})
    monkeypatch.setattr(abx_harness, "write_other_mcp_config", lambda path, project=None: None)
    monkeypatch.setattr(abx_harness, "record_test_repairs", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "_record_overreach_notes", lambda *a, **k: None)
    monkeypatch.setattr(abx_harness, "restore_ownership", lambda *a, **k: "n/a")
    trial = abx_harness.run_multirepo_trial(
        task,
        "a",
        1,
        run_dir,
        SAMPLE_NODE_CORPUS,
        tmp_path / "root",
        estate,
        abx_harness.Gate(enabled=False, toolchain="node"),
        None,
        5,
        artifacts_dir=tmp_path / "artifacts",
        require_sandbox=False,
        **extra,
    )
    return trial, seen


def test_exit_criteria_multirepo_inner_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- 1. the measurement reaches the arm and the boundary is recorded (the mono path's shape) ----
    trial, kwargs = _trial(tmp_path / "off", monkeypatch, inner_sandbox=False)
    assert kwargs["inner_sandbox"] is False
    assert trial.read_boundary == trial_read_boundary(inner_sandbox=False) == "container"

    # --- 2. the default is the mono path's default, byte for byte --------------------------------
    trial2, kwargs2 = _trial(tmp_path / "default", monkeypatch)
    assert kwargs2["inner_sandbox"] is True
    assert trial2.read_boundary == trial_read_boundary(inner_sandbox=True)

    # --- 3. the dispatcher hands its own flag through -----------------------------------------------
    import inspect

    assert "inner_sandbox" in inspect.signature(abx_harness.run_multirepo_trial).parameters
    src = inspect.getsource(abx_harness.run_trial)
    assert (
        "inner_sandbox=inner_sandbox," in src.split("return run_multirepo_trial(")[1].split(")")[0]
    )

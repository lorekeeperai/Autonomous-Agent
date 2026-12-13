"""Exit-criteria test for the backend-aware agent-arm cap.

EFS-bound shell work is 1.3-1.8x slower on AgentCore, so a cap calibrated locally loses whole arms
there. The agent arms' default cap under the `agentcore` backend is
`DEFAULT_AGENT_TIMEOUT_AGENTCORE_S` (9,000 s), the docker default is 5,400 s, `--agent-timeout` wins
over both, and `run-meta.json` says which default applied (`agent_timeout_default_s`,
`agent_timeout_source`).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import (
    ARM_X_OVERHEAD_ALLOWANCE_S,
    DEFAULT_AGENT_TIMEOUT_AGENTCORE_S,
    DEFAULT_AGENT_TIMEOUT_S,
    EXECUTION_TIMEOUT_ENV,
    Gate,
    declared_execution_ceiling_s,
    default_timeout_s,
)
from autonomous_agent.harness.arm_run import RUN_META_NAME, _write_run_meta, agent_timeout_source
from extensions.agentcore import preflight as preflight_module
from extensions.agentcore.constants import BACKEND_AGENTCORE, BACKEND_DOCKER
from extensions.agentcore.preflight import PreflightVerdict
from tests.harness.launch_support import SAMPLE_CORPUS, SAMPLE_TASK
from tests.unit.test_agentcore_benchmark_backend import _drive, _Spent

ROOT = Path(__file__).resolve().parents[2]


def test_default_timeout_depends_on_the_backend() -> None:
    assert DEFAULT_AGENT_TIMEOUT_AGENTCORE_S == 9000
    assert DEFAULT_AGENT_TIMEOUT_S == 5400
    for arm in ("a", "b"):
        assert default_timeout_s(arm, backend=BACKEND_AGENTCORE) == 9000
        assert default_timeout_s(arm, backend=BACKEND_DOCKER) == 5400
        assert default_timeout_s(arm, backend=None) == 5400
        assert (
            default_timeout_s(arm) == 5400
        ), "the positional call is the docker default, as before"
    # Arm X derives from the pipeline's budget under either backend; the agent arms do not move with it.
    # The cap is the execution ceiling's (or a larger declared budget's).
    raised = {EXECUTION_TIMEOUT_ENV: "9000"}
    larger = {EXECUTION_TIMEOUT_ENV: "14000"}
    for backend in (BACKEND_AGENTCORE, BACKEND_DOCKER, None):
        assert default_timeout_s("x", backend=backend) == (
            declared_execution_ceiling_s() + ARM_X_OVERHEAD_ALLOWANCE_S
        )
        assert default_timeout_s("x", larger, backend=backend) == 14000 + ARM_X_OVERHEAD_ALLOWANCE_S
    assert default_timeout_s("a", raised, backend=BACKEND_AGENTCORE) == 9000
    with pytest.raises(ValueError):
        default_timeout_s("q", backend=BACKEND_AGENTCORE)
    # The source words run-meta records.
    assert agent_timeout_source(None, BACKEND_AGENTCORE) == "default:agentcore"
    assert agent_timeout_source(None, BACKEND_DOCKER) == "default:docker"
    assert agent_timeout_source(None, None) == "default:docker"
    assert agent_timeout_source(7000, BACKEND_AGENTCORE) == "--agent-timeout"


def test_exit_criteria_backend_aware_agent_arm_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # --- run-meta carries the two keys; a writer that names none leaves None ----------------------
    run_dir = tmp_path / "runs" / "meta"
    run_dir.mkdir(parents=True)
    _write_run_meta(
        run_dir,
        started_at=1.0,
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=("a",),
        timeouts={"a": 9000},
        deviations=[],
        agent_timeout_default_s=9000,
        agent_timeout_source="default:agentcore",
    )
    meta = json.loads((run_dir / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["agent_timeout_default_s"] == 9000
    assert meta["agent_timeout_source"] == "default:agentcore"
    bare = tmp_path / "runs" / "bare"
    bare.mkdir(parents=True)
    _write_run_meta(
        bare,
        started_at=1.0,
        task=SAMPLE_TASK,
        corpus=SAMPLE_CORPUS,
        gate=Gate(enabled=False),
        model=None,
        layout="mono",
        arms=("a",),
        timeouts={"a": 5400},
        deviations=[],
    )
    meta = json.loads((bare / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["agent_timeout_default_s"] is None and meta["agent_timeout_source"] is None

    # --- the agentcore path of `_run_task`: the agent arms' cap is 9,000 s by default ------------------
    verdict = PreflightVerdict(
        ok=True, checks={name: {"ok": True, "detail": "fine"} for name in preflight_module.CHECKS}
    )
    with pytest.raises(_Spent):
        _drive(tmp_path / "default", monkeypatch, verdict=verdict)
    meta = json.loads(
        (tmp_path / "default" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["backend"] == BACKEND_AGENTCORE
    assert meta["timeouts"]["a"] == 9000 and meta["timeouts"]["b"] == 9000
    assert meta["timeouts"]["x"] == default_timeout_s("x", backend=BACKEND_AGENTCORE)
    assert meta["agent_timeout_default_s"] == 9000
    assert meta["agent_timeout_source"] == "default:agentcore"
    assert meta["credential_horizon"]["demands"]["a"] == 9000, "the preflight reads the larger cap"

    # --- `--agent-timeout` wins, and the source says so -------------------------------------------------
    with pytest.raises(_Spent):
        _drive(tmp_path / "flag", monkeypatch, "--agent-timeout", "7000", verdict=verdict)
    meta = json.loads(
        (tmp_path / "flag" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8")
    )
    assert meta["timeouts"]["a"] == 7000 and meta["agent_timeout_source"] == "--agent-timeout"
    assert meta["agent_timeout_default_s"] == 9000, "the default is recorded beside the override"

    # --- the docs state both defaults with the measurement ------------------------------------------
    gotchas = (ROOT / "docs" / "gotchas.md").read_text(encoding="utf-8")
    paragraphs = [p for p in gotchas.split("\n\n") if "9,000 s" in p and "agentcore" in p]
    assert paragraphs, "docs/gotchas.md does not state the AgentCore agent-arm default"
    assert any(
        "5,400 s" in p and "1:29:59" in p for p in paragraphs
    ), "the measurement beside both defaults"
    assert abx_benchmark.DEFAULT_AGENT_TIMEOUT_SOURCE_DOCKER == "default:docker"

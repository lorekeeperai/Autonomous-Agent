"""The model-id probe on
both launch paths - the harness's arm-X preflight (`_run_task`, the client factory on `args`, the
`model_probe` and `role_settings` run-meta keys) and the AgentCore orchestrator's `run` flow
(`bedrock_client_factory`, `HALT_PREFLIGHT`). Every client here is a fake; nothing reaches AWS.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import ROLE_MODEL_DEFAULTS, ROLE_TIERS
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.abx_harness import Trial
from autonomous_agent.harness.accounting import Metrics
from autonomous_agent.harness.arm_run import EXIT_OK, EXIT_PREFLIGHT, RUN_META_NAME, build_parser
from autonomous_agent.harness.task import Task
from extensions.agentcore import efs, orchestrator_server
from extensions.agentcore.constants import MAX_LIFETIME_ENV, STATE_FILE
from extensions.agentcore.runtime_app import FakeApp
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.harness.preflight_fakes import stub_pre_spend_probes

INVOCATION = "aa-20261107T110000-0123456789abcdef0123456789abcdef"
#: Every role defaults to the same model, so a probe that refuses one role of three sets
#: that role's model explicitly (`AA_MODEL_ARCHITECT_DESIGN`) to an id the fake does not list.
OPUS = "us.anthropic.claude-opus-5-5"
FABLE = "us.anthropic.claude-fable-5-2"  # the default model


class FakeBedrock:
    """One page of SYSTEM_DEFINED profiles, each `ACTIVE`; foundation models on request."""

    def __init__(self, active: list[str], models: list[str] | None = None) -> None:
        self.active = active
        self.models = models or []
        self.calls = 0

    def list_inference_profiles(self, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        return {
            "inferenceProfileSummaries": [
                {"inferenceProfileId": pid, "status": "ACTIVE"} for pid in self.active
            ]
        }

    def list_foundation_models(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "modelSummaries": [
                {"modelId": mid, "modelLifecycle": {"status": "ACTIVE"}} for mid in self.models
            ]
        }


def _clean_model_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nothing configured: every role resolves its `ROLE_MODEL_DEFAULTS` id."""
    for key in list(os.environ):
        if key.startswith("AA_") and ("MODEL" in key or key.startswith("AA_EFFORT")):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("LOREKEEPER_PYTHON", "/x")
    monkeypatch.setenv("AA_CONFIG", str(tmp_path / "absent.toml"))


def test_preflight_refuses_before_spend_and_records_run_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True, exist_ok=True)
    runs = tmp_path / "runs"
    monkeypatch.setattr(abx_benchmark, "corpus_root", lambda corpus: corpus_dir)
    monkeypatch.setattr(abx_benchmark, "RUNS_DIR", runs)
    monkeypatch.setattr(abx_benchmark, "other_mcp_servers", lambda project=None: {})
    register_sample_task(monkeypatch)
    stub_pre_spend_probes(monkeypatch)
    monkeypatch.setattr(abx_benchmark, "baseline_outcomes", lambda *a, **k: {})
    monkeypatch.delenv("AA_ARM_CACHE_BASELINE", raising=False)
    _clean_model_env(monkeypatch, tmp_path)
    spent: list[str] = []

    def fake_trial(task: Task, arm: str, trial: int, *args: object, **kwargs: object) -> Trial:
        spent.append(arm)
        row = Trial(task_id=task.id, arm=arm, trial=trial, status="ok")
        row.metrics = Metrics(wall_clock_s=1.0)
        return row

    monkeypatch.setattr(abx_benchmark, "run_trial", fake_trial)

    def drive(run_id: str, client: FakeBedrock) -> int:
        report = tmp_path / f"{run_id}.md"
        args = build_parser().parse_args(
            ["--tasks", SAMPLE_TASK.id, "--corpus", SAMPLE_TASK.corpus]
            + ["--arm", "x", "--layout", "mono", "--no-sandbox", "--skip-maven"]
            + ["--run-id", run_id, "--report", str(report)]
        )
        args.price_list_client = None
        args.bedrock_client = lambda: client
        return abx_benchmark._run_task(args, args.tasks[0], report)

    # The Architect's id is not listed: refused in three lines, nothing spent, no run-meta.
    monkeypatch.setenv("AA_MODEL_ARCHITECT_DESIGN", OPUS)
    partial = FakeBedrock([FABLE])
    capsys.readouterr()
    assert drive("refused", partial) == EXIT_PREFLIGHT
    err = capsys.readouterr().err
    assert "model probe: 1 role model id(s) do not resolve in" in err
    assert f"architect_design: {OPUS} (not an ACTIVE inference profile)" in err
    assert spent == []
    assert partial.calls == 1
    assert not (runs / "refused" / RUN_META_NAME).exists()
    monkeypatch.delenv("AA_MODEL_ARCHITECT_DESIGN")

    # Every default listed: the run proceeds and run-meta carries the probe and the role settings.
    full = FakeBedrock(list(ROLE_MODEL_DEFAULTS.values()))
    assert drive("resolved", full) == EXIT_OK
    assert spent == ["x"] and full.calls == 1
    meta = json.loads((runs / "resolved" / RUN_META_NAME).read_text(encoding="utf-8"))
    probe = meta["model_probe"]
    assert probe["ok"] is True and probe["resolved"] == dict(ROLE_MODEL_DEFAULTS)
    assert probe["missing"] == {}
    settings = meta["role_settings"]
    for role in ROLE_TIERS:
        assert {"model_id", "effort", "effort_note", "max_tokens"} <= set(settings[role]), role
        assert settings[role]["model_id"] == ROLE_MODEL_DEFAULTS[role]
    assert settings["business"]["effort"] == "medium"
    assert settings["architect_design"]["effort"] == "medium"
    assert settings["developer"]["effort"] == "medium"


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    """The orchestrator worker writes `process_environment_defaults` into `os.environ`
    (`AA_CORPUS_CACHE` at a `tmp_path`), which would leak into `test_agentcore_orchestrator.py` when this
    module runs first; the environment is restored after each test."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def test_orchestrator_preflight_refuses_an_unresolvable_default(tmp_path: Path) -> None:
    root = tmp_path / "aa"
    efs.ensure_layout(root)
    env = {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "no-such.toml"),
        MAX_LIFETIME_ENV: "28800",
        # The Architect's id is set explicitly, every default being the same model.
        "AA_MODEL_ARCHITECT_DESIGN": OPUS,
    }
    app = FakeApp()
    state = orchestrator_server.ServerState(
        app=app,
        root=root,
        env=env,
        config_root=tmp_path / "aa-config",
        config_admin_root=tmp_path / "aa-config-admin",
    )
    regions: list[str] = []
    client = FakeBedrock([FABLE])

    def factory(region: str) -> FakeBedrock:
        regions.append(region)
        return client

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("nothing past the preflight may run")

    orchestrator_server.register_handlers(
        state,
        run_pipeline=never,
        dispatcher_factory=never,
        roles_builder=never,
        grounded=never,
        bedrock_client_factory=factory,
    )
    answer = app.invoke(
        {"action": "run", "requirements": "x", "overrides": {}},
        type("Ctx", (), {"session_id": INVOCATION})(),
    )
    assert answer["status"] == "accepted"
    flow = state.flows[INVOCATION]
    assert flow.thread is not None
    flow.thread.join(timeout=15.0)
    assert not flow.thread.is_alive()
    doc = json.loads(
        (efs.invocation_dir(INVOCATION, root=root) / STATE_FILE).read_text(encoding="utf-8")
    )
    assert doc["state"] == "failed"
    assert doc["halt_reason"] == orchestrator_server.HALT_PREFLIGHT
    assert doc["detail"].startswith("model probe: 1 role model id(s) do not resolve in us-east-1")
    assert f"architect_design: {OPUS}" in doc["detail"]
    assert regions == ["us-east-1"] and client.calls == 1

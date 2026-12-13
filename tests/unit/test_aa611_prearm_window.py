"""The window before the arms start has spans; `role`/`settings` is written once per agent that
ran; `client abx --wait` shows its first line at once.

Spans: the gate's Maven baseline (`baseline_outcomes`), the arm-cache snapshot's description and
the multi-repository estate build each record a span.
Settings: `RoleSettingsRecorder` writes the event on an agent's first model call only, so a role
set built in every container yields one event per agent that ran.
Client: the client's default `out` flushes, so under `nohup` the invocation id is in the file at
once.
"""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import RoleModel
from autonomous_agent.harness import arm_run as abx_benchmark
from autonomous_agent.harness.activity_log import spans
from autonomous_agent.role_settings import RoleSettingsRecorder
from extensions.agentcore import client
from tests.harness.test_harness_activity_events import _drive, _harness_events, _steps

ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_orchestrator-abc123"


# --- spans before the arms ----------------------------------------------------------------------------


def test_the_pre_arm_window_is_covered_by_spans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = _drive(tmp_path, monkeypatch, maven=True)
    assert code == abx_benchmark.EXIT_OK, capsys.readouterr().err
    events = _harness_events(tmp_path)
    steps = _steps(events)
    first_arm = next(i for i, (step, _) in enumerate(steps) if step.startswith("arm."))
    before = steps[:first_arm]
    residue_end = before.index(("gate.m2_residue", "end"))
    assert before[residue_end + 1 :] == [
        ("gate.baseline", "start"),
        ("gate.baseline", "end"),
        ("cache.baseline", "start"),
        ("cache.baseline", "end"),
    ]
    assert not [s for s in spans(events) if s.kind == "open"], "nothing left open"


def test_a_baseline_that_cannot_build_closes_its_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("the baseline does not build")

    monkeypatch.setattr(abx_benchmark, "run_trial", lambda *a, **k: pytest.fail("no trial"))
    corpus_dir = tmp_path / "corpus"
    (corpus_dir / ".git").mkdir(parents=True)
    # `_drive` installs its own `baseline_outcomes`; patch after it has by wrapping `main`.
    real_main = abx_benchmark.main

    def main(argv: list[str]) -> int:
        monkeypatch.setattr(abx_benchmark, "baseline_outcomes", broken)
        return real_main(argv)

    monkeypatch.setattr(abx_benchmark, "main", main)
    code = _drive(tmp_path, monkeypatch, maven=True)
    assert code == abx_benchmark.EXIT_PREFLIGHT, capsys.readouterr().err
    events = _harness_events(tmp_path)
    assert ("gate.baseline", "end") in _steps(events)
    (end,) = [e for e in events if (e.step, e.phase) == ("gate.baseline", "end")]
    assert end.data == {"verdict": "RuntimeError"}


def test_a_dry_run_and_skip_maven_write_no_baseline_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _drive(tmp_path, monkeypatch) == abx_benchmark.EXIT_OK
    steps = _steps(_harness_events(tmp_path))
    assert ("gate.baseline", "start") not in steps
    assert ("cache.baseline", "start") in steps


# --- one settings event per agent that ran ------------------------------------------------------------


def _recorder(role: str, ledger: dict[str, Any]) -> RoleSettingsRecorder:
    model = RoleModel(id="a-model", max_tokens=1000, read_timeout=60)
    settings: Any = SimpleNamespace(child_context_clear_at=0, child_context_keep_turns=8)
    return RoleSettingsRecorder(role, ledger, model, settings)


def test_role_settings_is_written_once_per_agent_that_ran(tmp_path: Path) -> None:
    from autonomous_agent.ledger import read_trace

    run_dir = tmp_path / "runs" / "r1"
    run_dir.mkdir(parents=True)
    ledger: dict[str, Any] = {"run_id": "r1", "run_dir": str(run_dir)}
    # A container builds the whole role set and runs one agent of it.
    built = {
        role: _recorder(role, ledger) for role in ("business", "architect_design", "developer")
    }
    for _ in range(3):
        built["developer"]._before_model_call(SimpleNamespace())
    events = [e for e in read_trace(ledger) if e.get("node") == "role"]
    assert [(e["phase"], e["role"]) for e in events] == [("settings", "developer")]


# --- the client's first line --------------------------------------------------------------------------


class _CountingStream(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.flushed_after: list[str] = []

    def flush(self) -> None:
        self.flushed_after.append(self.getvalue())
        super().flush()


def test_the_clients_default_out_flushes_the_first_line(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = _CountingStream()
    monkeypatch.setattr("sys.stdout", stream)

    def invoker(payload: Any, *, session_id: str) -> dict[str, Any]:
        # The first line - the invocation id - is already flushed when the request is sent.
        assert stream.flushed_after and stream.flushed_after[0].strip() == session_id
        return {"invocation_id": session_id, "state": "completed"}

    code = client.main(
        ["status", "--invocation-id", _an_id(), "--runtime-arn", ARN], invoker=invoker
    )
    assert code == client.EXIT_OK
    lines = stream.getvalue().splitlines()
    assert lines[0] == _an_id()
    assert len(stream.flushed_after) >= 2, "every printed line is flushed"


def _an_id() -> str:
    return "aa-20261110T101500-0123456789abcdef0123456789abcdef"

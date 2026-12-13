"""An invocation's `env` overrides on the hosted backend reach the process environment the harness
reads.

`overrides.parse_overrides` validates the `env` section (prefix, refused names, string values) and
`to_json` echoes it into `state.json`; the in-process harness and pipeline read `os.environ` (and
the worker's `state.environ()` copy of it).

Both workers hold the validated variables in the process environment for the flow and put back
what was there when it ends; `state.json` names the keys (`env_applied`). The process environment is
one per process, so a flow that carries `env` is not started beside another live flow, and no flow is
started beside a live one that carries `env`: each is refused with the keys or the holder named.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.harness.arm_run import parse_tasks
from autonomous_agent.harness.task import TASKS
from extensions.agentcore import orchestrator_server
from extensions.agentcore.constants import STATE_COMPLETED
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    FakePipeline,
    _ctx,
    _env,
    _join,
    _passing_report,
    _process_environment_restored,  # noqa: F401 - the autouse fixture: the process environment put back
    _read_state,
    _server,
    _wait_until,
)

KEY = "AA_SYNTHETIC_SWITCH"
OTHER = "LOREKEEPER_SYNTHETIC_SWITCH"


@pytest.fixture(autouse=True)
def _sample_task_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


def _registered_task() -> str:
    for task_id in TASKS:
        try:
            parse_tasks(task_id)
        except Exception:  # noqa: BLE001, S112 - a retired id; the next one
            continue
        return task_id
    raise AssertionError("no registered task")


def _abx(app: Any, invocation_id: str, env: Mapping[str, str] | None = None) -> dict[str, Any]:
    overrides: dict[str, Any] = {"env": dict(env)} if env is not None else {}
    return app.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [_registered_task()],
            "corpus": SAMPLE_TASK.corpus,
            "overrides": overrides,
        },
        _ctx(invocation_id),
    )


def test_the_context_manager_sets_and_puts_back() -> None:
    target = {KEY: "before", "KEPT": "k"}
    with orchestrator_server.invocation_environment({KEY: "during", OTHER: "new"}, target):
        assert target == {KEY: "during", OTHER: "new", "KEPT": "k"}
    assert target == {KEY: "before", "KEPT": "k"}
    # Put back when the flow raises too; an empty section touches nothing.
    with (
        pytest.raises(RuntimeError),
        orchestrator_server.invocation_environment({KEY: "x"}, target),
    ):
        raise RuntimeError("the harness failed")
    assert target == {KEY: "before", "KEPT": "k"}
    with orchestrator_server.invocation_environment({}, target):
        assert target == {KEY: "before", "KEPT": "k"}


def test_an_abx_invocations_env_is_in_the_environment_the_harness_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(OTHER, "before")
    monkeypatch.delenv(KEY, raising=False)
    seen: dict[str, Any] = {}

    def ensure_corpus(corpus: Any, env: Mapping[str, str]) -> Path:
        seen["corpus"] = (env.get(KEY), env.get(OTHER))
        return tmp_path

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        seen["harness"] = (os.environ.get(KEY), os.environ.get(OTHER))
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task, ensure_corpus=ensure_corpus)
    assert _abx(app, INVOCATION_A, {KEY: "on", OTHER: "during"})["status"] == "accepted"
    _join(state, INVOCATION_A)
    assert seen["harness"] == ("on", "during")
    assert seen["corpus"] == ("on", "during")
    # For that invocation only: what was there before is there again.
    assert KEY not in os.environ and os.environ[OTHER] == "before"
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED
    assert doc["env_applied"] == sorted([KEY, OTHER])


def test_an_invocation_without_env_records_none_applied(tmp_path: Path) -> None:
    app, state, _ = _server(tmp_path, run_task=_passing_report)
    assert _abx(app, INVOCATION_A)["status"] == "accepted"
    _join(state, INVOCATION_A)
    assert _read_state(state.root, INVOCATION_A)["env_applied"] == []


def test_a_run_invocations_env_reaches_the_settings_the_pipeline_runs_under(
    tmp_path: Path,
) -> None:
    pipeline = FakePipeline(release_at_once=True)
    app, state, _ = _server(
        tmp_path, pipeline=pipeline, env=_env(tmp_path, AA_DEVELOPER_RETRIES="4")
    )
    overrides = {"env": {"AA_DEVELOPER_RETRIES": "7"}}
    app.invoke({"action": "run", "requirements": "x", "overrides": overrides}, _ctx(INVOCATION_A))
    _join(state, INVOCATION_A)
    assert pipeline.calls[0]["settings"].developer_retries == 7
    assert "AA_DEVELOPER_RETRIES" not in os.environ
    assert _read_state(state.root, INVOCATION_A)["env_applied"] == ["AA_DEVELOPER_RETRIES"]


def test_a_variable_the_section_may_not_carry_is_refused_by_name(tmp_path: Path) -> None:
    app, state, _ = _server(tmp_path, run_task=_passing_report)
    for key in ("PATH", "AWS_SECRET_ACCESS_KEY"):
        answer = _abx(app, INVOCATION_A, {key: "x"})
        assert answer.get("status") != "accepted"
        assert f"env.{key}" in str(answer)
    assert INVOCATION_A not in state.flows


def test_flows_do_not_see_each_others_env(tmp_path: Path) -> None:
    """One process environment: a flow carrying `env` and another live flow are never both started."""
    entered, release = threading.Event(), threading.Event()

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        entered.set()
        assert release.wait(15)
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task)
    try:
        # A live flow holds `env`: no other flow starts beside it, the holder named.
        assert _abx(app, INVOCATION_A, {KEY: "on"})["status"] == "accepted"
        _wait_until(entered.is_set)
        refused = _abx(app, INVOCATION_B)
        assert refused.get("status") != "accepted"
        assert INVOCATION_A in str(refused) and "env" in str(refused)
        assert INVOCATION_B not in state.flows
    finally:
        release.set()
    _join(state, INVOCATION_A)

    entered.clear()
    release.clear()
    app2, state2, _ = _server(tmp_path, run_task=run_task, root=tmp_path / "aa2")
    try:
        # A live flow without `env`: a second one may start, but not one that carries `env`.
        assert _abx(app2, INVOCATION_A)["status"] == "accepted"
        _wait_until(entered.is_set)
        refused = _abx(app2, INVOCATION_B, {KEY: "on"})
        assert refused.get("status") != "accepted"
        assert f"env.{KEY}" in str(refused) and INVOCATION_A in str(refused)
        assert KEY not in os.environ
    finally:
        release.set()
    _join(state2, INVOCATION_A)
    # The first has ended: the same request under a fresh id is taken.
    assert _abx(app2, INVOCATION_B, {KEY: "on"})["status"] == "accepted"
    _join(state2, INVOCATION_B)
    assert KEY not in os.environ

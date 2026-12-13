"""The
invocation state on the shared file system (`invocation_state.InvocationState` over
`invocations/<id>/state.json`) and the orchestrator runtime's server (`orchestrator_server`): `run`,
`abx`, `status`, `report`, `cancel`, `list`, `publish_config` and `list_runs`, every answer carrying the
invocation id, which is the session id the platform assigns.

Everything runs on `FakeApp`, a fake pipeline, a fake roles builder, a fake dispatcher and a fake
memory client: no SDK, no AWS, no docker, no Lorekeeper subprocess. The harness's `run_task` is
injected.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import TOOLCHAIN_ENV, Settings
from autonomous_agent.grounding.lorekeeper import server_environment
from autonomous_agent.harness.arm_cache import ARM_CACHE_BASELINE_ENV, describe_baseline
from autonomous_agent.harness.arm_store_probe import run_process
from autonomous_agent.harness.corpus import CORPUS_CACHE_ENV
from autonomous_agent.nodes.terminal import LEDGER_REPORT_WRITTEN, STATUS_DOCUMENT
from extensions.agentcore import efs, invocation_state, memory, orchestrator_server
from extensions.agentcore import overrides as overrides_module
from extensions.agentcore import preflight as preflight_module
from extensions.agentcore.constants import (
    LIFETIME_MARGIN_S,
    MAX_LIFETIME_ENV,
    MEMORY_ID_ENV,
    STATE_ACCEPTED,
    STATE_CANCELLED,
    STATE_COMPLETED,
    STATE_FAILED,
    STATE_FILE,
    STATE_PREFLIGHT,
    STATE_RUNNING,
    runtime_arn_env,
)
from extensions.agentcore.invocation_state import InvocationState
from extensions.agentcore.runtime_app import PING_HEALTHY, PING_HEALTHY_BUSY, FakeApp
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task

INVOCATION_A = "aa-20261025T180000-0123456789abcdef0123456789abcdef"
INVOCATION_B = "aa-20261025T180100-fedcba9876543210fedcba9876543210"
BUSINESS_ARN = "arn:aws:bedrock-agentcore:us-east-1:123456789012:runtime/aa_business-abc123"
WAIT_S = 15.0
#: The registered task an `abx` payload of these tests names, and the corpus it is written against.
TASK_ID = SAMPLE_TASK.id
CORPUS = SAMPLE_TASK.corpus


# -- helpers --------------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _sample_task(monkeypatch: pytest.MonkeyPatch) -> None:
    register_sample_task(monkeypatch)


@pytest.fixture(autouse=True)
def _process_environment_restored() -> Iterator[None]:
    """Both workers write `process_environment_defaults` into `os.environ`
    (`apply_process_defaults`, `setdefault`) the way `main()` does at process start, so every flow this
    module runs would otherwise leave `AA_CORPUS_CACHE` - and, with a snapshot, `AA_ARM_CACHE_BASELINE`
    - pointing at a `tmp_path` for the rest of the session. Every flow is joined inside its test, so the
    process environment is put back after each one."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def _ctx(session_id: str | None) -> Any:
    return SimpleNamespace(session_id=session_id) if session_id else SimpleNamespace()


def _env(tmp_path: Path, **extra: str) -> dict[str, str]:
    return {
        "LOREKEEPER_PYTHON": "/tmp/py",
        "AA_CONFIG": str(tmp_path / "no-such-autonomous_agent.toml"),
        "AA_AUTHORITY_MODEL": "a-model",
        "AA_IMPLEMENTER_MODEL": "i-model",
        MAX_LIFETIME_ENV: "28800",
        runtime_arn_env("business"): BUSINESS_ARN,
        **extra,
    }


def _wait_until(predicate: Callable[[], bool], *, timeout: float = WAIT_S) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


def _read_state(root: str | Path, invocation_id: str) -> dict[str, Any]:
    return json.loads(
        (efs.invocation_dir(invocation_id, root) / STATE_FILE).read_text(encoding="utf-8")
    )


def _states(doc: dict[str, Any]) -> list[str]:
    return [entry["state"] for entry in doc["history"]]


class FakePipeline:
    """`cli.run_pipeline`'s shape: records what it was handed, blocks until released, writes the
    report the way `run_report` does, and re-raises a cancellation like the real one."""

    def __init__(self, *, release_at_once: bool = False) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        if release_at_once:
            self.release.set()
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        seed: Any,
        roles: Any,
        settings: Settings,
        run_id: str,
        respond: Any,
        ledger: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        assert ledger is not None
        self.calls.append(
            {"seed": seed, "roles": roles, "settings": settings, "run_id": run_id, "ledger": ledger}
        )
        self.entered.set()
        while not self.release.is_set():
            await asyncio.sleep(0.01)
        run_dir = Path(ledger["run_dir"])
        (run_dir / STATUS_DOCUMENT).write_text("# Run report\n\ncompleted\n", encoding="utf-8")
        ledger[LEDGER_REPORT_WRITTEN] = True
        return ledger


class FakeDispatcher:
    def __init__(self, settings: Settings, ledger: dict[str, Any], **kwargs: Any) -> None:
        self.settings = settings
        self.ledger = ledger
        self.kwargs = kwargs
        self.sweeps = 0
        self.runtime = "agentcore"

    def sweep(self) -> list[str]:
        self.sweeps += 1
        return []


class FakeDispatcherFactory:
    def __init__(self) -> None:
        self.built: list[FakeDispatcher] = []

    def __call__(self, settings: Settings, ledger: dict[str, Any], **kwargs: Any) -> FakeDispatcher:
        dispatcher = FakeDispatcher(settings, ledger, **kwargs)
        self.built.append(dispatcher)
        return dispatcher


def _roles_builder(settings: Settings, **kwargs: Any) -> Any:
    return SimpleNamespace(dispatcher=kwargs.get("dispatcher"), kwargs=kwargs, settings=settings)


def _grounded(settings: Settings, use_tools: Callable[[list[Any]], None]) -> None:
    use_tools([])


class FakeMemoryClient:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    def create_event(self, **params: Any) -> dict[str, Any]:
        self.events.append(dict(params))
        return {"event": {"eventId": f"ev-{len(self.events)}"}}

    def get_event(self, **params: Any) -> dict[str, Any]:
        raise AssertionError("not called")

    def list_events(self, **params: Any) -> dict[str, Any]:
        return {
            "events": [
                {"eventId": f"ev-{i}", "payload": e["payload"]}
                for i, e in enumerate(self.events, start=1)
                if e["actorId"] == params["actorId"]
            ]
        }

    def retrieve_memory_records(self, **params: Any) -> dict[str, Any]:
        raise AssertionError("not called")


def _fake_ensure_corpus(corpus: Any, env: Mapping[str, str]) -> Path:
    """The `_server` default: the corpus is "present" under the environment's cache - the
    production default would `git clone` from GitHub."""
    root = Path(env[CORPUS_CACHE_ENV]) / corpus.name
    root.mkdir(parents=True, exist_ok=True)
    return root


class _ListingBedrock:
    """The model-id probe's fake - every id the flow resolves is listed ACTIVE
    (`_env`'s bare tier ids as foundation models, the role defaults as profiles), so no flow here
    reaches AWS and none is refused by the probe."""

    def list_inference_profiles(self, **kwargs: Any) -> dict[str, Any]:
        from autonomous_agent.config import ROLE_MODEL_DEFAULTS

        return {
            "inferenceProfileSummaries": [
                {"inferenceProfileId": pid, "status": "ACTIVE"}
                for pid in ROLE_MODEL_DEFAULTS.values()
            ]
        }

    def list_foundation_models(self, **kwargs: Any) -> dict[str, Any]:
        return {"modelSummaries": [{"modelId": mid} for mid in ("a-model", "i-model")]}


def _server(
    tmp_path: Path,
    *,
    pipeline: FakePipeline | None = None,
    env: dict[str, str] | None = None,
    run_task: Any = None,
    preflight: Any = None,
    memory_client: FakeMemoryClient | None = None,
    root: Path | None = None,
    ensure_corpus: Any = _fake_ensure_corpus,
) -> tuple[FakeApp, orchestrator_server.ServerState, FakeDispatcherFactory]:
    root = root or tmp_path / "aa"
    efs.ensure_layout(root)
    app = FakeApp()
    state = orchestrator_server.ServerState(
        app=app,
        root=root,
        env=env if env is not None else _env(tmp_path),
        config_root=tmp_path / "aa-config",
        config_admin_root=tmp_path / "aa-config-admin",
    )
    factory = FakeDispatcherFactory()
    orchestrator_server.register_handlers(
        state,
        run_pipeline=pipeline or FakePipeline(release_at_once=True),
        run_task=run_task,
        dispatcher_factory=factory,
        preflight=preflight,
        ensure_corpus=ensure_corpus,
        roles_builder=_roles_builder,
        grounded=_grounded,
        memory_client_factory=lambda region: memory_client or FakeMemoryClient(),
        bedrock_client_factory=lambda region: _ListingBedrock(),
    )
    return app, state, factory


def _join(state: orchestrator_server.ServerState, invocation_id: str) -> None:
    flow = state.flows[invocation_id]
    assert flow.thread is not None
    flow.thread.join(timeout=WAIT_S)
    assert not flow.thread.is_alive()


def test_server_state_reads_its_configuration_through_the_admin_mount() -> None:
    """The orchestrator mounts `aa-shared` and `aa-config-admin` only, so its own
    `settings.json` is read from `<admin root>/orchestrator/` - `config_root` defaults to the admin
    root, and both roots agree."""
    state = orchestrator_server.ServerState(app=FakeApp())
    assert str(state.config_root) == efs.CONFIG_ADMIN_ROOT
    assert str(state.config_admin_root) == efs.CONFIG_ADMIN_ROOT


# -- the state machine --------------------------------------------------------------------------------


def test_state_machine_and_atomic_writes(tmp_path: Path) -> None:
    root = tmp_path / "aa"
    ticks = iter(range(1000, 2000))
    state = InvocationState(INVOCATION_A, root=root, clock=lambda: float(next(ticks)))
    assert state.read() is None

    doc = state.start("run", {"requirements": "do it"})
    assert doc["state"] == STATE_ACCEPTED
    assert doc["kind"] == "run"
    assert doc["invocation_id"] == INVOCATION_A
    assert doc["started_at"] == 1000.0
    assert doc["updated_at"] == 1000.0
    assert doc["request"] == {"requirements": "do it"}

    # The illegal edges, refused before anything is written.
    for illegal in (STATE_RUNNING, STATE_COMPLETED, STATE_FAILED, STATE_CANCELLED, STATE_ACCEPTED):
        with pytest.raises(ValueError, match="accepted"):
            state.transition(illegal)
    with pytest.raises(ValueError, match="not a state"):
        state.transition("done")
    unchanged = state.read()
    assert unchanged is not None
    assert unchanged["updated_at"] == 1000.0

    doc = state.transition(STATE_PREFLIGHT)
    assert doc["state"] == STATE_PREFLIGHT
    assert doc["updated_at"] == 1001.0
    doc = state.transition(STATE_RUNNING, stage="business", run_id="run-1")
    assert (doc["state"], doc["stage"], doc["run_id"]) == (STATE_RUNNING, "business", "run-1")
    assert doc["updated_at"] == 1002.0

    # The launches mirror: live rows kept by session id, finished ones counted.
    launched = {"name": "s-1", "session_id": "s-1", "status": "launched", "kind": "role", "at": 1.0}
    state.record_launch(launched)
    state.record_launch({**launched, "name": "s-2", "session_id": "s-2"})
    doc = state.record_launch({**launched, "status": "exited", "exit_code": 0})
    assert [row["session_id"] for row in doc["launches"]["live"]] == ["s-2"]
    assert doc["launches"]["finished"] == 1
    assert doc["launches"]["total"] == 2
    assert doc["launches"]["by_status"] == {"exited": 1}

    doc = state.record_arm("x", state="ok", usage={"inputTokens": 10}, cost_usd=0.5)
    assert doc["arms"]["x"] == {"state": "ok", "usage": {"inputTokens": 10}, "cost_usd": 0.5}
    doc = state.record_settings_sources({"runs_dir": "orchestrator", "models.a.id": "image"})
    assert doc["settings_sources"]["runs_dir"] == "orchestrator"
    doc = state.record_observability(["/aws/bedrock-agentcore/runtimes/x"], 3)
    assert doc["log_groups"] == ["/aws/bedrock-agentcore/runtimes/x"]
    assert doc["span_count"] == 3

    doc = state.transition(STATE_COMPLETED, report_path=str(root / "runs" / "run-1" / "status.md"))
    assert doc["state"] == STATE_COMPLETED
    assert doc["report_path"].endswith("status.md")
    assert _states(doc) == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_RUNNING, STATE_COMPLETED]
    with pytest.raises(ValueError, match="completed"):
        state.transition(STATE_FAILED)

    # preflight -> failed is legal; a second invocation proves it and feeds list_all.
    other = InvocationState(INVOCATION_B, root=root, clock=lambda: 2000.0)
    other.start("abx", {"arm": "A+B"})
    other.transition(STATE_PREFLIGHT)
    doc = other.transition(STATE_FAILED, halt_reason="budget_over_lifetime")
    assert (doc["state"], doc["halt_reason"]) == (STATE_FAILED, "budget_over_lifetime")

    listed = InvocationState.list_all(root)
    assert [d["invocation_id"] for d in listed] == [INVOCATION_A, INVOCATION_B]
    assert [d["state"] for d in listed] == [STATE_COMPLETED, STATE_FAILED]

    leftovers = sorted(p.name for p in (root / "invocations").rglob("*") if p.is_file())
    assert leftovers == [STATE_FILE, STATE_FILE], leftovers
    assert not any(name.endswith(".tmp") for name in leftovers)
    # A state that was never started cannot transition.
    with pytest.raises(ValueError, match="start"):
        InvocationState("aa-never-started-0000000000000000000000000", root=root).transition(
            STATE_PREFLIGHT
        )


# -- run ----------------------------------------------------------------------------------------------


def test_run_answers_at_once_with_the_session_id_and_completes(tmp_path: Path) -> None:
    pipeline = FakePipeline()
    app, state, factory = _server(tmp_path, pipeline=pipeline)
    root = Path(state.root)

    answer = app.invoke(
        {"action": "run", "requirements": "Limit contacts per account", "overrides": {}},
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted"
    assert answer["invocation_id"] == INVOCATION_A
    assert answer["run_id"]
    assert not answer.get("error")

    assert pipeline.entered.wait(WAIT_S), "the pipeline never started"
    _wait_until(lambda: _read_state(root, INVOCATION_A)["state"] == STATE_RUNNING)
    doc = _read_state(root, INVOCATION_A)
    assert _states(doc) == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_RUNNING]
    assert doc["run_id"] == answer["run_id"]
    assert doc["stage"] == "business"
    assert app.ping_value() == PING_HEALTHY_BUSY
    assert orchestrator_server.ping_status(state) == PING_HEALTHY_BUSY

    # What the pipeline was handed: the EFS run, the orchestrator's forced settings, the dispatcher
    # built with the invocation id and the overrides, the seed referencing the invocation.
    call = pipeline.calls[0]
    settings = call["settings"]
    assert settings.agent_backend == "agentcore"
    assert settings.runs_dir == root / "runs"
    assert settings.maven_cache_dir == root / "m2"
    assert settings.contained_roles is True
    assert Path(call["ledger"]["run_dir"]) == root / "runs" / answer["run_id"]
    assert call["ledger"]["invocation_id"] == INVOCATION_A
    assert call["seed"].prompt == "Limit contacts per account"
    assert call["seed"].reference == INVOCATION_A
    assert factory.built[0].kwargs["invocation_id"] == INVOCATION_A
    assert call["roles"].dispatcher is factory.built[0]

    # A second run in the same session is refused while this one runs; a run without requirements too.
    busy = app.invoke(
        {"action": "run", "requirements": "again", "overrides": {}}, _ctx(INVOCATION_A)
    )
    assert busy["error"] and busy["status"] != "accepted" and busy["invocation_id"] == INVOCATION_A
    empty = app.invoke({"action": "run", "overrides": {}}, _ctx(INVOCATION_B))
    assert "requirements" in empty["error"] and empty["invocation_id"] == INVOCATION_B
    bad = app.invoke(
        {"action": "run", "requirements": "x", "overrides": {"settings": {"nope": 1}}},
        _ctx(INVOCATION_B),
    )
    assert "settings" in bad["error"] and "nope" in bad["error"]
    assert (efs.invocation_dir(INVOCATION_B, root) / STATE_FILE).exists() is False

    pipeline.release.set()
    _join(state, INVOCATION_A)
    doc = _read_state(root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED
    assert doc["report_path"] == str(root / "runs" / answer["run_id"] / STATUS_DOCUMENT)
    assert doc["halt_reason"] is None
    assert _states(doc) == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_RUNNING, STATE_COMPLETED]
    assert doc["arms"]["x"]["state"] == STATE_COMPLETED
    assert factory.built[0].sweeps == 1
    assert app.ping_value() == PING_HEALTHY
    assert app.active_tasks == []
    status = app.invoke({"action": "status"}, _ctx(INVOCATION_A))
    assert status["state"] == STATE_COMPLETED
    assert status["invocation_id"] == INVOCATION_A
    assert status["log_groups"] == ["/aws/bedrock-agentcore/runtimes/aa_business-abc123"]
    assert status["span_count"] >= 1


def test_budget_over_lifetime_is_refused_in_preflight(tmp_path: Path) -> None:
    pipeline = FakePipeline(release_at_once=True)
    env = _env(tmp_path, AA_EXECUTION_TIMEOUT="28800")
    env[MAX_LIFETIME_ENV] = "28800"
    app, state, factory = _server(tmp_path, pipeline=pipeline, env=env)

    answer = app.invoke({"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_A))
    assert answer["status"] == "accepted"
    _join(state, INVOCATION_A)
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == "budget_over_lifetime"
    assert _states(doc) == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_FAILED]
    assert str(28800 - LIFETIME_MARGIN_S) in doc["detail"]
    assert pipeline.calls == []
    assert factory.built == []
    assert app.ping_value() == PING_HEALTHY

    # The injected preflight callable covers the rest: a refusal names the check.
    refusing = _server(
        tmp_path,
        pipeline=FakePipeline(release_at_once=True),
        preflight=lambda **kw: SimpleNamespace(ok=False, refusal="efs: not writable"),
        root=tmp_path / "aa2",
    )
    app2, state2, _ = refusing
    app2.invoke({"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_B))
    _join(state2, INVOCATION_B)
    doc = _read_state(state2.root, INVOCATION_B)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == "preflight_refused"
    assert "efs: not writable" in doc["detail"]


def test_settings_merge_and_sources_recorded(tmp_path: Path) -> None:
    pipeline = FakePipeline(release_at_once=True)
    env = _env(tmp_path, AA_DEVELOPER_RETRIES="4")
    app, state, _ = _server(tmp_path, pipeline=pipeline, env=env)
    config_dir = Path(state.config_root) / "orchestrator"
    config_dir.mkdir(parents=True)
    (config_dir / "settings.json").write_text(
        json.dumps({"max_concurrent_developers": 3, "research_retries": 9}), encoding="utf-8"
    )
    overrides = {"settings": {"research_retries": 1, "execution_timeout_seconds": 1200}}

    app.invoke({"action": "run", "requirements": "x", "overrides": overrides}, _ctx(INVOCATION_A))
    _join(state, INVOCATION_A)
    settings = pipeline.calls[0]["settings"]
    assert settings.developer_retries == 4  # image (the environment)
    assert settings.max_concurrent_developers == 3  # the orchestrator's config
    assert settings.research_retries == 1  # overrides beat config
    assert settings.execution_timeout_seconds == 1200  # overrides
    doc = _read_state(state.root, INVOCATION_A)
    sources = doc["settings_sources"]
    assert sources["developer_retries"] == "image"
    assert sources["max_concurrent_developers"] == "config"
    assert sources["research_retries"] == "overrides"
    assert sources["execution_timeout_seconds"] == "overrides"
    for forced in (
        "agent_backend",
        "runs_dir",
        "artifacts_dir",
        "maven_cache_dir",
        "contained_roles",
    ):
        assert sources[forced] == "orchestrator", forced
    assert doc["state"] == STATE_COMPLETED
    assert doc["settings_layers"]["config"] == str(config_dir / "settings.json")


# -- abx ----------------------------------------------------------------------------------------------


def test_abx_calls_run_task_with_backend_agentcore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        calls.append({"args": args, "task": task, "report_path": report_path})
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# ABX smoke test\n\nPASS\n", encoding="utf-8")
        return 0

    app, state, _ = _server(tmp_path, run_task=run_task)
    answer = app.invoke(
        {
            "action": "abx",
            "arm": "A+B+X",
            # A payload's task id must be a registered one.
            "tasks": [TASK_ID],
            # The launch's project overlay names the default corpus.
            "overrides": {
                "harness": {"agent_timeout": 1200},
                "project": {"harness": {"corpus": CORPUS}},
            },
        },
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted"
    assert answer["invocation_id"] == INVOCATION_A
    assert answer["run_id"]
    _join(state, INVOCATION_A)

    assert len(calls) == 1
    args = calls[0]["args"]
    assert args.backend == "agentcore"
    assert args.arm == ("a", "b", "x")
    assert args.agent_timeout == 1200
    assert args.corpus == CORPUS, "no payload corpus, no harness.corpus - the configured default"
    assert args.runs_dir == Path(state.root) / "runs"
    assert args.run_id == answer["run_id"]
    assert calls[0]["task"].id == TASK_ID
    assert calls[0]["report_path"].is_relative_to(Path(state.root) / "reports")
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED
    assert doc["kind"] == "abx"
    assert doc["report_path"] == str(calls[0]["report_path"])
    assert set(doc["arms"]) == {"a", "b", "x"}
    assert _states(doc) == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_RUNNING, STATE_COMPLETED]
    assert app.ping_value() == PING_HEALTHY

    # A non-zero harness code is a failed flow naming the code; a bad arm or task is refused at once.
    app2, state2, _ = _server(tmp_path, run_task=lambda a, t, p: 2, root=tmp_path / "aa2")
    app2.invoke(
        {"action": "abx", "arm": "B", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(INVOCATION_B),
    )
    _join(state2, INVOCATION_B)
    doc = _read_state(state2.root, INVOCATION_B)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == "harness_exit_2"
    refused = app2.invoke(
        {"action": "abx", "arm": "Q", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx("aa-third-session-00000000000000000000000000"),
    )
    assert refused["error"] and refused["status"] != "accepted"
    refused = app2.invoke(
        {"action": "abx", "arm": "B", "tasks": ["no-such-task"], "corpus": CORPUS, "overrides": {}},
        _ctx("aa-third-session-00000000000000000000000000"),
    )
    assert "no-such-task" in refused["error"]
    # The default `run_task` is the benchmark's `run_task_for_agentcore`, resolved at call
    # time and never called from here: calling it runs the real harness, whose Lorekeeper health check
    # opens the store. Without the attribute the flow fails by name.
    from autonomous_agent.harness import arm_run as abx_benchmark

    assert orchestrator_server._default_run_task() is abx_benchmark.run_task_for_agentcore
    monkeypatch.delattr(abx_benchmark, "run_task_for_agentcore")
    with pytest.raises(orchestrator_server.HarnessUnavailable, match="run_task_for_agentcore"):
        orchestrator_server._default_run_task()
    app3, state3, _ = _server(tmp_path, root=tmp_path / "aa3")
    app3.invoke(
        {"action": "abx", "arm": "B", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(INVOCATION_B),
    )
    _join(state3, INVOCATION_B)
    doc = _read_state(state3.root, INVOCATION_B)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == "harness_unavailable"
    assert "run_task_for_agentcore" in doc["detail"]


def test_abx_arm_states_advance_and_report_is_partial_while_running(tmp_path: Path) -> None:
    """`client status` and `client report` follow a running flow. `start_abx` hands the harness
    `args.arm_observer` (`progress.ArmProgress` over this flow's state): a fake `run_task` calling it
    the way the per-arm job does moves `arms.x.state` to `running` (trial 1) while the flow runs, and
    `report` - from a server that did not start the flow - answers `partial: True` with the table,
    joined to the run's `trials.jsonl` once a row is there; after the harness exits the terminal write
    (`completed`) and the full report follow."""
    from autonomous_agent.harness.abx_harness import Trial, append_journal
    from autonomous_agent.harness.scoring import Score

    root = tmp_path / "aa"
    entered, release, journalled, release_again = (threading.Event() for _ in range(4))
    gate = "4 repositories; 4813 tests; 0 failing; 0 regressions"

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        observer = args.arm_observer
        observer("x", "running", trial=1)
        entered.set()
        assert release.wait(WAIT_S)
        run_dir = Path(args.runs_dir) / str(args.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        row = Trial(task_id=task.id, arm="x", trial=1, status="ok", score=Score(gate_summary=gate))
        append_journal(run_dir, row)
        observer("x", "ok", trial=1, gate=gate)
        journalled.set()
        assert release_again.wait(WAIT_S)
        return _passing_report(args, task, report_path)

    app1, state1, _ = _server(tmp_path, run_task=run_task, root=root)
    app2, _, _ = _server(tmp_path, root=root)
    started = app1.invoke(
        {
            "action": "abx",
            "arm": "B+X",
            "tasks": [TASK_ID],
            "corpus": CORPUS,
            "overrides": {},
        },
        _ctx(INVOCATION_A),
    )
    assert started["status"] == "accepted"
    assert entered.wait(WAIT_S)

    # status: arm X is `running` on trial 1 while the harness runs; the arm not started stays accepted.
    status = app2.invoke({"action": "status"}, _ctx(INVOCATION_A))
    assert status["state"] == STATE_RUNNING
    assert status["arms"]["x"] == {"state": "running", "trial": 1}
    assert status["arms"]["b"] == {"state": STATE_ACCEPTED}

    # report: partial, from the other server, the table before any row is journalled ...
    partial = app2.invoke({"action": "report"}, _ctx(INVOCATION_A))
    assert partial.get("error") is None, partial
    assert partial["partial"] is True
    assert partial["state"] == STATE_RUNNING
    assert partial["invocation_id"] == INVOCATION_A
    assert partial["run_id"] == started["run_id"]
    assert "| x | running | 1 | - | - |" in partial["report"], partial["report"]
    assert "| b | accepted | - | - | - |" in partial["report"]
    assert "no trial journalled yet" in partial["report"]

    # ... and joined to the journal's row once the trial is done and still inside the flow.
    release.set()
    assert journalled.wait(WAIT_S)
    status = app2.invoke({"action": "status"}, _ctx(INVOCATION_A))
    assert status["arms"]["x"] == {"state": "ok", "trial": 1, "gate": gate}
    joined = app2.invoke({"action": "report"}, _ctx(INVOCATION_A))
    assert joined["partial"] is True
    assert f"| x | ok | 1 | ok | {gate} |" in joined["report"], joined["report"]
    assert "no trial journalled yet" not in joined["report"]

    release_again.set()
    _join(state1, INVOCATION_A)
    doc = _read_state(root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED
    # The terminal write keeps the arm's own trial status (not `completed`, the flow's state);
    # an arm with no journalled row reads the flow's final state.
    assert doc["arms"]["x"]["state"] == "ok"
    assert doc["harness_exit_code"] == 0
    assert doc["arms"]["x"]["trial"] == 1 and doc["arms"]["x"]["gate"] == gate
    assert doc["arms"]["b"]["state"] == STATE_COMPLETED
    final = app2.invoke({"action": "report"}, _ctx(INVOCATION_A))
    assert final["report"] == "# ABX smoke test\n\nPASS\n"
    assert "partial" not in final and final["state"] == STATE_COMPLETED


# -- status, report, cancel, list ----------------------------------------------------------------------


def test_status_report_cancel_list_from_any_session(tmp_path: Path) -> None:
    root = tmp_path / "aa"
    blocking = FakePipeline()
    app1, state1, factory1 = _server(tmp_path, pipeline=blocking, root=root)
    app2, state2, _ = _server(tmp_path, pipeline=FakePipeline(release_at_once=True), root=root)

    started = app1.invoke(
        {"action": "run", "requirements": "slow", "overrides": {}}, _ctx(INVOCATION_A)
    )
    assert started["status"] == "accepted"
    assert blocking.entered.wait(WAIT_S)
    done = app2.invoke(
        {"action": "run", "requirements": "fast", "overrides": {}}, _ctx(INVOCATION_B)
    )
    assert done["status"] == "accepted"
    _join(state2, INVOCATION_B)

    # status: the second server knows nothing of A's flow and still answers from state.json.
    _wait_until(lambda: _read_state(root, INVOCATION_A)["state"] == STATE_RUNNING)
    status = app2.invoke({"action": "status"}, _ctx(INVOCATION_A))
    assert status["invocation_id"] == INVOCATION_A
    assert status["state"] == STATE_RUNNING
    assert status["stage"] == "business"
    assert status["launches"] == {"live": [], "finished": 0, "total": 0, "by_status": {}}
    unknown = app2.invoke({"action": "status"}, _ctx("aa-unknown-session-000000000000000000000000"))
    assert unknown["state"] == "unknown"
    assert unknown["invocation_id"] == "aa-unknown-session-000000000000000000000000"

    # report: B's report read by the server that did not run it.
    report = app1.invoke({"action": "report"}, _ctx(INVOCATION_B))
    assert report["invocation_id"] == INVOCATION_B
    assert report["report"] == "# Run report\n\ncompleted\n"
    assert report["report_path"].endswith(STATUS_DOCUMENT)
    not_yet = app1.invoke({"action": "report"}, _ctx(INVOCATION_A))
    assert not_yet["error"] and not_yet["invocation_id"] == INVOCATION_A

    # list: both, from either server.
    listed = app2.invoke({"action": "list"}, _ctx("aa-listing-session-000000000000000000000000"))
    assert [d["invocation_id"] for d in listed["invocations"]] == [INVOCATION_A, INVOCATION_B]
    assert listed["invocation_id"] == "aa-listing-session-000000000000000000000000"
    runs = app2.invoke({"action": "list_runs"}, _ctx(INVOCATION_B))
    assert set(runs["runs"]) >= {started["run_id"], done["run_id"]}

    # A payload id that differs from the session is refused; one that matches is accepted.
    mismatch = app1.invoke({"action": "status", "invocation_id": INVOCATION_B}, _ctx(INVOCATION_A))
    assert mismatch["error"] and mismatch["invocation_id"] == INVOCATION_A
    matching = app1.invoke({"action": "status", "invocation_id": INVOCATION_A}, _ctx(INVOCATION_A))
    assert matching["state"] == STATE_RUNNING
    # Without a session id in the context the payload's id is used; with neither it is refused.
    by_payload = app1.invoke({"action": "status", "invocation_id": INVOCATION_B}, _ctx(None))
    assert by_payload["state"] == STATE_COMPLETED
    neither = app1.invoke({"action": "status"}, _ctx(None))
    assert neither["error"] and neither["invocation_id"] is None
    unknown_action = app1.invoke({"action": "dance"}, _ctx(INVOCATION_A))
    assert "dance" in unknown_action["error"]

    # cancel: not from a session that does not hold the flow; from the one that does, it cancels.
    elsewhere = app2.invoke({"action": "cancel"}, _ctx(INVOCATION_A))
    assert elsewhere["error"] and elsewhere["state"] == STATE_RUNNING
    assert factory1.built[0].sweeps == 0
    cancelled = app1.invoke({"action": "cancel"}, _ctx(INVOCATION_A))
    assert cancelled["invocation_id"] == INVOCATION_A
    assert cancelled["state"] == STATE_CANCELLED
    _join(state1, INVOCATION_A)
    doc = _read_state(root, INVOCATION_A)
    assert doc["state"] == STATE_CANCELLED
    assert doc["halt_reason"] == "run_cancelled"
    assert _states(doc) == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_RUNNING, STATE_CANCELLED]
    assert factory1.built[0].sweeps >= 1
    assert app1.ping_value() == PING_HEALTHY
    again = app1.invoke({"action": "cancel"}, _ctx(INVOCATION_A))
    assert again["error"] and again["state"] == STATE_CANCELLED
    finished = app1.invoke(
        {"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_A)
    )
    assert finished["error"] and finished["status"] != "accepted"


# -- publish_config -----------------------------------------------------------------------------------


def test_publish_config_writes_atomically_and_answers_the_digest(tmp_path: Path) -> None:
    app, state, _ = _server(tmp_path)
    admin = Path(state.config_admin_root)
    files = {
        "settings.json": json.dumps({"max_concurrent_developers": 2}),
        "steering/notes.md": "# Notes\n\nkeep tests green\n",
    }
    answer = app.invoke(
        {"action": "publish_config", "type": "developer", "files": files}, _ctx(INVOCATION_A)
    )
    assert answer["invocation_id"] == INVOCATION_A
    assert not answer.get("error")
    assert answer["type"] == "developer"
    assert answer["files"] == 2
    target = admin / "developer"
    assert (target / "settings.json").read_text(encoding="utf-8") == files["settings.json"]
    assert (target / "steering" / "notes.md").read_text(encoding="utf-8") == files[
        "steering/notes.md"
    ]
    assert answer["digest"] == efs.config_digest(target)
    assert sorted(p.name for p in admin.iterdir()) == ["developer"], "a staging dir was left"

    # A second publish replaces the directory whole: the old file is gone, no leftovers.
    second = app.invoke(
        {"action": "publish_config", "type": "developer", "files": {"settings.json": "{}"}},
        _ctx(INVOCATION_A),
    )
    assert second["digest"] == efs.config_digest(target)
    assert not (target / "steering").exists()
    assert sorted(p.name for p in admin.iterdir()) == ["developer"]
    assert second["digest"] != answer["digest"]

    # Refusals: an unknown type, a path that leaves the directory, a non-text file, no files.
    for payload, word in (
        ({"type": "nope", "files": {"a": "b"}}, "nope"),
        ({"type": "arm", "files": {"../x": "b"}}, ".."),
        ({"type": "arm", "files": {"/etc/passwd": "b"}}, "absolute"),
        ({"type": "arm", "files": {"a": 1}}, "text"),
        ({"type": "arm", "files": {}}, "no files"),
        ({"type": "arm"}, "files"),
    ):
        refused = app.invoke({"action": "publish_config", **payload}, _ctx(INVOCATION_A))
        assert word in refused["error"], (payload, refused)
        assert refused["invocation_id"] == INVOCATION_A
    assert sorted(p.name for p in admin.iterdir()) == ["developer"]


# -- memory -------------------------------------------------------------------------------------------


def test_stage_events_to_memory_when_configured(tmp_path: Path) -> None:
    client = FakeMemoryClient()
    env = _env(tmp_path)
    env[MEMORY_ID_ENV] = "mem-0123456789"
    pipeline = FakePipeline(release_at_once=True)
    app, state, _ = _server(tmp_path, pipeline=pipeline, env=env, memory_client=client)

    app.invoke({"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_A))
    _join(state, INVOCATION_A)

    actor = memory.actor_id(INVOCATION_A, orchestrator_server.ORCHESTRATOR_LABEL)
    assert client.events, "no memory event was written"
    assert {e["actorId"] for e in client.events} == {actor}
    assert {e["memoryId"] for e in client.events} == {"mem-0123456789"}
    assert {e["sessionId"] for e in client.events} == {memory.memory_session_id(INVOCATION_A)}
    states = [e["payload"][0]["blob"]["state"] for e in client.events]
    assert states == [STATE_ACCEPTED, STATE_PREFLIGHT, STATE_RUNNING, STATE_COMPLETED]
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["memory"]["actor_id"] == actor
    assert doc["memory"]["events"] == 4

    # Without state.json, `status` summarises the memory instead of answering nothing.
    (efs.invocation_dir(INVOCATION_A, state.root) / STATE_FILE).unlink()
    status = app.invoke({"action": "status"}, _ctx(INVOCATION_A))
    assert status["state"] == "unknown"
    assert status["memory"]["events"] == 4
    assert status["memory"]["last_state"] == STATE_COMPLETED

    # Without the id, no client is built and nothing is written.
    quiet = FakeMemoryClient()
    app2, state2, _ = _server(
        tmp_path,
        pipeline=FakePipeline(release_at_once=True),
        memory_client=quiet,
        root=tmp_path / "aa2",
    )
    app2.invoke({"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_B))
    _join(state2, INVOCATION_B)
    assert quiet.events == []
    assert _read_state(state2.root, INVOCATION_B)["memory"] is None
    # The module reuses the shared state machine rather than redefining it.
    assert orchestrator_server.InvocationState is invocation_state.InvocationState


def _passing_report(args: Any, task: Any, report_path: Path) -> int:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("# ABX smoke test\n\nPASS\n", encoding="utf-8")
    return 0


def test_preflight_receives_the_readonly_root_and_the_admin_root(tmp_path: Path) -> None:
    """`check_config_mount` tests `config_root` for *absence*, so the orchestrator
    hands the preflight its read-only root (`readonly_config_root`, `/mnt/aa-config` in production)
    and the admin root - never `state.config_root`, which is the admin mount itself and would be
    refused ("/mnt/aa-config-admin is mounted on the orchestrator")."""
    assert (
        str(orchestrator_server.ServerState(app=FakeApp()).readonly_config_root) == efs.CONFIG_ROOT
    )
    seen: list[dict[str, Any]] = []

    def preflight(**facts: Any) -> Any:
        seen.append(facts)
        return SimpleNamespace(ok=True, refusal="")

    app, state, _ = _server(tmp_path, run_task=_passing_report, preflight=preflight)
    state.readonly_config_root = tmp_path / "aa-config-readonly"
    app.invoke(
        {"action": "abx", "arm": "B", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(INVOCATION_A),
    )
    _join(state, INVOCATION_A)
    app.invoke({"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_B))
    _join(state, INVOCATION_B)
    assert len(seen) == 2, [list(f) for f in seen]
    for facts in seen:
        assert Path(facts["config_root"]) == Path(state.readonly_config_root)
        assert Path(facts["config_root"]) != Path(state.config_root)
        assert Path(facts["admin_root"]) == Path(state.config_admin_root)
    assert _read_state(state.root, INVOCATION_A)["state"] != STATE_FAILED


def test_exit_criteria_preflight_on_the_live_orchestrator(tmp_path: Path) -> None:
    """The preflight on the live orchestrator, end to end."""
    env = {
        "LOREKEEPER_S3_KB_BUCKET": "kb",
        "AWS_REGION": "us-east-1",
        "OTEL_PROPAGATORS": "baggage,xray,tracecontext",
        "OTEL_PYTHON_ID_GENERATOR": "xray",
        "OTEL_TRACES_EXPORTER": "otlp",
        "ANTHROPIC_API_KEY": "never",
    }
    popen_calls: list[dict[str, Any]] = []

    def popen(argv: list[str], **kwargs: Any) -> Any:
        popen_calls.append({"argv": argv, **kwargs})
        return SimpleNamespace(pid=7)

    spawn = preflight_module.store_spawn(env, popen=popen)
    spawn(["srv"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    child = popen_calls[0]["env"]
    assert child == spawn.env == server_environment(env)
    assert not [k for k in child if k.startswith("OTEL_")]
    assert child["LOREKEEPER_S3_KB_BUCKET"] == "kb" and child["AWS_REGION"] == "us-east-1"
    assert "PATH" in child and "ANTHROPIC_API_KEY" not in child
    runner = preflight_module.store_runner_for(env)
    assert isinstance(runner, functools.partial) and runner.func is run_process
    assert not [k for k in runner.keywords["spawn"].env if k.startswith("OTEL_")]
    assert (
        str(orchestrator_server.ServerState(app=FakeApp()).readonly_config_root) == efs.CONFIG_ROOT
    )
    test_preflight_receives_the_readonly_root_and_the_admin_root(tmp_path)


def _abx_b(app: FakeApp, invocation_id: str) -> dict[str, Any]:
    return app.invoke(
        {"action": "abx", "arm": "B", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(invocation_id),
    )


def test_abx_ensures_the_corpus_on_the_shared_file_system(tmp_path: Path) -> None:
    """The `abx` action ensures the corpus under `<root>/corpora` - after the preflight, before the
    harness - with the cache named in the environment it hands down; without it the harness exits
    `EXIT_PREFLIGHT` on `corpus not found`."""
    order: list[str] = []
    seen: list[tuple[str, dict[str, str]]] = []

    def preflight(**facts: Any) -> Any:
        order.append("preflight")
        return SimpleNamespace(ok=True, refusal="")

    def ensure_corpus(corpus: Any, env: Mapping[str, str]) -> Path:
        order.append("corpus")
        seen.append((corpus.name, dict(env)))
        return Path(env[CORPUS_CACHE_ENV]) / corpus.name

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        order.append("run_task")
        return _passing_report(args, task, report_path)

    app, state, _ = _server(
        tmp_path, run_task=run_task, preflight=preflight, ensure_corpus=ensure_corpus
    )
    assert _abx_b(app, INVOCATION_A)["status"] == "accepted"
    _join(state, INVOCATION_A)
    assert order == ["preflight", "corpus", "run_task"]
    ((name, env),) = seen
    assert name == CORPUS
    assert env[CORPUS_CACHE_ENV] == str(Path(state.root) / "corpora")
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == orchestrator_server.STATE_COMPLETED
    assert doc["arms"]["b"]["state"] == orchestrator_server.STATE_COMPLETED


def test_abx_fails_when_the_corpus_cannot_be_ensured(tmp_path: Path) -> None:
    calls: list[str] = []

    def ensure_corpus(corpus: Any, env: Mapping[str, str]) -> Path:
        raise RuntimeError(
            "git clone --branch master https://example.invalid/x.git failed: no egress"
        )

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        calls.append("run_task")
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task, ensure_corpus=ensure_corpus)
    assert _abx_b(app, INVOCATION_A)["status"] == "accepted"
    _join(state, INVOCATION_A)
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_FAILED
    assert doc["halt_reason"] == "corpus_unavailable" == orchestrator_server.HALT_CORPUS
    assert "RuntimeError" in doc["detail"] and "no egress" in doc["detail"]
    assert doc["arms"]["b"]["state"] == STATE_FAILED
    assert _states(doc) == [
        STATE_ACCEPTED,
        STATE_PREFLIGHT,
        orchestrator_server.STATE_RUNNING,
        STATE_FAILED,
    ]
    assert calls == []
    assert app.ping_value() == PING_HEALTHY


def test_server_state_environ_defaults_the_corpus_cache(tmp_path: Path) -> None:
    root = tmp_path / "aa"
    state = orchestrator_server.ServerState(app=FakeApp(), root=root, env={"X": "1"})
    assert state.environ()[CORPUS_CACHE_ENV] == str(root / "corpora")
    assert state.environ()["X"] == "1"
    explicit = orchestrator_server.ServerState(
        app=FakeApp(), root=root, env={CORPUS_CACHE_ENV: "/elsewhere"}
    )
    assert explicit.environ()[CORPUS_CACHE_ENV] == "/elsewhere"
    assert orchestrator_server.process_environment_defaults(root) == {
        CORPUS_CACHE_ENV: str(root / "corpora")
    }
    # A Node corpus names its toolchain; the corpus cache is in both.
    assert orchestrator_server.process_environment_defaults(root, toolchain="node") == {
        CORPUS_CACHE_ENV: str(root / "corpora"),
        TOOLCHAIN_ENV: "node",
    }
    assert state.environ(toolchain="node")[TOOLCHAIN_ENV] == "node"
    assert TOOLCHAIN_ENV not in state.environ()
    assert efs.corpus_cache(efs.EFS_ROOT) == Path("/mnt/aa/corpora")
    assert efs.CORPORA_DIR == "corpora" and efs.CORPORA_DIR in efs.LAYOUT
    assert CORPUS_CACHE_ENV == "AA_CORPUS_CACHE"


def test_exit_criteria_corpus_on_the_shared_file_system(tmp_path: Path) -> None:
    """The corpus on the shared file system, end to end."""
    test_server_state_environ_defaults_the_corpus_cache(tmp_path / "defaults")
    test_abx_ensures_the_corpus_on_the_shared_file_system(tmp_path / "ensured")
    test_abx_fails_when_the_corpus_cannot_be_ensured(tmp_path / "refused")


# -- the Maven snapshot on EFS -------------------------------------------------------------------------


def _fake_snapshot(root: Path, *, files: tuple[str, ...] = ("a/b.jar", "a/b.pom")) -> str:
    """`<root>/m2/snapshot-<digest>/m2/repository/<files>` + `digest.txt`, `current` -> the snapshot;
    the digest is `describe_baseline`'s, so the layout is what `publish_m2_finish` writes.
    """
    partial = root / efs.M2_DIR / "staging"
    for name in files:
        target = partial / "m2" / "repository" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(name, encoding="utf-8")
    record = describe_baseline(partial)
    assert record is not None
    snapshot = efs.snapshot_dir(root, record.digest)
    partial.rename(snapshot)
    (snapshot / efs.DIGEST_FILE).write_text(record.digest + "\n", encoding="utf-8")
    current = root / efs.M2_DIR / efs.CURRENT_SNAPSHOT
    if current.is_symlink():
        current.unlink()
    current.symlink_to(snapshot.name)
    return record.digest


def test_process_environment_defaults_names_the_current_snapshot(tmp_path: Path) -> None:
    root = tmp_path / "aa"
    efs.ensure_layout(root)
    # The layout, spelled once.
    assert (efs.M2_DIR, efs.SNAPSHOT_PREFIX, efs.CURRENT_SNAPSHOT, efs.DIGEST_FILE) == (
        "m2",
        "snapshot-",
        "current",
        "digest.txt",
    )
    assert efs.M2_DIR in efs.LAYOUT
    assert efs.snapshot_dir(root, "ab" * 32) == root / "m2" / ("snapshot-" + "ab" * 32)
    assert efs.incoming_dir(root, "ab" * 32) == root / "m2" / ("incoming-" + "ab" * 32)
    with pytest.raises(ValueError):
        efs.snapshot_dir(root, "../escape")
    # Without a snapshot: nothing named, the line stays `cache baseline: unset`.
    assert efs.current_snapshot(root) is None
    assert orchestrator_server.process_environment_defaults(root) == {
        CORPUS_CACHE_ENV: str(root / "corpora")
    }
    assert (
        ARM_CACHE_BASELINE_ENV
        not in orchestrator_server.ServerState(app=FakeApp(), root=root, env={}).environ()
    )
    env = _env(tmp_path)
    merged, _layers = orchestrator_server.orchestrator_settings(
        env, overrides_module.Overrides(), root, "run-1", config_root=tmp_path / "aa-config"
    )
    assert merged.settings.maven_cache_dir == root / "m2"
    assert merged.sources["maven_cache_dir"] == "orchestrator"
    # A `current` that is not a snapshot: a dangling link, a link to a directory without a
    # repository - both are "no snapshot".
    current = root / "m2" / "current"
    current.symlink_to("snapshot-missing")
    assert efs.current_snapshot(root) is None
    current.unlink()
    (root / "m2" / "snapshot-empty").mkdir()
    current.symlink_to("snapshot-empty")
    assert efs.current_snapshot(root) is None
    assert ARM_CACHE_BASELINE_ENV not in orchestrator_server.process_environment_defaults(root)
    current.unlink()

    # With a snapshot: `AA_ARM_CACHE_BASELINE=<root>/m2/current`, the harness's `describe_baseline`
    # reads the snapshot through it (digest, Maven offline), and the orchestrator's own flows get
    # `maven_cache_dir=<current>/m2`.
    digest = _fake_snapshot(root)
    resolved = efs.current_snapshot(root)
    assert resolved == (root / "m2" / f"snapshot-{digest}").resolve()
    defaults = orchestrator_server.process_environment_defaults(root)
    assert defaults == {
        CORPUS_CACHE_ENV: str(root / "corpora"),
        ARM_CACHE_BASELINE_ENV: str(root / "m2" / "current"),
    }
    # A Node corpus reads no Maven snapshot - the published one is not named
    # for it, the toolchain is; Maven's shape is the default, byte for byte.
    assert orchestrator_server.process_environment_defaults(root, toolchain="node") == {
        CORPUS_CACHE_ENV: str(root / "corpora"),
        TOOLCHAIN_ENV: "node",
    }
    assert orchestrator_server.process_environment_defaults(root, toolchain="maven") == defaults
    record = describe_baseline(Path(defaults[ARM_CACHE_BASELINE_ENV]))
    assert record is not None and record.digest == digest and record.maven_offline is True
    assert orchestrator_server.ServerState(app=FakeApp(), root=root, env={"X": "1"}).environ()[
        ARM_CACHE_BASELINE_ENV
    ] == str(root / "m2" / "current")
    # An operator's explicit value wins, as the corpus cache's does.
    explicit = orchestrator_server.ServerState(
        app=FakeApp(), root=root, env={ARM_CACHE_BASELINE_ENV: "/elsewhere"}
    )
    assert explicit.environ()[ARM_CACHE_BASELINE_ENV] == "/elsewhere"
    merged, _layers = orchestrator_server.orchestrator_settings(
        env, overrides_module.Overrides(), root, "run-2", config_root=tmp_path / "aa-config"
    )
    assert merged.settings.maven_cache_dir == root / "m2" / "current" / "m2"
    assert merged.sources["maven_cache_dir"] == "orchestrator"
    assert (merged.settings.maven_cache_dir / "repository" / "a" / "b.jar").is_file()
    # Every other forced value is unaffected by the snapshot.
    assert merged.settings.agent_backend == "agentcore"
    assert merged.settings.runs_dir == root / "runs"


def test_abx_payload_expected_m2_digest_reaches_the_preflight(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    calls: list[Any] = []

    def preflight(**facts: Any) -> Any:
        seen.append(facts)
        return SimpleNamespace(ok=True, refusal="")

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        calls.append(args)
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task, preflight=preflight)
    digest = "ab" * 32
    answer = app.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [TASK_ID],
            "corpus": CORPUS,
            "overrides": {},
            "expected_m2_digest": digest,
        },
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted"
    _join(state, INVOCATION_A)
    assert len(seen) == 1 and seen[0]["expected_m2_digest"] == digest
    # The harness's own preflight inside the orchestrator checks the same digest.
    assert len(calls) == 1 and calls[0].expected_m2_digest == digest
    doc = _read_state(state.root, INVOCATION_A)
    assert doc["state"] == STATE_COMPLETED
    assert doc["request"]["expected_m2_digest"] == digest

    # Absent: the keyword travels as `None` (the check compares the snapshot with its digest.txt only).
    app.invoke(
        {"action": "abx", "arm": "B", "tasks": [TASK_ID], "corpus": CORPUS, "overrides": {}},
        _ctx(INVOCATION_B),
    )
    _join(state, INVOCATION_B)
    assert len(seen) == 2 and seen[1]["expected_m2_digest"] is None
    assert calls[1].expected_m2_digest is None

    # Not a string: refused before any flow starts.
    refused = app.invoke(
        {
            "action": "abx",
            "arm": "B",
            "tasks": [TASK_ID],
            "corpus": CORPUS,
            "overrides": {},
            "expected_m2_digest": 7,
        },
        _ctx("aa-third-session-00000000000000000000000000"),
    )
    assert refused["status"] != "accepted" and "expected_m2_digest" in refused["error"]
    assert len(seen) == 2


# -- the snapshot default per invocation ---------------------------------------------------------------


def test_exit_criteria_agentcore_snapshot_default_per_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every worker applies the process defaults first thing, so a snapshot published after the
    process started is seen by the next invocation.

    The platform starts the instance at deploy time, before `/mnt/aa/m2/current` exists; defaults
    written into `os.environ` once at process start would leave the in-process harness (which reads
    `os.environ`) printing `cache baseline: unset - Maven online` after a publish."""
    monkeypatch.delenv(ARM_CACHE_BASELINE_ENV, raising=False)
    seen: list[str | None] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        seen.append(os.environ.get(ARM_CACHE_BASELINE_ENV))
        return _passing_report(args, task, report_path)

    app, state, _ = _server(tmp_path, run_task=run_task)
    root = Path(state.root)
    assert efs.current_snapshot(root) is None
    # Without a snapshot the key stays unset: the line stays `cache baseline: unset - Maven online`.
    assert _abx_b(app, INVOCATION_A)["status"] == "accepted"
    _join(state, INVOCATION_A)
    assert seen == [None]
    assert ARM_CACHE_BASELINE_ENV not in os.environ
    assert _read_state(root, INVOCATION_A)["state"] == STATE_COMPLETED

    # The snapshot is published while the server process lives; nothing changes until a flow applies
    # the defaults, and the next invocation's harness sees `<root>/m2/current`.
    digest = _fake_snapshot(root)
    assert ARM_CACHE_BASELINE_ENV not in os.environ
    assert _abx_b(app, INVOCATION_B)["status"] == "accepted"
    _join(state, INVOCATION_B)
    assert seen == [None, str(root / "m2" / "current")]
    record = describe_baseline(Path(str(seen[1])))
    assert record is not None and record.digest == digest and record.maven_offline is True
    assert _read_state(root, INVOCATION_B)["state"] == STATE_COMPLETED

    # `apply_process_defaults` returns what it set: `{}` while every key is present, the absent keys
    # otherwise; a present value is never overwritten (an operator's explicit value wins).
    assert orchestrator_server.apply_process_defaults(root) == {}
    monkeypatch.setenv(ARM_CACHE_BASELINE_ENV, "/elsewhere")
    assert orchestrator_server.apply_process_defaults(root) == {}
    assert os.environ[ARM_CACHE_BASELINE_ENV] == "/elsewhere"
    monkeypatch.delenv(ARM_CACHE_BASELINE_ENV)
    assert orchestrator_server.apply_process_defaults(root) == {
        ARM_CACHE_BASELINE_ENV: str(root / "m2" / "current")
    }
    assert os.environ[ARM_CACHE_BASELINE_ENV] == str(root / "m2" / "current")
    assert os.environ[CORPUS_CACHE_ENV] == str(root / "corpora")

    # The `run` flow's worker applies them too, before the pipeline reads anything.
    monkeypatch.delenv(ARM_CACHE_BASELINE_ENV)

    class RecordingPipeline(FakePipeline):
        async def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            seen.append(os.environ.get(ARM_CACHE_BASELINE_ENV))
            return await super().__call__(*args, **kwargs)

    pipeline = RecordingPipeline(release_at_once=True)
    app2, state2, _ = _server(tmp_path, pipeline=pipeline, root=root)
    third = "aa-third-session-00000000000000000000000000"
    answer = app2.invoke(
        {"action": "run", "requirements": "Limit contacts per account", "overrides": {}},
        _ctx(third),
    )
    assert answer["status"] == "accepted"
    _join(state2, third)
    assert seen == [None, str(root / "m2" / "current"), str(root / "m2" / "current")]
    assert pipeline.calls[0]["settings"].maven_cache_dir == root / "m2" / "current" / "m2"
    assert _read_state(root, third)["state"] == STATE_COMPLETED

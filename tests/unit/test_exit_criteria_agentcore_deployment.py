"""End-to-end checks of the Amazon Bedrock AgentCore deployment (`extensions/agentcore`): eleven groups,
on fakes - no AWS, no docker, no network, no image build - but the one `live` test at the bottom, which
`pytest.ini` deselects and which deploys nothing.

The fakes are the ones the per-module suites drive (`tests/unit/test_agentcore_*.py`), imported rather
than restated.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autonomous_agent.config import (
    AGENT_BACKEND_ENV,
    AGENT_BACKENDS,
    BACKEND_AGENTCORE,
    BACKEND_DOCKER,
    DEFAULT_AGENT_BACKEND,
    Settings,
)
from autonomous_agent.contracts import TaskPlan
from autonomous_agent.dispatcher import (
    PHASE_EXITED,
    PHASE_LAUNCHED,
    PHASE_SWEPT,
    PHASE_TIMEOUT,
    ContainerDispatcher,
    ContainerFailed,
)
from autonomous_agent.graph import build_graph
from autonomous_agent.harness.arm_isolation import (
    CHANNEL_MEMORY_RECALL,
    CHANNELS,
    Reach,
    memory_recall_reaches,
)
from autonomous_agent.harness.arm_run import AGENTCORE_BACKEND_DEVIATION, RUN_META_NAME
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import dispatcher_for
from extensions.agentcore import agent_server
from extensions.agentcore import overrides as ov
from extensions.agentcore import schema as sc
from extensions.agentcore.builders_runtime import FORBIDDEN_ENV_KEYS
from extensions.agentcore.constants import (
    IMAGE_SIZE_LIMIT_BYTES,
    LIFETIME_MARGIN_S,
    MAX_LIFETIME_ENV,
    MAX_LIFETIME_S,
    MEMORY_ID_ENV,
    OTEL_ENV,
    RUNTIMES,
    SESSION_ID_MIN,
    SYNC_CAP_S,
    runtime_arn_env,
)
from extensions.agentcore.deploy_config import Lifecycle
from extensions.agentcore.deploy_state import DeploymentState
from extensions.agentcore.dispatcher import (
    LAUNCHES_FILE,
    AgentCoreDispatcher,
    session_id_for,
)
from extensions.agentcore.memory import (
    HANDLE_PREFIX,
    PHASE_RECALL,
    build_recall_tool,
    deviation_record,
    memory_sink,
)
from extensions.agentcore.observability import credential_free, launch_attributes
from extensions.agentcore.preflight import CHECKS, PreflightVerdict
from extensions.agentcore.runtime_app import PING_HEALTHY, PING_HEALTHY_BUSY, FakeApp
from tests.harness.launch_support import SAMPLE_TASK, register_sample_task
from tests.unit.test_agentcore_agent_server import (
    INVOCATION_ID,
    LAUNCH_ID,
    BlockingRunAgent,
    _clock,
    _layout,
    _run_payload,
)
from tests.unit.test_agentcore_agent_server import _join as _join_launch
from tests.unit.test_agentcore_backend_switch import (
    _module_level_extension_imports,
    _roles,
    _settings,
)
from tests.unit.test_agentcore_benchmark_backend import _drive, _Spent
from tests.unit.test_agentcore_builders_runtime import (
    _access_point_arns,
    _config,
    _create,
    _efs_statements,
    _policy_for,
)
from tests.unit.test_agentcore_deploy_commands import FakeAccount, Harness, _applied
from tests.unit.test_agentcore_dispatcher import (
    ARNS,
    FakeSession,
    FakeSessionClient,
    _container_events,
    _dispatcher,
    _rows,
)
from tests.unit.test_agentcore_images import BUILD_SH, CREDENTIAL_ENV, _dockerfile, _only, _read
from tests.unit.test_agentcore_memory import (
    INVOCATION,
    FakeMemoryClient,
    _ledger,
    _memory_events,
    _scope,
)
from tests.unit.test_agentcore_orchestrator import (
    INVOCATION_A,
    INVOCATION_B,
    FakePipeline,
    _ctx,
    _read_state,
    _server,
    _states,
    _wait_until,
)
from tests.unit.test_agentcore_orchestrator import _env as _orchestrator_env
from tests.unit.test_agentcore_orchestrator import _join as _join_flow
from tests.unit.test_agentcore_overrides import _base


def _joined(separator: str, *parts: str) -> str:
    """A fixture value assembled from parts, so that no literal has a credential's shape."""
    return separator.join(parts)


ROOT = Path(__file__).resolve().parents[2]
EXTENSION = ROOT / "extensions" / "agentcore"
DOCUMENTS = (
    "README.md",
    "docs/architecture.md",
    "docs/gotchas.md",
    "docs/operator-guide.md",
)
FEATURE_DATE = "25/10/2026"
EXAMPLE_SECRET_KEY = _joined("/", "wJalrXUtnFEMI", "K7MDENG", "bPxRfiCYEXAMPLEKEY")
EXAMPLE_ACCESS_KEY_ID = "AKIAIOSFODNN7EXAMPLE"
STORED_RESULT = "search_code: the order service owns refunds (hit 1 of 40)"


def _shape(graph: Any) -> tuple[set[str], set[tuple[str, str]], dict[str, str]]:
    return (
        set(graph.nodes),
        {(e.from_node.node_id, e.to_node.node_id) for e in graph.edges},
        {name: type(node.executor).__name__ for name, node in graph.nodes.items()},
    )


def extension_import_offenders(base: str) -> dict[str, Any]:
    """The modules under the checkout's `base` directory that import `extensions` at module level,
    with what each imports; run records and tests are not modules of the package."""
    return {
        str(path.relative_to(ROOT)): found
        for path in sorted((ROOT / base).rglob("*.py"))
        if not {"runs", "tests"} & set(path.relative_to(ROOT).parts)
        and (found := _module_level_extension_imports(path))
    }


def test_exit_criteria_agentcore_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    register_sample_task(monkeypatch)
    # (1) `AA_AGENT_BACKEND` defaults to `docker`; the default graph is the docker one
    #     (nodes, edges, executor classes); no module under `autonomous_agent/` imports
    #     `extensions` at module level - the one seam is a function-local import.
    assert DEFAULT_AGENT_BACKEND == BACKEND_DOCKER == "docker"
    assert AGENT_BACKENDS == (BACKEND_DOCKER, BACKEND_AGENTCORE)
    docker = _settings(tmp_path / "1", AA_IMPLEMENT_CODE="1", AA_FAN_OUT_DEVELOPERS="0")
    assert docker.agent_backend == BACKEND_DOCKER, "unset in the environment and the toml"
    agentcore = dataclasses.replace(docker, agent_backend=BACKEND_AGENTCORE)
    fake = SimpleNamespace(
        role_agent=lambda role: SimpleNamespace(contained=True, role=role),
        build_child=lambda s, **_: None,
        integration_agent=lambda: SimpleNamespace(contained=True, role="developer[integration]"),
    )
    assert _shape(build_graph(_roles(fake), new_run(docker, "d"), docker)) == _shape(
        build_graph(_roles(fake), new_run(agentcore, "a"), agentcore)
    )
    assert extension_import_offenders("autonomous_agent") == {}
    assert isinstance(dispatcher_for(docker, new_run(docker, "seam")), ContainerDispatcher)
    with pytest.raises(ValueError, match=AGENT_BACKEND_ENV):
        Settings.from_env({**os.environ, AGENT_BACKEND_ENV: "lambda", "LOREKEEPER_PYTHON": "/x"})

    # (2) The five Dockerfiles parse with the required `FROM`s, `USER agent`, `EXPOSE 8080`, a `CMD`
    #     under `opentelemetry-instrument`, no `ENTRYPOINT`, no credential `ENV`; `build.sh` names
    #     the five, the size limit and the smokes.
    from extensions.agentcore.constants import IMAGE_NAMES, PARENT_IMAGES, SERVER_COMMANDS

    for runtime in RUNTIMES:
        text, instructions = _dockerfile(runtime)
        assert instructions[0] == ("ARG", "AA_REGISTRY"), runtime
        assert (
            instructions[1][0] == "FROM"
            and instructions[1][1].split()[0] == "${AA_REGISTRY}/" + PARENT_IMAGES[runtime]
        )
        assert [a for h, a in instructions if h == "USER"][-1] == "agent", runtime
        assert ("EXPOSE", "8080") in instructions, runtime
        command = json.loads(_only(instructions, "CMD"))
        assert command == list(SERVER_COMMANDS[runtime]), runtime
        assert command[0].endswith("/opentelemetry-instrument"), runtime
        assert not any(h == "ENTRYPOINT" for h, _ in instructions), runtime
        assert not any(h == "ENV" and CREDENTIAL_ENV.search(a) for h, a in instructions), runtime
    build = _read(BUILD_SH)
    assert all(IMAGE_NAMES[r] in build and PARENT_IMAGES[r] in build for r in RUNTIMES)
    assert str(IMAGE_SIZE_LIMIT_BYTES) in build and IMAGE_SIZE_LIMIT_BYTES == 2_000_000_000
    for smoke in ("/ping", '"Healthy"', "arm_store_probe --smoke-image", "java -version", "mvn -v"):
        assert smoke in build, smoke

    # (3) The builders produce, for every runtime, the IAM/VPC/filesystem/lifecycle properties;
    #     `apply`/`update`/`rollback`/`destroy` over a fake account are idempotent.
    access_points = _access_point_arns()
    for runtime in RUNTIMES:
        policy = _policy_for(runtime)
        shared = _efs_statements(policy, access_points["aa-shared"])
        assert shared and all(
            {"elasticfilesystem:ClientMount", "elasticfilesystem:ClientWrite"}
            <= set(s["Action"] if isinstance(s["Action"], list) else [s["Action"]])
            for s in shared
        ), runtime
        config_statements = _efs_statements(policy, access_points[f"aa-config-{runtime}"])
        if runtime == "orchestrator":
            # Two mounts - the shared tree and the admin view, not its own reader.
            assert config_statements == [] and _efs_statements(
                policy, access_points["aa-config-admin"]
            )
        else:
            assert config_statements, runtime
        for statement in config_statements:
            actions = (
                statement["Action"]
                if isinstance(statement["Action"], list)
                else [statement["Action"]]
            )
            assert "elasticfilesystem:ClientMount" in actions, runtime
            assert "elasticfilesystem:ClientWrite" not in actions, (runtime, "read-only config")
        params = _create(runtime)
        assert params["networkConfiguration"]["networkMode"] == "VPC"
        assert params["protocolConfiguration"] == {"serverProtocol": "HTTP"}
        assert len(params["filesystemConfigurations"]) == 2, "two per runtime (AA-337)"
        assert params["lifecycleConfiguration"]["maxLifetime"] <= MAX_LIFETIME_S == 28_800
        assert len(params["clientToken"]) >= SESSION_ID_MIN
        assert not FORBIDDEN_ENV_KEYS & set(params["environmentVariables"]), runtime
        assert params["environmentVariables"][AGENT_BACKEND_ENV] == BACKEND_AGENTCORE
    with pytest.raises(ValueError, match="maxLifetime"):
        _create(
            "business",
            config=dataclasses.replace(
                _config(),
                lifecycle=Lifecycle(idle_timeout_s=900, max_lifetime_s=MAX_LIFETIME_S + 1),
            ),
        )
    account = FakeAccount()
    harness = Harness(account, tmp_path / "3")
    state = DeploymentState.empty()
    harness.deployer(state).apply()
    assert len(account.calls("agentcore_control", "create_agent_runtime")) == 5
    account.log.clear()
    harness.deployer(state).apply()
    assert not [
        c for c in account.log if c.op.startswith(("create_", "update_agent"))
    ], "a fixed point"
    account, harness, deployer = _applied(tmp_path / "3b")
    deployer.update(["developer"])
    assert len(account.calls("agentcore_control", "update_agent_runtime")) == 1
    assert deployer.state.get("runtimes", "developer")["previous_version"] == "1"
    account.log.clear()
    deployer.rollback("developer", "1")
    repoints = account.calls("agentcore_control", "update_agent_runtime_endpoint")
    assert [c.kwargs["agentRuntimeVersion"] for c in repoints] == ["1"]
    assert not account.calls("builder") and not account.calls("pusher")
    with pytest.raises(Exception, match="runs/"):
        _applied(tmp_path / "3c", runs=["run-1"])[2].destroy()
    deployer.destroy(delete_data=True)
    assert deployer.state.is_empty and DeploymentState.load(harness.state_path).is_empty
    for text in harness.lines:
        assert EXAMPLE_SECRET_KEY not in text

    # (4) The agent server accepts a launch at once, reports `HealthyBusy`, refuses a path outside
    #     `/mnt/aa/runs/` and a second launch.
    monkeypatch.delenv(MEMORY_ID_ENV, raising=False)
    root, agent_dir, workspace, shared_dir = _layout(tmp_path / "4")
    worker = BlockingRunAgent(ok=True)
    server = agent_server.ServerState(app=FakeApp())
    # The image ships `/workspace` as a link the server re-points at the launch's
    # workspace; the stand-in here is that link on a temporary directory.
    link_target = tmp_path / "4-image" / "home" / "agent" / "workspace"
    link_target.mkdir(parents=True)
    container_workspace = tmp_path / "4-image" / "workspace"
    container_workspace.symlink_to(link_target)

    def attempt(payload: dict[str, Any]) -> dict[str, Any]:
        return agent_server.handle_invocation(
            payload,
            None,
            state=server,
            run_agent=worker,
            root=root,
            clock=_clock(),
            container_workspace=container_workspace,
        )

    outside = attempt(_run_payload(root / "corpora" / "x", workspace, shared_dir))
    assert outside["accepted"] is False and outside["reason"] == "path"
    assert worker.calls == [] and agent_server.ping_status(server) == PING_HEALTHY
    # Only a Developer-family launch is linked; this one is the test preflight.
    accepted = attempt(
        _run_payload(
            agent_dir,
            workspace,
            shared_dir,
            kind="preflight",
            role="developer",
            label="developer[test_preflight]",
        )
    )
    assert accepted == {"accepted": True, "launch": LAUNCH_ID, "invocation_id": INVOCATION_ID}
    assert os.path.samefile(container_workspace, workspace), "AA-342: /workspace is the workspace"
    assert worker.entered.wait(20)
    assert agent_server.ping_status(server) == PING_HEALTHY_BUSY
    second = attempt(_run_payload(agent_dir, workspace, shared_dir, launch_id="another"))
    assert second == {"accepted": False, "reason": "busy", "launch": LAUNCH_ID}
    worker.release.set()
    _join_launch(server)
    assert agent_server.ping_status(server) == PING_HEALTHY
    assert agent_server.handle_invocation({"action": "status"}, None, state=server) == {
        "state": "finished",
        "exit_code": 0,
        "launch": LAUNCH_ID,
    }
    assert len(worker.calls) == 1, "one session = one launch"

    # (5) The dispatcher over a fake session client writes `launches.jsonl` and `container` events
    #     with `backend`, `session_id` and `runtime_arn`; ids >= 33 chars; caps; timeout -> stop; sweep.
    client = FakeSessionClient(lambda sid, payload: FakeSession(delay=0.05))
    dispatcher, ledger = _dispatcher(
        tmp_path / "5", client, _settings(tmp_path / "5", AA_MAX_CONCURRENT_DEVELOPERS="2")
    )
    assert isinstance(dispatcher, AgentCoreDispatcher) and isinstance(
        dispatcher, ContainerDispatcher
    )

    async def three() -> None:
        results = await asyncio.gather(
            *(dispatcher.build_child(s).invoke_async(f"build {s}") for s in ("S-1", "S-2", "S-3"))
        )
        assert all(isinstance(r.structured_output, TaskPlan) for r in results)

    asyncio.run(three())
    assert client.max_live == 2 and len(client.runs()) == 3
    rows = _rows(ledger)
    assert [r["status"] for r in rows].count(PHASE_LAUNCHED) == 3
    assert [r["status"] for r in rows].count(PHASE_EXITED) == 3
    for row in rows:
        assert row["backend"] == BACKEND_AGENTCORE and row["runtime_arn"] == ARNS["developer"]
        assert len(row["session_id"]) >= SESSION_ID_MIN and row["session_id"] == row["name"]
    events = [e for e in _container_events(ledger) if e["phase"] in (PHASE_LAUNCHED, PHASE_EXITED)]
    assert len(events) == 6 and all(
        e["backend"] == BACKEND_AGENTCORE and e["session_id"] and e["runtime_arn"] for e in events
    )
    assert (Path(ledger["run_dir"]) / LAUNCHES_FILE).is_file()
    assert not (Path(ledger["run_dir"]) / "containers.jsonl").exists()
    assert len(session_id_for("r", "child", "S-1", 1)) >= SESSION_ID_MIN
    hanging = FakeSessionClient(lambda sid, payload: FakeSession(hang=True))
    slow, slow_ledger = _dispatcher(
        tmp_path / "5t", hanging, _settings(tmp_path / "5t", AA_AGENT_TIMEOUT_S="1")
    )
    with pytest.raises(ContainerFailed, match="timeout"):
        asyncio.run(slow.role_agent("architect_design").invoke_async("design"))
    assert hanging.stops == [(ARNS["architect"], hanging.runs()[0][1], "live")]
    assert _rows(slow_ledger)[-1]["status"] == PHASE_TIMEOUT
    orphan = session_id_for("run-1", "child", "S-7", 1)
    row = {**rows[0], "name": orphan, "session_id": orphan, "runtime_arn": ARNS["developer"]}
    with (Path(ledger["run_dir"]) / LAUNCHES_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    assert dispatcher.sweep() == [orphan] and client.stops == [(ARNS["developer"], orphan, "live")]
    assert _rows(ledger)[-1]["status"] == PHASE_SWEPT and dispatcher.sweep() == []

    # (6) The orchestrator answers `run`/`abx`/`status`/`report`/`cancel`/`list` with the
    #     `invocation_id`, moves `state.json` through its states and refuses a budget above `maxLifetime`.
    pipeline = FakePipeline()
    app, flows, factory = _server(tmp_path / "6", pipeline=pipeline)
    started = app.invoke(
        {"action": "run", "requirements": "Limit contacts per account", "overrides": {}},
        _ctx(INVOCATION_A),
    )
    assert started["status"] == "accepted" and started["invocation_id"] == INVOCATION_A
    assert pipeline.entered.wait(15)
    _wait_until(lambda: _read_state(Path(flows.root), INVOCATION_A)["state"] == "running")
    assert _states(_read_state(Path(flows.root), INVOCATION_A)) == [
        "accepted",
        "preflight",
        "running",
    ]
    assert app.ping_value() == PING_HEALTHY_BUSY
    status = app.invoke({"action": "status"}, _ctx(INVOCATION_A))
    assert status["state"] == "running" and status["invocation_id"] == INVOCATION_A
    assert status["stage"] == "business" and status["run_id"] == started["run_id"]
    listed = app.invoke({"action": "list"}, _ctx(INVOCATION_B))
    assert [d["invocation_id"] for d in listed["invocations"]] == [INVOCATION_A]
    assert listed["invocation_id"] == INVOCATION_B
    assert app.invoke({"action": "report"}, _ctx(INVOCATION_A))["error"], "no report while running"
    cancelled = app.invoke({"action": "cancel"}, _ctx(INVOCATION_A))
    assert cancelled["state"] == "cancelled" and cancelled["invocation_id"] == INVOCATION_A
    _join_flow(flows, INVOCATION_A)
    assert _states(_read_state(Path(flows.root), INVOCATION_A)) == [
        "accepted",
        "preflight",
        "running",
        "cancelled",
    ]
    assert factory.built[0].sweeps >= 1 and app.ping_value() == PING_HEALTHY
    pipeline.release.set()  # the next flow runs through at once
    done = app.invoke(
        {"action": "run", "requirements": "fast", "overrides": {}}, _ctx(INVOCATION_B)
    )
    assert done["status"] == "accepted"
    # The flow completes through the server that holds it; the fake pipeline writes the report.
    _join_flow(flows, INVOCATION_B)
    completed = _read_state(Path(flows.root), INVOCATION_B)
    assert completed["state"] == "completed" and completed["report_path"]
    report = app.invoke({"action": "report"}, _ctx(INVOCATION_B))
    assert report["report"].startswith("# Run report") and report["invocation_id"] == INVOCATION_B
    abx_calls: list[Any] = []

    def run_task(args: Any, task: Any, report_path: Path) -> int:
        abx_calls.append(args)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("# ABX smoke test\n\nPASS\n", encoding="utf-8")
        return 0

    app_abx, flows_abx, _ = _server(tmp_path / "6", run_task=run_task, root=tmp_path / "6" / "abx")
    answer = app_abx.invoke(
        # A payload's task id must be registered.
        {
            "action": "abx",
            "arm": "A+B+X",
            "tasks": [SAMPLE_TASK.id],
            "corpus": SAMPLE_TASK.corpus,
            "overrides": {},
        },
        _ctx(INVOCATION_A),
    )
    assert answer["status"] == "accepted" and answer["invocation_id"] == INVOCATION_A
    _join_flow(flows_abx, INVOCATION_A)
    assert abx_calls[0].backend == BACKEND_AGENTCORE and abx_calls[0].arm == ("a", "b", "x")
    abx_state = _read_state(Path(flows_abx.root), INVOCATION_A)
    assert abx_state["kind"] == "abx" and abx_state["state"] == "completed"
    assert set(abx_state["arms"]) == {"a", "b", "x"}
    over = _orchestrator_env(tmp_path / "6", AA_EXECUTION_TIMEOUT=str(MAX_LIFETIME_S))
    over[MAX_LIFETIME_ENV] = str(MAX_LIFETIME_S)
    app_over, flows_over, factory_over = _server(
        tmp_path / "6", pipeline=FakePipeline(release_at_once=True), env=over, root=tmp_path / "6o"
    )
    app_over.invoke({"action": "run", "requirements": "x", "overrides": {}}, _ctx(INVOCATION_A))
    _join_flow(flows_over, INVOCATION_A)
    refused = _read_state(Path(flows_over.root), INVOCATION_A)
    assert refused["state"] == "failed" and refused["halt_reason"] == "budget_over_lifetime"
    assert str(MAX_LIFETIME_S - LIFETIME_MARGIN_S) in refused["detail"]
    assert factory_over.built == [], "refused before any dispatcher existed"
    assert SYNC_CAP_S == 900, "the synchronous cap never binds: every answer is immediate"

    # (7) Overrides precedence (image < config < overrides, every key sourced) and the committed schema.
    base = _base()
    merged = ov.merge_settings(
        base,
        {"segment_batch": 5, "max_concurrent_developers": 4},
        ov.parse_overrides({"settings": {"segment_batch": 7}}),
    )
    assert merged.settings.segment_batch == 7 and merged.sources["segment_batch"] == "overrides"
    assert merged.settings.max_concurrent_developers == 4
    assert merged.sources["max_concurrent_developers"] == "config"
    assert merged.sources["execution_timeout_seconds"] == "image"
    with pytest.raises(ValueError, match="nope"):
        ov.parse_overrides({"settings": {"nope": 1}})
    committed = (EXTENSION / "overrides.schema.json").read_text(encoding="utf-8")
    # The committed file is the project file's: no operator file and no registered overlay.
    generated = sc.generate(sc.project_file_parser())
    assert json.loads(committed) == generated and committed == sc.render(generated)
    assert set(generated["properties"]) == set(ov.SECTIONS)

    # (8) Memory hooks store and recall within the invocation; a cross-invocation recall is a recorded
    #     deviation and an audit hit.
    memory_client = FakeMemoryClient(
        records=[
            {
                "memoryRecordId": "mem-1",
                "content": {"text": "the order service owns refunds"},
                "namespaces": [f"/aa/{INVOCATION}/business/semantic"],
            }
        ]
    )
    (tmp_path / "8").mkdir()
    memory_ledger = _ledger(tmp_path / "8")
    scope = _scope()
    handle = memory_sink(scope, memory_client, memory_ledger)("search_code", "t-1", STORED_RESULT)
    assert handle is not None and handle.startswith(HANDLE_PREFIX)
    recall = build_recall_tool(scope, memory_client, memory_ledger)
    assert recall(handle=handle) == STORED_RESULT
    assert "owns refunds" in recall(query="who owns refunds")
    assert memory_client.calls[-1][1]["namespacePath"] == f"/aa/{INVOCATION}"
    assert deviation_record(scope) is None
    wide = _scope(cross_invocation=True)
    build_recall_tool(wide, memory_client, memory_ledger)(query="who owns refunds")
    assert memory_client.calls[-1][1]["namespacePath"] == "/aa"
    deviation = deviation_record(wide)
    assert deviation is not None and "memory_cross_invocation" in json.dumps(deviation)
    assert all(
        e["invocation_id"] == INVOCATION for e in _memory_events(memory_ledger, PHASE_RECALL)
    )
    assert CHANNELS[CHANNEL_MEMORY_RECALL].contaminating is True
    foreign = "/aa/other-inv/architect_design/semantic"
    trace = tmp_path / "8" / "trace.jsonl"
    trace.write_text(
        "\n".join(
            json.dumps(
                {
                    "node": "memory",
                    "phase": PHASE_RECALL,
                    "role": "developer[S-3]",
                    "query": "refunds",
                    "handle": "",
                    "records": 1,
                    "namespaces": [namespace],
                    "invocation_id": INVOCATION,
                }
            )
            for namespace in (f"/aa/{INVOCATION}/business/semantic", foreign)
        )
        + "\n",
        encoding="utf-8",
    )
    assert memory_recall_reaches(trace, INVOCATION) == (Reach(CHANNEL_MEMORY_RECALL, foreign, 1),)

    # (9) `--backend agentcore` records the preflight keys plus `backend` and the deviation line.
    verdict = PreflightVerdict(
        ok=True, checks={name: {"ok": True, "detail": "fine"} for name in CHECKS}
    )
    with pytest.raises(_Spent):
        _drive(tmp_path / "9", monkeypatch, verdict=verdict)
    meta = json.loads((tmp_path / "9" / "runs" / "t" / RUN_META_NAME).read_text(encoding="utf-8"))
    assert meta["backend"] == BACKEND_AGENTCORE
    for key in (
        "imds",
        "inner_sandbox",
        "inner_sandbox_decision",
        "store_probe",
        "credential_horizon",
    ):
        assert key in meta, key
    assert meta["agentcore"]["ok"] is True and set(meta["agentcore"]["checks"]) == set(CHECKS)
    assert AGENTCORE_BACKEND_DEVIATION in meta["deviations"]
    assert (
        FEATURE_DATE in AGENTCORE_BACKEND_DEVIATION
        and "new generation" in AGENTCORE_BACKEND_DEVIATION
    )

    # (10) The OTel attributes carry no credential: a secret-shaped value is refused by key, the
    #      refusal never prints it, and the runtime's OTEL environment has no credential key.
    for secret in (EXAMPLE_SECRET_KEY, EXAMPLE_ACCESS_KEY_ID):
        with pytest.raises(ValueError, match="aa.task") as refusal:
            launch_attributes(
                invocation_id=INVOCATION_A,
                run_id="r",
                role="business",
                kind="business",
                task=secret,
            )
        assert secret not in str(refusal.value)
    attributes = launch_attributes(
        invocation_id=INVOCATION_A, run_id="r", role="developer[S-3]", kind="developer", story="S-3"
    )
    assert credential_free(attributes) == attributes
    assert all(k.startswith("aa.") and isinstance(v, str) for k, v in attributes.items())
    assert not any(CREDENTIAL_ENV.search(k) for k in OTEL_ENV)
    assert OTEL_ENV["AGENT_OBSERVABILITY_ENABLED"] == "true"

    # (11) The product documents name the feature and the switch.
    for document in DOCUMENTS:
        text = (ROOT / document).read_text(encoding="utf-8")
        assert "AgentCore" in text, document
        assert AGENT_BACKEND_ENV in text, document
    assert '-m "not live"' in (ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert runtime_arn_env("orchestrator") == "AA_AGENTCORE_RUNTIME_ARN_ORCHESTRATOR"


@pytest.mark.live
def test_live_orchestrator_status() -> None:
    """One `status` request to a deployed orchestrator: needs `AA_AGENTCORE_RUNTIME_ARN_ORCHESTRATOR`
    and AWS credentials in the environment; deploys nothing, starts no flow (a `status` on a fresh
    invocation id answers `unknown`). Deselected by `pytest.ini`; run with `-m live`."""
    boto3 = pytest.importorskip("boto3")
    runtime_arn = os.environ.get(runtime_arn_env("orchestrator"))
    if not runtime_arn:
        pytest.skip(f"{runtime_arn_env('orchestrator')} is not set")
    if boto3.Session().get_credentials() is None:
        pytest.skip("no AWS credentials in the environment")
    from extensions.agentcore.client import boto3_invoker, new_invocation_id, resolve_region

    invocation_id = new_invocation_id()
    invoke = boto3_invoker(runtime_arn, resolve_region(None, runtime_arn, os.environ))
    answer = invoke({"action": "status"}, session_id=invocation_id)
    assert answer["invocation_id"] == invocation_id
    assert answer["state"] == "unknown"


def guide_section(guide: Path, heading: str, following: str) -> str:
    """The text of `guide` from the line `heading` up to the next `following` heading."""
    text = guide.read_text(encoding="utf-8")
    start = text.index(heading)
    return text[start : text.index(following, start)]


def test_the_guide_says_how_to_invoke_each_arm_on_each_backend() -> None:
    # One section, the command for each arm on each backend with every
    # default, and where each arm's prompt comes from.
    guide = (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8")
    start = guide.index("## Invoking an arm: local or AgentCore")
    section = guide_section(
        ROOT / "docs" / "operator-guide.md",
        "## Invoking an arm: local or AgentCore",
        "## Project configuration file",
    )
    for command in (
        './.venv/bin/autonomous-agent run --prompt "',
        '.venv/bin/python -m extensions.agentcore.client run --requirements "',
    ):
        assert command in section, command
    # The commands that hand an arm a typed prompt lead the table - on a hyperspace of the store
    # and on a registered corpus; the section says what the option is, what it does not score,
    # what `--start-repo` is for and where an arm's configuration lives.
    for command in (
        '.venv/bin/python local_arm_run.py -B --hyperspace <id> --prompt "',
        '.venv/bin/python -m extensions.agentcore.client arm -B --hyperspace <id> --prompt "',
        '.venv/bin/python local_arm_run.py -B --corpus <name> --prompt "',
        '.venv/bin/python -m extensions.agentcore.client arm -B --corpus <name> --prompt "',
    ):
        assert command in section, command
        assert section.index(command) < section.index("autonomous-agent run --prompt")
    assert "no free-prompt option" not in section
    for phrase in (
        "--start-repo auto",
        "--start-repo <repo>",
        '--prompt "<your prompt>" --wait',
        "start repository:",
        "Nothing is scored against an expected set",
        "arm-<arms>-<stamp>",
        "--no-gate",
        "[harness.arms]",
        "[harness.arms.a]",
        "[harness.arms.b]",
        "[harness.arms.x]",
        "[harness.arms.sandbox]",
        "[harness.mcp]",
        "[harness.container]",
        "[harness.images]",
        "[models]",
        "prompts/*.md",
        "project_config show",
        "--origin",
    ):
        assert phrase in section, phrase
    assert "`aws_profile` of `autonomous_agent.toml`" in section
    assert "implement_code" in section
    # The section stands before the project-file reference.
    assert start < guide.index("## Project configuration file")


def test_the_guide_says_how_to_register_a_corpus_and_launch_on_it() -> None:
    # One section - the three commands in order, the several-hyperspace form
    # with its name, `publish-corpus`, the naming rule and the refusals.
    guide = (ROOT / "docs" / "operator-guide.md").read_text(encoding="utf-8")
    start = guide.index("## Registering a corpus from the store")
    assert guide.index("## Invoking an arm: local or AgentCore") < start
    section = guide[start : guide.index("## Project configuration file", start)]
    commands = (
        "./.venv/bin/autonomous-agent list-corpus",
        "./.venv/bin/autonomous-agent add-corpus --hyperspace <id>",
        '.venv/bin/python local_arm_run.py -B --corpus <that id> --prompt "<your prompt>"',
    )
    positions = [section.index(command) for command in commands]
    assert positions == sorted(positions), "list, add, launch - in that order"
    for phrase in (
        "./.venv/bin/autonomous-agent add-corpus --space <space id>",
        "./.venv/bin/autonomous-agent add-corpus everything --hyperspace Payments --hyperspace Logistics",
        "--corpus everything",
        "./.venv/bin/autonomous-agent publish-corpus <name>",
        "extensions.agentcore.client arm -B --corpus <that id>",
        "--url-base <https://host/org/>",
        "--layout mono",
        "A-Z a-z 0-9 . _ - @",
        "add-corpus <name> --hyperspace <id>",
        "--replace",
        "check-corpus <name>",
        "refresh-corpus <name>",
        "show-corpus <name>",
        "remove-corpus <name>",
        "corpus_registry_dir",
        "spend only when told",
        "no image is rebuilt",
        "verified k of n changed repositories",
    ):
        assert phrase in section, phrase
    launch = section[positions[2] : positions[2] + 200]
    assert "--start-repo" not in launch.split("`")[0], "the launch line carries no --start-repo"
    assert "add-corpora" not in section and "corpora.py" not in guide
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "Registering a corpus from the store" in readme
    assert "add-corpus --hyperspace <id>" in readme
    example = (ROOT / "autonomous_agent.example.toml").read_text(encoding="utf-8")
    assert '# corpus_registry_dir = "~/.config/autonomous-agent/corpora"' in example

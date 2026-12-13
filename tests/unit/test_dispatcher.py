"""`autonomous_agent/dispatcher.py` on
a fake runner: no docker is started anywhere in this file. The fake plays the container - it reads the
launch's `input/agent.json`, writes the artifact its kind expects into `output.json`, a few trace lines
and a `usage.json` - so what is under test is the host side: the argv, the caps, the timeout, the kill,
the sweep, `containers.jsonl`, the `container` events, the trace merge, the usage fold, the stand-in's
result, and the research broker.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import containers
from autonomous_agent import dispatcher as dispatcher_module
from autonomous_agent.activity import USAGE_KEY
from autonomous_agent.agent_protocol import (
    INPUT_DIR,
    KIND_CHILD,
    KIND_RESEARCHER,
    KIND_ROLE,
    RESEARCH_DIR,
    AgentOutput,
    AgentSpec,
    write_agent_output,
)
from autonomous_agent.config import INTEGRATION_LABEL, Settings
from autonomous_agent.containers import CONTAINER_AGENT_DIR
from autonomous_agent.contracts import Requirement, RequirementSet, TaskPlan
from autonomous_agent.dispatcher import (
    AGENTS_DIR,
    CONTAINER_NODE,
    CONTAINERS_FILE,
    PHASE_EXITED,
    PHASE_KILLED,
    PHASE_LAUNCHED,
    PHASE_SWEPT,
    PHASE_TIMEOUT,
    BudgetExhausted,
    ContainedAgent,
    ContainerDispatcher,
    ContainerFailed,
)
from autonomous_agent.grounding.research import RESEARCH_NODE, ResearchDigest
from autonomous_agent.grounding.research_dispatch import _researcher_usage
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.dev_pool import _child_usage, _plan_of
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task


def _fixture_value(*parts: str) -> str:
    """A fixed stand-in for a credential field, assembled so no literal has a secret's shape."""
    return "-".join(parts)


SECRET = _fixture_value("dispatcher", "secret", "4e5f6a")
CREDS = {
    "AWS_ACCESS_KEY_ID": "AKIADISPATCH",
    "AWS_SECRET_ACCESS_KEY": SECRET,
    "AWS_SESSION_TOKEN": "tok",
    "AWS_REGION": "us-east-1",
}


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a-model",
            "AA_IMPLEMENTER_MODEL": "i-model",
            **env,
        }
    )


def _requirement_set() -> RequirementSet:
    return RequirementSet(
        status="validated",
        blocked_reason=None,
        requirements=[
            Requirement(
                id="R1",
                statement="WHEN a booking is made THE system SHALL count it.",
                input="a booking",
                logic="the rule",
                measurable_output="a count",
                acceptance_criteria=["R1.1 the count grows"],
                existing_surfaces=[],
                assumption=None,
            )
        ],
        markdown="Planners need one count.",
        guidance=GUIDANCE,
    )


def _plan() -> TaskPlan:
    return TaskPlan(
        markdown="# Tasks",
        tasks=[task("T-1")],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        unfinished=[],
        deviations=[],
    )


def _artifact_for(spec: AgentSpec) -> AgentOutput:
    if spec.kind == KIND_RESEARCHER:
        digest = ResearchDigest(query="q", notes="found it", components=["svc::A.f"])
        return AgentOutput(ok=True, model="ResearchDigest", artifact=digest.model_dump(mode="json"))
    # The Developer family shares a role: the kind and the label tell the
    # preflight and the integration pass apart from a child or the whole-run Developer.
    if spec.kind == "preflight":
        from autonomous_agent.nodes.test_preflight import PreflightReport

        report = PreflightReport(command="mvn -B -fae test", tests_passed=3, tests_failed=0)
        return AgentOutput(
            ok=True, model="PreflightReport", artifact=report.model_dump(mode="json")
        )
    if spec.label == INTEGRATION_LABEL:
        from autonomous_agent.contracts import IntegrationReport

        built = IntegrationReport(
            build_ok=True, tests_passed=3, tests_failed=0, status_markdown="ok"
        )
        return AgentOutput(
            ok=True, model="IntegrationReport", artifact=built.model_dump(mode="json")
        )
    if spec.kind == KIND_CHILD or spec.role == "developer":
        return AgentOutput(ok=True, model="TaskPlan", artifact=_plan().model_dump(mode="json"))
    return AgentOutput(
        ok=True, model="RequirementSet", artifact=_requirement_set().model_dump(mode="json")
    )


def _agent_dir_of(argv: Sequence[str]) -> Path:
    for previous, token in itertools.pairwise(argv):
        if previous == "-v" and token.endswith(f":{CONTAINER_AGENT_DIR}"):
            return Path(token.rsplit(":", 1)[0])
    raise AssertionError("no /agent mount in argv")


class FakeProcess:
    """One container: sleeps `delay`, writes what the kind expects (or what `output` says), exits `rc`.
    `hang=True` waits to be killed."""

    def __init__(
        self,
        runner: FakeRunner,
        agent_dir: Path,
        *,
        rc: int = 0,
        delay: float = 0.0,
        output: AgentOutput | None | str = "auto",
        trace: Sequence[dict[str, Any]] = (),
        usage: dict[str, Any] | None = None,
        hang: bool = False,
    ) -> None:
        self.runner = runner
        self.agent_dir = agent_dir
        self.rc = rc
        self.delay = delay
        self.output = output
        self.trace = list(trace)
        self.usage = usage
        self.hang = hang
        self.killed = asyncio.Event()

    async def wait(self) -> tuple[int, str]:
        self.runner.live += 1
        self.runner.max_live = max(self.runner.max_live, self.runner.live)
        try:
            if self.trace:
                with (self.agent_dir / "trace.jsonl").open("a", encoding="utf-8") as fh:
                    for event in self.trace:
                        fh.write(json.dumps(event) + "\n")
            if self.hang:
                await self.killed.wait()
                return 137, "killed"
            await asyncio.sleep(self.delay)
            if self.usage is not None:
                (self.agent_dir / "usage.json").write_text(json.dumps(self.usage))
            if self.output == "auto":
                spec = AgentSpec.from_json(
                    json.loads((self.agent_dir / INPUT_DIR / "agent.json").read_text())
                )
                write_agent_output(self.agent_dir, _artifact_for(spec))
            elif isinstance(self.output, AgentOutput):
                write_agent_output(self.agent_dir, self.output)
            return self.rc, "stderr: last line"
        finally:
            self.runner.live -= 1

    def kill(self) -> None:
        self.killed.set()


class FakeRunner:
    def __init__(self, make: Callable[[FakeRunner, Path], FakeProcess] | None = None) -> None:
        self.make = make or (lambda runner, agent_dir: FakeProcess(runner, agent_dir))
        self.started: list[list[str]] = []
        self.commands: list[list[str]] = []
        self.ps_ids: list[str] = []
        self.live = 0
        self.max_live = 0

    async def start(self, argv: Sequence[str]) -> FakeProcess:
        # Kept as handed over - a `LaunchArgv` is a list, and its values travel beside it.
        self.started.append(argv if isinstance(argv, list) else list(argv))
        return self.make(self, _agent_dir_of(argv))

    def output(self, argv: Sequence[str]) -> tuple[int, str]:
        self.commands.append(list(argv))
        if argv[1] == "ps":
            return 0, "\n".join(self.ps_ids) + ("\n" if self.ps_ids else "")
        return 0, ""


def _dispatcher(
    tmp_path: Path, runner: FakeRunner, settings: Settings | None = None, **kwargs: Any
) -> tuple[ContainerDispatcher, dict[str, Any]]:
    settings = settings or _settings(tmp_path)
    ledger = new_run(settings, "run-1")
    options: dict[str, Any] = {
        "credentials": lambda label, remaining: dict(CREDS),
        "lorekeeper_env": lambda: {
            "LOREKEEPER_S3_KB_BUCKET": "kb",
            "LOREKEEPER_AWS_REGION": "us-east-1",
        },
        "poll_s": 0.01,
        **kwargs,
    }
    d = ContainerDispatcher(settings, ledger, runtime="docker", runner=runner, **options)
    return d, ledger


def _rows(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    path = Path(ledger["run_dir"]) / CONTAINERS_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _container_events(ledger: dict[str, Any]) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("node") == CONTAINER_NODE]


def test_run_agent_writes_input_launches_and_reads_output(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner)
    agent = d.role_agent("business")
    assert isinstance(agent, ContainedAgent) and agent.contained is True
    result = asyncio.run(agent.invoke_async("Write the requirements."))
    assert isinstance(result.structured_output, RequirementSet)
    assert (
        result.structured_output.model_dump_json()
        in json.dumps(result.message["content"][0]["text"])
        or result.message["content"][0]["text"] == result.structured_output.model_dump_json()
    )
    argv = runner.started[0]
    assert argv[:3] == ["docker", "run", "--rm"]
    assert "aa-business:2026-09" in argv
    name = argv[argv.index("--name") + 1]
    assert name == "aa-run-1-role-business-1"
    assert argv[argv.index("--label") + 1] == "aa.run_id=run-1"
    mounts = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]
    assert [m.rsplit(":", 1)[1] for m in mounts] == [
        "/agent",
        "/shared",
    ], "an authority role: no workspace"
    agent_dir = Path(mounts[0].rsplit(":", 1)[0])
    assert agent_dir == Path(ledger["run_dir"]) / AGENTS_DIR / "role-business-1"
    assert (agent_dir / INPUT_DIR / "task.json").exists()
    envs = {argv[i + 1].split("=", 1)[0] for i, tok in enumerate(argv) if tok == "-e"}
    assert {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_REGION"} <= envs
    assert {"LOREKEEPER_S3_KB_BUCKET", "LOREKEEPER_AWS_REGION", "AA_AGENT_LABEL"} <= envs
    assert "LOREKEEPER_PYTHON" in envs, "the image's own interpreter for the in-image server"
    assert (
        "LOREKEEPER_AWS_PROFILE" not in envs
    ), "the profile is the host's identity source (AA-256)"
    rows = _rows(ledger)
    assert [r["status"] for r in rows] == [PHASE_LAUNCHED, PHASE_EXITED]
    assert rows[1]["exit_code"] == 0 and rows[1]["kind"] == KIND_ROLE and rows[1]["name"] == name
    events = _container_events(ledger)
    assert [e["phase"] for e in events] == [PHASE_LAUNCHED, PHASE_EXITED]
    assert events[1]["image"] == "aa-business:2026-09" and events[1]["exit_code"] == 0
    assert agent.last_outcome is not None and agent.last_outcome.status == PHASE_EXITED
    assert d.launches == [name]


def test_caps_by_kind_are_semaphores(tmp_path: Path) -> None:
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, delay=0.05))
    settings = _settings(tmp_path, AA_MAX_CONCURRENT_DEVELOPERS="2")
    d, _ledger = _dispatcher(tmp_path, runner, settings)

    async def go() -> None:
        children = [d.build_child(sid) for sid in ("S-1", "S-2", "S-3")]
        results = await asyncio.gather(*(c.invoke_async(f"build {c}") for c in children))
        assert all(isinstance(r.structured_output, TaskPlan) for r in results)

    asyncio.run(go())
    assert runner.max_live == 2, "three children under a cap of two: never more than two live"
    names = sorted(argv[argv.index("--name") + 1] for argv in runner.started)
    assert names == ["aa-run-1-child-S-1-1", "aa-run-1-child-S-2-1", "aa-run-1-child-S-3-1"]
    for argv in runner.started:
        mounts = [argv[i + 1].rsplit(":", 1)[1] for i, tok in enumerate(argv) if tok == "-v"]
        assert mounts == ["/agent", "/shared", "/workspace"], "a child writes code"
        assert "aa-developer:2026-09" in argv
    # A second attempt for the same story is a new container with the next attempt number.
    asyncio.run(d.build_child("S-1").invoke_async("again"))
    assert runner.started[-1][runner.started[-1].index("--name") + 1] == "aa-run-1-child-S-1-2"


def test_a_timeout_kills_and_records_timeout(tmp_path: Path) -> None:
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, hang=True))
    settings = _settings(tmp_path, AA_AGENT_TIMEOUT_S="1")
    d, ledger = _dispatcher(tmp_path, runner, settings)
    with pytest.raises(ContainerFailed, match="killed at its timeout"):
        asyncio.run(d.role_agent("architect_design").invoke_async("design"))
    assert [r["status"] for r in _rows(ledger)] == [PHASE_LAUNCHED, PHASE_TIMEOUT]
    assert ["docker", "kill", "aa-run-1-role-architect_design-1"] in runner.commands
    assert _container_events(ledger)[-1]["phase"] == PHASE_TIMEOUT
    assert d._live == {}


def test_cancel_all_kills_every_live_container_and_cancellation_records_killed(
    tmp_path: Path,
) -> None:
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, hang=True))
    d, ledger = _dispatcher(tmp_path, runner)

    async def cancel_all_path() -> None:
        launch = asyncio.create_task(d.role_agent("business").invoke_async("x"))
        while not d._live:
            await asyncio.sleep(0.005)
        killed = await d.cancel_all()
        assert killed == ["aa-run-1-role-business-1"]
        with pytest.raises(ContainerFailed, match="exited 137"):
            await launch

    asyncio.run(cancel_all_path())
    assert d._live == {}

    async def cancellation_path() -> None:
        launch = asyncio.create_task(d.build_child("S-9").invoke_async("x"))
        while not d._live:
            await asyncio.sleep(0.005)
        launch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await launch

    asyncio.run(cancellation_path())
    assert _rows(ledger)[-1]["status"] == PHASE_KILLED
    assert ["docker", "kill", "aa-run-1-child-S-9-1"] in runner.commands
    assert d._live == {}


def test_sweep_removes_only_this_runs_label(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner)
    assert d.sweep() == [] and runner.commands[-1] == [
        "docker",
        "ps",
        "-aq",
        "--filter",
        "label=aa.run_id=run-1",
    ]
    runner.ps_ids = ["abc123", "def456"]
    assert d.sweep() == ["abc123", "def456"]
    assert runner.commands[-1] == ["docker", "rm", "-f", "abc123", "def456"]
    swept = [e for e in _container_events(ledger) if e["phase"] == PHASE_SWEPT]
    assert [e["removed"] for e in swept] == [0, 2]


def test_the_containers_trace_is_merged_with_a_container_key_and_a_monotone_run_seq(
    tmp_path: Path,
) -> None:
    lines = [
        {"node": "tool", "phase": "attempt", "role": "business", "seq": 1, "tool": "search_code"},
        {"node": "tool", "phase": "result", "role": "business", "seq": 1, "tool": "search_code"},
        {"node": "guardrail", "phase": "relocated", "role": "business", "seq": 2},
    ]
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, trace=lines, delay=0.03))
    d, ledger = _dispatcher(tmp_path, runner)
    asyncio.run(d.role_agent("business").invoke_async("x"))
    merged = [e for e in read_trace(ledger) if "container" in e]
    assert [e["seq"] for e in merged] == [1, 1, 2], "the container's own seq is kept for pairing"
    assert [e["run_seq"] for e in merged] == [1, 2, 3], "and the run-level order is monotone"
    assert {e["container"] for e in merged} == {"aa-run-1-role-business-1"}
    assert merged[0]["tool"] == "search_code"
    # A second launch continues the run-level count.
    asyncio.run(d.role_agent("business").invoke_async("y"))
    merged = [e for e in read_trace(ledger) if "container" in e]
    assert [e["run_seq"] for e in merged] == [1, 2, 3, 4, 5, 6]


def test_usage_is_folded_into_the_ledger_per_label(tmp_path: Path) -> None:
    usage = {
        "usage_by_role": {"developer[S-1]": {"inputTokens": 100, "outputTokens": 10}},
        "activity_by_role": {"developer[S-1]": {"tool_calls": 3}},
        "context_by_role": {"developer[S-1]": {"peak": 5000}},
        "agent_usage": {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110},
    }
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, usage=usage))
    d, ledger = _dispatcher(tmp_path, runner)
    child = d.build_child("S-1")
    asyncio.run(child.invoke_async("x"))
    assert ledger[USAGE_KEY]["developer[S-1]"] == {"inputTokens": 100, "outputTokens": 10}
    assert ledger["activity_by_role"]["developer[S-1]"] == {"tool_calls": 3}
    assert child.event_loop_metrics.accumulated_usage == {
        "inputTokens": 100,
        "outputTokens": 10,
        "totalTokens": 110,
    }
    assert _child_usage(child) == {"inputTokens": 100, "outputTokens": 10, "totalTokens": 110}
    # A retry's usage adds to the label's total rather than replacing it.
    asyncio.run(d.build_child("S-1").invoke_async("again"))
    assert ledger[USAGE_KEY]["developer[S-1]"] == {"inputTokens": 200, "outputTokens": 20}
    assert ledger["context_by_role"]["developer[S-1]"] == {"peak": 10000}


def test_a_contained_agent_result_satisfies_the_existing_readers(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, _ledger = _dispatcher(tmp_path, runner)
    child = d.build_child("S-2")
    result = asyncio.run(child.invoke_async("build S-2"))
    assert isinstance(_plan_of(result), TaskPlan)
    assert (
        _child_usage(child) is None
    ), "no usage.json from the fake: the reader's None, not a crash"
    researcher = d.build_researcher("architect_design")(2, 1)
    result = asyncio.run(researcher.invoke_async("research 2 of 3"))
    assert isinstance(result.structured_output, ResearchDigest)
    assert researcher.name == "architect_design[research-2.1]"
    assert _researcher_usage(researcher) is None, "no usage.json from the fake: the reader's None"
    argv = runner.started[-1]
    mounts = [argv[i + 1].rsplit(":", 1)[1] for i, tok in enumerate(argv) if tok == "-v"]
    assert mounts == [
        "/agent",
        "/shared",
    ], "a researcher mounts the run's shared/ for the blast-radius cache, never the workspace"
    assert "aa-architect:2026-09" in argv
    assert argv[argv.index("--name") + 1] == "aa-run-1-researcher-architect_design-2-1"


def test_failures_are_named_and_no_credential_value_reaches_the_record(tmp_path: Path) -> None:
    # A prose answer is handed on as the message text; a failed output and a silent exit are named.
    outputs = iter(
        [
            AgentOutput(ok=True, model="RequirementSet", text='{"status": "validated"}'),
            AgentOutput(
                ok=False, model="RequirementSet", failure="the agent returned no RequirementSet"
            ),
            None,
        ]
    )
    runner = FakeRunner(lambda r, a: FakeProcess(r, a, output=next(outputs), rc=0))
    d, ledger = _dispatcher(tmp_path, runner)
    result = asyncio.run(d.role_agent("business").invoke_async("x"))
    assert result.structured_output is None
    assert result.message["content"][0]["text"] == '{"status": "validated"}'
    with pytest.raises(ContainerFailed, match="returned no RequirementSet"):
        asyncio.run(d.role_agent("business").invoke_async("x"))
    with pytest.raises(ContainerFailed, match="exited 0 without an output"):
        asyncio.run(d.role_agent("business").invoke_async("x"))
    run_dir = Path(ledger["run_dir"])
    recorded = (run_dir / CONTAINERS_FILE).read_text() + (run_dir / "trace.jsonl").read_text()
    for agent_dir in (run_dir / AGENTS_DIR).iterdir():
        for path in agent_dir.rglob("*"):
            if path.is_file():
                recorded += path.read_text()
    assert SECRET not in recorded and "AKIADISPATCH" not in recorded


def test_a_spent_budget_refuses_the_launch_before_any_container(tmp_path: Path) -> None:
    runner = FakeRunner()
    settings = _settings(tmp_path, AA_EXECUTION_TIMEOUT="100")
    far_future = 4_000_000_000.0
    d, ledger = _dispatcher(tmp_path, runner, settings, wall=lambda: far_future)
    with pytest.raises(BudgetExhausted, match="budget"):
        asyncio.run(d.role_agent("business").invoke_async("x"))
    assert runner.started == [] and not (Path(ledger["run_dir"]) / CONTAINERS_FILE).exists()
    # The credential provider is asked for the launch's own horizon, never more than the budget.
    asked: list[tuple[str, int]] = []

    def credentials(label: str, remaining: int) -> dict[str, str]:
        asked.append((label, remaining))
        return dict(CREDS)

    d2, _ledger2 = _dispatcher(
        tmp_path,
        FakeRunner(),
        _settings(tmp_path, AA_AGENT_TIMEOUT_S="600"),
        credentials=credentials,
    )
    asyncio.run(d2.role_agent("business").invoke_async("x"))
    assert asked == [("business", 600)]


def test_the_research_broker_answers_a_request_file(tmp_path: Path) -> None:
    runner = FakeRunner()
    d, ledger = _dispatcher(tmp_path, runner)
    agent_dir = tmp_path / "agents" / "role-architect_design-1"
    (agent_dir / RESEARCH_DIR).mkdir(parents=True)
    request = agent_dir / RESEARCH_DIR / "request-1.json"
    request.write_text(json.dumps({"queries": ["where is X?", "who calls Y?"], "dispatch": 1}))
    digest = asyncio.run(d.broker.answer(request, "architect_design"))
    assert digest == agent_dir / RESEARCH_DIR / "digest-1.txt"
    answer = json.loads(digest.read_text())
    assert answer["dispatch"] == 1 and [j["status"] for j in answer["jobs"]] == ["done", "done"]
    assert len(runner.started) == 2, "one researcher container per query"
    events = [e for e in read_trace(ledger) if e.get("node") == RESEARCH_NODE]
    assert events and all(e["role"] == "architect_design" for e in events)
    assert dispatcher_module.REQUEST_PATTERN.match("request-12.json")
    # The watcher answers a request that appears while a role container lives, then stops.

    async def watched() -> None:
        stop = asyncio.Event()
        watcher = asyncio.create_task(d.broker.watch(agent_dir, "architect_design", stop))
        (agent_dir / RESEARCH_DIR / "request-2.json").write_text(json.dumps({"queries": ["z?"]}))
        for _ in range(200):
            if (agent_dir / RESEARCH_DIR / "digest-2.txt").exists():
                break
            await asyncio.sleep(0.01)
        stop.set()
        await watcher

    asyncio.run(watched())
    assert (agent_dir / RESEARCH_DIR / "digest-2.txt").exists()
    assert len(d.broker.answered) == 2


# --- the test preflight ------------------------------------------------------------------------------


def test_the_preflight_kind_has_its_own_semaphore_image_and_mounts(tmp_path: Path) -> None:
    """`preflight_agent()` launches an Executer instance in the Executer's image with the workspace and
    the shared directory mounted, under its own semaphore - it must not queue behind the Business
    Agent's `KIND_ROLE` lock, because it runs beside the authoring roles - and its own cap."""
    from autonomous_agent.agent_protocol import KIND_PREFLIGHT
    from autonomous_agent.nodes.test_preflight import (
        TEST_PREFLIGHT_LABEL,
        TEST_PREFLIGHT_TIMEOUT_S,
        PreflightReport,
    )

    runner = FakeRunner(lambda r, a: FakeProcess(r, a, delay=0.05))
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    d, ledger = _dispatcher(tmp_path, runner, settings)

    async def go() -> None:
        business = d.role_agent("business")
        preflight = d.preflight_agent()
        results = await asyncio.gather(
            business.invoke_async("requirements"), preflight.invoke_async("measure")
        )
        assert isinstance(results[0].structured_output, RequirementSet)
        assert isinstance(results[1].structured_output, PreflightReport)
        assert preflight.spec is not None
        assert preflight.spec.kind == KIND_PREFLIGHT and preflight.spec.role == "developer"
        assert preflight.spec.label == TEST_PREFLIGHT_LABEL
        assert preflight.spec.timeout_s == TEST_PREFLIGHT_TIMEOUT_S

    asyncio.run(go())
    assert runner.max_live == 2, "a role and the preflight run at the same time"
    argv = next(a for a in runner.started if "aa-run-1-preflight-developer-preflight-1" in a)
    assert argv[argv.index("--name") + 1] == "aa-run-1-preflight-developer-preflight-1"
    assert "aa-developer:2026-09" in argv, "the developer image (AA-299)"
    mounts = [argv[i + 1].rsplit(":", 1)[1] for i, tok in enumerate(argv) if tok == "-v"]
    assert mounts == ["/agent", "/shared", "/workspace"], "it builds in the workspace"
    agent_dir = _agent_dir_of(argv)
    assert agent_dir.name == "preflight-developer-preflight-1"
    spec = AgentSpec.from_json(json.loads((agent_dir / INPUT_DIR / "agent.json").read_text()))
    assert spec.kind == KIND_PREFLIGHT and spec.image == "aa-developer:2026-09"
    rows = [r for r in _rows(ledger) if r["kind"] == KIND_PREFLIGHT]
    assert [r["status"] for r in rows] == [PHASE_LAUNCHED, PHASE_EXITED]
    # A second launch is attempt 2, in its own directory.
    asyncio.run(d.preflight_agent().invoke_async("again"))
    assert runner.started[-1][runner.started[-1].index("--name") + 1] == (
        "aa-run-1-preflight-developer-preflight-2"
    )


def test_every_building_kind_mounts_the_maven_cache(tmp_path: Path) -> None:
    """`settings.maven_cache_dir` reaches every kind that builds - the integration pass
    (`integration_agent()`, agent directory `role-integration-1`), the preflight and each story child -
    at `/home/agent/.m2`, created if absent; the authority roles and the researchers never mount it;
    unset, nothing mounts it. The run's build lock serialises every `mvn` of the run, so the children
    share it."""
    from autonomous_agent.containers import CONTAINER_M2

    m2 = tmp_path / "cache-x-1" / "m2"
    runner = FakeRunner()
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true", AA_MAVEN_CACHE_DIR=str(m2))
    d, _ledger = _dispatcher(tmp_path, runner, settings)

    async def go() -> None:
        await d.integration_agent().invoke_async("build")
        await d.preflight_agent().invoke_async("measure")
        await d.role_agent("business").invoke_async("requirements")
        await d.build_child("S-1").invoke_async("plan")
        await d.build_researcher("architect_design")(1, 1).invoke_async("trace")

    asyncio.run(go())

    def binds(argv: list[str]) -> list[str]:
        return [argv[i + 1] for i, tok in enumerate(argv) if tok == "-v"]

    by_image = {}
    for argv in runner.started:
        name = argv[argv.index("--name") + 1]
        by_image[name] = binds(argv)
    integration = by_image["aa-run-1-role-integration-1"]
    preflight = by_image["aa-run-1-preflight-developer-preflight-1"]
    child = by_image["aa-run-1-child-S-1-1"]
    for mounted in (integration, preflight, child):
        assert mounted[-1] == f"{m2}:{CONTAINER_M2}"
    assert [b.rsplit(":", 1)[1] for b in integration] == [
        "/agent",
        "/shared",
        "/workspace",
        "/home/agent/.m2",
    ]
    builders = {
        "aa-run-1-role-integration-1",
        "aa-run-1-preflight-developer-preflight-1",
        "aa-run-1-child-S-1-1",
    }
    for name, mounted in by_image.items():
        if name not in builders:
            assert not any(b.endswith(CONTAINER_M2) for b in mounted), name
            assert not any(b.endswith("/workspace") for b in mounted), name
    assert m2.is_dir(), "created before docker would create it as root"
    # Unset: the integration pass's mounts are the three of every building kind.
    runner = FakeRunner()
    d, _ledger = _dispatcher(
        tmp_path / "unset", runner, _settings(tmp_path / "unset", AA_IMPLEMENT_CODE="true")
    )
    asyncio.run(d.integration_agent().invoke_async("build"))
    assert [b.rsplit(":", 1)[1] for b in binds(runner.started[0])] == [
        "/agent",
        "/shared",
        "/workspace",
    ]


def test_launch_passes_observability_env_and_invocation_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The operator's OTLP endpoint and the invocation id reach the container
    when set in the harness environment, and neither does when unset."""
    for key in (
        *containers.OBSERVABILITY_ENV_KEYS,
        "OTEL_EXPORTER_OTLP_HEADERS",
        "AA_INVOCATION_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    runner = FakeRunner()
    d, _ = _dispatcher(tmp_path, runner)
    asyncio.run(d.role_agent("business").invoke_async("Write the requirements."))
    first = runner.started[0]
    # The argv names the variables, the values travel beside it.
    tokens = [first[i + 1] for i, tok in enumerate(first) if tok == "-e"]
    envs = {token.partition("=")[0] for token in tokens}
    assert envs == set(containers.launch_env_of(first))
    assert {t.partition("=")[0] for t in tokens if "=" in t} <= containers.CLIENT_OWN_VARIABLES
    assert not envs & {*containers.OBSERVABILITY_ENV_KEYS, "AA_INVOCATION_ID"}
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "Authorization=Bearer secret")
    monkeypatch.setenv("AGENT_OBSERVABILITY_ENABLED", "true")
    monkeypatch.setenv("AA_INVOCATION_ID", "aa-30102026T0900-0123456789abcdef0123456789abcdef")
    runner2 = FakeRunner()
    d2, _ = _dispatcher(tmp_path / "two", runner2)
    asyncio.run(d2.role_agent("business").invoke_async("Write the requirements."))
    started = runner2.started[0]
    pairs = containers.launch_env_of(started)
    assert pairs["OTEL_EXPORTER_OTLP_ENDPOINT"] == "http://collector:4318"
    assert pairs["AGENT_OBSERVABILITY_ENABLED"] == "true"
    assert pairs["AA_INVOCATION_ID"] == "aa-30102026T0900-0123456789abcdef0123456789abcdef"
    assert "OTEL_EXPORTER_OTLP_HEADERS" not in pairs, "a header is a credential's home: never"

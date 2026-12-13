"""The estate's libraries are prepared wherever a session builds, and a session start is tested
by starting a session: `agent_main.run_agent` with a scripted agent, in a many-repository Maven
workspace, with the preparation failing, raising and succeeding."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from strands.sandbox.types import ExecutionResult

from autonomous_agent import estate_libraries
from autonomous_agent.agent_main import run_agent
from autonomous_agent.agent_protocol import KIND_CHILD, KIND_PREFLIGHT, AgentSpec
from autonomous_agent.config import Settings
from autonomous_agent.contracts import TaskPlan
from autonomous_agent.nodes.test_preflight import PreflightReport
from autonomous_agent.roles import sandbox as sandbox_module
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from autonomous_agent.roles.sandbox import BuildLockedSandbox, LocalSandbox
from tests.unit.test_aa1044_session_builds_against_the_estate import Runner, _repository
from tests.unit.test_agent_main import FakeAgent, FakeClient, _launch, _settings
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task

TASK = "Implement story S-4.\n\n- one\n- two  \n\ttabbed, with trailing space \n"


def _plan() -> TaskPlan:
    return TaskPlan(
        markdown="# Tasks",
        tasks=[task("T-1")],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
        unfinished=[],
        deviations=[],
    )


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "ws"
    _repository(workspace, "billing-service", dependencies=("shared-lib",))
    _repository(workspace / "scratch", "shared-lib")
    return workspace


def _events(agent_dir: Path) -> list[dict[str, Any]]:
    lines = (agent_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    return [
        event
        for event in map(json.loads, lines)
        if (event.get("node"), event.get("phase")) == ("build", "estate_libraries")
    ]


class ShellAgent(FakeAgent):
    """A scripted agent whose one turn runs `commands` through the sandbox it was built with."""

    def __init__(self, structured: Any, commands: list[str]) -> None:
        super().__init__(structured, tool_names=sorted(SANDBOX_TOOLS))
        self.commands = commands
        self.sandbox: Any = None
        self.results: list[ExecutionResult] = []

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        for command in self.commands:
            self.results.append(await self.sandbox.execute(command, timeout=60))
        return await super().invoke_async(task, invocation_state)


def _start(
    tmp_path: Path,
    estate_run: Callable[..., Any],
    *,
    commands: tuple[str, ...] = (),
    kind: str = KIND_CHILD,
) -> tuple[Any, ShellAgent, Path, Path]:
    """One session on the real start path; the output, the agent, its directory, the workspace."""
    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    workspace = _workspace(tmp_path)
    preflight = kind == KIND_PREFLIGHT
    agent = ShellAgent(
        PreflightReport(command="mvn test", tests_passed=1) if preflight else _plan(),
        list(commands),
    )

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        agent.sandbox = kwargs["sandbox"]
        return SimpleNamespace(
            developer_factory=lambda story, **_: agent, test_preflight=SimpleNamespace(agent=agent)
        )

    spec = (
        AgentSpec(kind=KIND_PREFLIGHT, role="developer", label="developer[test_preflight]")
        if preflight
        else AgentSpec(kind=KIND_CHILD, role="developer", label="developer[S-4]", story="S-4")
    )
    agent_dir = _launch(tmp_path, spec, settings, task=TASK)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=roles_builder,
        client_factory=lambda s, e: FakeClient(),
        sandbox_factory=lambda s: LocalSandbox(str(workspace)),
        workspace=workspace,
        container_workspace=workspace,
        home=tmp_path / "home",
        estate_run=estate_run,
    )
    return output, agent, agent_dir, workspace


def _raising(argv: list[str], **options: Any) -> Any:
    raise OSError("mvn: cannot be started")


def _reached_the_model_with_the_task_as_given(output: Any, agent: ShellAgent) -> None:
    assert output.ok, output.failure
    assert output.model == "TaskPlan" and output.artifact is not None
    assert len(agent.calls) == 1, "the session reaches its first model call"
    (message,) = agent.calls[0]
    assert message["role"] == "user"
    assert [block["text"].encode("utf-8") for block in message["content"]] == [
        TASK.encode("utf-8")
    ], "the task the agent receives is the task given, byte for byte"


@pytest.mark.parametrize(
    "estate_run", [Runner(failing=("shared-lib",)), _raising], ids=["non-zero exit", "raises"]
)
def test_a_session_starts_when_the_preparation_fails(
    tmp_path: Path, estate_run: Callable[..., Any]
) -> None:
    output, agent, agent_dir, _ = _start(tmp_path, estate_run)
    _reached_the_model_with_the_task_as_given(output, agent)
    (event,) = _events(agent_dir)
    assert (event["repository"], event["installed"], event["at"]) == (
        "billing-service",
        [],
        "start",
    )
    (skipped,) = event["skipped"]
    assert skipped["library"] == "shared-lib"
    assert skipped["why"].startswith(estate_libraries.WHY_FAILED)


def test_a_session_starts_when_the_preparation_succeeds(tmp_path: Path) -> None:
    run = Runner()
    output, agent, agent_dir, _ = _start(tmp_path, run)
    _reached_the_model_with_the_task_as_given(output, agent)
    (event,) = _events(agent_dir)
    assert (event["repository"], event["installed"], event["skipped"], event["at"]) == (
        "billing-service",
        ["shared-lib"],
        [],
        "start",
    )
    assert [name for name, _ in run.installs()] == ["shared-lib"]


def test_a_session_starts_when_the_preparation_itself_breaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the preparation broke")

    monkeypatch.setattr(estate_libraries, "prepare", broken)
    output, agent, agent_dir, _ = _start(tmp_path, Runner())
    _reached_the_model_with_the_task_as_given(output, agent)
    assert _events(agent_dir) == []


def _clone_commands(tmp_path: Path) -> tuple[str, ...]:
    """Shell lines that make a repository of the estate outside the workspace and clone it in."""
    origin = _repository(tmp_path / "estate", "orders", dependencies=("shared-lib",))
    commit = "git -c user.name=t -c user.email=t@example.com commit -q -m one"
    return (
        f"cd {origin} && git init -q . && git add pom.xml && {commit}",
        f"git clone -q {origin} scratch/orders",
    )


def test_a_repository_cloned_during_a_session_is_prepared_when_the_clone_lands(
    tmp_path: Path,
) -> None:
    run = Runner()
    output, agent, agent_dir, workspace = _start(tmp_path, run, commands=_clone_commands(tmp_path))
    _reached_the_model_with_the_task_as_given(output, agent)
    assert (workspace / "scratch" / "orders" / "pom.xml").is_file()
    assert [result.exit_code for result in agent.results] == [0, 0]
    start, clone = _events(agent_dir)
    assert (start["repository"], start["at"]) == ("billing-service", "start")
    assert (clone["repository"], clone["installed"], clone["skipped"], clone["at"]) == (
        "orders",
        ["shared-lib"],
        [],
        "clone",
    )
    assert [name for name, _ in run.installs()] == [
        "shared-lib"
    ], "a library installed in this session is not installed again"


def test_a_clone_is_prepared_once_per_repository_per_session(tmp_path: Path) -> None:
    commands = (*_clone_commands(tmp_path), "git clone --help >/dev/null 2>&1; true")
    _, agent, agent_dir, _ = _start(tmp_path, Runner(), commands=commands)
    assert len(agent.results) == 3
    assert [event["at"] for event in _events(agent_dir)] == ["start", "clone"]


@pytest.mark.parametrize(
    "estate_run", [Runner(failing=("shared-lib",)), _raising], ids=["non-zero exit", "raises"]
)
def test_a_failed_preparation_of_a_clone_never_changes_the_tool_result(
    tmp_path: Path, estate_run: Callable[..., Any]
) -> None:
    output, agent, agent_dir, _ = _start(tmp_path, estate_run, commands=_clone_commands(tmp_path))
    _reached_the_model_with_the_task_as_given(output, agent)
    result = agent.results[1]
    assert (result.exit_code, result.stdout, result.stderr) == (0, "", "")
    clone = _events(agent_dir)[-1]
    assert (clone["repository"], clone["installed"], clone["at"]) == ("orders", [], "clone")
    assert clone["skipped"][0]["why"].startswith(estate_libraries.WHY_FAILED)


def test_a_watch_that_raises_never_fails_the_command(tmp_path: Path) -> None:
    sandbox = LocalSandbox(str(tmp_path))

    def broken(command: str) -> None:
        raise RuntimeError("the watch broke")

    sandbox.after_command = broken
    result = asyncio.run(sandbox.execute("echo done", timeout=30))
    assert (result.exit_code, result.stdout.strip()) == (0, "done")


def test_the_preflight_session_watches_no_clone(tmp_path: Path) -> None:
    run = Runner()
    output, _agent, agent_dir, workspace = _start(
        tmp_path, run, commands=_clone_commands(tmp_path), kind=KIND_PREFLIGHT
    )
    assert output.ok and (workspace / "scratch" / "orders").is_dir()
    assert _events(agent_dir) == [] and run.installs() == []


class Inner:
    """Stands in for the sandbox of the in-process path: a container this process is outside of."""

    working_dir = "/workspace"

    def __init__(self) -> None:
        self.commands: list[str] = []

    async def execute_streaming(self, command: str, **kwargs: Any) -> Any:
        self.commands.append(command)
        yield ExecutionResult(exit_code=0, stdout="", stderr="")


def _in_process(workspace: Path, run_dir: Path, role: str = "developer[S-1]") -> Any:
    run_dir.mkdir(exist_ok=True)
    ledger: Any = {"run_dir": str(run_dir), "run_id": "r"}
    return BuildLockedSandbox(
        Inner(),  # type: ignore[arg-type]
        lock_path=workspace / ".aa-build.lock",
        ledger=ledger,
        role=role,
    )


def test_the_in_process_path_records_the_libraries_and_writes_no_repository(
    tmp_path: Path,
) -> None:
    workspace = _workspace(tmp_path)
    run_dir = tmp_path / "run"
    first = _in_process(workspace, run_dir)
    second = _in_process(workspace, run_dir, role="developer[S-2]")
    before = sorted(str(path) for path in tmp_path.rglob("*"))
    asyncio.run(first.execute("ls", timeout=30))
    assert not (run_dir / "trace.jsonl").exists(), "nothing before the first build command"
    asyncio.run(first.execute("cd billing-service && mvn -o -q test", timeout=30))
    asyncio.run(first.execute("cd billing-service && mvn -o -q test", timeout=30))
    asyncio.run(second.execute("cd billing-service && mvn -o -q test", timeout=30))
    (event,) = _events(run_dir)
    assert (event["repository"], event["installed"], event["at"]) == (
        "billing-service",
        [],
        "in-process",
    )
    assert event["skipped"] == [
        {"library": "shared-lib", "why": estate_libraries.WHY_IN_PROCESS}
    ], "once per run and workspace, skipped with the reason"
    assert (
        estate_libraries.WHY_IN_PROCESS
        == "in-process run: the operator's repository is not written"
    )
    assert all("install" not in command for command in first.inner.commands)
    written = {str(path) for path in tmp_path.rglob("*")}
    assert written - set(before) == {
        str(workspace / ".aa-build.lock"),
        str(run_dir / "trace.jsonl"),
    }, "nothing is written beside the build lock and the trace"


def test_a_contained_session_is_not_prepared_twice(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ledger: Any = {"run_dir": str(run_dir), "run_id": "r"}
    locked = BuildLockedSandbox(
        LocalSandbox(str(workspace)),
        lock_path=workspace / ".aa-build.lock",
        ledger=ledger,
        role="developer[S-1]",
    )
    asyncio.run(locked.execute("cd billing-service && mvn -v >/dev/null 2>&1; true", timeout=30))
    asyncio.run(sandbox_module.in_process_estate_libraries(locked, "mvn -o test"))
    assert not (run_dir / "trace.jsonl").exists() or _events(run_dir) == []


def test_the_in_process_record_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the preparation broke")

    monkeypatch.setattr(estate_libraries, "prepare", broken)
    workspace = _workspace(tmp_path)
    locked = _in_process(workspace, tmp_path / "run")
    result = asyncio.run(locked.execute("cd billing-service && mvn -o -q test", timeout=30))
    assert result.exit_code == 0 and _events_or_none(tmp_path / "run") == []


def _events_or_none(run_dir: Path) -> list[dict[str, Any]]:
    return _events(run_dir) if (run_dir / "trace.jsonl").exists() else []

"""`autonomous_agent/agent_main.py`:
the container's entry point on fakes - no docker, no Bedrock, no Lorekeeper. What is checked is the
choice of builder per kind, the outputs written, the exit codes, and the local ledger's shape.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from autonomous_agent import agent_main
from autonomous_agent.agent_main import (
    build_agent,
    local_ledger,
    main,
    run_agent,
    server_environment_for,
)
from autonomous_agent.agent_protocol import (
    KIND_CHILD,
    KIND_RESEARCHER,
    KIND_ROLE,
    OUTPUT_FILE,
    USAGE_FILE,
    AgentSpec,
    read_agent_output,
    write_agent_input,
)
from autonomous_agent.config import Settings
from autonomous_agent.contracts import Requirement, RequirementSet
from autonomous_agent.grounding.research import ResearchDigest
from autonomous_agent.ledger import new_run
from autonomous_agent.roles.factory import SANDBOX_TOOLS
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, task


def _settings(tmp_path: Path, **env: str) -> Settings:
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a-model",
            "AA_IMPLEMENTER_MODEL": "i-model",
            "AA_SEGMENT_AUTHORING": "false",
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


class FakeAgent:
    """`invoke_async` answers a fixed result; `event_loop_metrics` carries a usage figure."""

    def __init__(
        self,
        structured: Any = None,
        *,
        text: str = "",
        raises: Exception | None = None,
        tool_names: Sequence[str] = (),
    ):
        self.structured = structured
        self.text = text
        self.raises = raises
        self.calls: list[Any] = []
        # What `build_agent`'s Executer check reads; a real Agent's `tool_names`.
        self.tool_names = list(tool_names)
        self.event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 11, "outputTokens": 7, "totalTokens": 18}
        )

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        self.calls.append(task)
        if self.raises is not None:
            raise self.raises
        return SimpleNamespace(
            structured_output=self.structured,
            message={"role": "assistant", "content": [{"text": self.text}]},
        )


class FakeClient:
    def __init__(self, tools: list[Any] | None = None) -> None:
        self.tools = tools or []
        self.entered = 0

    def __enter__(self) -> Self:
        self.entered += 1
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def list_tools_sync(self) -> list[Any]:
        return list(self.tools)


def _launch(
    tmp_path: Path, spec: AgentSpec, settings: Settings, task: Any = "Do the thing."
) -> Path:
    ledger = new_run(settings, "run-9")
    ledger["requirements"] = [{"id": "R1", "statement": "one"}]
    agent_dir = tmp_path / "agents" / spec.ident
    write_agent_input(agent_dir, spec=spec, task=task, settings=settings, ledger=ledger)
    return agent_dir


def test_a_role_run_writes_output_trace_and_usage_and_exits_zero(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    agent = FakeAgent(_requirement_set())
    seen: dict[str, Any] = {}

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        seen.update(kwargs, settings=s)
        return SimpleNamespace(business=agent, developer_factory=None)

    clients: list[Any] = []

    def client_factory(s: Settings, env: dict[str, str]) -> FakeClient:
        clients.append(env)
        return FakeClient()

    output = run_agent(
        agent_dir,
        env={"LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIASTORE", "LOREKEEPER_S3_KB_BUCKET": "b"},
        roles_builder=roles_builder,
        client_factory=client_factory,
    )
    assert output.ok and output.model == "RequirementSet"
    assert output.artifact is not None and output.artifact["status"] == "validated"
    assert read_agent_output(agent_dir) == output
    usage = json.loads((agent_dir / USAGE_FILE).read_text())
    assert usage["agent_usage"] == {"inputTokens": 11, "outputTokens": 7, "totalTokens": 18}
    assert set(usage) == {"usage_by_role", "activity_by_role", "context_by_role", "agent_usage"}
    # Built exactly as the host would: the container's settings, this ledger, no sandbox for an
    # authority role, `require_sandbox` off.
    assert seen["require_sandbox"] is False and seen["sandbox"] is None
    assert seen["settings"].contained_roles is False
    assert seen["ledger"]["run_dir"] == str(agent_dir)
    assert seen["ledger"]["requirements"] == [{"id": "R1", "statement": "one"}]
    # The task reached the agent in the message envelope, once.
    assert agent.calls == [[{"role": "user", "content": [{"text": "Do the thing."}]}]]
    # The server's environment carries the store identity re-keyed; the agent's env is untouched.
    assert clients[0]["AWS_ACCESS_KEY_ID"] == "AKIASTORE"
    assert clients[0]["LOREKEEPER_AWS_ACCESS_KEY_ID"] == "AKIASTORE"


def test_main_returns_the_exit_code_of_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autonomous_agent.agent_protocol import AgentOutput

    calls: list[dict[str, Any]] = []

    def fake_run(agent_dir: Path, **kwargs: Any) -> AgentOutput:
        calls.append({"agent_dir": agent_dir, **kwargs})
        return AgentOutput(ok=agent_dir.name == "ok")

    monkeypatch.setattr(agent_main, "run_agent", fake_run)
    assert main(["--agent-dir", str(tmp_path / "ok")]) == 0
    assert main(["--agent-dir", str(tmp_path / "bad")]) == 1
    assert calls[0]["agent_dir"] == tmp_path / "ok"
    # Outside a container `/workspace` and `/shared` do not exist, so neither is claimed as a mount.
    assert calls[0]["workspace"] is None and calls[0]["shared"] is None


def test_a_failing_agent_writes_the_failure_and_exits_one(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            business=FakeAgent(raises=RuntimeError("Bedrock said no"))
        ),
        client_factory=lambda s, e: FakeClient(),
    )
    assert not output.ok and "RuntimeError: Bedrock said no" in output.failure
    assert read_agent_output(agent_dir) == output
    assert (agent_dir / USAGE_FILE).exists(), "what was spent is written even on failure"
    # No structured output and no text: a named failure, not a crash.
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=FakeAgent(None)),
        client_factory=lambda s, e: FakeClient(),
    )
    assert not output.ok and "no RequirementSet" in output.failure
    # Prose instead of the output tool, three turns running: not a report - re-asked twice,
    # then the failure quoting the text; never `ok` with an empty artifact.
    prose_agent = FakeAgent(None, text='{"status": "validated"}')
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=prose_agent),
        client_factory=lambda s, e: FakeClient(),
    )
    assert not output.ok and output.artifact is None
    assert output.failure.startswith("the agent returned no RequirementSet")
    assert 'text only: "{"status": "validated"}"' in output.failure
    assert output.text == '{"status": "validated"}' and len(prose_agent.calls) == 3
    # A missing input directory is a failure in output.json too, when the directory exists.
    empty = tmp_path / "empty"
    empty.mkdir()
    output = run_agent(empty, env={}, client_factory=lambda s, e: FakeClient())
    assert not output.ok and "FileNotFoundError" in output.failure
    assert (empty / OUTPUT_FILE).exists()


def test_a_child_and_a_researcher_are_built_through_the_factories(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    plan = FakeAgent(
        __import__("autonomous_agent.contracts", fromlist=["TaskPlan"]).TaskPlan(
            markdown="# Tasks",
            tasks=[task("T-1")],
            guidance=GUIDANCE,
            blast_radius=BLAST_RADIUS,
            unfinished=[],
            deviations=[],
        )
    )
    stories: list[str] = []

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        return SimpleNamespace(developer_factory=lambda story, **_: stories.append(story) or plan)

    child = AgentSpec(kind=KIND_CHILD, role="developer", label="developer[S-4]", story="S-4")
    agent_dir = _launch(tmp_path, child, settings)
    output = run_agent(
        agent_dir, env={}, roles_builder=roles_builder, client_factory=lambda s, e: FakeClient()
    )
    assert output.ok and output.model == "TaskPlan" and stories == ["S-4"]

    digest = FakeAgent(
        ResearchDigest(query="where are bookings counted?", notes="in BookingService")
    )
    built: list[tuple[Any, ...]] = []

    def researcher_builder(family: str, s: Settings, tools: list[Any], **kwargs: Any) -> Any:
        def build(job: int, attempt: int) -> FakeAgent:
            built.append((family, job, attempt))
            return digest

        return build

    researcher = AgentSpec(
        kind=KIND_RESEARCHER,
        role="architect_design",
        label="architect_design[research-2.1]",
        job=2,
        of=3,
    )
    agent_dir = _launch(tmp_path, researcher, settings, task="Research job 2 of 3.")
    output = run_agent(
        agent_dir,
        env={},
        researcher_builder=researcher_builder,
        roles_builder=lambda *a, **k: pytest.fail("a researcher is not built through build_roles"),
        client_factory=lambda s, e: FakeClient(),
    )
    assert output.ok and output.model == "ResearchDigest" and built == [("architect_design", 2, 1)]
    assert output.artifact is not None and output.artifact["notes"] == "in BookingService"


def test_the_integration_pass_is_built_with_a_local_sandbox(tmp_path: Path) -> None:
    """A role kind launched under `INTEGRATION_LABEL` is the integration pass, built from the roles'
    `integration` field."""
    from autonomous_agent.config import INTEGRATION_LABEL

    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    spec = AgentSpec(kind=KIND_ROLE, role="developer", label=INTEGRATION_LABEL)
    seen: dict[str, Any] = {}
    sentinel = object()
    factory_saw: list[Settings] = []

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        seen.update(kwargs)
        # The built Executer must hold the two sandbox tools, or `build_agent` refuses it.
        return SimpleNamespace(integration=FakeAgent(None, tool_names=sorted(SANDBOX_TOOLS)))

    def factory(s: Settings) -> Any:
        factory_saw.append(s)
        return sentinel

    build_agent(spec, settings, [], {}, roles_builder=roles_builder, sandbox_factory=factory)
    assert seen["sandbox"] is sentinel and seen["require_sandbox"] is False
    assert factory_saw == [settings], "the factory receives the Settings (AA-258)"
    # The default factory is the product's `LocalSandbox`: a `Sandbox` in the mounted workspace,
    # bounded by the run's execution timeout.
    from strands.sandbox.base import Sandbox

    from autonomous_agent.roles.sandbox import SANDBOX_WORKING_DIR, LocalSandbox

    default = agent_main._local_sandbox(settings)
    assert isinstance(default, Sandbox) and isinstance(default, LocalSandbox)
    assert default.working_dir == SANDBOX_WORKING_DIR
    assert default.default_timeout_s == settings.execution_timeout_seconds
    # An authority role gets none.
    seen.clear()
    build_agent(
        AgentSpec(kind=KIND_ROLE, role="architect_design", label="architect_design"),
        settings,
        [],
        {},
        roles_builder=lambda s, **kw: seen.update(kw)
        or SimpleNamespace(architect_design=FakeAgent()),
        sandbox_factory=lambda s: pytest.fail("no sandbox for an authority role"),
    )
    assert seen["sandbox"] is None


def test_local_ledger_records_the_shared_scope(tmp_path: Path) -> None:
    """The ledger says whether shared/ is the kind's mount
    or the container's private fallback, so the wrapper's event can carry `cache`."""
    from autonomous_agent.agent_main import SHARED_SCOPE_MOUNTED, SHARED_SCOPE_PRIVATE

    agent_dir = tmp_path / "agents" / "researcher-1-1"
    agent_dir.mkdir(parents=True)
    mounted = local_ledger(agent_dir, {}, shared=tmp_path / "shared", now=lambda: 1.0)
    private = local_ledger(agent_dir, {}, shared=None, now=lambda: 1.0)
    assert mounted["shared_scope"] == SHARED_SCOPE_MOUNTED == "mounted"
    assert private["shared_scope"] == SHARED_SCOPE_PRIVATE == "private"
    assert private["shared"] == str(agent_dir / "shared")


def test_container_mounts_are_recognised_by_mount_point_not_by_presence(tmp_path: Path) -> None:
    """The images carry empty `/shared` and `/workspace` directories as mount points, so `is_dir()`
    is true in every container; only a bind mount makes them the run's directories (a write into the
    image's read-only `/shared` fails)."""
    from autonomous_agent.agent_main import container_mounts

    both = container_mounts(is_mounted=lambda p: True)
    assert both == (Path("/workspace"), Path("/shared"))
    neither = container_mounts(is_mounted=lambda p: False)
    assert neither == (None, None)
    shared_only = container_mounts(is_mounted=lambda p: str(p) == "/shared")
    assert shared_only == (None, Path("/shared"))


def test_the_local_ledger_points_at_the_agent_dir_and_carries_the_stash(tmp_path: Path) -> None:
    agent_dir = tmp_path / "agents" / "business"
    agent_dir.mkdir(parents=True)
    workspace = tmp_path / "ws"
    stash = {
        "run_id": "run-3",
        "mode": "interactive",
        "implement_code": True,
        "requirement_ids": ["R1"],
        "requirements": [{"id": "R1"}],
        "design": {"stories": []},
        "models_by_role": {"business": "a-model"},
    }
    ledger = local_ledger(agent_dir, stash, workspace=workspace, now=lambda: 1000.0)
    assert ledger["run_dir"] == str(agent_dir)
    assert ledger["workspace"] == str(workspace) and workspace.is_dir()
    assert ledger["shared"] == str(agent_dir / "shared") and (agent_dir / "shared").is_dir()
    assert (
        ledger["artifacts_dir"] == str(agent_dir / "artifacts")
        and (agent_dir / "artifacts").is_dir()
    )
    assert ledger["mode"] == "interactive" and ledger["implement_code"] is True
    assert ledger["requirements"] == [{"id": "R1"}] and ledger["design"] == {"stories": []}
    assert ledger["started_at"] == 1000.0 and ledger["story_ids"] == []
    assert server_environment_for({"LOREKEEPER_AWS_REGION": "eu-west-1", "X": "1"}) == {
        "LOREKEEPER_AWS_REGION": "eu-west-1",
        "X": "1",
    }, "the region is a store key, not an identity key"
    # A profile never reaches the in-image server, under either name.
    profiled = server_environment_for(
        {"LOREKEEPER_AWS_PROFILE": "lorekeeper", "LOREKEEPER_AWS_REGION": "r"}
    )
    assert "AWS_PROFILE" not in profiled and "LOREKEEPER_AWS_PROFILE" not in profiled


def test_the_architect_kind_hands_the_segment_factory_and_the_width_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The contained Architect fans out in-process: `run_agent` passes the roles' segment factory and
    `settings.segment_width` to `author_in_segments`; a child (the plan side) gets width 1 and no factory.
    """
    from autonomous_agent.nodes.segments import assemble_design
    from tests.unit.test_segments import design_sketch, story

    settings = Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/tmp/py",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_AUTHORITY_MODEL": "a-model",
            "AA_IMPLEMENTER_MODEL": "i-model",
            "AA_SEGMENT_AUTHORING": "true",
            "AA_SEGMENT_WIDTH": "6",
        }
    )
    seen: dict[str, Any] = {}

    async def fake_author_in_segments(agent: Any, segments: Any, task: Any, **kwargs: Any) -> Any:
        seen.update(kwargs, segments=segments, agent=agent)
        return assemble_design(design_sketch("S1"), [[story("S1")]])

    monkeypatch.setattr(agent_main, "author_in_segments", fake_author_in_segments)
    built: list[int] = []

    def factory(number: int) -> FakeAgent:
        built.append(number)
        return FakeAgent(None)

    architect = FakeAgent(None)
    spec = AgentSpec(kind=KIND_ROLE, role="architect_design", label="architect_design")
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            architect_design=architect, architect_segment_factory=factory
        ),
        client_factory=lambda s, e: FakeClient(),
    )
    assert output.ok and output.model == "Design"
    assert seen["agent"] is architect and seen["width"] == 6
    assert seen["agent_factory"] is not None
    seen["agent_factory"](3)
    assert built == [3], "the factory the roles carry is the one the engine is handed"

    seen.clear()
    child = AgentSpec(kind=KIND_CHILD, role="developer", label="developer[S-4]", story="S-4")
    child_dir = _launch(tmp_path / "child", child, settings)
    run_agent(
        child_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(
            developer_factory=lambda story, **_: FakeAgent(None), architect_segment_factory=factory
        ),
        client_factory=lambda s, e: FakeClient(),
    )
    assert seen["width"] == 1 and seen["agent_factory"] is None, "the plan side stays sequential"


def test_the_preflight_kind_is_built_with_a_local_sandbox_and_its_own_model(tmp_path: Path) -> None:
    """The `preflight` kind builds the roles'
    `test_preflight.agent` - the Executer instance - with the local sandbox, refuses one without the
    two shell tools exactly as the Executer is refused, and expects a `PreflightReport`."""
    from autonomous_agent.agent_main import DeveloperWithoutShell
    from autonomous_agent.agent_protocol import KIND_PREFLIGHT
    from autonomous_agent.nodes.test_preflight import PreflightReport

    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    spec = AgentSpec(kind=KIND_PREFLIGHT, role="developer", label="developer[test_preflight]")
    seen: dict[str, Any] = {}
    sentinel = object()
    inner = FakeAgent(
        PreflightReport(command="mvn test", tests_passed=1), tool_names=sorted(SANDBOX_TOOLS)
    )

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return SimpleNamespace(
            integration=FakeAgent(None), test_preflight=SimpleNamespace(agent=inner)
        )

    built = build_agent(
        spec, settings, [], {}, roles_builder=roles_builder, sandbox_factory=lambda s: sentinel
    )
    assert built is inner and seen["sandbox"] is sentinel and seen["require_sandbox"] is False
    assert agent_main._expected_model(spec) is PreflightReport
    # End to end: the container writes a PreflightReport.
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=roles_builder,
        client_factory=lambda s, env: FakeClient(),
        sandbox_factory=lambda s: sentinel,
    )
    assert output.ok and output.model == "PreflightReport"
    assert output.artifact is not None and output.artifact["command"] == "mvn test"
    # Without a shell: refused before any model call, as the Executer is.
    shell_less = SimpleNamespace(
        integration=FakeAgent(None), test_preflight=SimpleNamespace(agent=FakeAgent(None))
    )
    with pytest.raises(DeveloperWithoutShell):
        build_agent(spec, settings, [], {}, roles_builder=lambda s, **kw: shell_less)
    # A roles object without a preflight (the switch off) is a named failure.
    with pytest.raises(RuntimeError, match="test_preflight"):
        build_agent(
            spec,
            settings,
            [],
            {},
            roles_builder=lambda s, **kw: SimpleNamespace(
                integration=FakeAgent(None), test_preflight=None
            ),
        )


# --- An empty final turn earns one re-ask -----------------------------------------------------------


class QueueAgent(FakeAgent):
    """Answers from a queue of `(structured, text)` or `(structured, text, stop_reason)` tuples.

    An answer may hold neither structured output nor text, or be `content_filtered` with thinking
    only. Like a real Agent
    this one appends the prompt and its answer to `messages` - an empty answer is a reasoning-only
    assistant message - grows `event_loop_metrics.accumulated_usage` by `output_tokens[i]` per answer
    (7 when unspecified), snapshots `messages` at the start of every invoke (`snapshots`), and raises
    `raises_on_call[1]` on the call with index `raises_on_call[0]`.
    """

    def __init__(
        self,
        answers: Sequence[tuple[Any, ...]],
        tool_names: Sequence[str] = (),
        *,
        output_tokens: Sequence[int] = (),
        raises_on_call: tuple[int, Exception] | None = None,
    ) -> None:
        super().__init__(None, tool_names=tool_names)
        self.answers = list(answers)
        self.output_tokens = list(output_tokens)
        self.raises_on_call = raises_on_call
        self.messages: list[dict[str, Any]] = []
        self.snapshots: list[str] = []
        self.event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
        )

    async def invoke_async(self, task: Any, invocation_state: dict[str, Any] | None = None) -> Any:
        self.calls.append(task)
        index = len(self.calls) - 1
        self.snapshots.append(json.dumps(self.messages))
        prompt = task if isinstance(task, str) else json.dumps(task)
        self.messages.append({"role": "user", "content": [{"text": prompt}]})
        if self.raises_on_call is not None and self.raises_on_call[0] == index:
            raise self.raises_on_call[1]
        answer = self.answers.pop(0) if self.answers else (None, "")
        structured, text = answer[0], answer[1]
        stop_reason = answer[2] if len(answer) > 2 else None
        grown = self.output_tokens[index] if index < len(self.output_tokens) else 7
        usage = self.event_loop_metrics.accumulated_usage
        usage["outputTokens"] += grown
        usage["totalTokens"] += grown
        content: list[dict[str, Any]]
        if structured is None and not text:
            content = [{"reasoningContent": {"reasoningText": {"text": "(thinking only)"}}}]
        elif structured is not None:
            content = [
                {
                    "toolUse": {
                        "name": type(structured).__name__,
                        "toolUseId": f"t-{index}",
                        "input": {},
                    }
                }
            ]
        else:
            content = [{"text": text}]
        self.messages.append({"role": "assistant", "content": content})
        result = SimpleNamespace(
            structured_output=structured,
            message={"role": "assistant", "content": [{"text": text}]},
        )
        if stop_reason is not None:
            result.stop_reason = stop_reason
        return result


def _agent_events(agent_dir: Path, phase: str) -> list[dict[str, Any]]:
    trace = agent_dir / "trace.jsonl"
    if not trace.exists():  # a run that logged no event at all writes no trace file
        return []
    lines = trace.read_text().splitlines()
    return [
        e for e in map(json.loads, lines) if e.get("node") == "agent" and e.get("phase") == phase
    ]


def _reask_events(agent_dir: Path) -> list[dict[str, Any]]:
    return _agent_events(agent_dir, agent_main.REASK_PHASE)


def _model_json() -> str:
    return _requirement_set().model_dump_json()


def _run_with(tmp_path: Path, agent: Any, spec: AgentSpec, settings: Settings) -> tuple[Any, Path]:
    agent_dir = _launch(tmp_path, spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=agent),
        client_factory=lambda s, e: FakeClient(),
    )
    return output, agent_dir


def test_an_empty_turn_is_re_asked_once(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    # empty, then the output tool: the role's work is reported after one more model call
    agent = QueueAgent([(None, ""), (_requirement_set(), "")])
    output, agent_dir = _run_with(tmp_path / "recovers", agent, spec, settings)
    assert output.ok and output.artifact is not None and output.artifact["status"] == "validated"
    assert len(agent.calls) == 2
    second = json.dumps(agent.calls[1])
    assert "Your last turn was empty" in second and "RequirementSet" in second
    assert agent.calls[1] == agent_main.EMPTY_TURN_REASK.format(model="RequirementSet")
    events = _reask_events(agent_dir)
    assert len(events) == 1 and events[0]["role"] == "business"
    assert events[0]["model"] == "RequirementSet"
    # empty, then empty, then empty: the failure after `MAX_REASKS` re-asks (two rounds when nothing
    # says a third call is pointless)
    agent2 = QueueAgent([(None, ""), (None, ""), (None, "")])
    output2, agent_dir2 = _run_with(tmp_path / "stays-empty", agent2, spec, settings)
    assert not output2.ok and "no RequirementSet" in output2.failure
    assert len(agent2.calls) == 3 and len(_reask_events(agent_dir2)) == agent_main.MAX_REASKS == 2
    # empty, then prose that is the model's JSON: the artifact, read from the text
    agent3 = QueueAgent([(None, ""), (None, _model_json())])
    output3, agent_dir3 = _run_with(tmp_path / "prose", agent3, spec, settings)
    assert output3.ok and output3.artifact is not None and output3.artifact["status"] == "validated"
    assert len(agent3.calls) == 2 and len(_reask_events(agent_dir3)) == 1
    assert len(_agent_events(agent_dir3, agent_main.TEXT_PARSED_PHASE)) == 1


def test_exit_criteria_empty_turn_re_ask(tmp_path: Path) -> None:
    """The empty-turn re-ask: its acceptance cases."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent = QueueAgent([(None, ""), (_requirement_set(), "")])
    output, agent_dir = _run_with(tmp_path / "a", agent, spec, settings)
    assert output.ok and output.artifact is not None
    assert len(agent.calls) == 2
    assert "Your last turn was empty" in str(agent.calls[1]) and "RequirementSet" in str(
        agent.calls[1]
    )
    assert len(_reask_events(agent_dir)) == 1
    # empty then empty: a second re-ask (`MAX_REASKS = 2`) precedes the failure
    agent2 = QueueAgent([(None, ""), (None, ""), (None, "")])
    output2, agent_dir2 = _run_with(tmp_path / "b", agent2, spec, settings)
    assert not output2.ok and "no RequirementSet" in output2.failure
    assert len(agent2.calls) == 3 and len(_reask_events(agent_dir2)) == 2
    # a complete first answer: one invoke, no event
    agent3 = QueueAgent([(_requirement_set(), "")])
    output3, agent_dir3 = _run_with(tmp_path / "c", agent3, spec, settings)
    assert output3.ok and len(agent3.calls) == 1 and _reask_events(agent_dir3) == []


def test_the_reask_event_records_both_stop_reasons_and_the_outcome(tmp_path: Path) -> None:
    """A re-ask may itself be `content_filtered` and add no usage. The record says so, and the
    conversation is handed back as it stood.
    """
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    reask = agent_main.EMPTY_TURN_REASK.format(model="RequirementSet")
    # a filtered, thinking-only turn, then a filtered re-ask that added nothing
    agent = QueueAgent(
        [(None, "", "content_filtered"), (None, "", "content_filtered")], output_tokens=(664, 0)
    )
    output, agent_dir = _run_with(tmp_path / "filtered", agent, spec, settings)
    assert not output.ok
    assert output.failure == (
        "the agent returned no RequirementSet (stop reason content_filtered; re-ask content_filtered)"
    )
    (event,) = _reask_events(agent_dir)
    assert event["role"] == "business" and event["model"] == "RequirementSet"
    assert event["stop_reason"] == "content_filtered"
    assert event["reask_stop_reason"] == "content_filtered"
    assert event["rescued"] is False and event["reask_output_tokens"] == 0
    assert "error" not in event
    # `agent.messages` was not edited before the re-ask: the reasoning-only turn is still there, the
    # re-ask prompt follows it, and what stood before the second invoke is byte-identical.
    assert len(agent.calls) == 2 and agent.calls[1] == reask
    assert [m["role"] for m in agent.messages] == ["user", "assistant", "user", "assistant"]
    assert agent.messages[1]["content"] == [
        {"reasoningContent": {"reasoningText": {"text": "(thinking only)"}}}
    ]
    assert agent.messages[2] == {"role": "user", "content": [{"text": reask}]}
    assert json.loads(agent.snapshots[1]) == agent.messages[:2]
    # an empty `end_turn`, then the output tool: rescued, with the second call's stop reason and cost
    agent2 = QueueAgent(
        [(None, "", "end_turn"), (_requirement_set(), "", "tool_use")], output_tokens=(12, 300)
    )
    output2, dir2 = _run_with(tmp_path / "rescued", agent2, spec, settings)
    assert output2.ok and output2.artifact is not None and output2.artifact["status"] == "validated"
    (event2,) = _reask_events(dir2)
    assert event2["rescued"] is True
    assert event2["stop_reason"] == "end_turn" and event2["reask_stop_reason"] == "tool_use"
    assert event2["reask_output_tokens"] == 300
    # a re-ask that raises: the event is still written, with the error, and the failure is the error's
    agent3 = QueueAgent(
        [(None, "", "content_filtered")], raises_on_call=(1, RuntimeError("boom on re-ask"))
    )
    output3, dir3 = _run_with(tmp_path / "raised", agent3, spec, settings)
    assert not output3.ok and "boom on re-ask" in output3.failure
    (event3,) = _reask_events(dir3)
    assert event3["rescued"] is False and event3["stop_reason"] == "content_filtered"
    assert event3["reask_stop_reason"] is None and "boom on re-ask" in event3["error"]
    # a fake reporting no stop reason: the plain wording, the fields None - and two rounds, because
    # nothing says a second re-ask is pointless (no `content_filtered`)
    agent4 = QueueAgent([(None, ""), (None, ""), (None, "")])
    output4, dir4 = _run_with(tmp_path / "plain", agent4, spec, settings)
    assert output4.failure == "the agent returned no RequirementSet"
    event4, event4b = _reask_events(dir4)
    assert event4["stop_reason"] is None and event4["reask_stop_reason"] is None
    assert event4["rescued"] is False and event4["reask_output_tokens"] == 7
    assert event4b["reask_round"] == 2 and event4b["rescued"] is False


def test_exit_criteria_reask_on_the_record(tmp_path: Path) -> None:
    """The re-ask on the record: its acceptance cases."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    reask = agent_main.EMPTY_TURN_REASK.format(model="RequirementSet")
    agent = QueueAgent(
        [(None, "", "content_filtered"), (None, "", "content_filtered")], output_tokens=(664, 0)
    )
    output, agent_dir = _run_with(tmp_path / "a", agent, spec, settings)
    assert output.ok is False
    assert output.failure == (
        "the agent returned no RequirementSet (stop reason content_filtered; re-ask content_filtered)"
    )
    (event,) = _reask_events(agent_dir)
    assert event["rescued"] is False
    assert event["stop_reason"] == "content_filtered"
    assert event["reask_stop_reason"] == "content_filtered"
    assert event["reask_output_tokens"] == 0
    assert json.loads(agent.snapshots[1]) == agent.messages[:2]
    assert "reasoningContent" in agent.messages[1]["content"][0]
    assert agent.messages[2] == {"role": "user", "content": [{"text": reask}]}
    agent2 = QueueAgent([(None, "", "end_turn"), (_requirement_set(), "", "tool_use")])
    output2, dir2 = _run_with(tmp_path / "b", agent2, spec, settings)
    assert output2.ok
    (event2,) = _reask_events(dir2)
    assert event2["rescued"] is True and event2["reask_stop_reason"] == "tool_use"
    agent3 = QueueAgent([(_requirement_set(), "", "tool_use")])
    output3, dir3 = _run_with(tmp_path / "c", agent3, spec, settings)
    assert output3.ok and len(agent3.calls) == 1 and _reask_events(dir3) == []


def test_a_text_only_turn_is_re_asked_until_the_model_or_the_bound(tmp_path: Path) -> None:
    """A turn that ends with text and no output model is unfinished, not done: it is re-asked with
    `TEXT_TURN_REASK`, at most `MAX_REASKS` times, then the failure quotes the text.
    """
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    sentence = "A failure in the new company code. Let me look at it before moving on."
    # prose, then the model: rescued after one re-ask worded for a turn that spoke
    agent = QueueAgent([(None, sentence, "end_turn"), (_requirement_set(), "", "tool_use")])
    output, agent_dir = _run_with(tmp_path / "rescued", agent, spec, settings)
    assert output.ok and output.artifact is not None and output.artifact["status"] == "validated"
    assert len(agent.calls) == 2
    assert agent.calls[1] == agent_main.TEXT_TURN_REASK.format(model="RequirementSet")
    assert "ended without calling the `RequirementSet` tool" in agent.calls[1]
    assert "continue it now" in agent.calls[1]
    (event,) = _reask_events(agent_dir)
    assert event["had_text"] is True and event["reask_round"] == 1
    assert event["rescued"] is True and event["reask_had_text"] is False
    assert event["stop_reason"] == "end_turn" and event["reask_stop_reason"] == "tool_use"
    # prose three times: two re-asks, then the failure that names every stop reason and the text
    agent2 = QueueAgent(
        [(None, sentence, "end_turn"), (None, sentence, "end_turn"), (None, sentence, "end_turn")]
    )
    output2, dir2 = _run_with(tmp_path / "bound", agent2, spec, settings)
    assert not output2.ok and output2.artifact is None
    assert output2.failure == (
        "the agent returned no RequirementSet (stop reason end_turn; re-asks end_turn, end_turn)"
        f' — text only: "{sentence}"'
    )
    assert output2.text == sentence
    assert len(agent2.calls) == 3 == agent_main.MAX_REASKS + 1
    events = _reask_events(dir2)
    assert [e["reask_round"] for e in events] == [1, 2]
    assert all(e["had_text"] and e["reask_had_text"] and not e["rescued"] for e in events)
    # a long text is quoted bounded
    long = "x" * 500
    agent3 = QueueAgent([(None, long), (None, long), (None, long)])
    output3, _ = _run_with(tmp_path / "long", agent3, spec, settings)
    assert not output3.ok and output3.failure.endswith(
        f' — text only: "{"x" * agent_main.TEXT_ONLY_CHARS}…"'
    )
    assert output3.failure.startswith("the agent returned no RequirementSet — text only")
    # an empty turn keeps the empty-turn sentence; a spoken one gets the text-turn one
    agent4 = QueueAgent([(None, ""), (None, sentence), (_requirement_set(), "")])
    output4, dir4 = _run_with(tmp_path / "mixed", agent4, spec, settings)
    assert output4.ok
    assert agent4.calls[1] == agent_main.EMPTY_TURN_REASK.format(model="RequirementSet")
    assert agent4.calls[2] == agent_main.TEXT_TURN_REASK.format(model="RequirementSet")
    events4 = _reask_events(dir4)
    assert [e["had_text"] for e in events4] == [False, True]
    assert [e["reask_had_text"] for e in events4] == [True, False]
    # filtered then filtered: the loop stops after the second `content_filtered`
    agent5 = QueueAgent([(None, "", "content_filtered"), (None, "", "content_filtered")])
    output5, dir5 = _run_with(tmp_path / "filtered", agent5, spec, settings)
    assert output5.failure == (
        "the agent returned no RequirementSet (stop reason content_filtered; re-ask content_filtered)"
    )
    assert len(agent5.calls) == 2 and len(_reask_events(dir5)) == 1


def test_text_that_is_the_model_is_the_artifact_without_a_re_ask(tmp_path: Path) -> None:
    """The gate's second chance, inside the container - prose carrying the model's JSON is
    the artifact, one call, one `text_parsed` event, no re-ask."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    agent = QueueAgent([(None, "Here it is:\n" + _model_json() + "\nDone.", "end_turn")])
    output, agent_dir = _run_with(tmp_path / "json", agent, spec, settings)
    assert output.ok and output.artifact is not None and output.artifact["status"] == "validated"
    assert len(agent.calls) == 1 and _reask_events(agent_dir) == []
    (event,) = _agent_events(agent_dir, agent_main.TEXT_PARSED_PHASE)
    assert event["role"] == "business" and event["model"] == "RequirementSet"
    # JSON that is not the model is prose: re-asked
    agent2 = QueueAgent([(None, '{"status": "validated"}'), (_requirement_set(), "")])
    output2, dir2 = _run_with(tmp_path / "not-the-model", agent2, spec, settings)
    assert output2.ok and len(agent2.calls) == 2 and len(_reask_events(dir2)) == 1
    assert _agent_events(dir2, agent_main.TEXT_PARSED_PHASE) == []


def test_author_never_returns_ok_without_an_artifact(tmp_path: Path) -> None:
    """The invariant: `ok` means the model came - never an empty artifact with prose."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    model = _requirement_set()
    scenarios: list[list[tuple[Any, ...]]] = [
        [(None, "")],
        [(None, "prose")],
        [(None, "prose"), (None, "")],
        [(None, ""), (None, "prose"), (None, "prose")],
        [(None, "", "content_filtered"), (None, "", "content_filtered")],
        [(None, "prose", "content_filtered"), (None, "", "content_filtered")],
        [(model, "")],
        [(None, ""), (model, "")],
        [(None, "prose"), (None, "prose"), (model, "")],
        [(None, _model_json())],
        [(None, '{"status": "validated"}')],
    ]
    for i, answers in enumerate(scenarios):
        agent = QueueAgent(list(answers))
        output, _ = _run_with(tmp_path / f"s{i}", agent, spec, settings)
        assert (not output.ok) or output.artifact is not None, (i, answers, output)
        assert output.ok == (output.artifact is not None), (i, answers, output)
        assert len(agent.calls) <= agent_main.MAX_REASKS + 1, (i, answers)


def test_exit_criteria_output_tool_or_re_ask(tmp_path: Path) -> None:
    """Output tool or re-ask: its acceptance cases."""
    settings = _settings(tmp_path)
    spec = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    prose = "Let me look at it before moving on."
    agent = QueueAgent([(None, prose, "end_turn"), (_requirement_set(), "", "tool_use")])
    output, agent_dir = _run_with(tmp_path / "a", agent, spec, settings)
    assert output.ok and output.artifact is not None and len(agent.calls) == 2
    assert "ended without calling the `RequirementSet` tool" in agent.calls[1]
    (event,) = _reask_events(agent_dir)
    assert event["had_text"] is True and event["reask_round"] == 1 and event["rescued"] is True
    agent2 = QueueAgent([(None, prose, "end_turn")] * 3)
    output2, dir2 = _run_with(tmp_path / "b", agent2, spec, settings)
    assert output2.ok is False and len(agent2.calls) == 3
    events = _reask_events(dir2)
    assert [e["reask_round"] for e in events] == [1, 2]
    assert all(e["rescued"] is False and e["reask_had_text"] is True for e in events)
    assert output2.failure.startswith(
        'the agent returned no RequirementSet (stop reason end_turn; re-asks end_turn, end_turn) — text only: "'
    )
    assert output2.text == prose
    agent3 = QueueAgent([(None, _model_json(), "end_turn")])
    output3, dir3 = _run_with(tmp_path / "c", agent3, spec, settings)
    assert output3.ok and output3.artifact is not None and len(agent3.calls) == 1
    assert len(_agent_events(dir3, agent_main.TEXT_PARSED_PHASE)) == 1
    agent4 = QueueAgent([(None, "", "content_filtered"), (None, "", "content_filtered")])
    output4, dir4 = _run_with(tmp_path / "d", agent4, spec, settings)
    assert not output4.ok and len(agent4.calls) == 2 and len(_reask_events(dir4)) == 1
    for name, out in (("a", output), ("c", output3)):
        assert out.ok and out.artifact is not None, name


def test_exit_criteria_agentcore_session_workspace_invariant(tmp_path: Path) -> None:
    """A building kind whose
    `/workspace` is not the given workspace is refused before the Lorekeeper client opens and before
    any model call - an `output.json` naming `WorkspaceNotMapped`; a link to the workspace passes; a
    non-building kind is never checked; no `workspace` given means no check (the docker default)."""
    from autonomous_agent.agent_main import WorkspaceNotMapped, check_workspace_mapping
    from autonomous_agent.agent_protocol import KIND_PREFLIGHT
    from autonomous_agent.nodes.test_preflight import PreflightReport

    settings = _settings(tmp_path, AA_IMPLEMENT_CODE="true")
    spec = AgentSpec(kind=KIND_PREFLIGHT, role="developer", label="developer[test_preflight]")
    inner = FakeAgent(
        PreflightReport(command="mvn test", tests_passed=1), tool_names=sorted(SANDBOX_TOOLS)
    )

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        return SimpleNamespace(
            integration=FakeAgent(None), test_preflight=SimpleNamespace(agent=inner)
        )

    workspace = tmp_path / "wt-x-1"
    workspace.mkdir()
    (workspace / "pom.xml").write_text("<project/>", encoding="utf-8")
    other = tmp_path / "image-workspace"  # the image's empty directory: not the workspace
    other.mkdir()
    link = tmp_path / "workspace-link"  # a link the server re-pointed at the workspace
    link.symlink_to(workspace)
    clients: list[dict[str, str]] = []

    def client_factory(s: Settings, env: dict[str, str]) -> FakeClient:
        clients.append(env)
        return FakeClient()

    agent_dir = _launch(tmp_path / "a", spec, settings)
    output = run_agent(
        agent_dir,
        env={},
        roles_builder=roles_builder,
        client_factory=client_factory,
        sandbox_factory=lambda s: object(),
        workspace=workspace,
        container_workspace=other,
    )
    assert output.ok is False and "WorkspaceNotMapped" in output.failure, output.failure
    assert str(other) in output.failure and str(workspace) in output.failure
    assert (
        clients == [] and inner.calls == []
    ), "refused before the client and before any model call"
    written = read_agent_output(agent_dir)
    assert written.ok is False and "WorkspaceNotMapped" in written.failure
    # Linked: `/workspace` is the workspace by inode -> the launch runs.
    agent_dir2 = _launch(tmp_path / "b", spec, settings)
    output2 = run_agent(
        agent_dir2,
        env={},
        roles_builder=roles_builder,
        client_factory=client_factory,
        sandbox_factory=lambda s: object(),
        workspace=workspace,
        container_workspace=link,
    )
    assert output2.ok and output2.model == "PreflightReport" and len(clients) == 1
    # A non-building kind is never checked.
    business = FakeAgent(_requirement_set())
    spec3 = AgentSpec(kind=KIND_ROLE, role="business", label="business")
    output3 = run_agent(
        _launch(tmp_path / "c", spec3, settings),
        env={},
        roles_builder=lambda s, **kw: SimpleNamespace(business=business, developer_factory=None),
        client_factory=client_factory,
        workspace=workspace,
        container_workspace=other,
    )
    assert output3.ok and output3.model == "RequirementSet"
    # No workspace given: no check (a plain run, or docker with nothing mounted).
    output4 = run_agent(
        _launch(tmp_path / "d", spec, settings),
        env={},
        roles_builder=roles_builder,
        client_factory=client_factory,
        sandbox_factory=lambda s: object(),
        container_workspace=other,
    )
    assert output4.ok
    # The check itself, and its default.
    assert check_workspace_mapping(spec, workspace, link) is None
    assert check_workspace_mapping(spec, workspace, workspace) is None
    assert check_workspace_mapping(spec3, workspace, other) is None
    assert check_workspace_mapping(spec, None, other) is None
    with pytest.raises(WorkspaceNotMapped):
        check_workspace_mapping(spec, workspace, other)
    with pytest.raises(WorkspaceNotMapped):
        check_workspace_mapping(spec, workspace, tmp_path / "absent")
    import inspect

    from autonomous_agent.roles.sandbox import SANDBOX_WORKING_DIR

    assert (
        inspect.signature(run_agent).parameters["container_workspace"].default
        == SANDBOX_WORKING_DIR
    )


@pytest.mark.parametrize(
    "kind,role,label,expected",
    [
        ("preflight", "developer", "developer[test_preflight]", True),
        ("child", "developer", "developer[S-1]", True),
        ("child", "developer", "developer[S-7]", True),
        ("role", "developer", "developer[integration]", True),
        ("role", "developer", "developer", True),
        ("role", "business", "business", False),
        ("role", "architect_design", "architect_design", False),
        ("researcher", "business", "business[research-1.1]", False),
        ("researcher", "architect_design", "architect_design[research-3.1]", False),
        ("researcher", "developer", "developer[research-1.1]", False),
        # the integration label makes a `role` kind the integration pass whatever its role says
        ("role", "business", "developer[integration]", True),
    ],
)
def test_builds_in_workspace_is_the_one_developer_family_predicate(
    kind: str, role: str, label: str, expected: bool
) -> None:
    """The agent server
    and `run_agent` decide "does this launch build in `/workspace`?" with one predicate, so a
    non-building session is never linked nor refused and a building one always is."""
    extra: dict[str, Any] = {}
    if kind == "child":
        extra["story"] = label[label.index("[") + 1 : -1]
    if kind == "researcher":
        extra["job"] = 1
    spec = AgentSpec(kind=kind, role=role, label=label, **extra)
    assert agent_main.builds_in_workspace(kind, role, label) is expected
    assert agent_main._builds(spec) is expected
    assert agent_main.builds_in_workspace(kind, role, label) == agent_main._builds(spec)


def _in_memory_tracer(monkeypatch: pytest.MonkeyPatch) -> Any:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(
        trace, "get_tracer", lambda name, *args, **kwargs: provider.get_tracer(name)
    )
    return exporter, provider


def _spans(exporter: Any, name: str) -> list[Any]:
    return [s for s in exporter.get_finished_spans() if s.name == name]


def test_run_agent_installs_sinks_and_span_per_detail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every local launch is observed - `run_agent` configures the exporters,
    installs the sinks at the settings' detail with the launch's attributes and runs under one
    `aa.launch` span; `off` installs nothing; a current span is reused; an exporter failure is a
    stderr line, never a failed launch."""
    from autonomous_agent import observability as obs

    monkeypatch.setattr(obs, "_INSTALLED", None)
    obs.uninstall_sinks()
    exporter, provider = _in_memory_tracer(monkeypatch)
    store = {"LOREKEEPER_AWS_ACCESS_KEY_ID": "AKIASTORE", "LOREKEEPER_S3_KB_BUCKET": "b"}
    enabled = {**store, "AGENT_OBSERVABILITY_ENABLED": "true", "AA_INVOCATION_ID": "aa-inv-1"}
    configured: list[dict[str, str]] = []

    def configure(env: Mapping[str, str], **kwargs: Any) -> str:
        configured.append(dict(env))
        return "none"

    monkeypatch.setattr(obs, "configure_exporters", configure)

    def roles_builder(s: Settings, **kwargs: Any) -> Any:
        return SimpleNamespace(business=FakeAgent(_requirement_set()), developer_factory=None)

    def launch(detail: str, env: dict[str, str], story: str | None = None) -> Any:
        settings = _settings(tmp_path, AA_OBSERVABILITY_DETAIL=detail)
        spec = (
            AgentSpec(kind=KIND_ROLE, role="business", label="business")
            if story is None
            else AgentSpec(kind="child", role="developer", label=f"developer[{story}]", story=story)
        )
        agent_dir = _launch(tmp_path / detail / (story or "role"), spec, settings)
        return run_agent(
            agent_dir,
            env=env,
            roles_builder=roles_builder,
            client_factory=lambda s, e: FakeClient(),
        )

    # detailed: exporters configured from the launch environment, sinks installed with the spec's
    # attributes, one launch span carrying them and the session baggage id.
    assert launch("detailed", enabled).ok
    assert configured and configured[-1]["AGENT_OBSERVABILITY_ENABLED"] == "true"
    installed = obs.installed_sinks()
    assert installed is not None and installed.detail == "detailed"
    assert (
        installed.attributes["aa.role"] == "business" and installed.attributes["aa.kind"] == "role"
    )
    assert installed.attributes["aa.run_id"] == "run-9"
    assert installed.attributes["aa.invocation_id"] == "aa-inv-1"
    (span,) = _spans(exporter, "aa.launch")
    assert span.attributes["aa.role"] == "business" and span.attributes["aa.run_id"] == "run-9"
    assert span.attributes["aa.invocation_id"] == "aa-inv-1"
    assert span.attributes["session.id"] == "aa-inv-1"
    # Without an invocation id in the environment the run id stands in (one process = one run).
    exporter.clear()
    assert launch("detailed", {**store, "AGENT_OBSERVABILITY_ENABLED": "true"}).ok
    (span,) = _spans(exporter, "aa.launch")
    assert (
        span.attributes["aa.invocation_id"] == "run-9" and span.attributes["session.id"] == "run-9"
    )
    # off: nothing installed, no span - whatever the environment says.
    exporter.clear()
    assert launch("off", enabled).ok
    assert obs.installed_sinks() is None and _spans(exporter, "aa.launch") == []
    # Observability not enabled: the sinks stay out and no span is opened.
    exporter.clear()
    assert launch("detailed", store).ok
    assert obs.installed_sinks() is None and _spans(exporter, "aa.launch") == []
    # A recording span already current (the AgentCore server's): reused, no second launch span.
    exporter.clear()
    with provider.get_tracer("test").start_as_current_span("server.launch"):
        assert launch("detailed", enabled).ok
    assert _spans(exporter, "aa.launch") == [] and len(_spans(exporter, "server.launch")) == 1
    # An exporter or sink failure is the observer's own: one stderr line, the launch still `ok`.
    exporter.clear()
    capsys.readouterr()

    def broken(env: Mapping[str, str], **kwargs: Any) -> str:
        raise RuntimeError("collector refused")

    monkeypatch.setattr(obs, "configure_exporters", broken)
    assert launch("detailed", enabled).ok
    err = capsys.readouterr().err
    assert "observability" in err and "collector refused" in err
    obs.uninstall_sinks()

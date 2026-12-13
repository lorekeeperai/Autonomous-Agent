"""Routing over the single-pass graph, driven end to end with deterministic role stand-ins.

Every test here builds the **real** `Graph` — the same object `cli.run_pipeline` builds — with
`nodes.base.FunctionNode` stand-ins for the four model-backed roles, drives it, and then asserts on
the artifacts, the trace log and the terminal document. Nothing is asserted about a node's internals:
the customer's rules are properties of a finished run, so they are checked where a human would check
them — in `status.md`, in `HALT.md`, in the execution artifacts directory.

Each role runs exactly once and there is nothing to iterate: `test_each_role_runs_exactly_once_*`
asserts that rule on invocation counts rather than inferring it from the graph's shape.

`tests/unit/test_edge_conditions.py` is the unit-level companion — one crafted `state` per gate,
asserting exactly one predicate is true and none of them raise. This file is the end-to-end half.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.cli import PipelineHalted, run_pipeline
from autonomous_agent.config import DEFAULT_SEGMENT_BATCH, Settings
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Implementation,
    IntegrationReport,
    Requirement,
    RequirementSet,
    Task,
    TaskPlan,
    UserStory,
)
from autonomous_agent.graph import RoleNodes, build_graph
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import RunLedger, new_run
from autonomous_agent.nodes.base import FunctionNode
from autonomous_agent.nodes.dev_pool import LEDGER_FAN_OUT, PHASE_FANOUT, build_dev_pool
from autonomous_agent.nodes.integration import PHASE_UNFINISHED
from autonomous_agent.nodes.segments import (
    PLAN_SEGMENTS,
    SEGMENT_DELEGATED,
    SEGMENT_DONE,
    PlanSketch,
    TaskDetails,
    TaskSkeleton,
)
from autonomous_agent.nodes.segments import (
    TRACE_NODE as SEGMENT_NODE,
)
from autonomous_agent.nodes.terminal import (
    BLOCKED_REQUIREMENTS,
    DESIGN_REJECTED,
    MALFORMED_PAYLOAD,
    NOTHING_IMPLEMENTED,
    PARTIAL_FAN_OUT,
    PIPELINE_ERROR,
    TASKS_REJECTED,
)
from autonomous_agent.triggers.base import Seed

pytestmark = pytest.mark.integration

#: The stakeholder prompt every run in this file starts from. Deliberately ordinary prose: several
#: tests below vary it to prove a prompt cannot shadow an artifact, and a baseline that was already
#: unusual would make those variations prove less.
DEFAULT_PROMPT = "Report how many campaigns exist."


# --- artifact fixtures -------------------------------------------------------------------------
#
# Built as real contract objects rather than as dicts, so a fixture that stops satisfying the schema
# fails here at import instead of arriving at a gate as an "unreadable payload" and passing a halt
# test for the wrong reason.


LOREKEEPER_GUIDANCE = GuidanceRecord(
    queries=["search_spaces requirement templates", "search_code acceptance criteria"],
    sources=["docs@main::CONTRIBUTING"],
    fallback_used=False,
    summary="Followed the house template found in the docs space.",
)

#: The purely additive record every routing fixture carries: these tests drive the gates' routing, and
#: a record naming no story or task is valid beside whatever stories or tasks a case builds.
ADDITIVE_BLAST_RADIUS = BlastRadius(summary="purely additive: no existing component is changed")


def steering_guidance(role: str) -> GuidanceRecord:
    """The fallback branch of the guidance rule: Lorekeeper held nothing, the steering file was used.

    `fallback_file` is read out of `ROLE_GUIDANCE` rather than spelled here, because
    `grounding.guidance.guidance_findings` compares the two and reports a mismatch as a finding in
    `status.md`. A hand-written path that drifted would therefore fail an assertion in a different
    test about a different subject.
    """
    return GuidanceRecord(
        queries=["search_spaces authoring guidance"],
        fallback_used=True,
        fallback_file=ROLE_GUIDANCE[role].steering_file,
        summary="Nothing specific was indexed, so the checked-in steering file was followed.",
    )


def requirement(rid: str) -> Requirement:
    return Requirement(
        id=rid,
        statement=f"Report the figure {rid} covers",
        input="a GET request with no parameters",
        logic="count the rows in the campaign store",
        measurable_output="an integer count",
        acceptance_criteria=[f"WHEN the endpoint is called THEN {rid} is satisfied"],
    )


def requirements(*ids: str, guidance: GuidanceRecord | None = None) -> RequirementSet:
    return RequirementSet(
        status="validated",
        markdown="# Requirements Document\n\n### Requirement 1\n\nThe system reports a count.\n",
        guidance=LOREKEEPER_GUIDANCE if guidance is None else guidance,
        requirements=[requirement(rid) for rid in ids],
    )


def story(sid: str, requirement_ids: list[str], *, test_plan: list[str] | None = None) -> UserStory:
    return UserStory(
        id=sid,
        requirement_ids=requirement_ids,
        title=f"Story {sid}",
        description="Add the count endpoint and its test",
        test_plan=(
            ["assert the count matches the number of rows in the store"]
            if test_plan is None
            else test_plan
        ),
        measurable_done="the endpoint returns 200 with an integer count",
    )


def design(*stories: UserStory, guidance: GuidanceRecord | None = None) -> Design:
    return Design(
        markdown="# Design Document\n\n```mermaid\nflowchart TD\n  client-->api\n```\n",
        stories=list(stories),
        guidance=steering_guidance("architect_design") if guidance is None else guidance,
        blast_radius=ADDITIVE_BLAST_RADIUS,
    )


def task(
    tid: str,
    requirement_ids: list[str],
    *,
    story_ids: Sequence[str] = ("S1",),
    depends_on: Sequence[str] = (),
    done: bool = False,
) -> Task:
    return Task(
        id=tid,
        title=f"Add the endpoint ({tid})",
        requirement_ids=requirement_ids,
        story_ids=list(story_ids),
        steps=["add the route", "add the test"],
        depends_on=list(depends_on),
        done=done,
    )


def task_plan(
    *tasks: Task,
    implementation: Implementation | None = None,
    guidance: GuidanceRecord | None = None,
) -> TaskPlan:
    ticked = "x" if implementation is not None else " "
    return TaskPlan(
        markdown=f"# Implementation Plan\n\n- [{ticked}] 1. Add the endpoint\n"
        "  - _Requirements: R1_\n",
        tasks=list(tasks),
        guidance=LOREKEEPER_GUIDANCE if guidance is None else guidance,
        blast_radius=ADDITIVE_BLAST_RADIUS,
        implementation=implementation,
    )


def implementation(
    *,
    files_added: Sequence[str] = ("app/main.py",),
    tests_added: Sequence[str] = ("tests/test_main.py",),
) -> Implementation:
    return Implementation(
        requirement_ids=["R1"],
        files_added=list(files_added),
        tests_added=list(tests_added),
        test_command="pytest -q",
    )


#: A validated one-requirement set, its design and its plan-only task plan: the happy path's inputs.
VALIDATED = requirements("R1")
DESIGN = design(story("S1", ["R1"]))
PLAN = task_plan(task("T1", ["R1"]))

BLOCKED = RequirementSet(
    status="blocked", blocked_reason="two of the stated requirements contradict each other"
)
#: A payload `req_gate` recognises as *shaped* like a RequirementSet and cannot validate — the shape
#: a live Business Agent produces when it answers in prose with a status word in it.
UNREADABLE_BUSINESS: dict[str, Any] = {"status": "ok"}

#: The files an implementing run's stand-in developer actually writes, so `nodes.workspace` can
#: verify the paths its `Implementation` claims. A fake that only narrated them would fail the run.
IMPLEMENTED_FILES = ("app/main.py", "tests/test_main.py")
IMPLEMENTED_PLAN = task_plan(task("T1", ["R1"], done=True), implementation=implementation())

EXECUTER: dict[str, Any] = {
    "build_ok": True,
    "tests_passed": 3,
    "tests_failed": 0,
    "failures": [],
    "status_markdown": "built and tested in the sandbox",
}

#: A two-requirement, two-story design, for the fan-out. Two stories because a width-1 fan-out asserts
#: almost nothing — the wave, the concurrency bound, the disjointness check and the merge's id-prefixing
#: all become trivial — and two is the widest wave the real corpus contains (nine 1s and seven 2s across
#: the 16 designs on disk, per `dev_pool.WAVE_LIMIT`). Neither story declares a dependency, so both land
#: in one wave and run concurrently.
TWO_REQUIREMENTS = requirements("R1", "R2")
TWO_STORY_DESIGN = design(
    # Disjoint `writes_under`: the rolling dispatcher lets two stories run at once only when their
    # declared write sets are disjoint — a story that declares nothing runs alone.
    story("S1", ["R1"]).model_copy(update={"writes_under": ["src/s1/"]}),
    story("S2", ["R2"]).model_copy(update={"writes_under": ["src/s2/"]}),
)

#: What a single Developer produces for that design: one plan covering both stories.
WHOLE_RUN_PLAN = task_plan(
    task("T1", ["R1"], story_ids=["S1"]), task("T2", ["R2"], story_ids=["S2"])
)

#: What each child produces for its own slice. **Both number their tasks `"1"`**, which is not an
#: untidiness to be fixed: every real plan on disk numbers from `"1"`, so every slice collides on almost
#: every id, and `dev_pool.merge_task_plans`' prefixing (`S1/1`, `S2/1`) is what keeps
#: `task_gate._check_task_order` from crashing with a `KeyError` instead of refusing.
SLICE_PLANS: dict[str, TaskPlan] = {
    "S1": task_plan(task("1", ["R1"], story_ids=["S1"])),
    "S2": task_plan(task("1", ["R2"], story_ids=["S2"])),
}


# --- the harness -------------------------------------------------------------------------------


class RoleNode(FunctionNode):
    """A role stand-in that returns a fixed payload, and counts how often it was invoked.

    The count is the point. "Business, Solutions-Architect and Developer each run exactly once" is
    the customer's requirement, and counting invocations is the only way to assert it *about a run*
    rather than about the graph's shape (`tests/unit/` covers the topology). `inputs` records what
    the node was handed, which is a fact about the wiring.
    """

    def __init__(self, name: str, payload: Any, *, raises: BaseException | None = None) -> None:
        self.payload = payload
        self.raises = raises
        self.calls = 0
        self.inputs: list[str] = []
        super().__init__(self._emit, name=name)

    def _emit(self, task_text_in: str, invocation_state: dict[str, Any]) -> Any:
        self.calls += 1
        self.inputs.append(task_text_in)
        # `raises` is how a role failure is driven through the real graph. The count is bumped first:
        # "the role ran and then failed" is the case under test, and a stand-in that failed before
        # counting would make `calls` disagree with what the trace log records.
        if self.raises is not None:
            raise self.raises
        return self.payload


def build_settings(tmp_path: Path, *, implement: bool = False, fan_out: bool = False) -> Settings:
    """Settings rooted entirely inside `tmp_path`, including the execution artifacts directory.

    `AA_ARTIFACTS_DIR` is passed explicitly rather than left to `conftest`'s session-wide default,
    because several tests assert that a run wrote into *its* artifacts directory and that exactly one
    such directory exists. A shared default would make that a count over every test in the session.

    `fan_out` is spelled out for every run rather than left to default, because the whole point of the
    fan-out tests below is that a fan-out run and a single-Developer run are indistinguishable by route —
    so a checked-in configuration turning it on would make the *comparison* tests pass while comparing a
    fan-out against itself.

    `AA_SEGMENT_AUTHORING` is deliberately **not** spelled out, unlike `fan_out`: it defaults on, the
    stand-in roles are `FunctionNode`s that `SegmentedAuthor` delegates to whole, and the fan-out children
    answer a sketch plus batches (`AgentResultRole`), so every route here is driven with segmentation in
    the state an ordinary run has.
    """
    return Settings.from_env(
        {
            "LOREKEEPER_PYTHON": "/x",
            "AA_RUNS_DIR": str(tmp_path / "runs"),
            "AA_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
            "AA_IMPLEMENT_CODE": "true" if implement else "false",
            "AA_FAN_OUT_DEVELOPERS": "true" if fan_out else "false",
            # `AA_CONTAINED_ROLES` is pinned **off**, for `fan_out`'s reason: the routes here are driven
            # with `RoleNodes` stand-ins that carry no dispatcher, and under the switch `build_graph`
            # records one `container`/`in_process` event that every trace-order pin below would then
            # have to name, while the CLI tests' Executer lifecycle is skipped in the contained shape.
            # The contained shape has its own tests (`tests/unit/test_contained_graph.py`).
            "AA_CONTAINED_ROLES": "false",
        }
    )


class AgentResultRole:
    """An Executer stand-in that returns an `AgentResult`, which is what the real role returns.

    Every other role stand-in in this suite is a `FunctionNode`, which drives only the pass-through
    arm of `nodes/integration.py::_as_multiagent_result` through a real `Graph`. This drives the
    production arm: wrap the `AgentResult`, keep it as the `NodeResult`'s `result` so
    `get_agent_results()` flattens to it and `_build_node_input` stringifies
    `structured_output.model_dump_json()`. Both SDK behaviours it depends on are outside this repo.

    `metrics` carries a real `EventLoopMetrics` because the wrapper reads `accumulated_usage` off it,
    and `calls` is kept so `Driven.calls` reads the same shape it reads from a `RoleNode`.

    **It is also a fan-out child, and a child is segmented** — `settings.segment_authoring` is on by
    default, so `DevPool._authored` asks this object for a `PlanSketch` and then for one
    `TaskDetails` per batch instead of for the `TaskPlan` in one call. The `structured_output_model`
    keyword is therefore honoured: `report` is taken apart by `_segment_answers` and handed back one
    call at a time, in order. A model nobody queued is an `AssertionError` naming it, not a silent
    `None` the engine would report as "the segment returned no ...". The Executer path asks for no
    model, so the queue is never built and `report` is returned whole.
    """

    def __init__(self, report: Any) -> None:
        self.report = report
        self.calls = 0
        self.name = "integration"
        self.messages: list[Any] = []
        self.answers: list[Any] | None = None

    def _answer(self, model: type[Any]) -> Any:
        """The next queued answer, refused unless it is the model that was asked for."""
        if self.answers is None:
            self.answers = _segment_answers(self.report)
        assert self.answers, f"nothing left to answer with, and {model.__name__} was asked for"
        answer = self.answers.pop(0)
        assert isinstance(
            answer, model
        ), f"asked for {model.__name__}, queued {type(answer).__name__}"
        return answer

    async def invoke_async(
        self,
        task: Any,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: type[Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        from strands.agent.agent_result import AgentResult
        from strands.telemetry.metrics import EventLoopMetrics
        from strands.types.content import ContentBlock, Message
        from strands.types.event_loop import Usage

        self.calls += 1
        metrics = EventLoopMetrics()
        metrics.accumulated_usage = Usage(
            inputTokens=700 * self.calls, outputTokens=90 * self.calls, totalTokens=790 * self.calls
        )
        return AgentResult(
            stop_reason="end_turn",
            message=Message(role="assistant", content=[ContentBlock(text="built it")]),
            metrics=metrics,
            state={},
            structured_output=(
                self.report
                if structured_output_model is None
                else self._answer(structured_output_model)
            ),
        )


def _segment_answers(plan: Any) -> list[Any]:
    """`plan` taken apart into the one `PlanSketch` plus the `TaskDetails` a segmented child emits.

    Split by `PLAN_SEGMENTS.group` at the engine's own default size, so the number of calls a child makes
    here is the number a paid child would make for the same plan — one, for a one-story slice whose tasks
    fit a batch. Not shared with `tests/unit/test_task_gate.py::_assembled`, which does the same split for
    the gate: a shared home would make one test module import another.
    """
    if not isinstance(plan, TaskPlan):
        return []
    sketch = PlanSketch(
        markdown=plan.markdown,
        guidance=plan.guidance,
        blast_radius=plan.blast_radius,
        implementation=plan.implementation,
        unfinished=list(plan.unfinished),
        deviations=list(plan.deviations),
        tasks=[
            TaskSkeleton(
                id=t.id,
                title=t.title,
                requirement_ids=list(t.requirement_ids),
                story_ids=list(t.story_ids),
                depends_on=list(t.depends_on),
                intent=f"write {t.id}",
            )
            for t in plan.tasks
        ],
    )
    # A detail call writes no steps: the batch is the plan's tasks without them, which is what
    # `TaskDetails` accepts.
    by_id = {t.id: t.model_copy(update={"steps": []}) for t in plan.tasks}
    groups = PLAN_SEGMENTS.group(sketch.tasks, DEFAULT_SEGMENT_BATCH)
    return [sketch] + [TaskDetails(tasks=[by_id[s.id] for s in group]) for group in groups]


class StoryDevelopers:
    """`roles.factory.developer_factory`'s stand-in: one child per story, and the ids it was asked for.

    **`built` is the point of the class.** A fan-out is N Agents inside *one* node, so "the node ran
    once" and "one child was built per story" are two different facts — and only asserting both
    distinguishes a real fan-out from a dispatcher that found no stories and quietly ran nothing, which
    `DevPool._without_a_design` can produce and which every route assertion in this file would pass.

    A child returns an `AgentResult`, through `AgentResultRole`, because that is what a real Agent
    returns and `dev_pool._plan_of` reads `structured_output` off it. A `FunctionNode` stand-in carries
    none, so every child would contribute nothing and the merge would refuse the run — passing a halt
    test for entirely the wrong reason. `RoleNode(raises=...)` is the failing child, since a raise out of
    `invoke_async` is what `DevPool._child` catches.
    """

    def __init__(
        self, plans: dict[str, TaskPlan], *, raises: dict[str, BaseException] | None = None
    ) -> None:
        self.plans = plans
        self.raises = raises or {}
        self.built: list[str] = []

    def __call__(self, story: str, writes_under: Any = None) -> Any:
        self.built.append(story)
        if story in self.raises:
            return RoleNode(story, None, raises=self.raises[story])
        return AgentResultRole(self.plans[story])


def role_nodes(
    *,
    business: Any = None,
    design_payload: Any = None,
    plan: Any = None,
    executer: Any = None,
    executer_raises: BaseException | None = None,
    executer_node: Any = None,
    developer_factory: Any = None,
    implement: bool = False,
) -> RoleNodes:
    """Four fresh `RoleNode`s, so invocation counts belong to one run rather than to the module.

    `executer` is built only for an implementing run: `build_graph` refuses `implement_code` with no
    Executer node, and a plan-only graph has no path to one, so handing it a node anyway would hide
    which configuration a test is actually exercising.

    `executer_raises` drives a failure inside the Executer, which `graph.py` wraps in
    `nodes/integration.py` so that it is reported rather than fatal. It is the Executer's alone:
    the Developer's failure ends the run with a `HALT.md`.

    `executer_node` replaces the stand-in wholesale, for the one case a `FunctionNode` cannot express:
    a role that returns an `AgentResult`, which is what the real Executer returns. See
    `AgentResultRole`.

    `developer_factory` is what `settings.fan_out_developers` needs in order to be honoured — see
    `StoryDevelopers`. The `developer` stand-in is still built and still passed, because on a fan-out run
    it becomes the dispatcher's *fallback* rather than being discarded, and a test that asserts it was
    never invoked needs it to exist.
    """
    return RoleNodes(
        business=RoleNode("business", VALIDATED if business is None else business),
        architect_design=RoleNode(
            "architect_design", DESIGN if design_payload is None else design_payload
        ),
        developer=RoleNode("developer", PLAN if plan is None else plan),
        integration=(
            (
                executer_node
                if executer_node is not None
                else RoleNode(
                    "integration",
                    EXECUTER if executer is None else executer,
                    raises=executer_raises,
                )
            )
            if implement
            else None
        ),
        developer_factory=developer_factory,
    )


@dataclass
class Driven:
    """One finished run, with the handful of views every test below reads it through."""

    ledger: RunLedger
    settings: Settings
    roles: RoleNodes
    result: Any

    @property
    def run_dir(self) -> Path:
        return Path(self.ledger["run_dir"])

    @property
    def artifacts_dir(self) -> Path:
        return Path(self.ledger["artifacts_dir"])

    @property
    def executed(self) -> list[str]:
        return [node.node_id for node in self.result.execution_order]

    @property
    def status_md(self) -> Path:
        return self.run_dir / "status.md"

    @property
    def halt_md(self) -> Path:
        return self.run_dir / "HALT.md"

    @property
    def calls(self) -> dict[str, int]:
        counted = {}
        for role in ("business", "architect_design", "developer", "integration"):
            node = getattr(self.roles, role)
            if node is not None:
                counted[role] = node.calls
        return counted

    @property
    def events(self) -> list[dict[str, Any]]:
        return [
            json.loads(line)
            for line in (self.run_dir / "trace.jsonl").read_text().splitlines()
            if line.strip()
        ]

    @property
    def fan_out(self) -> dict[str, Any]:
        """The fan-out's own record, off the ledger rather than out of `trace.jsonl`.

        Both copies exist and they carry the same facts; the ledger one is what survives a crash and
        what a consumer outside the graph reads without parsing the log. `{}` on a run that never
        fanned out, so a test can say so without a `KeyError`.
        """
        record = self.ledger.get(LEDGER_FAN_OUT)
        return record if isinstance(record, dict) else {}


async def drive_graph(
    tmp_path: Path,
    *,
    implement: bool = False,
    business: Any = None,
    design_payload: Any = None,
    plan: Any = None,
    executer: Any = None,
    executer_raises: BaseException | None = None,
    executer_node: Any = None,
    fan_out: Any = None,
    prompt: str = DEFAULT_PROMPT,
    workspace_files: Sequence[str] = (),
    run_id: str = "r1",
) -> Driven:
    """Build a run, write any workspace files it needs, drive the real graph, return the result.

    `workspace_files` exists because `nodes.workspace.path_findings` checks a claimed path against
    the filesystem: an implementing stand-in that reported files without writing them would fail
    every happy-path assertion for a reason that has nothing to do with routing.

    `fan_out` is a `developer_factory` (see `StoryDevelopers`), and passing one is what turns
    `settings.fan_out_developers` on: the two are set together because `build_graph` refuses the setting
    without a factory, and a test that could reach that refusal by forgetting an argument would be
    exercising the refusal rather than the fan-out.
    """
    settings = build_settings(tmp_path, implement=implement, fan_out=fan_out is not None)
    ledger = new_run(settings, run_id)
    workspace = Path(ledger["workspace"])
    for relative in workspace_files:
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# generated by the stand-in developer\n")
    roles = role_nodes(
        business=business,
        design_payload=design_payload,
        plan=plan,
        executer=executer,
        executer_raises=executer_raises,
        executer_node=executer_node,
        developer_factory=fan_out,
        implement=implement,
    )
    graph = build_graph(roles, ledger, settings)
    result = await graph.invoke_async(prompt, invocation_state=ledger)
    return Driven(ledger, settings, roles, result)


# --- the happy paths ---------------------------------------------------------------------------


async def test_the_plan_only_path_delivers_three_documents_to_both_roots(tmp_path: Path) -> None:
    """The headline requirement of a default run, asserted in the place the customer collects it.

    A plan-only run's whole deliverable is `requirements.md`, `design.md` and `tasks.md`, and the
    requirement is that each is *saved to the artifacts directory* — not merely written somewhere
    under `runs/`. The artifacts-directory copy is made by `ledger.write_spec_artifact`, whose second
    half deliberately degrades to a trace note rather than raising, so nothing else in the pipeline
    would notice it silently never happening. Hence the explicit assertion on both roots.
    """
    driven = await drive_graph(tmp_path)

    assert driven.executed == [
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "run_report",
    ]
    assert not driven.halt_md.exists()
    assert driven.status_md.is_file()
    for name in ("requirements.md", "design.md", "tasks.md"):
        assert (driven.run_dir / name).is_file(), f"{name} missing from the run directory"
        assert (driven.artifacts_dir / name).is_file(), f"{name} missing from the artifacts dir"

    status = driven.status_md.read_text()
    assert "**Mode:** plan only" in status
    assert "| R1 | T1 — Add the endpoint (T1) | S1 | planned |" in status
    assert "Every requirement is cited by at least one task." in status
    assert str(driven.artifacts_dir) in status, "the report names where the deliverable copy went"


async def test_the_implement_path_reports_the_work_that_landed(tmp_path: Path) -> None:
    """`AA_IMPLEMENT_CODE=true`: the same three documents, plus evidence the code exists.

    The claimed paths are really written into the workspace, because `task_gate` checks every one of
    them against the filesystem before it accepts the plan. That check is what makes `status.md`'s
    Implementation section a record rather than the developer's narration of one — and `diff.patch`
    is the authoritative form of it, which only an implementing run produces.
    """
    driven = await drive_graph(
        tmp_path, implement=True, plan=IMPLEMENTED_PLAN, workspace_files=IMPLEMENTED_FILES
    )

    assert driven.executed == [
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "integration",
        "run_report",
    ]
    assert not driven.halt_md.exists()
    status = driven.status_md.read_text()
    assert "**Mode:** implemented" in status
    assert "**Build:** ok · **Tests passed:** 3 · **Tests failed:** 0" in status
    assert "| R1 | T1 — Add the endpoint (T1) | S1 | done |" in status
    assert "`app/main.py`" in status and "`tests/test_main.py`" in status
    assert (driven.run_dir / "implementation.json").is_file()
    assert (driven.run_dir / "diff.patch").is_file()
    assert "+# generated by the stand-in developer" in (driven.run_dir / "diff.patch").read_text()
    for name in ("requirements.md", "design.md", "tasks.md"):
        assert (driven.artifacts_dir / name).is_file(), name


@pytest.mark.parametrize(
    ("implement", "expected"),
    [
        (False, {"business": 1, "architect_design": 1, "developer": 1}),
        (True, {"business": 1, "architect_design": 1, "developer": 1, "integration": 1}),
    ],
    ids=["plan only", "implementing"],
)
async def test_each_role_runs_exactly_once(
    tmp_path: Path, implement: bool, expected: dict[str, int]
) -> None:
    """The customer's requirement, tested directly rather than inferred from the graph's shape.

    `graph.py` argues the property from topology — no edge leads backwards, so no role can be
    revisited — and `tests/unit/` asserts that topology. This asserts the consequence, by counting
    invocations of the role nodes themselves, because the two can come apart: a retry inside a node,
    a reset-on-revisit setting, or a second entry point would leave the shape intact and run a role
    twice. Both configurations are checked, since the implement/plan-only branch is a difference in
    the graph that is built.
    """
    kwargs: dict[str, Any] = (
        {"implement": True, "plan": IMPLEMENTED_PLAN, "workspace_files": IMPLEMENTED_FILES}
        if implement
        else {}
    )
    driven = await drive_graph(tmp_path, **kwargs)

    assert not driven.halt_md.exists(), driven.halt_md.read_text()
    assert driven.calls == expected
    for node_id in expected:
        assert driven.executed.count(node_id) == 1, node_id


# --- every halt path, one test each ------------------------------------------------------------


async def test_blocked_requirements_halt_before_the_architect_is_asked_anything(
    tmp_path: Path,
) -> None:
    """The Business Agent's own refusal: requirement definition could not be completed.

    It must stop *and explain*, not merely stop, and it must stop before a design exists — a design
    for requirements nobody could agree on is work spent on a question a human has to answer.
    """
    driven = await drive_graph(tmp_path, business=BLOCKED)

    assert "escalate" in driven.executed
    assert driven.roles.architect_design.calls == 0
    assert driven.roles.developer.calls == 0
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {BLOCKED_REQUIREMENTS}" in halt
    assert "contradict" in halt
    assert not driven.status_md.exists()


async def test_a_business_payload_the_gate_cannot_read_reaches_a_human(tmp_path: Path) -> None:
    """`req_gate`'s third exit, which exists because neither a node nor a predicate may raise.

    A `ValidationError` from inside the node — or worse, from an edge condition, where Strands'
    `should_traverse` has no exception handling — ends the run at `Status.FAILED` with no `escalate`,
    no `HALT.md` and no explanation. The gate returns a refusal payload instead, and this asserts the
    human-readable end of that: a named reason and the parser's own complaint.
    """
    driven = await drive_graph(tmp_path, business=UNREADABLE_BUSINESS)

    assert "escalate" in driven.executed
    assert driven.roles.architect_design.calls == 0
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {MALFORMED_PAYLOAD}" in halt
    assert "could not read a RequirementSet" in halt
    assert not driven.status_md.exists()


async def test_a_design_that_leaves_a_requirement_uncovered_halts(tmp_path: Path) -> None:
    """Traceability is a set difference over ids, checked against what `req_gate` recorded.

    There is no later reviewer to notice the gap — each role runs once — so a design covering one of
    two requirements has to be refused here or never at all. It is judged against
    `ledger["requirement_ids"]` rather than against anything the design says about its own coverage.
    """
    driven = await drive_graph(
        tmp_path,
        business=requirements("R1", "R2"),
        design_payload=design(story("S1", ["R1"])),
    )

    assert "escalate" in driven.executed
    assert driven.roles.developer.calls == 0, "the Developer is never handed an untraceable design"
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {DESIGN_REJECTED}" in halt
    assert "no story covers requirement(s): R2" in halt
    assert not driven.status_md.exists()


async def test_a_story_whose_test_plan_is_all_review_time_verification_halts(
    tmp_path: Path,
) -> None:
    """`UndeliverableTestPlan`: the one deferral case that cannot be repaired in band.

    A test-plan item that can only be discharged against the finished change — a `git status`, the
    diff, a sibling checkout, a running service — is deferred out of the story rather than refused,
    because the rest of the story is sound. A story left with *nothing* buildable is different:
    the design gave a requirement no in-module work at all, which is a decision a human owns. The
    exception's own name reaches `HALT.md`, because "UndeliverableTestPlan" tells a reader what to
    fix where "TraceabilityError" sends them looking for a missing id.
    """
    driven = await drive_graph(
        tmp_path,
        design_payload=design(
            story(
                "S1",
                ["R1"],
                test_plan=[
                    "Confirm via git status that ts-admin-basic-info-service has zero modified files"
                ],
            )
        ),
    )

    assert "escalate" in driven.executed
    assert driven.roles.developer.calls == 0
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {DESIGN_REJECTED}" in halt
    assert "UndeliverableTestPlan" in halt
    assert not driven.status_md.exists()


async def test_a_task_plan_citing_an_unknown_requirement_halts(tmp_path: Path) -> None:
    """ "Every task references the specific requirement(s) it refers to", as an assertion.

    A citation of an id no `Requirement` carries breaks the requirement -> task chain the run is
    scored on, and `task_gate` is the last place anything is checked. The refusal names the task and
    the id, because with no repair round the detail text is all a human is given.
    """
    driven = await drive_graph(tmp_path, plan=task_plan(task("T1", ["R9"])))

    assert "escalate" in driven.executed
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {TASKS_REJECTED}" in halt
    assert "task T1 cites unknown requirement R9" in halt
    assert not driven.status_md.exists()


async def test_a_task_plan_that_leaves_a_requirement_uncovered_halts(tmp_path: Path) -> None:
    """The other direction of the same rule: a requirement no task discharges.

    Checked separately from the design's coverage because the two can disagree — the architect may
    cover R2 with a story the Developer then plans nothing for — and this is the failure a
    traceability matrix cannot show, since a requirement with no task produces no row.
    """
    driven = await drive_graph(
        tmp_path,
        business=requirements("R1", "R2"),
        design_payload=design(story("S1", ["R1"]), story("S2", ["R2"])),
        plan=task_plan(task("T1", ["R1"], story_ids=["S1"])),
    )

    assert "escalate" in driven.executed
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {TASKS_REJECTED}" in halt
    assert "no task covers requirement(s): R2" in halt
    assert not driven.status_md.exists()


async def test_a_task_plan_with_a_dependency_cycle_halts(tmp_path: Path) -> None:
    """`depends_on` is only the order a human would work the tasks in — so a cycle is unworkable.

    Nothing schedules waves from it: a plan whose tasks each wait on the other cannot be started at
    either end, and the refusal names the set that would not peel so a human knows which tasks to
    look at.
    """
    driven = await drive_graph(
        tmp_path,
        plan=task_plan(
            task("T1", ["R1"], depends_on=["T2"]), task("T2", ["R1"], depends_on=["T1"])
        ),
    )

    assert "escalate" in driven.executed
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {TASKS_REJECTED}" in halt
    assert "dependency cycle among tasks: ['T1', 'T2']" in halt
    assert not driven.status_md.exists()


async def test_an_implementation_attached_to_a_plan_only_run_halts(tmp_path: Path) -> None:
    """Arithmetic, not judgement: the Developer had no write tool, so this cannot be an artifact.

    With `implement_code` false, `roles.factory.developer_allowed_tools` omits the write tool
    entirely, so nothing the plan reports here could have reached the filesystem. Accepting it would
    put ticked checkboxes and a `done` traceability matrix in front of a human for code that does not
    exist, which is the outcome this pipeline treats as worse than stopping.
    """
    driven = await drive_graph(
        tmp_path,
        plan=task_plan(task("T1", ["R1"], done=True), implementation=implementation()),
    )

    assert "escalate" in driven.executed
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {TASKS_REJECTED}" in halt
    assert "configured not to implement code" in halt
    assert "AA_IMPLEMENT_CODE=1" in halt, "the halt names the fix, not just the fault"
    assert not driven.status_md.exists()


async def test_an_implementation_whose_every_claimed_path_is_imaginary_halts(
    tmp_path: Path,
) -> None:
    """`nothing_implemented`: no verified file anywhere, so there is nothing to report on.

    A *partial* finding travels as a finding (see the next test), because the code may be on disk
    while only the report is wrong. When every claimed path fails, that reading is not available:
    there is no evidence the run produced any code, and a `status.md` with a `done` matrix would be
    describing work that does not exist. The Executer is never reached, so nothing gets to build a
    plan whose files are absent.
    """
    driven = await drive_graph(tmp_path, implement=True, plan=IMPLEMENTED_PLAN, workspace_files=())

    assert "escalate" in driven.executed
    assert driven.calls["integration"] == 0, "an Executer node exists but is never reached"
    halt = driven.halt_md.read_text()
    assert f"# Run halted — {NOTHING_IMPLEMENTED}" in halt
    assert "app/main.py" in halt and "tests/test_main.py" in halt
    assert "not a file inside the run workspace" in halt
    assert not driven.status_md.exists()
    assert (
        driven.run_dir / "implementation.json"
    ).is_file(), "the claim is banked before the refusal, so a human can read what was claimed"


async def test_a_partial_path_finding_is_reported_rather_than_halting(tmp_path: Path) -> None:
    """The other side of the same evidence, and the reason the split is a judgement worth making.

    One claimed path verifies and one does not. There is nobody to hand a correction to, so refusing
    would discard code that exists in order to punish a mislabelled field. The finding travels
    instead — into `ledger["unverified"]`, `task_gate`'s trace event and the run's report — and the
    run reaches `run_report` with the unverified claim named in `status.md`, where a human reads
    exactly which claim did not check out.
    """
    driven = await drive_graph(
        tmp_path,
        implement=True,
        plan=task_plan(
            task("T1", ["R1"], done=True),
            implementation=implementation(
                files_added=["app/never-written.py"], tests_added=["tests/test_main.py"]
            ),
        ),
        workspace_files=("tests/test_main.py",),
    )

    assert "run_report" in driven.executed
    assert "escalate" not in driven.executed
    assert not driven.halt_md.exists()
    status = driven.status_md.read_text()
    assert "app/never-written.py" in status
    assert "findings about the report, not errors found in the code" in status
    assert driven.ledger["unverified"] == {
        "app/never-written.py": "not a file inside the run workspace"
    }


# --- the pipeline's hard floor -----------------------------------------------------------------


_OUTCOMES: list[tuple[str, dict[str, Any], bool]] = [
    ("the plan-only happy path", {}, True),
    (
        "an implementing run whose files landed",
        {"implement": True, "plan": IMPLEMENTED_PLAN, "workspace_files": IMPLEMENTED_FILES},
        True,
    ),
    ("blocked requirements", {"business": BLOCKED}, False),
    ("a business payload the gate cannot read", {"business": UNREADABLE_BUSINESS}, False),
    (
        "a design covering one of two requirements",
        {"business": requirements("R1", "R2"), "design_payload": design(story("S1", ["R1"]))},
        False,
    ),
    (
        "a task plan with a dependency cycle",
        {
            "plan": task_plan(
                task("T1", ["R1"], depends_on=["T2"]), task("T2", ["R1"], depends_on=["T1"])
            )
        },
        False,
    ),
    (
        "an implementation whose every path is imaginary",
        {"implement": True, "plan": IMPLEMENTED_PLAN},
        False,
    ),
    (
        "an implementation whose paths partly verify",
        {
            "implement": True,
            "plan": task_plan(
                task("T1", ["R1"], done=True),
                implementation=implementation(
                    files_added=["app/never-written.py"], tests_added=["tests/test_main.py"]
                ),
            ),
            "workspace_files": ("tests/test_main.py",),
        },
        True,
    ),
    # An Executer that raised *completes* the run: one more way to reach the `status.md` side of
    # the exclusive-or.
    (
        "an executer that raised",
        {
            "implement": True,
            "plan": IMPLEMENTED_PLAN,
            "workspace_files": IMPLEMENTED_FILES,
            "executer_raises": RuntimeError("the container went away"),
        },
        True,
    ),
]


@pytest.mark.parametrize(
    ("kwargs", "completes"),
    [(kwargs, completes) for _, kwargs, completes in _OUTCOMES],
    ids=[label for label, _, _ in _OUTCOMES],
)
async def test_a_run_ends_in_exactly_one_of_status_md_or_halt_md(
    tmp_path: Path, kwargs: dict[str, Any], completes: bool
) -> None:
    """The pipeline's floor, as an exclusive-or over both outcomes and every routed path to them.

    "A run either completes with `status.md` or halts with `HALT.md`; there is no silent third
    outcome" is asserted over a spread of cases rather than once on the happy path. Both directions
    matter: a missing document is the silent third outcome, and *both* documents is a run reporting
    success and failure at the same time.
    """
    driven = await drive_graph(tmp_path, **kwargs)

    assert driven.status_md.exists() is completes
    assert driven.halt_md.exists() is (not completes)


async def test_an_exception_no_gate_routes_still_produces_a_halt_document(tmp_path: Path) -> None:
    """The run-level backstop, which is `cli._drive_or_halt`'s entire job.

    No gate can route a failure nobody anticipated — a `StructuredOutputException`, Bedrock
    throttling, a bug — and every one of those must end in a `HALT.md` rather than a bare traceback.
    The raise is put in a role node rather than in a gate: the gates are the paths that *are* routed.
    """
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "r1")

    def explode(task_text_in: str, invocation_state: dict[str, Any]) -> Any:
        raise RuntimeError("Bedrock said no")

    roles = role_nodes()
    roles.architect_design = FunctionNode(explode, name="architect_design")
    seed = Seed(prompt=DEFAULT_PROMPT, source="cli", reference=None)

    with pytest.raises(PipelineHalted, match="Bedrock said no"):
        await run_pipeline(seed, roles, settings, "r1", lambda i: "1", ledger=ledger)

    halt = (Path(ledger["run_dir"]) / "HALT.md").read_text()
    assert f"# Run halted — {PIPELINE_ERROR}" in halt
    assert "RuntimeError" in halt
    assert "Bedrock said no" in halt
    assert not (Path(ledger["run_dir"]) / "status.md").exists()


# --- the Executer is the one role whose failure is not the run's ---------------------------------
#
# Everything above this line treats a raise inside a role as the end of the run, because for three
# of the four roles it is: an authority role that failed produced no artifact for anything
# downstream to work from. The Executer is different: the tree it builds and tests is already on
# disk and already gate-checked when it runs, so a failure there must not lose `status.md`,
# `diff.patch`, the traceability matrix and the fulfilment annotation.
#
# So the Executer stage catches its own failures (`nodes/integration.py`) and returns a report saying
# it did not finish. The graph keeps its shape — same nodes, same edges, acyclic, one pass —
# because the wrapping happens at `add_node` and the node id is passed explicitly.


async def test_an_executer_that_raised_still_lets_the_run_report_what_it_produced(
    tmp_path: Path,
) -> None:
    """A run whose Executer raised still completes with its whole report.

    `diff.patch` is named explicitly because it is produced only by an *implementing* run and only
    from inside `run_report`, so it proves the run reached the report. The reason has to be visible
    in the header's notes as well as in the sections, because readers take the header at face value.
    """
    driven = await drive_graph(
        tmp_path,
        implement=True,
        plan=IMPLEMENTED_PLAN,
        workspace_files=IMPLEMENTED_FILES,
        executer_raises=RuntimeError("the container went away"),
    )

    assert driven.executed == [
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "integration",
        "run_report",
    ]
    assert not driven.halt_md.exists()
    status = driven.status_md.read_text()
    assert "**Build:** not attempted (the integration pass did not finish)" in status
    assert "**Build:** failed" not in status, "there was no build for this to be a verdict on"
    assert "**The integration pass did not finish, so nothing here is a build verdict.**" in status
    assert "RuntimeError: the container went away" in status
    assert "| R1 | T1 — Add the endpoint (T1) | S1 | done |" in status
    assert (driven.run_dir / "diff.patch").is_file(), "b4 lost this"
    assert "+# generated by the stand-in developer" in (driven.run_dir / "diff.patch").read_text()
    assert "Every requirement is cited by at least one task." in status
    for name in ("requirements.md", "design.md", "tasks.md"):
        assert (driven.artifacts_dir / name).is_file(), name
    # `report()` writes this last, after the coverage join and after
    # `annotate_requirements_document` — so its presence is what says the whole node ran and not
    # merely that a file with a build line in it appeared. The fulfilment annotation is on that same
    # path; it is asserted through here rather than by reading the document, because these
    # fixtures' requirement ids (`R1`) do not match the `### Requirement N` headings the annotator
    # resolves, so it correctly declines on the happy path too.
    events = [
        json.loads(line)
        for line in (driven.run_dir / "trace.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [e for e in events if e.get("node") == "run_report" and e.get("phase") == "exit"]


async def test_the_reason_the_executer_stage_stopped_is_recorded_in_the_trace_log(
    tmp_path: Path,
) -> None:
    """The audit half, and it must not disturb the two consumers that share the file.

    `nodes/terminal.py` builds the traceability matrix from `phase == "exit"` events and the guidance
    table from `node == "guidance"`, and both of those are computed *after* this event is written in
    the same run — so asserting the matrix and the guidance table still render is the end-to-end form
    of "the new event kind is invisible to them".
    """
    driven = await drive_graph(
        tmp_path,
        implement=True,
        plan=IMPLEMENTED_PLAN,
        workspace_files=IMPLEMENTED_FILES,
        executer_raises=RuntimeError("no maven on PATH"),
    )

    events = [
        json.loads(line)
        for line in (driven.run_dir / "trace.jsonl").read_text().splitlines()
        if line.strip()
    ]
    unfinished = [e for e in events if e.get("node") == "integration"]
    assert len(unfinished) == 1
    assert unfinished[0]["phase"] == "unfinished"
    assert unfinished[0]["error"] == "RuntimeError: no maven on PATH"
    assert unfinished[0]["phase"] != "exit" and unfinished[0]["node"] != "guidance"

    status = driven.status_md.read_text()
    assert "| R1 | T1 — Add the endpoint (T1) | S1 | done |" in status
    assert "## Guidance" in status


async def test_the_production_result_shape_reaches_the_report_through_a_real_graph(
    tmp_path: Path,
) -> None:
    """An Executer that returns an `AgentResult` is reported through the real `Graph`.

    Every other role stand-in here is a `FunctionNode`, which drives only `_as_multiagent_result`'s
    pass-through arm. The production arm depends on two behaviours that live in the SDK rather than
    in this repo — `NodeResult.get_agent_results()` flattening the nested `MultiAgentResult` down to
    the inner `AgentResult`, and `Graph._build_node_input` stringifying *that*, which for a role
    Agent yields `structured_output.model_dump_json()`. `pyproject.toml` pins
    `strands-agents >=1.52,<1.53` on exactly this class of dependency.

    Three states are driven through one run each, because the header is what a reader takes at face
    value: a pass, the `failed (compiled)` form, and the seventh state written by a model rather
    than by the frame. The tokens are asserted too — the Executer's usage has to arrive at the graph
    level or arm X's per-role table loses the role.
    """
    green = IntegrationReport(
        build_ok=True,
        compiled=True,
        workspace_present=True,
        tests_passed=3,
        tests_failed=0,
        status_markdown="built and tested",
    )
    driven = await drive_graph(
        tmp_path,
        run_id="agent-result-ok",
        implement=True,
        plan=IMPLEMENTED_PLAN,
        workspace_files=IMPLEMENTED_FILES,
        executer_node=AgentResultRole(green),
    )
    assert driven.executed[-2:] == ["integration", "run_report"]
    status = driven.status_md.read_text()
    assert "**Build:** ok · **Tests passed:** 3 · **Tests failed:** 0" in status
    assert "built and tested" in status, "the structured output reached the report, not the prose"
    assert driven.result.accumulated_usage["totalTokens"] == 790, (
        "the role's tokens have to reach the graph total through the wrapper, or arm X's per-role "
        "figures lose the Executer with no error at all"
    )

    failed = await drive_graph(
        tmp_path,
        run_id="agent-result-failed",
        implement=True,
        plan=IMPLEMENTED_PLAN,
        workspace_files=IMPLEMENTED_FILES,
        executer_node=AgentResultRole(
            IntegrationReport(
                build_ok=False,
                compiled=True,
                workspace_present=True,
                tests_passed=50,
                tests_failed=8,
                status_markdown="surefire found failures; every module compiled",
            )
        ),
    )
    failed_status = failed.status_md.read_text()
    assert (
        "**Build:** failed (compiled) · **Tests passed:** 50 · **Tests failed:** 8" in failed_status
    )
    assert "**The failure here is not a compilation failure.**" in failed_status

    stopped = await drive_graph(
        tmp_path,
        run_id="agent-result-stopped",
        implement=True,
        plan=IMPLEMENTED_PLAN,
        workspace_files=IMPLEMENTED_FILES,
        executer_node=AgentResultRole(
            IntegrationReport(
                build_ok=False,
                tests_passed=0,
                tests_failed=0,
                status_markdown="I could not finish",
                did_not_finish="I ran out of context before the build finished",
            )
        ),
    )
    stopped_status = stopped.status_md.read_text()
    assert "**Build:** not attempted (the integration pass did not finish)" in stopped_status
    assert "I ran out of context before the build finished" in stopped_status
    # The frame's event by its own node and phase, not by the substring `"unfinished"`:
    # `task_gate`'s exit event carries an `unfinished` key (the Developer's delivery entries,
    # `[]` here) on every accepted plan, so the substring would match a line the frame never wrote.
    trace_events = [
        json.loads(line)
        for line in (stopped.run_dir / "trace.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert not [
        event
        for event in trace_events
        if event.get("node") == "integration" and event.get("phase") == PHASE_UNFINISHED
    ], (
        "the frame caught nothing here — the model's own report said the stage did not finish, and the "
        "note in `status.md` is what tells the two producers apart"
    )


async def test_a_developer_that_raised_still_halts_the_run(tmp_path: Path) -> None:
    """A Developer that raised halts the run: only the Executer's failure is reported instead.

    A Developer that aimed outside its jail, or that failed for any other reason, **has produced
    nothing correctable**, and with an acyclic graph there is nobody to hand a correction to, so a
    human is exactly who should see it. The Executer is the opposite case: a finished, gate-clean
    tree is already on disk when it fails.

    A `GuardrailViolation` is used rather than a bare `RuntimeError` because it is the failure the
    two roles treat in opposite ways. Note what the halt names: the *message*, not the type. Out of
    a real Agent the violation arrives wrapped in an `EventLoopException`, so a `HALT.md` for the
    real thing says `EventLoopException` — the type name here is an artefact of the stand-in raising
    directly.
    """
    settings = build_settings(tmp_path, implement=True)
    ledger = new_run(settings, "r1")
    roles = role_nodes(implement=True, plan=IMPLEMENTED_PLAN)
    roles.developer = RoleNode(
        "developer",
        IMPLEMENTED_PLAN,
        raises=GuardrailViolation(
            "path '/etc/passwd' resolves outside the run workspace",
            tool="file_editor",
            path="/etc/passwd",
        ),
    )
    seed = Seed(prompt=DEFAULT_PROMPT, source="cli", reference=None)

    with pytest.raises(PipelineHalted, match="resolves outside the run workspace"):
        await run_pipeline(seed, roles, settings, "r1", lambda i: "1", ledger=ledger)

    run_dir = Path(ledger["run_dir"])
    halt = (run_dir / "HALT.md").read_text()
    assert f"# Run halted — {PIPELINE_ERROR}" in halt
    assert "/etc/passwd" in halt
    assert not (run_dir / "status.md").exists()
    assert not [
        line
        for line in (run_dir / "trace.jsonl").read_text().splitlines()
        if '"integration"' in line
    ], "the Executer never ran, so its frame recorded nothing"


# --- the per-story fan-out: N agents inside one node ---------------------------------------------
#
# `settings.fan_out_developers` runs one Developer Agent per user story inside the `developer`
# node — one concurrent wave of the dependency-free stories, then the rest sequentially — and merges their
# plans into the single `TaskPlan` `task_gate` expects. The graph keeps its shape: same node ids, same
# edges, acyclic, one pass. Everything below asserts that from the outside, where a reader
# checks it: the route, the run's own fan-out record, and the deliverable.
#
# With the setting off a run has no dispatcher in its graph at all, and every test above this
# line is describing that shape.


async def test_a_fan_out_runs_the_same_route_a_single_developer_run_does(tmp_path: Path) -> None:
    """**`developer` appears exactly once, which is the benchmark's `developer_invocations == 1` tripwire.**

    `autonomous_agent/harness/accounting.py` derives that figure from `node_order` — the route — as 0 or 1 by graph
    shape, where "anything above 1 means a node was revisited and the flat graph-level token counters
    are double-counting". A fan-out visible as a second `developer` entry would therefore invalidate
    every token figure in the journal that recorded it, which is why the fan-out lives inside one node
    rather than as per-story nodes.

    Asserted as equality against the route of the **same design** driven through a single Developer, so the
    claim is "indistinguishable by route" rather than "matches the list I typed" — and against the literal
    route as well, because two runs that both stopped early would also be equal.
    """
    children = StoryDevelopers(SLICE_PLANS)
    fanned = await drive_graph(
        tmp_path / "fanned",
        business=TWO_REQUIREMENTS,
        design_payload=TWO_STORY_DESIGN,
        fan_out=children,
    )
    single = await drive_graph(
        tmp_path / "single",
        business=TWO_REQUIREMENTS,
        design_payload=TWO_STORY_DESIGN,
        plan=WHOLE_RUN_PLAN,
    )

    assert fanned.executed == single.executed
    assert fanned.executed == [
        "business",
        "req_gate",
        "architect_design",
        "design_gate",
        "developer",
        "task_gate",
        "run_report",
    ]
    assert fanned.executed.count("developer") == 1
    assert children.built == ["S1", "S2"], "two Agents ran, and the node still fired once"


async def test_a_fan_out_invokes_the_developer_node_once_and_never_its_fallback(
    tmp_path: Path,
) -> None:
    """One node invocation, one fan-out record, two children — and the single Developer left unused.

    `Driven.calls` reads `roles.developer`, which on a fan-out run is the dispatcher's **fallback** rather
    than the node the graph runs, so `0` is the correct reading here and is the assertion worth making:
    the fallback exists only for a node whose input carries no design, and a `1` would mean the dispatcher
    had taken that path and not fanned out. The count that answers "how many times did the `developer`
    node run" is `execution_order`'s, and the count that answers "how many Agents ran inside it" is
    `StoryDevelopers.built`'s. Neither is a `.calls` attribute, because a `DevPool` has none.

    The `fanout` trace event is counted as well, because it is written once per invocation of the node and
    it is the record a reader outside the graph actually has. Its `phase` is deliberately neither `exit`
    nor `tool`/`model`, so `nodes/terminal.py`'s traceability matrix, its guidance table and
    `activity.recount_events` all ignore it — and the run below still renders both tables, which is the
    end-to-end form of that claim.
    """
    children = StoryDevelopers(SLICE_PLANS)
    driven = await drive_graph(
        tmp_path,
        business=TWO_REQUIREMENTS,
        design_payload=TWO_STORY_DESIGN,
        fan_out=children,
    )

    assert driven.executed.count("developer") == 1
    assert children.built == ["S1", "S2"]
    assert driven.calls["developer"] == 0, "the fallback is not the node the graph ran"
    assert len([e for e in driven.events if e.get("phase") == PHASE_FANOUT]) == 1
    assert [(e["role"], e["phase"]) for e in driven.events if e.get("node") == SEGMENT_NODE] == [
        ("architect_design", SEGMENT_DELEGATED),
        ("developer", SEGMENT_DONE),
        ("developer", SEGMENT_DONE),
    ], (
        "each child authored its one story in one batch, inside the one node (AA-142); the Architect's"
        " stand-in is a graph node, so its wrapper delegated instead of segmenting"
    )

    record = driven.fan_out
    assert record["assigned"] == ["S1", "S2"]
    assert record["wave"] == ["S1", "S2"], "neither story depends on the other, so both run at once"
    assert record["tail"] == []
    assert record["complete"] is True
    assert record["missing"] == []

    status = driven.status_md.read_text()
    assert "## Guidance" in status, "the new trace kind is invisible to the provenance table"
    assert "Every requirement is cited by at least one task." in status


async def test_a_devpool_child_that_raised_halts_the_run_and_names_the_story_it_lost(
    tmp_path: Path,
) -> None:
    """A fan-out child that raised halts the run at `task_gate`, end to end through the real graph.

    **The dispatcher itself neither raises nor reports `FAILED`.** One child's failure does not
    cost its peers their plans, the failing child is still built and still run, the merge still delivers
    the survivors, and `DevPool` still returns `COMPLETED` — which is the load-bearing line, since
    `Graph._build_node_input` includes a dependency's payload only for a node in `completed_nodes` and a
    `FAILED` result would hand `task_gate` the stakeholder prompt instead of the merged plan. The refusal
    is `task_gate`'s, from the record in the payload.

    Both stories cite `R1` on purpose: it is the arrangement in which losing a slice still leaves every
    requirement covered, so **nothing else in this graph would refuse the run**. A fixture whose missing
    story owned its own requirement would halt through `task_gate`'s coverage check instead, and this
    test could not tell the two halts apart.

    The pool is built by hand and put in `RoleNodes.developer` with the setting *off*, which `build_graph`
    accepts: what is under test is the seam between the dispatcher and the gate, and reaching it
    through the setting would add the factory-refusal branch to the same test.
    """
    settings = build_settings(tmp_path)
    ledger = new_run(settings, "r1")
    children = StoryDevelopers(
        {"S1": task_plan(task("1", ["R1"], story_ids=["S1"]))},
        raises={"S2": RuntimeError("the provider refused the request")},
    )
    roles = role_nodes(
        business=requirements("R1"),
        design_payload=design(story("S1", ["R1"]), story("S2", ["R1"])),
    )
    roles.developer = build_dev_pool(children, ledger, None)
    seed = Seed(prompt=DEFAULT_PROMPT, source="cli", reference=None)

    await run_pipeline(seed, roles, settings, "r1", lambda i: "1", ledger=ledger)

    run_dir = Path(ledger["run_dir"])
    assert children.built == ["S1", "S2"], "the failing child was still built and still ran"
    assert not (run_dir / "status.md").exists(), "a run that lost a story delivers no report"
    halt = (run_dir / "HALT.md").read_text()
    assert f"# Run halted — {PARTIAL_FAN_OUT}" in halt
    assert "`S2`" in halt, "the halt names the story that is absent"
    assert "RuntimeError: the provider refused the request" in halt, "and why it is absent"

    record = ledger[LEDGER_FAN_OUT]
    assert record["complete"] is False
    assert record["missing"] == ["S2"]
    # The survivor's plan is preserved rather than discarded, under the name that is not the deliverable:
    # it is a correct plan for one of two stories.
    kept = json.loads((run_dir / "tasks.rejected.json").read_text())
    assert [t["id"] for t in kept["tasks"]] == ["S1/1"]
    assert not (run_dir / "tasks.md").exists()
    assert ledger["task_ids"] == [], "the accept path never ran"


async def test_a_fan_out_delivers_the_same_three_documents_to_both_roots(tmp_path: Path) -> None:
    """The deliverable, which is what the customer collects and the only place the merge is visible.

    `tasks.md` is the one document a fan-out changes, and the change is a disclosure rather than a
    rewrite: it is composed from N per-story plans, so its preamble says so and says no role authored it
    as one document. A merged file that read as a single authored plan would be a claim about work nobody
    did, which is the class of failure this pipeline refuses everywhere else.

    The traceability matrix is asserted through the *merged* ids, because that is the join a reader
    follows: `S1/1` and `S2/1` are `dev_pool`'s renumbering of two slices that both called their task
    `"1"`, and a matrix showing one row would mean the merge had silently dropped a slice.
    """
    children = StoryDevelopers(SLICE_PLANS)
    driven = await drive_graph(
        tmp_path,
        business=TWO_REQUIREMENTS,
        design_payload=TWO_STORY_DESIGN,
        fan_out=children,
    )

    assert not driven.halt_md.exists()
    assert driven.status_md.is_file()
    for name in ("requirements.md", "design.md", "tasks.md"):
        assert (driven.run_dir / name).is_file(), f"{name} missing from the run directory"
        assert (driven.artifacts_dir / name).is_file(), f"{name} missing from the artifacts dir"

    tasks_md = (driven.run_dir / "tasks.md").read_text()
    assert "**This document was composed by the pipeline, not authored.**" in tasks_md
    assert "## Story `S1`" in tasks_md and "## Story `S2`" in tasks_md

    status = driven.status_md.read_text()
    assert "**Mode:** plan only" in status
    assert "| R1 | S1/1 — Add the endpoint (1) | S1 | planned |" in status
    assert "| R2 | S2/1 — Add the endpoint (1) | S2 | planned |" in status
    assert "Every requirement is cited by at least one task." in status
    assert driven.ledger["task_ids"] == ["S1/1", "S2/1"]


# --- what the report says about grounding ------------------------------------------------------


async def test_the_guidance_each_role_recorded_reaches_the_run_report(tmp_path: Path) -> None:
    """A reader comparing two runs must be able to see that one had Lorekeeper and the other did not.

    Searching Lorekeeper for the organisation's own authoring guidance, and falling back to the
    checked-in steering file only when that finds nothing, is the requirement the whole `guidance`
    layer exists for — and the only durable evidence of which branch a run took is the `guidance`
    trace event the gate writes and this table renders. Both runs are driven here, in one test,
    because the assertion that matters is the *difference*: a Guidance section that looked the same
    either way would satisfy any single-run assertion while recording nothing.
    """
    grounded = await drive_graph(
        tmp_path,
        run_id="grounded",
        business=requirements("R1", guidance=LOREKEEPER_GUIDANCE),
        design_payload=design(story("S1", ["R1"]), guidance=LOREKEEPER_GUIDANCE),
        plan=task_plan(task("T1", ["R1"]), guidance=LOREKEEPER_GUIDANCE),
    )
    fell_back = await drive_graph(
        tmp_path,
        run_id="fell-back",
        business=requirements("R1", guidance=steering_guidance("business")),
        design_payload=design(story("S1", ["R1"]), guidance=steering_guidance("architect_design")),
        plan=task_plan(task("T1", ["R1"]), guidance=steering_guidance("developer")),
    )

    grounded_status = grounded.status_md.read_text()
    fallback_status = fell_back.status_md.read_text()

    for role, guidance in ROLE_GUIDANCE.items():
        grounded_row = f"| {role} | `{guidance.artifact}` | Lorekeeper | docs@main::CONTRIBUTING |"
        fallback_row = (
            f"| {role} | `{guidance.artifact}` | steering file `{guidance.steering_file}` |"
        )
        assert grounded_row in grounded_status, role
        assert grounded_row not in fallback_status, role
        assert fallback_row in fallback_status, role
        assert fallback_row not in grounded_status, role

    # The absence of a guidance record is itself a finding, so it must not be what either run shows.
    # Scoped to the `## Guidance` section: `status.md` also carries a `## Research` section that
    # legitimately reads `**not recorded**` on a run whose Architect dispatched no research — every
    # stubbed graph here — so a whole-document substring check would be asserting about the wrong
    # section.
    def guidance_section(status: str) -> str:
        return status[status.index("## Guidance") : status.index("## Blast radius")]

    assert "**not recorded**" not in guidance_section(grounded_status)
    assert "**not recorded**" not in guidance_section(fallback_status)
    # And a correctly-named fallback file is not a finding: `guidance_findings` compares the claim
    # against the role's own steering file, and a mismatch would surface in the Findings column.
    assert "not this role's steering file" not in fallback_status


# --- the stakeholder's own prose is not a parse surface ----------------------------------------
#
# The SDK prepends `Original Task: <the prompt>` to every downstream node's input, so a prompt that
# quotes a payload puts a decodable, artifact-shaped object *ahead* of the real artifact.
# `nodes.base.task_text` keeps only the upstream `From <node>:` sections, and
# `extract_json_object`'s shape predicates are the second line of defence for a *model* that wraps
# its artifact in prose.


@pytest.mark.parametrize(
    "prompt",
    [
        'make the endpoint return {"status": "ok"} on success',
        'the wire format is {"stories": ["one string per row"]}',
        'the job posts {"tasks": ["a list of ids"]} to the queue',
        "report the count per {advertiser} and per {campaign}",
    ],
    ids=["shadows req_gate", "shadows design_gate", "shadows task_gate", "placeholder braces"],
)
async def test_a_prompt_quoting_json_cannot_shadow_any_gates_artifact(
    tmp_path: Path, prompt: str
) -> None:
    """One prompt per gate, plus the `{placeholder}` shape that defeats a greedy brace match.

    All three gates are covered because the defence is shared — `task_text` narrows the input and
    `extract_json_object` matches on shape — so a change to either could break one gate while the
    other two kept passing. The assertion is on the ids each gate recorded, not merely on the run
    completing: a gate that parsed the prompt's object and happened to validate it would also
    complete, and would have written a `status.md` about the stakeholder's example payload.
    """
    driven = await drive_graph(tmp_path, prompt=prompt)

    assert not driven.halt_md.exists()
    assert driven.status_md.is_file()
    assert driven.ledger["requirement_ids"] == ["R1"], "the real RequirementSet reached req_gate"
    assert driven.ledger["story_ids"] == ["S1"], "the real Design reached design_gate"
    assert driven.ledger["task_ids"] == ["T1"], "the real TaskPlan reached task_gate"

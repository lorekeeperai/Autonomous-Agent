"""`autonomous_agent/nodes/segments.py` part 1: the sketch contracts, `batch` and the assembly.

**The evidence is the recorded corpus, not a fixture.** The claim segmentation rests on is that a
`Design` or a `TaskPlan` assembled in code from a sketch plus per-batch items is the *same artifact* the
single-response path would have produced — so the round-trip tests take every `design.json` and
`tasks.json` of the runs directory, split each into the sketch the Architect/Developer would emit plus
the item batches the detail calls would emit, reassemble it, and compare the JSON byte for byte. A
recorded artifact carries the real shapes (ids in four spellings, cross-story `depends_on`, tasks citing
no story, `impacts` naming items by id) that a hand-written fixture would not.

The corpus is read through `tests/harness/recorded_runs.py` — the only test code allowed to touch that
directory — and the two validation patches for artifacts recorded before a contract field existed are
imported from `tests/unit/test_dev_pool.py` rather than copied, so the two suites cannot drift on what a
recorded artifact is.

No model call anywhere: `segments` part 1 is arithmetic over validated data.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import pytest
from pydantic import BaseModel, ValidationError
from strands.multiagent.base import NodeResult, Status

from autonomous_agent.config import (
    DEFAULT_SEGMENT_BATCH,
    Settings,
)
from autonomous_agent.contracts import BlastRadius, Design, Impact, TaskPlan, UserStory
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.base import FunctionNode, node_result, payload_of
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate, design_ready
from autonomous_agent.nodes.dev_pool import DEVELOPER_NODE
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENT_RULE,
    DESIGN_SEGMENTS,
    PLAN_SEGMENT_RULE,
    PLAN_SEGMENTS,
    SEGMENT_DELEGATED,
    SEGMENT_DONE,
    SEGMENT_FAILED,
    TRACE_NODE,
    DesignSketch,
    PlanSketch,
    StoryDetails,
    StorySkeleton,
    TaskDetails,
    TaskSkeleton,
    assemble_design,
    assemble_plan,
    author_in_segments,
    batch,
    build_segmented_architect,
    build_segmented_developer,
    group_by_story,
    segment_prompt,
)
from autonomous_agent.nodes.task_gate import build_task_gate, tasks_ready
from tests.harness.recorded_runs import (
    DesignRecord,
    PlanRecord,
    sweep,
    sweep_designs,
    sweep_plans,
)

# The two validation patches for artifacts recorded before a contract field existed, imported rather
# than copied — `tests/unit/test_dev_pool.py` established them and a second copy would drift.
from tests.unit.test_dev_pool import (
    _recorded_before_blast_radius,
    _recorded_before_unfinished,
)

# `tests/unit/test_task_gate.py` holds the gate's own fixtures, and an assembled artifact has to be one
# the gate could really receive, so the suites share them rather than each inventing a `GuidanceRecord`
# and a `BlastRadius`. `_ledger` comes from there for the same reason: a `segment` trace event has to
# land in a run directory a gate would recognise, and a second way of making one would drift.
from tests.unit.test_task_gate import BLAST_RADIUS, GUIDANCE, _ledger, task

pytestmark = pytest.mark.unit


# --- fixtures: the smallest sketch each side of the pipeline can have --------------------------


def skeleton(
    ident: str, *, depends_on: tuple[str, ...] = (), reqs: tuple[str, ...] = ("R1",)
) -> StorySkeleton:
    return StorySkeleton(
        id=ident,
        title=f"story {ident}",
        requirement_ids=list(reqs),
        depends_on=list(depends_on),
        intent=f"build {ident}",
    )


def story(ident: str) -> UserStory:
    return UserStory(
        id=ident,
        requirement_ids=["R1"],
        title=f"story {ident}",
        description="Edit `A.java`.",
        test_plan=["unit"],
        measurable_done="the test passes",
    )


def design_sketch(*idents: str) -> DesignSketch:
    return DesignSketch(
        markdown="## Overview\n\nOne service.\n",
        stories=[skeleton(ident) for ident in idents],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def task_skeleton(ident: str, *stories: str, reqs: tuple[str, ...] = ("R-1",)) -> TaskSkeleton:
    """One task skeleton. `stories` is what the plan side batches by, so it is positional here."""
    return TaskSkeleton(
        id=ident,
        title=f"task {ident}",
        requirement_ids=list(reqs),
        story_ids=list(stories),
        intent=f"do {ident}",
    )


def plan_sketch(*skeletons: TaskSkeleton) -> PlanSketch:
    return PlanSketch(
        markdown="## Overview\n\nOne plan.\n",
        tasks=list(skeletons),
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


# --- batching ---------------------------------------------------------------------------------


def test_batching_is_document_order_and_the_last_batch_is_short() -> None:
    """18 skeletons at 3 give 6 full batches; 17 give 6 with 2 in the last, and order is preserved.

    Order is the whole point: `assemble_*` emits items in skeleton order, and the prompt for batch *n*
    names that batch's skeletons, so a reordering here would silently re-attribute a detail call.
    """
    eighteen = [skeleton(f"S{n}") for n in range(1, 19)]
    batches = batch(eighteen, 3)
    assert [len(b) for b in batches] == [3, 3, 3, 3, 3, 3]
    assert [s.id for b in batches for s in b] == [s.id for s in eighteen]

    seventeen = eighteen[:-1]
    short = batch(seventeen, 3)
    assert [len(b) for b in short] == [3, 3, 3, 3, 3, 2]
    assert [s.id for b in short for s in b] == [s.id for s in seventeen]

    assert batch([], 3) == [], "no skeletons is no batches, not one empty batch"
    assert [len(b) for b in batch(eighteen, 50)] == [18], "a size past the end is one batch"


@pytest.mark.parametrize("size", [0, -1])
def test_batch_refuses_a_non_positive_size(size: int) -> None:
    """`size <= 0` is refused at the boundary rather than clamped: 0 would loop forever."""
    with pytest.raises(ValueError, match="batch size"):
        batch([skeleton("S1")], size)


def test_task_batches_are_grouped_by_story() -> None:
    """A plan's batch is **one story's tasks**, cut at `size` when a story has more than that.

    Three properties:

    - **the group is the story, and the cut inside it is `size`** — `DEFAULT_SEGMENT_BATCH`'s own comment
      says what three means on each side ("three stories, or three of one story's tasks"), and it is what
      makes a detail call's prompt one coherent piece of work: the tasks of one story cite one story's
      requirements and repair one story's dependents, which is exactly what `segment_prompt` selects on;
    - **a task the sketch attributes to no story is not dropped**, it is batched with the others that cite
      none, in document order — recorded plans have those (the cross-story plumbing task), and dropping
      one would fail `assemble_plan`'s own completeness check on a real run;
    - **a task citing several stories belongs to the first**, because the alternative is writing it twice
      and `assemble_plan` refuses a duplicate. Order is first appearance in the sketch, so the document
      order of the stories is the order of the calls.

    The design side stays `batch`: a design's stories have nothing to group by.
    """
    skeletons = [
        task_skeleton("1", "S-1"),
        task_skeleton("2", "S-1"),
        task_skeleton("3", "S-2"),
        task_skeleton("4", "S-1"),
        task_skeleton("5"),
        task_skeleton("6", "S-2", "S-3"),
        task_skeleton("7"),
    ]

    groups = group_by_story(skeletons, 2)

    assert [[s.id for s in group] for group in groups] == [
        ["1", "2"],
        ["4"],
        ["3", "6"],
        ["5", "7"],
    ]
    assert sorted(s.id for group in groups for s in group) == [str(n) for n in range(1, 8)]
    assert group_by_story([], 3) == [], "no tasks is no batches, as for `batch`"
    assert [[s.id for s in g] for g in group_by_story(skeletons, 50)] == [
        ["1", "2", "4"],
        ["3", "6"],
        ["5", "7"],
    ], "a size past the end is one batch per story, not one batch"

    with pytest.raises(ValueError, match="batch size"):
        group_by_story(skeletons, 0)

    assert PLAN_SEGMENTS.group is group_by_story, "the engine groups a plan by story"
    assert DESIGN_SEGMENTS.group is batch, "and a design in document order, as it always did"


# --- assembly: the two refusals ---------------------------------------------------------------


def test_assembly_refuses_an_item_that_is_not_in_the_sketch() -> None:
    """The sketch is the contract: an item the sketch never declared cannot be placed in the artifact."""
    sketch = design_sketch("S1", "S2")
    with pytest.raises(ValueError) as excinfo:
        assemble_design(sketch, [[story("S1"), story("S9")], [story("S2")]])
    message = str(excinfo.value)
    assert "S9" in message, "the unknown id, so the caller can say what came back"
    assert "S1" not in message.replace("S9", ""), "and only the offending one"


def test_assembly_names_a_missing_item_by_id() -> None:
    """A skeleton no batch answered is named, so the caller can say which batch failed."""
    sketch = design_sketch("S1", "S2", "S3")
    with pytest.raises(ValueError) as excinfo:
        assemble_design(sketch, [[story("S1")], [story("S3")]])
    message = str(excinfo.value)
    assert "S2" in message
    assert "S3" not in message, "a skeleton that was answered is not a finding"

    # The same rule on the plan side, from the same code path.
    plan_sketch = PlanSketch(
        markdown="## Overview\n\nOne plan.\n",
        tasks=[
            TaskSkeleton(id="1", title="t1", requirement_ids=["R1"], intent="do 1"),
            TaskSkeleton(id="2", title="t2", requirement_ids=["R1"], intent="do 2"),
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    with pytest.raises(ValueError, match="'2'"):
        assemble_plan(plan_sketch, [[task("1")]])


def test_a_duplicated_item_is_refused_rather_than_silently_dropped() -> None:
    """Two batches answering the same skeleton is a finding: nothing here decides which one wins."""
    sketch = design_sketch("S1", "S2")
    with pytest.raises(ValueError, match="S1"):
        assemble_design(sketch, [[story("S1"), story("S2")], [story("S1")]])


# --- every recorded artifact round-trips -------------------------------------------------------


def _sketch_of(design: Design) -> DesignSketch:
    """The sketch the Architect would have emitted for this design: everything but the stories.

    `intent` is synthesised — no recorded design has the field, and it is deliberately *not* carried into
    the assembled `UserStory`: it exists to brief the detail call, not to appear in the artifact. The
    round-trip is therefore also the test that it does not leak.
    """
    return DesignSketch(
        markdown=design.markdown,
        guidance=design.guidance,
        blast_radius=design.blast_radius,
        # The sketch decides the assumed exclusions, so the round-trip's sketch
        # carries them or every recorded design with a decision reads `[]`.
        scope_decisions=list(design.scope_decisions),
        stories=[
            StorySkeleton(
                id=s.id,
                title=s.title,
                requirement_ids=list(s.requirement_ids),
                depends_on=list(s.depends_on),
                writes_under=list(s.writes_under),
                # The sketch ranks the stories, so the round-trip's sketch
                # must carry the ranks or every recorded design with a non-default one reads P1/None.
                priority=s.priority,
                effort=s.effort,
                intent=f"deliver {s.id}",
            )
            for s in design.stories
        ],
    )


def _plan_sketch_of(plan: TaskPlan) -> PlanSketch:
    """The sketch the Developer would have emitted for this plan: everything but the tasks.

    `implementation`, `unfinished`, `deviations` and `verification` are plan-level records like `guidance`,
    so they belong to the sketch rather than to a batch — which is what makes a recorded *implementing* plan
    round-trip. Every plan-level field of the contract has to be copied here, or the
    sweep goes red on the first recording that carries it (ranks, ticks, verification).
    """
    return PlanSketch(
        markdown=plan.markdown,
        guidance=plan.guidance,
        blast_radius=plan.blast_radius,
        implementation=plan.implementation,
        unfinished=list(plan.unfinished),
        deviations=list(plan.deviations),
        # The fourth plan-level record is the sketch's too.
        verification=plan.verification,
        tasks=[
            TaskSkeleton(
                id=t.id,
                title=t.title,
                requirement_ids=list(t.requirement_ids),
                story_ids=list(t.story_ids),
                depends_on=list(t.depends_on),
                intent=f"do {t.id}",
                done=t.done,  # the tick is the sketch's
            )
            for t in plan.tasks
        ],
    )


def _recorded_designs(records: list[DesignRecord]) -> list[tuple[str, Design]]:
    """Every swept `design.json` as `(run name, Design)`; a file that no longer parses is a finding."""
    out: list[tuple[str, Design]] = []
    for record in records:
        assert record.error == "", f"{record.path}: {record.error}"
        data: dict[str, Any] = json.loads(record.path.read_text(encoding="utf-8"))
        try:
            out.append(
                (record.aa_run_id, Design.model_validate(_recorded_before_blast_radius(data)))
            )
        except ValidationError as exc:
            pytest.fail(f"{record.path} no longer parses as a Design: {exc}")
    return out


def _recorded_plans(records: list[PlanRecord]) -> list[tuple[str, TaskPlan]]:
    """Every swept `tasks.json` as `(run name, TaskPlan)`; a file that no longer parses is a finding."""
    out: list[tuple[str, TaskPlan]] = []
    for record in records:
        assert record.errors == (), f"{record.path}: {record.errors}"
        data: dict[str, Any] = json.loads(record.path.read_text(encoding="utf-8"))
        try:
            out.append(
                (
                    record.aa_run_id,
                    TaskPlan.model_validate(
                        _recorded_before_unfinished(_recorded_before_blast_radius(data))
                    ),
                )
            )
        except ValidationError as exc:
            pytest.fail(f"{record.path} no longer parses as a TaskPlan: {exc}")
    return out


@sweep("designs")
def test_assemble_design_produces_an_artifact_the_validator_accepts() -> None:
    """Every recorded `Design` round-trips byte-equal through sketch + batches.

    The batches are the real ones the engine would build — `batch(sketch.stories,
    DEFAULT_SEGMENT_BATCH)` — so the number of detail calls is the number a real run would make, and the
    assembled artifact is validated by `Design` itself (its `blast_radius` cross-check included).
    """
    designs = _recorded_designs(sweep_designs())
    assert designs, "no recorded design.json to round-trip"
    for name, design in designs:
        sketch = _sketch_of(design)
        by_id = {s.id: s for s in design.stories}
        batches = [
            [by_id[s.id] for s in group] for group in batch(sketch.stories, DEFAULT_SEGMENT_BATCH)
        ]
        assert len(batches) == -(-len(sketch.stories) // DEFAULT_SEGMENT_BATCH), name
        assembled = assemble_design(sketch, batches)
        assert assembled.model_dump_json() == design.model_dump_json(), name


@sweep("plans")
def test_assemble_plan_round_trips_a_recorded_task_plan() -> None:
    """Every recorded `TaskPlan` round-trips byte-equal, implementing runs included.

    `implemented` is recomputed by the contract, and `unfinished` is refused when it disagrees with the
    ticks, so an assembled implementing plan that validates at all is one whose ticks survived the split.

    The batches are `PLAN_SEGMENTS.group` — grouped by story, which is what a real run sends —
    so this is also the test that the *reordering* grouping does to a recorded plan's tasks is undone by
    `assemble_plan`: 117 tasks whose stories interleave come back in the document's own order or the
    comparison below fails.
    """
    plans = _recorded_plans(sweep_plans())
    assert plans, "no recorded tasks.json to round-trip"
    for name, plan in plans:
        sketch = _plan_sketch_of(plan)
        by_id = {t.id: t for t in plan.tasks}
        batches = [
            [by_id[t.id] for t in group]
            for group in PLAN_SEGMENTS.group(sketch.tasks, DEFAULT_SEGMENT_BATCH)
        ]
        assembled = assemble_plan(sketch, batches)
        assert assembled.model_dump_json() == plan.model_dump_json(), name


# --- the engine: the sketch call, then one detail call per batch --------------------------------


#: A string that only ever enters the **sketch** call's conversation, shaped like the Lorekeeper trace
#: output a sketch call spends most of its turns on. The claim is about exactly this: a detail call's
#: prompt is the batch, not the sketch call's tool history, so this is the sentinel that makes the claim
#: falsifiable rather than merely stated.
TOOL_RESULT = "LOREKEEPER-TRACE-BLOB ts-company-service@master::x.Y.getReach#1:abcd"


class _Call(NamedTuple):
    """What the engine handed the agent for one call, captured **before** the agent answers."""

    prompt: Any
    history: list[dict[str, Any]]
    output_model: type[BaseModel] | None
    #: The live model's `max_tokens` at the moment of the call: the per-segment
    #: ceiling is a claim about what each call was *asked with*, not about what is left on the model.
    max_tokens: int | None = None


class StubModel:
    """A `BedrockModel` as far as the per-segment ceiling uses one."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {"model_id": "stub", "max_tokens": 80_000}

    def update_config(self, **config: Any) -> None:
        self.config.update(config)

    def get_config(self) -> dict[str, Any]:
        """`BedrockModel.get_config`, which is how the engine reads the ceiling it will restore."""
        return dict(self.config)


class StubAgent:
    """An `Agent` as far as `author_in_segments` uses one, and no further.

    `messages` is recorded **by copy** at each call, because the engine's whole claim is about that list:
    a stub holding the reference would be asserting on the conversation as it is when the run is over.
    The usage counters accumulate the way a real `EventLoopMetrics` does — per instance, cumulative — so
    a per-segment figure has to be a difference, and a *failed* call still spends.
    """

    def __init__(self, answers: Sequence[Any], *, fails_on: int | None = None) -> None:
        self.answers = list(answers)
        self.fails_on = fails_on
        #: `True` when the script holds the answer to the follow-up ask whatever it is.
        self.scripts_followup = False
        self.messages: list[dict[str, Any]] = []
        self.calls: list[_Call] = []
        self.model = StubModel()
        self.event_loop_metrics = SimpleNamespace(
            accumulated_usage={"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}
        )

    async def invoke_async(
        self,
        prompt: Any = None,
        *,
        invocation_state: dict[str, Any] | None = None,
        structured_output_model: type[BaseModel] | None = None,
        **kwargs: Any,
    ) -> Any:
        self.calls.append(
            _Call(
                prompt,
                list(self.messages),
                structured_output_model,
                self.model.config.get("max_tokens"),
            )
        )
        # What a real Agent leaves behind: the prompt, the tool results of any grounding turn, and its
        # own answer. The tool result is planted on the first call only, which is the sketch call.
        self.messages.append({"role": "user", "content": [{"text": str(prompt)}]})
        if len(self.calls) == 1:
            self.messages.append({"role": "user", "content": [{"text": TOOL_RESULT}]})
        self.messages.append({"role": "assistant", "content": [{"text": "answered"}]})
        usage = self.event_loop_metrics.accumulated_usage
        usage["inputTokens"] += 1_000 * len(self.calls)
        usage["outputTokens"] += 100 * len(self.calls)
        usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
        if self.fails_on == len(self.calls):
            raise RuntimeError("Bedrock said no")
        # A sketch that leaves an in-scope surface without a story is asked
        # for one once more (`nodes/scope_followup.py`). A script written without that ask
        # answers it with nothing added - the sketch stands - unless
        # `scripts_followup` says the script holds the answer itself.
        if (
            not self.scripts_followup
            and getattr(structured_output_model, "__name__", "") == "ScopeFollowup"
            and not (self.answers and isinstance(self.answers[0], structured_output_model))
        ):
            return SimpleNamespace(structured_output=structured_output_model())
        return SimpleNamespace(structured_output=self.answers.pop(0))


def _story_details(*idents: str) -> StoryDetails:
    return StoryDetails(stories=[story(ident) for ident in idents])


def _impact(repaired_by: str, effect: str) -> Impact:
    return Impact(
        component=f"ts-order-service@master::order.{repaired_by}.get#1:aaaa",
        service="ts-order-service",
        effect=effect,
        repaired_by=repaired_by,
    )


def _segment_events(ledger: Any) -> list[dict[str, Any]]:
    return [event for event in read_trace(ledger) if event.get("node") == TRACE_NODE]


async def test_each_segment_starts_a_fresh_conversation(tmp_path: Path) -> None:
    """One sketch call plus one detail call per batch, and no detail call carries a previous turn.

    Asserted on what the agent was **handed**, not on what the engine meant to hand it: the stub records
    `messages` before it answers, so a conversation that grew across the batches shows up here as the
    turns of the call before. The last call's whole input is then checked for both things a detail call excludes —
    the sketch call's tool result and the first batch's own prompt.
    """
    agent = StubAgent(
        [
            design_sketch("S1", "S2", "S3", "S4"),
            _story_details("S1", "S2"),
            _story_details("S3", "S4"),
        ]
    )
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the requirement brief", size=2, ledger=led
    )
    assert isinstance(design, Design)
    assert [s.id for s in design.stories] == ["S1", "S2", "S3", "S4"]

    assert len(agent.calls) == 3, "one sketch call plus one detail call per batch"
    assert agent.calls[0].output_model is DesignSketch
    for number, call in enumerate(agent.calls[1:], start=1):
        assert call.history == [], f"detail call {number} was handed a conversation"
        assert call.output_model is StoryDetails

    last = str(agent.calls[2].prompt) + json.dumps(agent.calls[2].history)
    assert TOOL_RESULT not in last, "the sketch call's tool history reached a detail call"
    assert "S1" not in last, "the first batch's stories reached the second batch's call"


def test_a_segment_prompt_carries_only_its_own_batch() -> None:
    """`segment_prompt` is pure, so what a segment does and does not carry is a unit assertion.

    Three selections: this batch's skeletons, the briefs for *its* `requirement_ids`,
    and the blast-radius impacts repaired by *its* items. Everything else the sketch knows — four other
    stories, five other requirements, an impact another story repairs — is the context the split exists
    to leave out, so its absence is asserted rather than assumed.
    """
    sketch = DesignSketch(
        markdown="## Overview\n\nOne service, six stories.\n",
        stories=[skeleton(f"S{n}", reqs=(f"R{n}",)) for n in range(1, 7)],
        guidance=GUIDANCE,
        blast_radius=BlastRadius(
            impacts=[_impact("S2", "CARRIED-IMPACT"), _impact("S5", "OTHER-IMPACT")],
            summary="one caller of each changed route breaks",
        ),
    )
    briefs = [
        {
            "id": f"R{n}",
            "statement": f"STATEMENT-R{n}",
            "acceptance_criteria": [f"CRITERION-R{n}"],
        }
        for n in range(1, 7)
    ]
    prompt = segment_prompt(sketch, sketch.stories[1:3], briefs, number=2, of=3)

    assert "S2" in prompt and "S3" in prompt, "this batch's skeletons"
    assert "build S2" in prompt, "and their intent, which is what the detail call writes from"
    assert "STATEMENT-R2" in prompt and "CRITERION-R3" in prompt, "the briefs for this batch"
    assert "CARRIED-IMPACT" in prompt, "the impact this batch's story repairs"
    assert "2 of 3" in prompt, "where in the artifact this batch sits"

    for absent in ("S1", "S4", "S5", "S6"):
        assert absent not in prompt, f"{absent} belongs to another batch"
    for absent in ("STATEMENT-R1", "STATEMENT-R4", "STATEMENT-R5", "STATEMENT-R6"):
        assert absent not in prompt, f"{absent} is not cited by this batch"
    assert (
        "OTHER-IMPACT" not in prompt
    ), "an impact another story repairs is another batch's business"

    # A batch of one is the ordinary last batch of every artifact, so the prompt has to read as English
    # there too: the headings stay plural and only the instruction counts.
    one = segment_prompt(sketch, sketch.stories[:1], briefs, number=1, of=6)
    assert "1 story below" in one and "storys" not in one
    assert "these stories cite" in one, "the headings do not inflect with the batch size"


def test_a_segment_prompt_carries_its_artifacts_layer_rule() -> None:
    """Each detail call is briefed with its own layer's rule and not the other's.

    The design segment's rule is the story contract — the 1,200 budget, the 2,400 cap, no code bodies,
    pseudo-code or flowcharts, and a cited `design/notes/` note is not repeated; the plan segment's is
    that a task is its title and its ids and carries no steps. The rule is a module constant so this test
    and the exit-criteria test read the sentence the prompt renders rather than a copy of it.
    """
    design = segment_prompt(design_sketch("S1", "S2"), [skeleton("S1")], [], number=1, of=2)
    assert DESIGN_SEGMENT_RULE in design, "a design segment is briefed with the story contract"
    assert PLAN_SEGMENT_RULE not in design, "and not with the plan's rule"
    for phrase in (
        "1,200",
        "2,400",
        "no code bodies, no pseudo-code, no flowcharts",
        "design/notes/",
    ):
        assert phrase in DESIGN_SEGMENT_RULE, phrase

    plan = segment_prompt(
        plan_sketch(task_skeleton("1", "S-1"), task_skeleton("2", "S-2")),
        [task_skeleton("1", "S-1")],
        [],
        number=1,
        of=2,
    )
    assert PLAN_SEGMENT_RULE in plan, "a plan segment is briefed with the no-steps rule"
    assert DESIGN_SEGMENT_RULE not in plan, "and not with the design's rule"
    assert "write no steps" in PLAN_SEGMENT_RULE
    assert "checklist line" in PLAN_SEGMENT_RULE


async def test_one_segment_trace_event_per_batch(tmp_path: Path) -> None:
    """18 skeletons at 3: six events, `segment` 1..6, `of` 6, and the tokens each one really spent.

    The token figures are differences of a cumulative counter: the six calls are visible one by one
    without a stdout log, and a segment that grew its own context would show it here.
    """
    ids = [f"S{n}" for n in range(1, 19)]
    groups = [ids[start : start + 3] for start in range(0, 18, 3)]
    agent = StubAgent([design_sketch(*ids), *(_story_details(*group) for group in groups)])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=3, ledger=led)
    assert [s.id for s in design.stories] == ids

    events = _segment_events(led)
    assert len(events) == 6, "one event per batch, and none for the sketch call"
    assert [event["segment"] for event in events] == [1, 2, 3, 4, 5, 6]
    assert {event["of"] for event in events} == {6}
    assert [event["items"] for event in events] == groups
    assert {event["role"] for event in events} == {"architect_design"}
    assert {event["phase"] for event in events} == {SEGMENT_DONE}
    assert [event["context_tokens"] for event in events] == [
        2_000,
        3_000,
        4_000,
        5_000,
        6_000,
        7_000,
    ]
    assert [event["output_tokens"] for event in events] == [200, 300, 400, 500, 600, 700]


async def test_a_failed_segment_raises_what_the_role_raises(tmp_path: Path) -> None:
    """The role's own exception propagates unwrapped, and the segment is recorded as `failed` first.

    No new exception type, for `nodes/dev_pool.py`'s reason one layer out: `escalate`'s predecessors are
    the gates, so a raise from here cannot become a named refusal, and inventing a type would only make
    the generic `pipeline_error` halt harder to read. What the record has to keep is which segment died
    and what it had already spent — a failed call is paid for.
    """
    agent = StubAgent(
        [design_sketch("S1", "S2", "S3", "S4"), _story_details("S1", "S2")], fails_on=3
    )
    led, _ = _ledger(tmp_path)
    with pytest.raises(RuntimeError) as excinfo:
        await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=2, ledger=led)
    assert type(excinfo.value) is RuntimeError, "the role's own exception, not a wrapper"
    assert "Bedrock said no" in str(excinfo.value)

    events = _segment_events(led)
    assert [(event["segment"], event["phase"]) for event in events] == [
        (1, SEGMENT_DONE),
        (2, SEGMENT_FAILED),
    ]
    failed = events[-1]
    assert failed["items"] == ["S3", "S4"]
    assert failed["of"] == 2
    assert "Bedrock said no" in failed["why"]
    assert failed["output_tokens"] > 0, "a failed segment still spent, and the record says so"


async def test_a_segment_call_is_sized_for_one_batch(tmp_path: Path) -> None:
    """Each detail call runs under `segment_response_tokens`, and the ceiling does not outlive the call."""
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path)})
    agent = StubAgent([design_sketch("S1"), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", settings=settings)
    # the detail ceiling as the role clamps it
    assert agent.calls[1].max_tokens == settings.segment_response_tokens(
        "architect_design"
    ), "the detail call"
    assert agent.model.config["max_tokens"] == 80_000, "restored after the call"


async def test_the_plan_side_runs_through_the_same_engine(tmp_path: Path) -> None:
    """`PLAN_SEGMENTS` differs from `DESIGN_SEGMENTS` in its models and its role, and nothing else."""
    sketch = PlanSketch(
        markdown="## Overview\n\nOne plan.\n",
        tasks=[
            TaskSkeleton(id=str(n), title=f"t{n}", requirement_ids=["R-1"], intent=f"do {n}")
            for n in (1, 2, 3)
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    agent = StubAgent(
        [
            sketch,
            TaskDetails(tasks=[task("1", steps=[]), task("2", steps=[])]),
            TaskDetails(tasks=[task("3", steps=[])]),
        ]
    )
    led, _ = _ledger(tmp_path)
    plan = await author_in_segments(agent, PLAN_SEGMENTS, "the design", size=2, ledger=led)
    assert isinstance(plan, TaskPlan)
    assert [t.id for t in plan.tasks] == ["1", "2", "3"]
    assert agent.calls[1].output_model is TaskDetails
    assert [event["role"] for event in _segment_events(led)] == ["developer", "developer"]


# --- the graph node: the segmented Architect ----------------------------------------------------
#
# `build_segmented_architect` is what `graph.py` puts in the `architect_design` node's place when
# `settings.segment_authoring` is on — one `add_node`, the id passed explicitly, no new edge and no new
# node name, exactly as `build_dev_pool` takes the Developer's place. Everything downstream is therefore
# unchanged by construction, and the one thing that could still break it is the *shape* of what the node
# returns: `design_gate` parses the node's text payload, so an assembled `Design` has to reach it looking
# like the single-response one. That is what these tests are about.


def _brief() -> list[dict[str, Any]]:
    """The requirement text `req_gate` stashes in the ledger, in the shape `stashed_requirements` reads."""
    return [
        {"id": "R1", "statement": "STATEMENT-R1", "acceptance_criteria": ["CRITERION-R1"]},
    ]


async def test_the_segmented_architect_hands_the_gate_the_same_shape(tmp_path: Path) -> None:
    """The node returns one result, under the role's own node id, that the real `design_gate` accepts.

    Four claims, and the last is the only one a reader should need convincing of:

    - **one `results` entry, keyed `architect_design`** — the Graph stores a node's result under the id
      it was added with, and a node returning two entries or the wrong key would make `design_gate`'s
      payload lookup miss;
    - **the payload is byte-for-byte the assembled `Design`**, compared against `assemble_design` called
      directly on the same sketch and batch, so the node is proved to add nothing of its own to the
      artifact;
    - **the ledger's requirement text reaches the detail call**, because the briefs are what let a
      detail call read a requirement rather than only cite its id, and the node is the only thing that
      can fetch them (the engine takes them as an argument);
    - **the real gate accepts it and routes it on**, driven here rather than stubbed: `design_ready` and
      the three payload keys are the interface the downstream nodes read, so they are asserted
      against the *assembled* artifact and not only against a hand-written one.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R1"])
    led[REQUIREMENTS_KEY] = _brief()
    agent = StubAgent([design_sketch("S1", "S2"), _story_details("S1", "S2")])

    node = build_segmented_architect(agent, led, settings)
    assert node.name == ARCHITECT_NODE, "the node's own name is the role's, as `DevPool`'s is"

    result = await node.invoke_async("From req_gate:\nthe requirement brief", led)

    assert result.status is Status.COMPLETED
    assert list(result.results) == [ARCHITECT_NODE]
    assert result.accumulated_usage["totalTokens"] == 3_300, (
        "the two calls inside the one node, so the Graph's own accounting sees what it spent: "
        "1,100 for the sketch call and 2,200 for the detail call"
    )

    payload = payload_of(result.results[ARCHITECT_NODE])
    expected = assemble_design(design_sketch("S1", "S2"), [[story("S1"), story("S2")]])
    assert json.loads(payload) == json.loads(expected.model_dump_json())

    assert "the requirement brief" in str(agent.calls[0].prompt), "the node's task, verbatim"
    assert "STATEMENT-R1" in str(agent.calls[1].prompt), "the ledger's requirement text"

    gate = await build_design_gate(led).invoke_async(payload, led)
    verdict = SimpleNamespace(
        results={"design_gate": NodeResult(result=gate, status=Status.COMPLETED)}
    )
    assert design_ready(verdict, invocation_state={}) is True
    # The accept payload is a hand-off note and the design goes to
    # `ledger["design"]` as written.
    assert "# Hand-off from design_gate" in payload_of(gate.results["design_gate"])
    assert led[DESIGN_KEY] == json.loads(
        expected.model_dump_json()
    ), "the assembled design reaches the ledger byte for byte, exactly as for a one-response design"


async def test_a_node_handed_instead_of_an_agent_is_run_as_the_node_it_already_is(
    tmp_path: Path,
) -> None:
    """Wrapping something that is already a graph node delegates to it instead of segmenting it.

    `DevPool._without_a_design`'s discipline, one setting over: a role object with no conversation, no
    per-call structured output and no metrics cannot be segmented, and the thing to do about it is to
    run it — "not segmenting" instead of a lost run. It is how every stand-in in
    `tests/integration/test_graph_routing.py` and every `FunctionNode` role in the CLI tests keeps
    working with the setting on by default, and it would otherwise be the whole suite's failure mode
    rather than a corner.

    Recorded, because a fallback must not be silent: one `segment` event
    with a phase of its own, so a run that delegated says so in `trace.jsonl`.
    """
    led, settings = _ledger(tmp_path)
    inner = FunctionNode(lambda task, state: {"node": ARCHITECT_NODE}, name=ARCHITECT_NODE)

    result = await build_segmented_architect(inner, led, settings).invoke_async("brief", led)

    assert list(result.results) == [ARCHITECT_NODE]
    assert json.loads(payload_of(result.results[ARCHITECT_NODE])) == {"node": ARCHITECT_NODE}
    events = _segment_events(led)
    assert [event["phase"] for event in events] == [SEGMENT_DELEGATED]
    assert events[0]["role"] == ARCHITECT_NODE


async def test_a_failing_segment_reaches_the_graph_as_the_role_own_failure(tmp_path: Path) -> None:
    """The node adds no rescue: a failed segment raises out of it, as a failed Architect Agent does.

    Deliberate, and the reason is `graph.py`'s: `escalate`'s predecessors are the gates, so there is no
    edge a refusal from an authoring node could take, and a node that swallowed the failure would hand
    `design_gate` a partial design to refuse for the wrong reason. The Architect is not the Executer —
    it has written nothing yet — so the generic `pipeline_error` halt, which is what a bare Agent's
    failure already produces, is the same outcome and the right one.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R1"])
    agent = StubAgent([design_sketch("S1")], fails_on=2)

    with pytest.raises(RuntimeError, match="Bedrock said no"):
        await build_segmented_architect(agent, led, settings).invoke_async("brief", led)

    assert [event["phase"] for event in _segment_events(led)] == [SEGMENT_FAILED]


# --- the graph node: the segmented Developer -----------------------------------------------------
#
# `build_segmented_developer` is the same substitution one role over: the `developer` node's
# place when `settings.segment_authoring` is on and the fan-out is off. What is different from the
# Architect is what is downstream — `task_gate`, the delivery account and the blast-radius re-trace — so
# these tests drive the real gate over an *assembled* plan rather than asserting the payload alone.


async def test_the_segmented_developer_hands_the_gate_the_same_shape(tmp_path: Path) -> None:
    """One result keyed `developer`, the payload byte-equal to `assemble_plan`, and `task_gate` accepts.

    The briefs assertion is the decision this test pins: the Developer's requirement text arrives inside
    the `design_gate` payload, and the detail calls are briefed from the **ledger** stash instead — the
    same bytes `design_gate` built that payload key from, without a second parse of the node input that
    could fail. `STATEMENT-R-1` is in the ledger only, so it can only have reached the detail call that
    way.
    """
    led, settings = _ledger(tmp_path, requirement_ids=["R-1"], story_ids=["S-1", "S-2"])
    led[REQUIREMENTS_KEY] = [
        {"id": "R-1", "statement": "STATEMENT-R-1", "acceptance_criteria": ["CRITERION-R-1"]}
    ]
    sketch = plan_sketch(task_skeleton("T-1", "S-1"), task_skeleton("T-2", "S-2"))
    batches = [[task("T-1", stories=["S-1"], steps=[])], [task("T-2", stories=["S-2"], steps=[])]]
    agent = StubAgent([sketch, TaskDetails(tasks=batches[0]), TaskDetails(tasks=batches[1])])

    node = build_segmented_developer(agent, led, settings)
    assert node.name == DEVELOPER_NODE

    result = await node.invoke_async("From design_gate:\nthe design", led)

    assert result.status is Status.COMPLETED
    assert list(result.results) == [DEVELOPER_NODE]
    payload = payload_of(result.results[DEVELOPER_NODE])
    expected = assemble_plan(plan_sketch(*sketch.tasks), batches)
    assert json.loads(payload) == json.loads(expected.model_dump_json())

    assert len(agent.calls) == 3, "one sketch call, then one detail call per story"
    assert "the design" in str(agent.calls[0].prompt), "the node's task, verbatim"
    assert "STATEMENT-R-1" in str(agent.calls[1].prompt), "the ledger's requirement text"
    assert "T-2" not in str(agent.calls[1].prompt), "one story's tasks per batch"
    events = _segment_events(led)
    assert [(e["role"], e["items"]) for e in events] == [
        (DEVELOPER_NODE, ["T-1"]),
        (DEVELOPER_NODE, ["T-2"]),
    ]

    gate = build_task_gate(led, settings).func(payload, led)
    assert gate == {
        "tasks": ["T-1", "T-2"],
        "implemented": False,
        "test_command": None,
        "unverified": {},
    }, "the usual accept shape, from an assembled plan"
    verdict = SimpleNamespace(
        results={
            "task_gate": NodeResult(result=node_result("task_gate", gate), status=Status.COMPLETED)
        }
    )
    assert tasks_ready(verdict, invocation_state={}) is True
    assert (Path(led["run_dir"]) / "tasks.md").is_file()


def test_the_round_trip_sketch_carries_scope_decisions() -> None:
    """A design carrying `scope_decisions` round-trips with them: the sweep's sketch keeps a
    recorded `card: kept`."""
    from autonomous_agent.contracts import ScopeDecision

    design = assemble_design(design_sketch("S1"), [[story("S1")]]).model_copy(
        update={
            "scope_decisions": [ScopeDecision(term="card", decision="kept", reason="never by card")]
        }
    )
    assert (
        assemble_design(_sketch_of(design), [[story("S1")]]).scope_decisions
        == design.scope_decisions
    )

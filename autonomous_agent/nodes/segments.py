"""Segmented authoring: the sketch contracts, the batching, the assembly, and the engine that calls.

**The design's detail calls are a dependency-ordered pool** — *Parallel Architect detail segments*:
`batch_dependencies` reads the sketch's `depends_on`, `_run_pool` runs ready batches concurrently up to
`Settings.segment_width`, each on its own Architect from `agent_factory`, and two `segment_schedule` events bracket
the pool. Width 1 is a sequential loop over the batches.

**Why an artifact is authored in parts.** A whole artifact emitted in one model response can be tens of
thousands of output tokens, long enough for the one call to exceed the model read timeout. The response
is split instead: a **sketch** call that emits the artifact minus its item list, then one **detail** call
per batch of items.

This module holds both halves, and they are deliberately separable. The **first** is the contracts and the
arithmetic (the skeletons, the sketches, `batch`, `assemble_design`, `assemble_plan`): no model call, no
I/O, no ledger and no trace, so the split and the reassembly stand on
their own. The **second** is the engine (`segment_prompt`, `author_in_segments`), which invokes a role
already built for it, briefs each batch in a fresh conversation and records one `segment` event per batch.
The engine is built *on top of* the arithmetic rather than around it — it does no slicing and no assembling
of its own — and `segment_prompt` is a pure function of a sketch and a batch so that "what a
segment carries" is decided by its arguments alone. The **third** part is
two nodes: `build_segmented_architect` and `build_segmented_developer` put a `SegmentedAuthor` in the
`architect_design` / `developer` node's place when `settings.segment_authoring` is on, which is one
`add_node` each in `graph.py` and no new edge and no new node name.

**The two sides batch differently, and only there.** A design's stories are cut in document
order (`batch`); a plan's tasks are **grouped by story** first and each story's group then cut at the same
size (`group_by_story`), so a detail call writes one story's tasks — the unit `DEFAULT_SEGMENT_BATCH`'s own
comment already names ("three stories, or three of one story's tasks") and the unit `segment_prompt`
selects context by, since one story's tasks cite one story's requirements and repair one story's
dependents. It also makes the fan-out's arithmetic fall out rather than be a second rule: a per-story
child has one group, so it segments only when that one story has more tasks than a batch holds.

**The fan-out is not wrapped, it calls the engine.** `nodes/dev_pool.py` keeps its own per-story slicing
and its merge and invokes `author_in_segments` inside `_child`, because a child wrapped in
`SegmentedAuthor` would hand the pool a `MultiAgentResult` its `_plan_of` and `_child_usage` cannot read —
so a story's plan and a story's spend would both be lost to the merge. The import direction is therefore
`dev_pool -> segments`, and this module must never import the pool.

**A sketch is a pydantic model, not a dict.** It is emitted by a model through forced structured output
exactly as `Design` and `TaskPlan` are, so it needs the same treatment: field descriptions and examples the
model can read (pydantic emits no validator into a tool schema: a
rule the model cannot read is a refusal rather than a constraint), one model-facing sentence per docstring
because pydantic emits a nested docstring as its schema node's `description`, and the repo-facing reasoning
in `#:` comments and here.

**The assembly is a total function of the sketch and the batches, and the sketch is the contract.** An
item whose id no skeleton declared, an id two batches both answered, and a skeleton no batch answered are
each refused with the ids named, in one message — a mismatch means a detail call answered a question
nobody asked, and inventing or dropping an item would make a partial authoring look like a complete
artifact. That is the one place this module raises, and the caller is the engine: it catches, records its
`failed` phase and halts, the same way `dev_pool.merge_task_plans` raises only for input its caller broke.
Nothing else here has an opinion — the assembled artifact is validated by `Design` / `TaskPlan`
themselves, so `design_gate` and `task_gate` receive exactly what the single-response path gives them.

**Item order is the sketch's order, not the batches' arrival order.** The engine may retry or reorder a
detail call; the document must not move. A `design.json` or `tasks.json` round-trips byte-equal
through sketch plus batches, whatever its shapes — ids in several spellings, cross-story `depends_on`,
tasks citing no story, impacts naming items by id.

**What a sketch deliberately does not carry.** `StorySkeleton.intent` and `TaskSkeleton.intent` are for the
*detail call's* prompt and appear in no artifact: the assembled `UserStory` / `Task` is built from the
batch's items alone. So the sketch is free to say more about an item than the artifact records, which is
the whole point of briefing a fresh conversation, and `intent` does not leak into the document. Two
exceptions, the other way round — `StorySkeleton.priority` and `.effort` are copied from the sketch
**onto** the assembled story, because the sketch call is the one that ranked the whole set.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError
from strands.multiagent.base import MultiAgentBase, MultiAgentResult
from strands.types.exceptions import MaxTokensReachedException, StructuredOutputException

from autonomous_agent.activity import MAX_EVENT_BYTES, context_tokens, log_audit_event, truncate
from autonomous_agent.authoring import (
    DESCRIPTION_CAP_STATE,
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_PAST_THE_CAP,
    DESCRIPTION_SHORT_REWRITE_CHARS,
    DESCRIPTION_WORKED_LENGTH,
    IDENTIFIERS_LOST_NAMED,
    AuthoredStory,
    AuthoredTask,
    DescriptionCapState,
    DescriptionRewrite,
    StoryFieldsRewrite,
    carried_counts,
    carry_lost_names,
    contract_identifiers,
    identifiers_lost,
    over_cap_refusal,
    truncate_at_sentence,
)
from autonomous_agent.config import DEFAULT_SEGMENT_BATCH, Settings, ShapeThresholds

# `_refuse_dangling_repairs` is the one private name imported here, and it is deliberate: it is what gives
# `Design` and `TaskPlan` their "an impact repaired_by an item this artifact does not contain is refused"
# message, and a sketch holding the same ids owes the same refusal in the same words. Re-implementing it
# would be a second message shape for one rule.
from autonomous_agent.contracts import (
    DEFAULT_PRIORITY,
    EMITS_IDENTIFIER_MAX_CHARS,
    GUIDANCE_RECORD_DESCRIPTION,
    SCOPE_DECISIONS_DESCRIPTION,
    BlastRadius,
    Design,
    Deviation,
    GuidanceRecord,
    Impact,
    Implementation,
    Priority,
    ScopeDecision,
    Task,
    TaskPlan,
    Unfinished,
    UserStory,
    Verification,
    _refuse_dangling_repairs,
    absent_list_is_empty,
    absent_priority_is_default,
    absent_verification_is_none_shaped,
    root_tool_schema,
    tool_schema,
)
from autonomous_agent.grounding.consumers import (
    IDENTIFIER_GRAMMAR,
    is_identifier,
    search_caller_for,
)
from autonomous_agent.ledger import RunLedger, read_trace
from autonomous_agent.nodes import reach_reask, scope_followup, stage_keep
from autonomous_agent.nodes.base import node_result, usage_counts
from autonomous_agent.nodes.design_backlog import _nested
from autonomous_agent.nodes.design_checks import (
    entry_point_findings,
    entry_points,
    guarded_entry_points,
    open_producers,
    producer_sentence,
    split_callers,
)
from autonomous_agent.nodes.design_gate import SHAPE_REASKED_KEY

# The briefs a detail call needs are the ones `req_gate` stashed, and `stashed_requirements` is the reader
# that never raises for a ledger that has none. Imported rather than re-read here for `design_gate`'s
# reason — it reads the same stash through the same function — and the direction is safe: `req_gate`
# imports the gates' own neighbours and nothing from this module.
from autonomous_agent.nodes.req_gate import stashed_requirements
from autonomous_agent.nodes.scope import (
    SCOPE_DESIGN_REASKED_KEY,
    SCOPE_KEY,
    SCOPE_REASK_ISSUES_MAX,
    SCOPE_REASK_PHASE,
    UNWRITTEN_UNDECIDED,
    Finding,
    ScopeIssue,
    multirepo_start_repository,
    scope_reask_prompt,
    scope_refusal_prompt,
    scope_resolution,
    sketch_scope_issues,
    term_surfaces,
    write_surface,
)
from autonomous_agent.nodes.scope_evidence import (
    ANSWERED_COMPONENT,
    ANSWERED_NOT_NEEDED,
    ANSWERED_STORY,
    EVIDENCE_KIND,
    EVIDENCE_ROUND,
    LOOKUP_NOT_POSSIBLE,
    LOOKUP_STORE,
    StoreLookup,
    behaviour_lost,
    component_ids,
    evidence_issues,
    evidence_prompt,
    fit_scope_event,
    judge,
    open_after,
    reused_checks,
    reused_lookup_event,
    scope_terms_event,
    unchecked_after,
    within_bound,
)
from autonomous_agent.nodes.scope_round_files import SKETCHES_KEY
from autonomous_agent.nodes.scope_round_files import keep as keep_sketches
from autonomous_agent.nodes.scope_round_files import record_final as record_final_sketch
from autonomous_agent.nodes.skeleton_writes import (
    WRITES_FINDING,
    WRITES_FROM_SKELETON_KEY,
    WRITES_KIND,
    kept_writes,
)
from autonomous_agent.nodes.sketch_delta import CHANGED_KEY, answer_changes
from autonomous_agent.nodes.stage_retry import run_stage
from autonomous_agent.nodes.story_merge import merge_sketch_chains
from autonomous_agent.shape import SHAPE, reask_prompt, shape_report
from autonomous_agent.verbosity import FIELD_BUDGETS

# --- the skeletons: one item as the sketch call declares it --------------------------------------


class StorySkeleton(BaseModel):
    """One story of the design, named and placed but not yet written."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    id: str = Field(
        description="This story's id, unique in the design: 'S-1'. The detail call fills it in.",
        examples=["S-1"],
    )
    title: str = Field(
        description="One short noun phrase naming the story.",
        examples=["Add the settle endpoint to orders-service"],
    )
    requirement_ids: list[str] = Field(
        min_length=1,
        description="The requirement ids this story discharges, at least one.",
        examples=[["R3", "R4"]],
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="The ids of the stories this one must be built after. Empty when it rests on none.",
        examples=[["S-1"]],
    )
    #: Same field, same meaning and same optionality as `UserStory.writes_under` - declared here so the
    #: sketch call can state the writing ownership while it still sees every story at once, which is the
    #: only point in the run where that comparison is possible.
    writes_under: list[str] = Field(
        default_factory=list,
        description=(
            "Workspace-relative paths this story will write, each a file or a directory. Two stories "
            "that could be built at the same time must not name overlapping paths. Omit it if you "
            "cannot say."
        ),
        examples=[["orders-service/src/main/java/orders/service/"]],
    )
    intent: str = Field(
        min_length=1,
        description=(
            "One line: what this story does, for the call that will write it out in full. Not a "
            "paragraph - the design document carries the reasoning once."
        ),
        examples=["Expose POST /orders/{id}/settle over the existing repository."],
    )
    #: Same two fields, same meaning and same defaults as `UserStory.priority` / `.effort` -
    #: declared here because the sketch call is the one that sees every story
    #: at once, which is the only point in the run where the *set* can be ranked. `assemble_design` copies
    #: both onto the assembled story, so what the detail call says about them does not survive.
    priority: Priority = Field(
        default=DEFAULT_PRIORITY,
        description=(
            "This story's priority in the design: P0 a blocker - nothing else in the design starts "
            "until every P0 story is done; P1 fundamental; P2 important but not fundamental; P3 "
            "nice-to-have. P1 when unsure."
        ),
        examples=["P1"],
    )
    effort: str | None = Field(
        default=None,
        description=(
            "Your estimate of the build for this story, as '~Nm' or '~Nh': '~30m', '~2h'. Omit it if "
            "you cannot say."
        ),
        examples=["~30m"],
    )

    @field_validator("depends_on", "writes_under", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: object) -> object:
        """`None` -> `[]`, because Strands advertises an optional list as nullable. See
        `contracts.absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @field_validator("priority", mode="before")
    @classmethod
    def _absent_priority_is_default(cls, v: object) -> object:
        """`None` -> `P1`, `p1` -> `P1` - a spelling of the default is not a fifth level, and refusing
        one would cost the whole sketch call. See `contracts.absent_priority_is_default`."""
        return absent_priority_is_default(v)


class TaskSkeleton(BaseModel):
    """One task of the plan, named and placed but not yet written."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    id: str = Field(
        description="This task's id, unique in the plan: '2.1'.",
        examples=["2.1"],
    )
    title: str = Field(
        description="One short imperative phrase naming the task.",
        examples=["Add OrderController"],
    )
    requirement_ids: list[str] = Field(
        min_length=1,
        description="The requirement ids this task discharges, at least one.",
        examples=[["R3"]],
    )
    #: Optional for the reason `Task.story_ids` is: a plumbing task serves several stories and cites
    #: none. It is also what the engine groups a plan's batches by, so a task without
    #: one is batched in document order rather than dropped.
    story_ids: list[str] = Field(
        default_factory=list,
        description="The design's stories this task builds. Empty for plumbing that serves several.",
        examples=[["S-1"]],
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="The ids of the tasks this one must follow. Empty when it follows none.",
        examples=[["1"]],
    )
    intent: str = Field(
        min_length=1,
        description=(
            "One line: what this task does, for the call that will write out its steps. Not a "
            "paragraph."
        ),
    )
    #: The tick is authored here, because the sketch call is the conversation that
    #: wrote the code: on a segmented implementing run the detail calls are fresh conversations that never
    #: see the implementation, so a batch cannot know which work is in the worktree. `assemble_plan`
    #: copies this value into the assembled `Task`; a detail's disagreeing `done` is recorded as a
    #: finding, never honoured.
    done: bool = Field(
        default=False,
        description=(
            "True only when this task's work is already in the workspace as you write this sketch; "
            "false for work not done, and false for every task on a plan-only run."
        ),
    )

    @field_validator("story_ids", "depends_on", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: object) -> object:
        """`None` -> `[]`, because Strands advertises an optional list as nullable. See
        `contracts.absent_list_is_empty`."""
        return absent_list_is_empty(v)


# --- the sketches: an artifact minus its item list ----------------------------------------------


class DesignSketch(BaseModel):
    """The design without its stories: the Overview, the impact analysis, the guidance record, and one
    skeleton per story."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: `design.md`'s Overview only, exactly as `Design.markdown` means: the document itself is
    #: `nodes/render.py`'s rendering of the artifact.
    markdown: str = Field(
        min_length=1,
        description="The design's Overview: what is being built, in a few sentences. Nothing per story.",
    )
    stories: list[StorySkeleton] = Field(
        min_length=1,
        description="Every story of the design, in the order they should be built.",
    )
    #: A bare-nested record's docstring is not carried by the tool, so the field states it.
    guidance: GuidanceRecord = Field(description=GUIDANCE_RECORD_DESCRIPTION)
    blast_radius: BlastRadius = Field(
        description=(
            "The mandatory impact analysis, whole: which existing components this design changes, that "
            "each was traced upstream in Lorekeeper, and the story of this design that repairs each "
            "dependent the change would break. A purely additive design records an empty `changed` and "
            "says so in `summary`."
        ),
    )
    #: The sketch decides the assumed exclusions; `assemble_design` copies them.
    scope_decisions: list[ScopeDecision] = Field(
        default_factory=list, description=SCOPE_DECISIONS_DESCRIPTION
    )

    @field_validator("scope_decisions", mode="before")
    @classmethod
    def _absent_decisions_are_empty(cls, v: Any) -> Any:
        return absent_list_is_empty(v)

    @model_validator(mode="after")
    def _every_impact_is_repaired_by_a_skeleton(self) -> DesignSketch:
        """The refusal `Design` makes, made here so it costs one sketch call rather than a sketch call
        plus every detail call."""
        _refuse_dangling_repairs(
            self.blast_radius,
            [story.id for story in self.stories],
            "story",
            "design sketch",
        )
        return self


# --- the additions to a sketch: the answer to the one ask after the scope rounds -------------------


class LeftOpen(BaseModel):
    """One named surface that gets no story."""

    model_config = ConfigDict(json_schema_extra=tool_schema)

    surface: str = Field(description="The surface, exactly as the ask names it.")
    reason: str = Field(
        min_length=1,
        description="One sentence: why no story writes it. It is recorded as a finding.",
    )


class ScopeFollowup(BaseModel):
    """The answer to the one ask after the scope rounds: only what is added to the sketch."""

    # An output tool of the design role (`nodes/scope_followup.py`). Here and
    # not in that module because its stories are this module's skeletons.
    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    stories: list[StorySkeleton] = Field(
        default_factory=list,
        description=(
            "Only the NEW stories, each a skeleton as the sketch has them, each writing under one "
            "of the named surfaces. Never a story the sketch already has. Empty when no surface "
            "needs a change."
        ),
    )
    left_open: list[LeftOpen] = Field(
        default_factory=list,
        description="One entry per named surface that gets no story.",
    )

    @field_validator("stories", "left_open", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: object) -> object:
        """`None` -> `[]`. See `contracts.absent_list_is_empty`."""
        return absent_list_is_empty(v)


# --- what a Developer child's plan sketch says of the shared records -----------------------------
#
# The plan sketch's output tool is part of every Developer child's first request, so its text is
# bounded (`authoring.SKETCH_DESCRIPTION_MAX_CHARS`). The shared models state the full rules for
# the roles that design; the short text is the sketch's own, through
# two subclasses that override descriptions and examples and nothing else: the same fields,
# types, bounds and validators (inherited), the same dumped data. `PlanSketch` loads a shared
# record given to it as one (`_shared_record_loads`), and the plan a sketch feeds holds the shared
# classes (`_shared`), so every reader of a plan meets the shared type.


class PlanSketchImpact(Impact):
    """One dependent the change would break, and the story or task that repairs it."""

    component: str = Field(
        description=(
            "The Lorekeeper id of the dependent that would break, copied verbatim from the trace "
            "output."
        ),
        examples=["billing@main::svc.Billing.charge#1"],
    )
    files: list[str] = Field(
        default_factory=list,
        description=(
            "Repository-relative paths of the dependent's files the repair touches. Empty when the "
            "repair is on the changed side."
        ),
    )
    effect: str = Field(min_length=1, description="What breaks and how, in one sentence.")
    repaired_by: str = Field(
        min_length=1,
        description=(
            "The id of the story (in a design) or task (in a plan) that carries the repair. An id "
            "this artifact does not contain refuses the whole artifact."
        ),
        examples=["S-3", "4.2"],
    )


class PlanSketchBlastRadius(BlastRadius):
    """What a change to existing code reaches, and where each dependent it would break is repaired."""

    changed: list[str] = Field(
        default_factory=list,
        description=(
            "Lorekeeper ids of the existing components this artifact changes. Empty means purely "
            "additive: nothing that exists is edited."
        ),
        examples=[["orders@main::svc.Orders.get#1"]],
    )
    traced: list[str] = Field(
        default_factory=list,
        description=(
            "The ids you ran trace_dependencies on. Every changed id must be here, or the whole "
            "artifact is refused."
        ),
    )
    # A list is invariant to a type checker; to pydantic this is the same field with the item's
    # short text.
    impacts: list[PlanSketchImpact] = Field(  # type: ignore[assignment]
        default_factory=list,
        description=(
            "One entry per dependent the change would break. Empty when the trace reached nothing "
            "that breaks."
        ),
    )
    summary: str = Field(
        min_length=1,
        description=(
            "In your own words: what changed, what the trace reached, what is repaired where - or "
            "that the change is purely additive and why."
        ),
    )


def _shared[RecordT: BaseModel](record: BaseModel, model: type[RecordT]) -> RecordT:
    """`record` as the shared class `model`: the data a sketch's own subclass holds, in the class
    an assembled plan holds."""
    return record if type(record) is model else model.model_validate(record.model_dump())


class PlanSketch(BaseModel):
    """The task plan without its tasks: the Overview, the impact analysis, the guidance and delivery
    records, and one skeleton per task."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    #: `tasks.md`'s Overview only, as `TaskPlan.markdown` means.
    markdown: str = Field(
        min_length=1,
        description="The plan's Overview: how the work is ordered, in a few sentences. Nothing per task.",
    )
    tasks: list[TaskSkeleton] = Field(
        min_length=1,
        description="Every task of the plan, in dependency order, grouped by the story it builds.",
    )
    #: The record's own rules, as a design's and a whole plan's field states
    #: them - a bare-nested record's docstring is not carried.
    guidance: GuidanceRecord = Field(description=GUIDANCE_RECORD_DESCRIPTION)
    blast_radius: PlanSketchBlastRadius = Field(
        description=(
            "The impact analysis at file level: the existing components this plan changes, that each "
            "was traced, and the task that repairs each dependent the change would break."
        ),
    )
    #: The three plan-level records of an implementing run. They belong to the sketch and not to a batch
    #: for the reason `guidance` does - they are properties of the plan, not of a task - and carrying them
    #: here is what lets an *implementing* plan round-trip: `TaskPlan` recomputes `implemented`
    #: from `implementation` and refuses an `unfinished` that disagrees with the ticks, so all three have
    #: to arrive together with the tasks. They default to the plan-only shape, which is every default run.
    implementation: Implementation | None = None
    unfinished: list[Unfinished] = Field(default_factory=list)
    deviations: list[Deviation] = Field(default_factory=list)
    #: The fourth plan-level record: what this Developer built and tested itself.
    #: The sketch's for the reason the three above are - the call that did the work authors it.
    verification: Verification = Field(
        default_factory=Verification,
        description=(
            "What you built and tested yourself, in the modules you changed, before the "
            "integration pass. Leave the defaults when you ran no build."
        ),
    )

    @field_validator("unfinished", "deviations", mode="before")
    @classmethod
    def _absent_is_empty(cls, v: object) -> object:
        """`None` -> `[]`, because Strands advertises an optional list as nullable. See
        `contracts.absent_list_is_empty`."""
        return absent_list_is_empty(v)

    @field_validator("verification", mode="before")
    @classmethod
    def _absent_verification(cls, v: object) -> object:
        return absent_verification_is_none_shaped(v)

    @field_validator("blast_radius", mode="before")
    @classmethod
    def _shared_record_loads(cls, v: object) -> object:
        """A record given as a model - the shared class, as a plan holds it - loads from its data."""
        return v.model_dump() if isinstance(v, BaseModel) else v

    @model_validator(mode="after")
    def _ticks_need_an_implementation(self) -> PlanSketch:
        """`TaskPlan._coherent`'s plan-only half, one sketch call early: a ticked
        skeleton with no `implementation` is refused here, so the re-ask costs the sketch call and not
        every detail batch after it. The words are the validator's, so a reader meets one rule."""
        if self.implementation is None and any(task.done for task in self.tasks):
            raise ValueError(
                "a task is marked done but no implementation was attached; a plan-only run "
                "must leave every checkbox unticked"
            )
        return self

    @model_validator(mode="after")
    def _every_impact_is_repaired_by_a_skeleton(self) -> PlanSketch:
        """The refusal `TaskPlan` makes, made here so it costs one sketch call rather than all of them."""
        _refuse_dangling_repairs(
            self.blast_radius,
            [task.id for task in self.tasks],
            "task",
            "plan sketch",
        )
        return self


# --- batching -----------------------------------------------------------------------------------


def batch[SkeletonT](skeletons: Sequence[SkeletonT], size: int) -> list[list[SkeletonT]]:
    """`skeletons` in document order, cut into groups of `size`, the last one short.

    No skeletons is no batches — `[]`, never one empty batch, because an empty batch would be a detail
    call with nothing to write. A `size` past the end is one batch, which is the single-response shape and
    is how a design of two stories behaves under the default three.

    `size <= 0` is refused at the boundary rather than clamped: 0 is an infinite loop and a negative size
    is a slice that silently returns nothing, and `settings.segment_batch` already refuses 0 at the other
    end (`config.SEGMENT_BATCH_ENV`), so a caller reaching here with one has computed it.
    """
    if size <= 0:
        raise ValueError(f"batch size must be at least 1; got {size}")
    return [list(skeletons[start : start + size]) for start in range(0, len(skeletons), size)]


def group_by_story[SkeletonT](skeletons: Sequence[SkeletonT], size: int) -> list[list[SkeletonT]]:
    """The plan side's batching: one story's tasks per batch, cut at `size` when a story has more.

    Three cases it has to survive:

    * **a task citing no story** — the cross-story plumbing task.
      It is grouped with the other unattributed tasks, in document order, and never dropped:
      `assemble_plan` refuses a sketch item no batch answered, so losing one would fail the run at the
      assembly rather than quietly shorten the plan.
    * **a task citing several stories** — it belongs to the **first** one it cites, and to that batch
      only. Writing it in both batches is the alternative, and `assemble_plan` refuses a duplicate: no
      code here can decide which of two answers to a question asked twice is the document's.
    * **a story whose tasks do not sit together in the document** — they are grouped anyway, which is why
      this reorders, and `_in_sketch_order` puts the assembled plan back into the sketch's order.

    Group order is the stories' first appearance in the sketch, so the calls follow the document's own
    order of stories, and the unattributed group is last only if the sketch put it last. `size` is
    delegated to `batch`, including the refusal of `size <= 0`.
    """
    by_story: dict[str, list[SkeletonT]] = {}
    for skeleton in skeletons:
        stories = list(getattr(skeleton, "story_ids", ()) or ())
        # `""` for "this task cites no story": a key no story id can be, so the unattributed tasks form
        # one group of their own rather than being distributed by accident.
        by_story.setdefault(stories[0] if stories else "", []).append(skeleton)
    return [group for story in by_story for group in batch(by_story[story], size)]


# --- assembly -----------------------------------------------------------------------------------


def batch_dependencies(groups: Sequence[Sequence[Any]]) -> dict[int, list[int]]:
    """Which batches each batch waits on, from the sketch alone: `{batch: [batches it depends on]}`, 1-based.

    Batch *B* depends on batch *A* (A ≠ B) when an item of *B* names in `depends_on` an item of *A*. An id
    no batch holds is ignored — `assemble_design` drops such a reference with a finding, so it orders
    nothing here either — and a dependency inside one batch is not an edge: the batch is one call. Reads
    `.id` and `.depends_on` and nothing else, guarded, for `dev_pool.partition_stories`'s reason.
    """
    owner: dict[str, int] = {}
    for number, group in enumerate(groups, start=1):
        for item in group:
            ident = getattr(item, "id", None)
            if ident is not None:
                owner.setdefault(str(ident), number)
    dependencies: dict[int, list[int]] = {}
    for number, group in enumerate(groups, start=1):
        waits: set[int] = set()
        for item in group:
            for dep in getattr(item, "depends_on", None) or ():
                other = owner.get(str(dep))
                if other is not None and other != number:
                    waits.add(other)
        dependencies[number] = sorted(waits)
    return dependencies


def schedule_waves(dependencies: Mapping[int, Sequence[int]]) -> tuple[list[list[int]], list[int]]:
    """The levels a dependency-ordered pool would open, and the batches a cycle kept it from ordering.

    Kahn-style peeling in document order (`partition_stories`'s algorithm). When nothing is ready and
    batches remain, the members of the cycle among them are named once — a batch is on a cycle when it
    reaches itself through the remaining edges — and the first remaining batch in document order is
    released as a level of its own; peeling resumes from there, so a dependent of a cycle is placed once
    the cycle is. Never raises and never leaves a batch unplaced: the pool must not deadlock over an
    ordering claim nothing validated (`UserStory.depends_on` is checked nowhere upstream).
    """
    remaining = {number: set(deps) for number, deps in dependencies.items()}
    placed: set[int] = set()
    waves: list[list[int]] = []
    cycle: list[int] = []
    while remaining:
        ready = [number for number in sorted(remaining) if remaining[number] <= placed]
        if not ready:
            for member in sorted(remaining):
                if member not in cycle and _reaches_itself(member, remaining):
                    cycle.append(member)
            ready = [min(remaining)]
        for number in ready:
            del remaining[number]
        placed |= set(ready)
        waves.append(ready)
    return waves, sorted(cycle)


def _reaches_itself(start: int, remaining: Mapping[int, set[int]]) -> bool:
    """Whether `start` depends, through the remaining batches, on itself."""
    seen: set[int] = set()
    frontier = [dep for dep in remaining.get(start, ()) if dep in remaining]
    while frontier:
        node = frontier.pop()
        if node == start:
            return True
        if node in seen:
            continue
        seen.add(node)
        frontier.extend(dep for dep in remaining.get(node, ()) if dep in remaining)
    return False


def assemble_design(
    sketch: DesignSketch,
    batches: Iterable[Sequence[UserStory]],
    *,
    findings: (
        list[AccountRepair] | None
    ) = None,  # the plan side's; accepted so both assemblers share one call shape
) -> Design:
    """The `Design` the single-response path would have emitted: the sketch's fields plus the batches'
    stories, in skeleton order.

    Returns a fully validated `Design` — constructing it runs the contract's own cross-checks, so
    `design_gate` receives what the single-response path gives it. Raises `ValueError` naming the ids
    when the batches and
    the sketch disagree; see the module docstring for why that is a refusal and not a repair.

    `priority` and `effort` are the sketch's: the sketch call ranked
    the whole set at once and a detail call saw one batch, so where the two disagree the sketch is the
    authority, copied onto each story by id.
    """
    ranked = {s.id: s for s in sketch.stories}
    # A story whose detail answer states no path keeps its skeleton's
    # (`nodes/skeleton_writes.py`) - declared surface is only ever added.
    ordered, from_skeleton = kept_writes(
        sketch.stories,
        _in_sketch_order([s.id for s in sketch.stories], batches, "story", "design"),
    )
    if findings is not None:
        findings.extend(
            AccountRepair(WRITES_KIND, sid, WRITES_FINDING.format(story=sid))
            for sid in from_skeleton
        )
    return Design(
        markdown=sketch.markdown,
        stories=[
            story.model_copy(
                update={"priority": ranked[story.id].priority, "effort": ranked[story.id].effort}
            )
            for story in ordered
        ],
        guidance=sketch.guidance,
        blast_radius=sketch.blast_radius,
        scope_decisions=list(sketch.scope_decisions),
    )


#: The reason on an `unfinished` entry the **assembly** wrote. Its wording says so,
#: for `nodes/dev_pool.py::_SUPPLIED_REASON`'s reason: the entry is rendered in `status.md` beside the
#: Developer's own reasons, and a reader must be able to tell the assembly's bookkeeping from a self-report.
ASSEMBLY_SUPPLIED_REASON = (
    "no account in the sketch for {story}: a task naming it was left unticked in a detail call, and the "
    "sketch that carries the delivery account was written before any batch ticked a task. This entry is "
    "the assembly's, not a Developer's."
)


#: The finding for a plan-only sketch's `unfinished` entry: the entry is dropped —
#: a plan with no `implementation` owes no account, and `nodes/dev_pool.py::_merge_unfinished` writes the
#: story's entry beside an implementing sibling — but the sketch's own reason is kept here, because the
#: child's account is the only place it is stated. Kept, the entry would be refused by
#: `TaskPlan._unfinished_matches_done`, while the same plan with an empty list is accepted.
PLAN_ONLY_DROPPED_FINDING = (
    "the sketch's unfinished entry for {story} dropped: the sketch attached no implementation, so the "
    "plan is plan-only and owes no account (the merge supplies one beside an implementing sibling); the "
    "sketch's reason was: {reason}"
)
#: How much of the sketch's reason the finding carries; a longer reason is cut here and ends in an ellipsis.
REASON_EXCERPT_CHARS = 300


@dataclass(frozen=True)
class AccountRepair:
    """One repair the assembly made: `kind` is `supplied`, `dropped` or `repeated` (an `unfinished`
    entry, `reconcile_unfinished`), or `ticks` (a detail batch's `done` values that
    disagreed with the sketch's and were overruled — `story` then names the batch, `tasks` every id the
    batch got wrong, `restored` the ids whose tick the sketch put back)."""

    kind: str
    story: str
    text: str
    tasks: tuple[str, ...] = ()
    restored: tuple[str, ...] = ()


#: The finding for a detail batch whose `done` values disagreed with the sketch's.
TICKS_FINDING = (
    "batch {batch}'s detail call disagreed with the sketch's ticks and was overruled - the sketch's "
    "ticks stand: restored {restored}; unticked {unticked}"
)
#: The plan side's extra instruction to every detail call: the tick is not the
#: batch's to decide.
COPY_TICK_SENTENCE = (
    "Each task's `done` is already recorded in the sketch above and the assembly copies it from there: "
    "write it exactly as sketched. A detail call writes the task's fields, never verdicts."
)
#: The length a story description is budgeted at: over it and inside the cap, the description
#: is asked for again once, alone.
DESCRIPTION_BUDGET_CHARS = FIELD_BUDGETS[Design.__name__]["description"]
#: The layer rule each detail call is briefed with:
#: the detail calls are fresh conversations, so the rule the Architect's and the Developer's prompts
#: state reaches them only if the segment prompt repeats it. The design's also states the
#: description budget and what a description over it is asked for.
DESIGN_SEGMENT_RULE = (
    "Each story states its contract — files, exported signatures, error codes, observable behaviour — "
    "never past 2,400 characters: no code bodies, no pseudo-code, no flowcharts. Write the boundary "
    f"contract only: the budget is {DESCRIPTION_BUDGET_CHARS:,} characters, and a description over "
    "it is asked for again. "
    "A story that cites a note under `design/notes/` does not repeat it; the note holds only what "
    "several stories share."
)
PLAN_SEGMENT_RULE = (
    "A task is its title and its ids; write no steps — the checklist line is the record."
)
#: The `StoryDetails` cap as the design's detail call is told it.
DESIGN_CAP_SENTENCE = (
    f"Each story description is at most {DESCRIPTION_MAX_CHARS:,} characters (aim for 1,200)."
    # The unit with a worked length, and what happens past the cap.
    f" {DESCRIPTION_WORKED_LENGTH} {DESCRIPTION_PAST_THE_CAP}"
)
#: The identifier grammar as the design's detail call is told it: the rule
#: `AuthoredStory` refuses on and the design gate sets aside by, for `emits` and a `push` integration
#: point's `api` alike (`grounding/consumers.is_identifier`, one rule and one text:
#: `IDENTIFIER_GRAMMAR`; the length bound is a finding) - stated, because a detail call is a fresh
#: conversation and would otherwise write routes as `METHOD:/path` or lists of routes in one `api`.
DESIGN_EMITS_SENTENCE = (
    f"Each `emits` entry is one identifier: {IDENTIFIER_GRAMMAR}. The `api` of a `push` "
    "integration point is one identifier by the same rule, and an entry of either that is not is "
    "refused. One name per entry: no lists, no commentary; what is not an identifier is left out. "
    f"Keep a name within {EMITS_IDENTIFIER_MAX_CHARS} characters - a longer one that is not a "
    "route is reported as oversize."
)
#: The whole request of a length re-ask made with the story alone: the story's
#: id and title, the figures of the refusal (`over_cap_refusal`), what to keep, and the text.
#: Nothing of the segment - not its other stories, not the sketch, not the Overview, not its tool
#: history: the call that follows runs in a conversation of its own, so it does not re-read the
#: segment's context or write the other stories again.
LONE_REASK = (
    "One story description of the design you are writing is over its cap. Rewrite that "
    "description alone.\n\n"
    "Story {story}: {title}\n\n"
    "As you wrote it, {figures}.\n\n"
    "{target}\n\n"
    "Keep the contract: the files, the exported signatures, the error codes, the observable "
    "behaviour, and every identifier spelled as it is. Drop what a Developer does not build from: "
    "rationale, restatement, examples, anything a design note already holds. Add no new fact and "
    "change nothing else - the story's other fields and the other stories are already recorded.\n\n"
    "{names}"
    "No lookup is needed: answer at once with the output tool, the rewritten description only.\n\n"
    "## The description as you wrote it\n\n"
    "{text}"
)


#: The length a lone rewrite is asked to aim for: 85% of the cap. The cap
#: stays the rule - a rewrite between the two loads as it is - and the target is what the request
#: names, because a model does not count characters: asked to cut exactly its overage, a rewrite
#: cuts less and is refused again.
LONE_TARGET_CHARS = DESCRIPTION_MAX_CHARS * 85 // 100
#: Characters a word of a long description (paths, signatures and backticks), where
#: `CHARS_PER_WORD` says 8. The target is stated in words by this figure so that a count in
#: words lands under it.
LONE_CHARS_PER_WORD = 9
LONE_TARGET = (
    "Aim under the cap, not at it: write at most {target:,} characters - about {words:,} words, "
    "or {lines} lines of 80 characters. That is {cut:,} characters fewer than now, about "
    "{share}% of the text. Trimming a few words leaves it over the cap and it is refused: drop "
    "whole sentences of rationale and restatement until it is that short."
)
LONE_NAMES = (
    "The rewrite is compared with your text by these {count} identifiers. Each must be in it, "
    "spelled exactly as here: {names}.\n\n"
)


def lone_target(chars: int) -> str:
    """The length a lone rewrite of a `chars`-long description aims for, and the cut that
    reaches it. Pure."""
    cut = max(0, chars - LONE_TARGET_CHARS)
    return LONE_TARGET.format(
        target=LONE_TARGET_CHARS,
        words=LONE_TARGET_CHARS // LONE_CHARS_PER_WORD,
        lines=LONE_TARGET_CHARS // 80,
        cut=cut,
        share=round(100 * cut / chars) if chars else 0,
    )


def lone_names(text: str) -> str:
    """The identifiers `text` spells (`contract_identifiers` - the list the rewrite is checked
    against), as the paragraph a lone request states them in; nothing for a
    text that spells none. Pure."""
    names = contract_identifiers(text)
    if not names:
        return ""
    return LONE_NAMES.format(count=len(names), names=", ".join(f"`{n}`" for n in names))


def lone_reask_prompt(story: str, title: str, text: str) -> str:
    """The request of one lone length re-ask. Pure."""
    return LONE_REASK.format(
        story=story,
        title=title,
        figures=over_cap_refusal(len(text)),
        target=lone_target(len(text)),
        names=lone_names(text),
        text=text,
    )


#: The system prompt of a lone ask: the job, and nothing of the role's brief.
#: The role's system prompt and tool definitions would be many times the request, and a cache
#: **write**: the output tool is part of the tool list, which opens the cached prefix, so a lone
#: call never reads the segment's entry. The call uses no tool but its output tool and nothing
#: of the brief: what it must keep is in the request.
LONE_SYSTEM_PROMPT = (
    "You are the Solutions Architect of a software design that is written and recorded. One "
    "story of it was refused on a field, and this conversation is about that field alone.\n\n"
    "The request holds all there is: the story's id and title, the field as you wrote it, why it "
    "was refused and the rule it has to satisfy. You hold the output tool and no other, and need "
    "none: nothing is looked up, nothing is designed again, no fact is added.\n\n"
    "A Developer builds from what you send, so the contract survives: every file, path, exported "
    "signature, route, error code and identifier stays, spelled exactly as it is. What goes is "
    "rationale, restatement and examples.\n\n"
    "A length is a limit in characters, spaces and line breaks counted. Aim for the length the "
    "request names, which is under the limit. Answer once, with the output tool: the field or "
    "fields asked for, nothing else."
)
#: What `LONE_SYSTEM_PROMPT` may grow to.
LONE_SYSTEM_PROMPT_MAX_CHARS = 1_200
#: What a lone request weighs besides the description it rewrites - the system prompt, the one
#: output tool's definition, the request's own sentences and the names it lists.
LONE_REQUEST_MAX_CHARS = 6_000


#: The trace event of one budget re-ask: `{node, phase, segment, story, before, after}`.
BUDGET_REASK_NODE = "design"
BUDGET_REASK_PHASE = "description_budget_reask"
#: The whole request of a budget re-ask: the story's id and title, its length and the budget,
#: what a description holds, and the text. It runs as a lone ask does - `LONE_SYSTEM_PROMPT`,
#: the one output tool, a conversation of its own.
BUDGET_REASK = (
    "One story description of the design you are writing is longer than its budget. Rewrite "
    "that description alone, once.\n\n"
    "Story {story}: {title}\n\n"
    "As you wrote it, the description is {chars:,} characters; the budget is {budget:,} "
    "characters - about {words:,} words, or {lines} lines of 80 characters.\n\n"
    "Write the boundary contract only: the routes, the shapes, the state names and the limits, "
    "with the files and identifiers they name spelled exactly as they are. Implementation detail "
    "- how the code behind the boundary does it, rationale, restatement, examples - leaves the "
    "contract: a choice in it the Developer still has to settle becomes one line under "
    "`Open questions:` at the end of the description, the rest is dropped. Add no new fact and "
    "change nothing else - the story's other fields and the other stories are already "
    "recorded.\n\n"
    "No lookup is needed: answer at once with the output tool, the rewritten description only.\n\n"
    "## The description as you wrote it\n\n"
    "{text}"
)


def budget_reask_prompt(story: str, title: str, text: str) -> str:
    """The request of one budget re-ask. Pure."""
    return BUDGET_REASK.format(
        story=story,
        title=title,
        chars=len(text),
        budget=DESCRIPTION_BUDGET_CHARS,
        words=DESCRIPTION_BUDGET_CHARS // LONE_CHARS_PER_WORD,
        lines=DESCRIPTION_BUDGET_CHARS // 80,
        text=text,
    )


#: The trace event of one entry-point re-ask: `{node, phase, segment, story, kinds, before,
#: after, guarded}` - the kinds of the story's open entry-point findings, their count before and
#: after, and how many of its entry points state a guard.
ENTRY_POINT_REASK_NODE = "design"
ENTRY_POINT_REASK_PHASE = "entry_point_reask"
#: The whole request of an entry-point re-ask: the story's id and title, the findings of the
#: entry-point checks on it, its entry points as it spells them, how to answer, and the text. It
#: runs as a lone ask does - `LONE_SYSTEM_PROMPT`, the one output tool, a conversation of its
#: own.
ENTRY_POINT_REASK = (
    "One story of the design you are writing opens an entry point and leaves open who may call "
    "it. Answer that in the story's description alone, once.\n\n"
    "Story {story}: {title}\n\n"
    "{findings}\n\n"
    "Its entry points: {entries}.\n\n"
    "Name the caller of each entry point: a service by its name, the end user, an operator, or "
    "a test only. Write them as a line of their own at the end of the description, starting "
    "`Callers:`, each entry point spelled exactly as above and followed by its caller, separated "
    "by `;` - Callers: `<entry point>` - <caller>; `<entry point>` - <caller>.\n\n"
    "Where the end user may call an entry point that changes state, say what stops a caller "
    "acting on another's record - the check made and the error returned - on a line after that "
    "one, starting `Guards:`, in the same form - Guards: `<entry point>` - <what stops a caller "
    "acting on another's record> - or narrow the caller on the `Callers:` line. A `Guards:` "
    "part must say what the check is: a guard not yet defined is written as an open question "
    "instead, and the entry point stays open.\n\n"
    "{keep}\n\n"
    "No lookup is needed: answer at once with the output tool, the whole description with the "
    "answer in it.\n\n"
    "## The description as you wrote it\n\n"
    "{text}"
)
#: What an entry-point re-ask says of the rest of the description when it is inside its budget.
ENTRY_POINT_KEEP = (
    "Keep the rest of the description as it is, every file, signature, route, error code and "
    "identifier spelled exactly. The callers and the guards are the only addition - the "
    "story's other fields and the other stories are already recorded."
)
#: What it says when the description is also over its budget: the one ask shortens it too.
ENTRY_POINT_KEEP_WITHIN_BUDGET = (
    "The description is also longer than its budget: it is {chars:,} characters and the budget "
    "is {budget:,}, the `Callers:` and `Guards:` lines aside. In the same answer, shorten the "
    "rest to the boundary contract only: the routes, the shapes, the state names and the "
    "limits, with the files and identifiers they name spelled exactly as they are. "
    "Implementation detail - how the code behind the boundary does it, rationale, restatement, "
    "examples - leaves the contract: a choice in it the Developer still has to settle becomes "
    "one line under `Open questions:`, the rest is dropped. Add no new fact - the story's other "
    "fields and the other stories are already recorded."
)


def entry_point_reask_prompt(
    story: str,
    title: str,
    text: str,
    findings: Sequence[Finding],
    entries: Sequence[str],
    *,
    over_budget: bool = False,
) -> str:
    """The request of one entry-point re-ask; with `over_budget`, the same request also asks
    for the description inside its budget (`ENTRY_POINT_KEEP_WITHIN_BUDGET`). Pure."""
    keep = (
        ENTRY_POINT_KEEP_WITHIN_BUDGET.format(chars=len(text), budget=DESCRIPTION_BUDGET_CHARS)
        if over_budget
        else ENTRY_POINT_KEEP
    )
    return ENTRY_POINT_REASK.format(
        story=story,
        title=title,
        findings="\n".join(f"- {finding.text}" for finding in findings),
        entries=", ".join(f"`{entry}`" for entry in entries),
        keep=keep,
        text=text,
    )


#: What the lone rewrite of a description keeps and drops - `LONE_REASK`'s own paragraph, restated
#: where the description is one of several fields asked for.
LONE_KEEP = (
    "Keep the contract: the files, the exported signatures, the error codes, the observable "
    "behaviour, and every identifier spelled as it is. Drop what a Developer does not build from: "
    "rationale, restatement, examples, anything a design note already holds. Add no new fact."
)
#: The whole request of a lone ask that names an identifier field: the story's
#: id and title, each refused field as it was written, its refusal and the rule it must satisfy -
#: and, when the story is also over its cap, the description with its figures, so both are settled
#: by one call. The answer is the field(s) (`StoryFieldsRewrite`), not the story, so the
#: segment's conversation is not re-read and the refused story is not written again.
LONE_FIELDS_REASK = (
    "One story of the design you are writing was refused on {what}. Write {that} again, alone.\n\n"
    "Story {story}: {title}\n\n"
    "{sections}\n\n"
    "Change nothing else - the story's other fields and the other stories are already recorded. "
    "No lookup is needed: answer at once with the output tool, {answer} only."
)
LONE_EMITS_SECTION = (
    "## `emits` as you wrote it\n\n"
    "{entries}\n\n"
    "Refused: {refusal}.\n\n"
    "Answer `emits`: the whole list again. Each entry is one identifier: {grammar}. An entry "
    "that cannot be written as one identifier is left out."
)
LONE_API_SECTION = (
    "## The `api` of the `push` integration points refused, as you wrote them\n\n"
    "{entries}\n\n"
    "Refused: {refusal}.\n\n"
    "Answer `apis`: exactly {count}, in this order - for each point the one name the code "
    "spells. Each is one identifier: {grammar}."
)
LONE_DESCRIPTION_SECTION = (
    "## `description`\n\n"
    "As you wrote it, {figures}.\n\n"
    "{target}\n\n"
    "{keep}\n\n"
    "{names}"
    "Answer `description`: the rewritten description. As you wrote it:\n\n"
    "{text}"
)
LONE_REFERENCE_SECTION = (
    "## The story's description (for reference - it is recorded, do not send it back)\n\n{text}"
)


def refused_push_points(item: Any) -> list[int]:
    """The positions of `item`'s `push` integration points whose `api` is not an identifier -
    what `AuthoredStory` refuses on, in the story's order."""
    return [
        n
        for n, point in enumerate(getattr(item, "integration_points", None) or [])
        if point.direction == "push" and not is_identifier(point.api)
    ]


def lone_fields_prompt(
    item: Any, over_cap_text: str | None, fields: Mapping[str, Mapping[str, Any]]
) -> str:
    """The request of one lone ask over identifier fields. Pure. `fields` is
    the story's `DescriptionCapState.pending_fields` entry;
    `over_cap_text` its whole over-cap description when that waits too, else `None`."""
    sections: list[str] = []
    named: list[str] = []
    if over_cap_text is not None:
        named.append("`description`")
        sections.append(
            LONE_DESCRIPTION_SECTION.format(
                figures=over_cap_refusal(len(over_cap_text)),
                target=lone_target(len(over_cap_text)),
                keep=LONE_KEEP,
                names=lone_names(over_cap_text),
                text=over_cap_text,
            )
        )
    if "emits" in fields:
        named.append("`emits`")
        bad = set(fields["emits"].get("entries") or ())
        sections.append(
            LONE_EMITS_SECTION.format(
                entries="\n".join(
                    f"- `{e}`" + ("  <- not an identifier" if e in bad else "") for e in item.emits
                ),
                refusal=fields["emits"].get("refusal", ""),
                grammar=IDENTIFIER_GRAMMAR,
            )
        )
    if "api" in fields:
        named.append("`apis`")
        points = [item.integration_points[n] for n in refused_push_points(item)]
        sections.append(
            LONE_API_SECTION.format(
                entries="\n".join(
                    f"{n}. service `{p.service}`: `{p.api}`" for n, p in enumerate(points, 1)
                ),
                refusal=fields["api"].get("refusal", ""),
                count=f"{len(points)} entr{'y' if len(points) == 1 else 'ies'}",
                grammar=IDENTIFIER_GRAMMAR,
            )
        )
    if over_cap_text is None:
        sections.append(LONE_REFERENCE_SECTION.format(text=item.description))
    what = " and ".join(
        ["its length" if n == "`description`" else n.replace("apis", "api") for n in named]
    )
    return LONE_FIELDS_REASK.format(
        what=what,
        that="that field" if len(named) == 1 else "those fields",
        story=item.id,
        title=item.title,
        sections="\n\n".join(sections),
        answer=" and ".join(named),
    )


RESEND_ONLY = (
    "resend only {stories} - the other stories of this segment are kept as written; an answer "
    "that carries them again replaces them"
)


@dataclass(frozen=True)
class Reconciliation:
    """`reconcile_unfinished`'s answer: the entries to carry, and what was done to get them."""

    entries: list[Unfinished]
    supplied: list[str]
    dropped: list[str]
    findings: list[AccountRepair]


def reconcile_unfinished(
    entries: Sequence[Unfinished], tasks: Sequence[Task], *, implementing: bool
) -> Reconciliation:
    """The sketch's delivery account reconciled with the assembled tasks' ticks.

    `TaskPlan._unfinished_matches_done` is a rule about one response that authored the account and the
    ticks together. Segmentation authors them apart: `PlanSketch.unfinished` is stated in the sketch call,
    before any batch ticks a task, and the ticks arrive from fresh detail conversations that never saw the
    account. This does for one child what `nodes/dev_pool.py::_merge_unfinished` does
    between children, in the same words: the ticks are the authority (a story's *partial* / *not built*
    verdict is computed from them, never from the entry), a story with an undone task and no entry gets one
    that says the assembly wrote it, an entry for a story whose every task is ticked is dropped, a story
    the sketch named twice keeps its first entry - and every repair is a finding, never a refusal.

    **A plan-only account that names stories is dropped, and the reason kept.** The validator's
    plan-only rule ("an unfinished entry would describe work nothing attempted") would refuse it, while
    the same plan with an empty list is accepted and `nodes/dev_pool.py::_merge_unfinished` writes the
    story's entry itself. `implementation` and `unfinished` are both authored in the one sketch call, so the
    account cannot be made consistent with a decision the sketch has already taken; the ticks (none) are
    the authority, as everywhere else here. Every entry is therefore dropped - one `dropped` finding per
    distinct story, carrying the sketch's own reason (cut at `REASON_EXCERPT_CHARS`), the first reason when
    a story was named twice - and an empty account is untouched: no finding, no event.
    """
    if not implementing:
        return _drop_plan_only_entries(entries)
    undone: list[str] = []
    for t in tasks:
        if not t.done:
            for story in t.story_ids:
                if story and story not in undone:
                    undone.append(story)
    findings: list[AccountRepair] = []
    chosen: dict[str, Unfinished] = {}
    for entry in entries:
        if entry.story_id in chosen:
            findings.append(
                AccountRepair(
                    "repeated",
                    entry.story_id,
                    f"the sketch named {entry.story_id} unfinished more than once; the first entry is kept",
                )
            )
            continue
        chosen[entry.story_id] = entry
    dropped = [s for s in chosen if s not in undone]
    supplied = [s for s in undone if s not in chosen]
    for story in dropped:
        findings.append(
            AccountRepair(
                "dropped",
                story,
                f"the sketch's unfinished entry for {story} dropped: every task naming it was ticked in "
                "the detail calls",
            )
        )
    for story in supplied:
        findings.append(
            AccountRepair(
                "supplied",
                story,
                f"an unfinished entry for {story} supplied by the assembly: a task naming it was left "
                "unticked in a detail call and the sketch's account has no entry for it",
            )
        )
    kept = [chosen[s] for s in chosen if s in undone]
    added = [
        Unfinished(story_id=s, reason=ASSEMBLY_SUPPLIED_REASON.format(story=s)) for s in supplied
    ]
    return Reconciliation(kept + added, supplied, dropped, findings)


def _drop_plan_only_entries(entries: Sequence[Unfinished]) -> Reconciliation:
    """`reconcile_unfinished`'s plan-only branch: every entry dropped, one finding
    per distinct story with the sketch's first reason for it, nothing when there was nothing."""
    reasons: dict[str, str] = {}
    for entry in entries:
        reasons.setdefault(entry.story_id, entry.reason)
    findings = [
        AccountRepair(
            "dropped",
            story,
            PLAN_ONLY_DROPPED_FINDING.format(story=story, reason=_excerpt(reason)),
        )
        for story, reason in reasons.items()
    ]
    return Reconciliation([], [], list(reasons), findings)


def _excerpt(reason: str) -> str:
    """The reason as the finding carries it: whole up to `REASON_EXCERPT_CHARS`, else cut with an ellipsis."""
    if len(reason) <= REASON_EXCERPT_CHARS:
        return reason
    return reason[:REASON_EXCERPT_CHARS] + "\u2026"


def assemble_plan(
    sketch: PlanSketch,
    batches: Iterable[Sequence[Task]],
    *,
    findings: list[AccountRepair] | None = None,
) -> TaskPlan:
    """The `TaskPlan` the single-response path would have emitted: the sketch's fields plus the batches'
    tasks, in skeleton order.

    Returns a fully validated `TaskPlan`, `_coherent` and `_unfinished_matches_done` included.
    The sketch's `unfinished` is first reconciled with the batches' ticks (`reconcile_unfinished`) -
    a missing entry supplied, a surplus one dropped, each appended to `findings` when a list is given - so
    what reaches the validator is the account the ticks support; a plan-only sketch's entries are dropped.
    Raises `ValueError` naming the ids when the batches and the sketch disagree.
    """
    groups = [list(group) for group in batches]
    ordered = _in_sketch_order([t.id for t in sketch.tasks], groups, "task", "plan")
    tasks, tick_repairs = _ticks_from_sketch(sketch, ordered, groups)
    if findings is not None:
        findings.extend(tick_repairs)
    reconciled = reconcile_unfinished(
        sketch.unfinished, tasks, implementing=sketch.implementation is not None
    )
    if findings is not None:
        findings.extend(reconciled.findings)
    return TaskPlan(
        markdown=sketch.markdown,
        tasks=tasks,
        guidance=sketch.guidance,
        blast_radius=_shared(sketch.blast_radius, BlastRadius),
        implementation=sketch.implementation,
        unfinished=reconciled.entries,
        deviations=list(sketch.deviations),
        verification=sketch.verification,
    )


def _ticks_from_sketch(
    sketch: PlanSketch, ordered: Sequence[Task], groups: Sequence[Sequence[Task]]
) -> tuple[list[Task], list[AccountRepair]]:
    """Every assembled task's `done` copied from its skeleton, and one `ticks`
    finding per detail batch whose answer disagreed.

    The skeleton is the authority because the sketch call is the conversation that wrote the code; a
    detail call is a fresh conversation that never saw the implementation, so its `done` is a guess about
    another conversation's work. A disagreement in either direction is overruled and
    recorded, never refused: a refusal would re-run the whole child for a value the assembly already knows.

    **A sketch that ticked nothing hands the verdict to the details.** An implementing sketch that
    ticked no task came from a model that ignored the field, and the details' ticks are the only ones
    there are —
    overruling them with the sketch's blanket `false` would turn every such run into `TaskPlan._coherent`'s
    "implementation attached but no task done" refusal. So the copy applies only when the sketch ticked at
    least one task; otherwise the tasks are returned as the batches wrote them and nothing is recorded.
    """
    if not any(skeleton.done for skeleton in sketch.tasks):
        return list(ordered), []
    sketched = {skeleton.id: skeleton.done for skeleton in sketch.tasks}
    batch_of = {item.id: number for number, group in enumerate(groups, start=1) for item in group}
    tasks: list[Task] = []
    wrong: dict[int, list[str]] = {}
    restored: dict[int, list[str]] = {}
    for item in ordered:
        expected = sketched[item.id]
        if item.done != expected:
            number = batch_of[item.id]
            wrong.setdefault(number, []).append(item.id)
            if expected:
                restored.setdefault(number, []).append(item.id)
            item = item.model_copy(update={"done": expected})
        tasks.append(item)
    repairs = [
        AccountRepair(
            "ticks",
            f"batch {number}",
            TICKS_FINDING.format(
                batch=number,
                restored=", ".join(repr(i) for i in restored.get(number, [])) or "none",
                unticked=", ".join(repr(i) for i in ids if i not in restored.get(number, []))
                or "none",
            ),
            tasks=tuple(ids),
            restored=tuple(restored.get(number, [])),
        )
        for number, ids in sorted(wrong.items())
    ]
    return tasks, repairs


#: `ItemT` is constrained to the two item models rather than bound to an "`.id` holder" protocol, because
#: the assembly reads nothing else of them and the constraint keeps the caller's own type: `assemble_design`
#: returns stories, not items.
def _in_sketch_order[ItemT: (UserStory, Task)](
    declared: Sequence[str],
    batches: Iterable[Sequence[ItemT]],
    unit: str,
    artifact: str,
) -> list[ItemT]:
    """Every batch's items as one list in `declared` order, or one `ValueError` naming every disagreement.

    Three disagreements, reported together rather than one per attempt — the same discipline as
    `TaskPlan._unfinished_matches_done`, and for a sharper reason: each retry here is a model call.

    * an item the sketch does not declare (an id, and the batch it came back in);
    * an id two batches both answered, which nothing here may choose between;
    * a skeleton no batch answered, named by id — with the batches aligned to the sketch's order, that
      names the failed detail call as precisely as the caller's own batching does.
    """
    known = set(declared)
    found: dict[str, ItemT] = {}
    undeclared: list[str] = []
    repeated: list[str] = []
    for number, group in enumerate(batches, start=1):
        for item in group:
            where = f"{item.id!r} (batch {number})"
            if item.id not in known:
                undeclared.append(where)
            elif item.id in found:
                repeated.append(where)
            else:
                found[item.id] = item
    missing = [ident for ident in declared if ident not in found]
    problems: list[str] = []
    if undeclared:
        problems.append(f"{unit}s the sketch does not declare: {', '.join(undeclared)}")
    if repeated:
        problems.append(f"{unit}s answered by more than one batch: {', '.join(repeated)}")
    if missing:
        problems.append(f"{unit}s no batch answered: {', '.join(repr(ident) for ident in missing)}")
    if problems:
        raise ValueError(
            f"the {artifact}'s batches do not match its sketch - " + "; ".join(problems)
        )
    return [found[ident] for ident in declared]


# --- the details: one batch's items, as the detail call returns them ------------------------------


#: The items are the *authored* models (`authoring.py`): `AuthoredStory` caps `description`
#: at 2,400 chars and `AuthoredTask` leaves `steps` out of the schema the model is shown
#: (`STEPS_MAX_ITEMS = 0`: a batch that sends steps anyway is refused naming the field), on these output
#: models only — `assemble_*` carries them into `Design`/`TaskPlan` as the `UserStory`/`Task` instances
#: they are, and the artifact models stay uncapped so stored artifacts keep loading. The Guardrail's
#: output-tool allowlist is by the class `__name__`.
#:
#: The SDK always hands these models dicts (`StructuredOutputTool.stream`: `Model(**tool_input)`), so
#: the `mode="before"` coercion below serves only an in-process caller that builds a batch from plain
#: `UserStory`/`Task` instances, which pydantic
#: would otherwise refuse as "not an instance of AuthoredStory". It re-validates such an item through the
#: authored model, so the caps hold for it too; like `_absent_is_empty`, it is invisible in the schema.
def _as_authored[AuthoredT: BaseModel](
    authored: type[AuthoredT], base: type[BaseModel], items: Any
) -> Any:
    if not isinstance(items, list):
        return items
    return [
        authored.model_validate(item.model_dump()) if type(item) is base else item for item in items
    ]


class StoryDetails(BaseModel):
    """The stories of one segment of the design, each written out in full."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    stories: list[AuthoredStory] = Field(
        min_length=1,
        description=(
            "Exactly the stories this segment was asked for - the same ids, in the same order, one "
            "entry each. Do not write a story another segment covers and do not leave one of yours out."
        ),
    )

    @field_validator("stories", mode="before")
    @classmethod
    def _plain_stories_are_authored(cls, v: Any) -> Any:
        return _as_authored(AuthoredStory, UserStory, v)

    @model_validator(mode="wrap")
    @classmethod
    def _a_refused_story_is_reasked_alone(
        cls, data: Any, handler: ModelWrapValidatorHandler[StoryDetails]
    ) -> StoryDetails:
        """Inside a segment a refusal names its stories and asks for them only.

        The stories of a refused answer that validated are held as they were sent
        (`DescriptionCapState.held`) and the refusal says so (`RESEND_ONLY`); the next answer is
        merged with them, in the segment's order, before it is validated - an answer that carries
        a held story again replaces it. What a refused answer recorded as loaded or cut is taken
        back: only the accepted answer's stories are counted. Outside a segment, and for an answer
        that is not a list of plain stories, nothing changes.
        """
        state = DESCRIPTION_CAP_STATE.get()
        stories = data.get("stories") if isinstance(data, dict) else None
        if (
            state is None
            or not isinstance(stories, list)
            or not all(isinstance(s, dict) and isinstance(s.get("id"), str) for s in stories)
        ):
            return handler(data)
        sent = {s["id"] for s in stories}
        merged = [sid for sid in state.held if sid not in sent]
        if merged:
            rank = {sid: n for n, sid in enumerate(state.order)}
            stories = sorted(
                [*(state.held[sid] for sid in merged), *stories],
                key=lambda s: rank.get(s["id"], len(rank)),
            )
            data = {**data, "stories": stories}
        state.held = {}
        cut, kept, apis = len(state.truncated), len(state.emits_kept), len(state.api_kept)
        entries = len(state.kept_entries)
        try:
            answer = handler(data)
        except ValidationError as exc:
            del state.truncated[cut:], state.emits_kept[kept:], state.api_kept[apis:]
            del state.kept_entries[entries:]
            # The next answer's refusals are another re-ask of their stories.
            state.answers += 1
            errors = exc.errors()
            refused = {
                e["loc"][1]
                for e in errors
                if len(e["loc"]) > 1 and e["loc"][0] == "stories" and isinstance(e["loc"][1], int)
            }
            if not refused or len(refused) == len(stories):
                raise
            state.held = {s["id"]: s for n, s in enumerate(stories) if n not in refused}
            named = ", ".join(repr(stories[n]["id"]) for n in sorted(refused))
            raise ValidationError.from_exception_data(
                exc.title,
                [
                    *(
                        InitErrorDetails(
                            type=e["type"], loc=e["loc"], input=e["input"], ctx=e.get("ctx", {})
                        )
                        for e in errors
                    ),
                    InitErrorDetails(
                        type=PydanticCustomError("resend_only", RESEND_ONLY, {"stories": named}),
                        loc=("stories",),
                        input=None,
                    ),
                ],
            ) from exc
        state.merged = merged
        return answer


class TaskDetails(BaseModel):
    """The tasks of one segment of the plan, each written out in full."""

    model_config = ConfigDict(json_schema_extra=root_tool_schema)

    tasks: list[AuthoredTask] = Field(
        min_length=1,
        description=(
            "Exactly the tasks this segment was asked for - the same ids, in the same order, one entry "
            "each. Do not write a task another segment covers and do not leave one of yours out."
        ),
    )

    @field_validator("tasks", mode="before")
    @classmethod
    def _plain_tasks_are_authored(cls, v: Any) -> Any:
        return _as_authored(AuthoredTask, Task, v)


# --- what one side of the pipeline segments into --------------------------------------------------

#: The `node` of every event this module writes. Its own value, not `model`: `activity.recount_events`
#: counts `model` and `tool` nodes and would publish a segment as a second model call. `phase == "exit"`
#: is safe under it — `nodes/terminal.py::_joins` filters that phase and then dispatches on `node`
#: through an `elif` chain of gate names, so a `segment` event falls off the end of every join, and
#: `_guidance_section` needs `node == "guidance"`.
TRACE_NODE = "segment"
SEGMENT_DONE = "exit"
SEGMENT_FAILED = "failed"
#: The fourth phase: a detail call **cut at its ceiling** (`MaxTokensReachedException`)
#: is re-asked once, in a fresh conversation, under the sketch ceiling. Written *before* the second ask,
#: with the cut call's spend since the batch began, `why`, and both ceilings (`ceiling`, `retry_ceiling`);
#: the batch's `exit` or `failed` follows and its figures cover both calls. `max_tokens`
#: bounds thinking plus JSON and nothing bounds the thinking, so a batch ceiling below the role's own
#: can cut a call. The retry is not a retry policy on the provider ladder (the ladder handles transport
#: errors; a cut response is a completed call) but one further ask at a size the first was denied; a
#: second cut propagates. Three shapes share the phase - the cut, the
#: **prose answer** (`StructuredOutputException`) and the **missing answer** (`MissingStructuredOutput`:
#: the call returned normally with `structured_output` None or another model's instance), the last two
#: re-asked at the same batch ceiling with no ceiling keys.
SEGMENT_RETRIED = "retried"
#: The fifth phase: the plan's delivery account was **reconciled** with the detail
#: batches' ticks before the plan was validated - a missing `unfinished` entry supplied, a surplus one
#: dropped (`reconcile_unfinished`). At most one event per segmented plan, carrying `supplied`, `dropped`
#: (story ids) and `findings` (one sentence each). Written because `PlanSketch.unfinished` is authored in
#: the sketch call before any batch ticks a task, so the two halves of `TaskPlan._unfinished_matches_done`
#: are written in different conversations.
SEGMENT_RECONCILED = "reconciled"
#: The schedule of a segmented design's detail batches.
#: Its own node name rather than a sixth `segment` phase because every reader of `segment` events indexes
#: them by `segment` number, and a
#: schedule has no number. Two events per segmented design: one **before** the first detail call —
#: `batches`, `width`, `dependencies` (batch → the batches it waits on, from the sketch's `depends_on`),
#: `waves` (the levels the dependencies imply) and `cycle` (batch numbers that
#: could not be ordered and were released in document order) — and one **after** the last, carrying
#: `max_in_flight`, the concurrency the pool actually reached. Every detail `segment` event also carries
#: `wave` (its level, 1-based) and `started_after` (the batches it waited on that had answered).
SCHEDULE_NODE = "segment_schedule"
SEGMENT_SCHEDULE = "schedule"

#: The graph's id for the Solutions-Architect's node, which is also the `SegmentedAuthor`'s own
#: `name`, the trace event's `role` and the role key `Settings` reads — one string for all four,
#: for `nodes/dev_pool.py::DEVELOPER_NODE`'s reason. The Developer's equivalent below is the same four
#: things and is **spelled out rather than imported**: `dev_pool` imports *this* module, so
#: importing `DEVELOPER_NODE` back would be a cycle. The two spellings must be the same string.
ARCHITECT_NODE = "architect_design"
DEVELOPER_NODE = "developer"


@dataclass(frozen=True)
class SegmentSpec:
    """Everything the engine needs to know about *which* artifact it is authoring, in one value.

    The design side and the plan side differ in six places — the role that pays, the word for one item,
    the two pydantic models, the two accessors, and how the items are grouped into calls — and in nothing
    else. Carrying those as data rather
    than as two nearly identical coroutines is what makes "the plan side runs through the same engine" a
    fact about the code instead of a claim about two copies of it.

    The callables are instance fields of a dataclass, not methods: a function stored on an instance is not
    bound, so `spec.skeletons(sketch)` passes the sketch and nothing else.
    """

    #: The model-settings role, which is also what the trace event's `role` says: `architect_design` or
    #: `developer`. It is the *role's* own key, because a segment is that role making a smaller call.
    role: str
    unit: str
    artifact: str
    sketch_model: type[BaseModel]
    details_model: type[BaseModel]
    skeletons: Callable[[Any], Sequence[Any]]
    items: Callable[[Any], Sequence[Any]]
    #: Both assemblers take `findings=`.
    assemble: Callable[..., Design | TaskPlan]
    #: How the skeletons become the calls: `batch` for a design, `group_by_story` for a plan.
    #: Data rather than a branch in the engine, for this dataclass's own reason — the engine does no
    #: slicing of its own, so "the plan side runs through the same engine" stays a fact about the code.
    group: Callable[[Sequence[Any], int], list[list[Any]]]


DESIGN_SEGMENTS = SegmentSpec(
    role=ARCHITECT_NODE,
    unit="story",
    artifact="design",
    sketch_model=DesignSketch,
    details_model=StoryDetails,
    skeletons=lambda sketch: sketch.stories,
    items=lambda details: details.stories,
    assemble=assemble_design,
    group=batch,
)

PLAN_SEGMENTS = SegmentSpec(
    role=DEVELOPER_NODE,
    unit="task",
    artifact="plan",
    sketch_model=PlanSketch,
    details_model=TaskDetails,
    skeletons=lambda sketch: sketch.tasks,
    items=lambda details: details.tasks,
    assemble=assemble_plan,
    group=group_by_story,
)

#: Every structured-output model a segmented role can be *asked for*, by role key - the sketch and the
#: details model of its spec, in that order. Derived from the two specs rather than written twice, so a
#: renamed or added model reaches its consumer without a second edit.
#:
#: The consumer is `roles/factory.py`, which hands these to the role's `Guardrail` as `output_models`.
#: Strands delivers a structured output as an injected tool named after the model, and
#: the jail admits tools by name from a list composed where the role is built - which knows the
#: *registered* `ROLE_OUTPUT_MODELS` entry and nothing about the models `_call` forces per invocation,
#: so an unlisted model's tool is refused as not permitted for the role. Admission does not depend on
#: `Settings.segment_authoring`: a name whose tool is never injected admits nothing, and an allowlist
#: that followed the setting would be a second place for the two to drift apart.
SEGMENT_OUTPUT_MODELS: dict[str, tuple[type[BaseModel], ...]] = {
    spec.role: (spec.sketch_model, spec.details_model) for spec in (DESIGN_SEGMENTS, PLAN_SEGMENTS)
}
# The design's lone length re-ask answers with its own model,
# and its lone ask over identifier fields with a second one.
SEGMENT_OUTPUT_MODELS[DESIGN_SEGMENTS.role] += (DescriptionRewrite, StoryFieldsRewrite)
# And the one look at the finished design (`nodes/reach_reask.py`) with
# a third - unregistered, the role's guard refuses it.
SEGMENT_OUTPUT_MODELS[DESIGN_SEGMENTS.role] += (reach_reask.ReachAnswer,)
# And the one ask after the scope rounds (`nodes/scope_followup.py`).
SEGMENT_OUTPUT_MODELS[DESIGN_SEGMENTS.role] += (ScopeFollowup,)


def segment_output_models(role: str) -> tuple[type[BaseModel], ...]:
    """The models `role` can be asked for by a segment call, `()` for a role that never segments."""
    return SEGMENT_OUTPUT_MODELS.get(role, ())


# The plan sketch's output tool is bounded by its models - short docstrings,
# descriptions and examples within `authoring.SKETCH_DESCRIPTION_MAX_CHARS` /
# `SKETCH_EXAMPLE_MAX_CHARS`, no generated titles (`contracts.tool_schema`). The text is on the
# classes because the structured-output library rebuilds a nested model from its class.


def sketch_schema_chars(role: str) -> int:
    """The size of `role`'s sketch output tool as a request carries it - name, description and
    input schema, in characters; 0 for a role that never segments (a key of a
    child's `child_start` event). Never raises."""
    models = segment_output_models(role)
    if not models:
        return 0
    try:
        from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

        return len(json.dumps(StructuredOutputTool(models[0]).tool_spec))
    except Exception:  # noqa: BLE001 - a size for the record never costs a role its build
        return 0


# --- the prompt: what one segment carries, and what it deliberately does not ----------------------


def segment_prompt(
    sketch: DesignSketch | PlanSketch,
    items: Sequence[StorySkeleton | TaskSkeleton],
    briefs: Sequence[Mapping[str, Any]],
    *,
    number: int,
    of: int,
) -> str:
    """The whole input of one detail call: this batch, its requirements, its repairs, and nothing else.

    **Pure.** The other batches' items and the sketch call's tool history do not reach here: the
    prompt is a function of a sketch and a slice of it.

    Three selections, each narrowed by this batch rather than by the artifact:

    * **the batch's skeletons**, whole, `intent` included — that field exists for this prompt and appears
      in no document;
    * **the requirement briefs this batch cites**, matched on `requirement_ids` against the briefs the
      upstream gate stashed. A brief no item of this batch cites is another segment's context: it is the
      single heaviest thing in the Developer's payload, and a design of six stories citing six
      requirements would otherwise send all six six times;
    * **the blast-radius impacts this batch repairs**, matched on `Impact.repaired_by`. That field is the
      only per-item attribution the record has, which is why `changed` and `traced` are *not* split: they
      are component ids the sketch attributes to no item, so cutting them per batch would have to invent
      the attribution. `summary` goes to every segment — one sentence, and an item written without it
      would not know a repair is in progress at all.

    The Overview travels with every segment too, as context and marked as already recorded. It is the
    artifact's own few sentences (`Design.markdown` is the Overview only), and
    a segment that did not know what is being built writes prose the assembled document cannot hold
    together.
    """
    # "stories", not "storys": the headings below always read the plural, because a batch of one is the
    # ordinary case at the end of every artifact and a prompt that reads as broken English is a prompt the
    # role has to interpret. Only the instruction counts the items, where the singular is correct.
    unit, plural, artifact = (
        ("story", "stories", "design")
        if isinstance(sketch, DesignSketch)
        else ("task", "tasks", "plan")
    )
    counted = unit if len(items) == 1 else plural
    cited = {rid for item in items for rid in item.requirement_ids}
    wanted = {item.id for item in items}
    mine = [brief for brief in briefs if brief.get("id") in cited]
    repairs = [impact for impact in sketch.blast_radius.impacts if impact.repaired_by in wanted]
    ids = ", ".join(repr(item.id) for item in items)
    return "\n".join(
        [
            f"Segment {number} of {of} of this {artifact}.",
            "",
            (
                f"You have already sketched the whole {artifact}: every {unit} is named and placed. "
                f"Write out **only the {len(items)} {counted} below**, in full — the same ids ({ids}), "
                f"one entry each, nothing added and nothing left out. The other segments cover the "
                f"rest of the {artifact}; do not write their {plural} here, and do not restate the "
                f"Overview."
            ),
            # The layer rule, for this artifact only.
            "",
            DESIGN_SEGMENT_RULE if isinstance(sketch, DesignSketch) else PLAN_SEGMENT_RULE,
            # The cap the detail call is refused on, stated.
            *([DESIGN_CAP_SENTENCE] if isinstance(sketch, DesignSketch) else []),
            # And the grammar its `emits` are refused on.
            *([DESIGN_EMITS_SENTENCE] if isinstance(sketch, DesignSketch) else []),
            # On the plan side the tick is the sketch's, and the batch is told so.
            *(["", COPY_TICK_SENTENCE] if isinstance(sketch, PlanSketch) else []),
            "",
            f"## Already recorded: the {artifact}'s Overview, verbatim",
            "",
            sketch.markdown.strip(),
            "",
            f"## The {plural} of this segment, as you sketched them",
            "",
            _as_json([item.model_dump(mode="json") for item in items]),
            "",
            f"## The requirements these {plural} cite",
            "",
            (
                _as_json([dict(brief) for brief in mine])
                if mine
                else (
                    f"No requirement brief was handed over for the ids these {plural} cite. Author "
                    f"from the ids themselves and from the Overview above."
                )
            ),
            "",
            f"## The blast radius these {plural} repair",
            "",
            sketch.blast_radius.summary.strip(),
            "",
            (
                _as_json([impact.model_dump(mode="json") for impact in repairs])
                if repairs
                else (
                    f"No dependent's repair is carried by "
                    f"{'this ' if len(items) == 1 else 'these '}{counted}. The repairs the rest of the "
                    f"{artifact} carries belong to the segments that own them."
                )
            ),
        ]
    )


def _as_json(value: Any) -> str:
    """One shape for every structure in a segment prompt: a fenced, indented JSON block."""
    return f"```json\n{json.dumps(value, indent=2, ensure_ascii=False)}\n```"


# --- the engine ----------------------------------------------------------------------------------


async def author_in_segments(
    agent: Any,
    segments: SegmentSpec,
    task: Any,
    *,
    briefs: Sequence[Mapping[str, Any]] = (),
    size: int | None = None,
    ledger: RunLedger | None = None,
    settings: Settings | None = None,
    invocation_state: dict[str, Any] | None = None,
    width: int = 1,
    agent_factory: Callable[[int], Any] | None = None,
    scope_lookup: Any = None,
) -> Design | TaskPlan:
    """One sketch call, then one detail call per batch in a fresh conversation, assembled in code.

    `scope_lookup` is the store's `search_code` caller a design's `reused`
    scope decisions are looked up through; absent, it is the one over the agent's own tools
    (`_search_caller`), and without either the decisions stand unchecked and the record says so.

    Returns exactly what the single-response path returns — a validated `Design` or `TaskPlan`, built by
    `assemble_design` / `assemble_plan`, so `design_gate` and `task_gate` receive the same artifact.
    `Design | TaskPlan` rather than a generic parameter because one engine serves both specs;
    the two `build_segmented_*` builders narrow it for their node, which is the one place that knows.

    **Only the detail calls get a fresh conversation, and the reset is an assignment of a new list**
    (`agent.messages = []`, which is what `Agent.restore_from_session` itself does). The sketch call keeps
    whatever the agent arrived with: it is the role's first call, it is where the mandatory Lorekeeper
    search happens, and its turns are precisely the context the split exists to stop carrying — so it is
    thrown away *after* it, once, rather than accumulated. A run of six batches therefore sends six
    prompts of roughly equal size instead of one that grows with every batch.

    **No retry lives here.** `roles/retry.py`'s `TransientModelRetry` is attached to the *model* the agent
    was built with, so every call this function makes is already inside the bounded ladder, and a
    loop here would multiply it. For the same reason a failed segment's exception propagates untouched:
    by the time it reaches here the ladder is spent. One exception that is not a retry
    of the same call - a detail call **cut at its ceiling** (`MaxTokensReachedException`, which the ladder
    does not retry because the response completed) is re-asked once under the sketch ceiling, in a fresh
    conversation, and recorded `retried`; a second cut propagates. See `SEGMENT_RETRIED`. A detail
    call whose result carries **no** output model (`MissingStructuredOutput`) is re-asked the same
    once, at the batch ceiling.

    **A failed segment is recorded and then re-raised.** There is no new exception type and no partial
    artifact: the caller is a node whose predecessors are the gates, so a raise from here becomes the
    generic `pipeline_error` halt, and a `Design` assembled from five of six batches would be a partial
    authoring that looks complete. What the record keeps is which segment died, of how many, which items
    it was carrying and what it had already spent — a failed call still costs.

    **The detail calls are a dependency-ordered pool.**
    `batch_dependencies` reads the sketch's `depends_on`; a batch is ready when the batches it waits on
    have answered; ready batches run concurrently up to `width`, the next ready one (document order among
    the ready) starting as one finishes; a cycle is released one batch at a time in document order and
    named in the `segment_schedule` event. Each in-flight batch runs on `agent_factory(number)` when a
    factory is given — its own Agent, so `_segment`'s conversation reset, ceiling and spend are per
    instance — and on `agent` when it is not. `width=1` runs batch after batch in
    document order whatever the dependencies say.
    """
    per_call = DEFAULT_SEGMENT_BATCH if size is None else size
    if size is None and settings is not None:
        per_call = settings.segment_batch
    # The sketch runs under the largest response this role can be asked for on this run
    # (`DEFAULT_SKETCH_MAX_TOKENS` for the Architect and a plan-only Developer) — the same
    # figure `Settings.built_model` derives its construction-time `read_timeout` from — and the ceiling
    # is scoped to the call (see `_ceiling`). For an implementing Developer that is
    # the role's own ceiling, because its sketch loop is where the code is written.
    # The conversation stays whole until the sketch and its re-asks are over
    # (`_whole_conversation`) - a re-ask replays the sketch's reasoning blocks.
    # A stage tried once more after a model-service error starts from the
    # sketch its first attempt accepted and the detail batches it finished (`nodes/stage_keep`).
    kept = stage_keep.begin(ledger, segments.role)
    sketch = stage_keep.sketch_of(kept, segments.sketch_model)
    resumed = sketch is not None
    if sketch is None:
        with (
            _ceiling(
                agent, None if settings is None else settings.largest_response_tokens(segments.role)
            ),
            _whole_conversation(agent),
        ):
            sketch = _answer(
                await _call(agent, task, segments.sketch_model, invocation_state),
                segments.sketch_model,
            )
            if isinstance(sketch, DesignSketch):
                sketch = await _reshaped(
                    agent, segments, sketch, ledger, settings, invocation_state, scope_lookup
                )
                # A system that must produce an outcome, cannot today and is written by no
                # story is put to the role once, before any story is merged or written out.
                sketch = await _producers_asked(
                    agent, segments, sketch, ledger, invocation_state, briefs
                )
                # A dependency chain inside one tree is one story (`nodes/story_merge.py`):
                # merged on the accepted sketch, so the merged story is written out once.
                if settings is not None and settings.merge_module_chain_max > 0:
                    sketch = merge_sketch_chains(sketch, settings.merge_module_chain_max, ledger)
        stage_keep.keep_sketch(ledger, segments.role, sketch)
        record_final_sketch(ledger, segments.role)  # where the finished sketch is kept
    groups = segments.group(segments.skeletons(sketch), per_call)
    kept_batches: dict[int, list[Any]] = {}
    if resumed:
        kept_batches = stage_keep.batches_of(
            kept,
            groups,
            lambda dumps: list(
                segments.items(
                    segments.details_model.model_validate(
                        {next(iter(segments.details_model.model_fields)): dumps}
                    )
                )
            ),
        )
        stage_keep.record_resumed(
            ledger, segments.role, sketch=True, batches=list(kept_batches), of=len(groups)
        )
    answered = await _run_pool(
        agent,
        segments,
        sketch,
        groups,
        briefs,
        width=max(1, int(width)),
        agent_factory=agent_factory,
        ledger=ledger,
        settings=settings,
        invocation_state=invocation_state,
        kept=kept_batches,
    )
    repairs: list[AccountRepair] = []
    artifact = segments.assemble(sketch, answered, findings=repairs)
    if repairs:
        # The account the sketch stated was reconciled with the ticks the batches
        # wrote; one event, so a reader of `trace.jsonl` sees the repair beside the batches it repaired.
        log_audit_event(
            ledger,
            {
                "node": TRACE_NODE,
                "phase": SEGMENT_RECONCILED,
                "role": segments.role,
                "supplied": [r.story for r in repairs if r.kind == "supplied"],
                "dropped": [r.story for r in repairs if r.kind == "dropped"],
                # The detail batches whose `done` the sketch overruled.
                "ticks_from_sketch": [i for r in repairs if r.kind == "ticks" for i in r.restored],
                "detail_disagreed": [i for r in repairs if r.kind == "ticks" for i in r.tasks],
                # The stories whose paths are their skeleton's.
                WRITES_FROM_SKELETON_KEY: [r.story for r in repairs if r.kind == WRITES_KIND],
                "findings": [r.text for r in repairs],
            },
        )
    if isinstance(artifact, Design):
        # One look at the assembled design for the parts no scope term names
        # (`nodes/reach_reask.py`) - at most one call, stories only added, never a raise.
        artifact = await reach_reask.asked(
            agent,
            artifact,
            ledger,
            settings,
            invocation_state,
            scope_lookup if scope_lookup is not None else _search_caller(agent),
        )
    return artifact


#: The phase of a batch whose over-cap descriptions were truncated.
SEGMENT_DESCRIPTION_TRUNCATED = "description_truncated"
#: The phase of a batch whose `emits` kept a non-identifier after the one re-ask.
SEGMENT_EMITS_NOT_IDENTIFIERS = "emits_not_identifiers"
#: The phase of a batch that refused a story: one event per segment, `stories`
#: holding `{story, field, taken}` per refusal - `taken` when the accepted answer's story conformed -
#: with `taken` (their count), `held` (the stories the accepted answer left as first written) and
#: the counts of what was loaded or cut after it (`emits_not_identifiers` entries,
#: `description_truncated` stories). `field` is `api` for a `push` integration
#: point's `api` that is prose, counted in `api_not_identifiers`.
SEGMENT_STORY_REASK = "story_reask"


async def _reshaped(
    agent: Any,
    segments: SegmentSpec,
    sketch: DesignSketch,
    ledger: RunLedger | None,
    settings: Settings | None,
    invocation_state: dict[str, Any] | None,
    scope_lookup: Any = None,
) -> DesignSketch:
    """The Architect's sketch measured against the shape rules, re-asked once in the same conversation
    on a finding. The second sketch is taken whatever it says; any failure of
    the re-ask keeps the first. Never a second re-ask, never a halt. Runs under the sketch's `_ceiling`.

    On its **scope** the second sketch is measured once more - a surface the re-ask
    named that it still neither writes nor decides (`unwritten_undecided`) is refused once, named, with
    the `scope_decisions` entry asked for (`scope.scope_refusal_prompt`); the third sketch is taken as
    it is and what it leaves is recorded (`scope_reask`, `round: 2`). A failed refusal keeps the
    second. At most `SCOPE_REASK_ROUNDS_MAX` extra turns per design; the shape is never asked twice.
    A turn the provider refuses over a reasoning block is sent once more without them (`_reask`).

    A surface those rounds settled by a stated decision and no story is asked
    about **once more** (`_evidence_asked`) - one further turn per design at most, three in all.

    What all of them leave without a story is asked for one **in a fresh
    conversation**, answered with the additions only (`scope_followup.asked`) - one call more.
    """
    # The surfaces the taken rounds named, for the one extra ask after them,
    # and the ones a taken round's ask listed (its bound cuts the rest).
    named: set[str] = set()
    quoted: set[str] = set()
    if ledger is not None:
        # The terms the rounds read and the start repository, once per sketch.
        terms = scope_terms_event(
            ARCHITECT_NODE,
            ledger.get(SCOPE_KEY),
            multirepo_start_repository(str(ledger.get("workspace") or "")),
        )
        if terms is not None:
            log_audit_event(ledger, terms)
    sketch = await _scope_rounds(
        agent, segments, sketch, ledger, settings, invocation_state, named, quoted
    )
    caller = scope_lookup if scope_lookup is not None else _search_caller(agent)
    lookup = StoreLookup(caller) if caller is not None else None
    sketch = await _evidence_asked(
        agent, segments, sketch, ledger, invocation_state, named, lookup, quoted
    )
    # What those rounds leave without a story is put to the role once more,
    # for a story or an explicit `left_open` - one call at most, additions only, never a raise.
    followed = await scope_followup.asked(agent, sketch, ledger, invocation_state, lookup)
    return followed if isinstance(followed, DesignSketch) else sketch


#: The one event of the question about producers: `asked` - how many producers the question
#: listed; `still_open` - how many the sketch that goes on leaves unwritten; `taken` - whether the
#: call answered; `kept_first` - whether the first sketch goes on (a failed call, or an answer
#: without a story or a requirement id the first sketch had, named under `dropped_stories` and
#: `dropped_requirement_ids`).
PRODUCER_REASK_NODE = "design"
PRODUCER_REASK_PHASE = "producer_reask"
PRODUCER_REASK = (
    "Each outcome below has to be produced by a system that cannot produce it today, and no "
    "story of your sketch writes that system:"
)
PRODUCER_REASK_CLOSE = (
    "Answer with the whole sketch again. For each line add a story, give an existing story a "
    "path in that system under `writes_under`, or say in the Overview why the ask does not need "
    "it. Keep every story, path, decision and requirement id the sketch has."
)


def producer_reask_prompt(producers: Sequence[Mapping[str, str]]) -> str:
    """The question about the producers no story writes: one line per producer, then what an
    answer may do - add a story, give a story a path, or state a reason."""
    return "\n".join(
        [
            PRODUCER_REASK,
            *(f"- {producer_sentence(producer)}" for producer in producers),
            "",
            PRODUCER_REASK_CLOSE,
        ]
    )


async def _producers_asked(
    agent: Any,
    segments: SegmentSpec,
    sketch: DesignSketch,
    ledger: RunLedger | None,
    invocation_state: dict[str, Any] | None,
    briefs: Sequence[Mapping[str, Any]],
) -> DesignSketch:
    """The accepted sketch measured against the requirements' producers (`design_checks.
    open_producers` over `briefs`) and, when one that cannot produce its outcome today is written
    by no story, asked about once in the sketch's conversation (`_reask`).

    The second sketch is taken whatever it leaves open - what stays open is the design gate's
    finding - unless it lacks a story or a requirement id the first sketch had: then the first
    goes on, as it does when the call fails. One call at most, one `producer_reask` event when
    asked, nothing when no producer is open. Never raises.
    """
    try:
        asked = open_producers(sketch.stories, briefs)
    except Exception:  # noqa: BLE001 - producers that cannot be read are not asked about
        return sketch
    if not asked:
        return sketch
    event: dict[str, Any] = {
        "node": PRODUCER_REASK_NODE,
        "phase": PRODUCER_REASK_PHASE,
        "asked": len(asked),
        "still_open": len(asked),
        "taken": False,
        "kept_first": True,
    }
    attempt = new_attempt()
    try:
        second = _answer(
            await _reask(
                agent,
                producer_reask_prompt(asked),
                segments.sketch_model,
                invocation_state,
                attempt,
            ),
            segments.sketch_model,
        )
        assert isinstance(second, DesignSketch)
    except Exception as exc:  # noqa: BLE001 - a failed question keeps the first sketch
        log_audit_event(ledger, {**event, "error": _why(exc), **attempt})
        return sketch
    gone = dropped_stories(ledger, sketch, second)["dropped_stories"]
    cited = {rid for story in second.stories for rid in story.requirement_ids}
    uncited = [
        rid
        for rid in dict.fromkeys(rid for story in sketch.stories for rid in story.requirement_ids)
        if rid not in cited
    ]
    event["taken"] = True
    if gone or uncited:
        log_audit_event(
            ledger,
            {**event, "dropped_stories": gone, "dropped_requirement_ids": uncited, **attempt},
        )
        return sketch
    event["kept_first"] = False
    event["still_open"] = len(open_producers(second.stories, briefs))
    log_audit_event(ledger, {**event, **attempt})
    return second


def _search_caller(agent: Any) -> Any:
    """The store's `search_code` caller over the agent's own tools (`consumers.search_caller_for`,
    the caller the design gate looks consumers up through), or `None` - an agent without a tool
    registry, without the tool, or a registry this cannot read. Never raises."""
    try:
        registry = getattr(getattr(agent, "tool_registry", None), "registry", None)
        tools = list(registry.values()) if isinstance(registry, Mapping) else []
        return search_caller_for(tools)
    except Exception:  # noqa: BLE001 - no caller is a lookup that is not possible, never a raise
        return None


async def _scope_rounds(
    agent: Any,
    segments: SegmentSpec,
    sketch: DesignSketch,
    ledger: RunLedger | None,
    settings: Settings | None,
    invocation_state: dict[str, Any] | None,
    named: set[str],
    quoted: set[str],
) -> DesignSketch:
    """The shape re-ask and the two scope rounds of `_reshaped`; `named` gains the
    surfaces of every round that was taken, `quoted` the ones its ask listed."""
    thresholds = ShapeThresholds() if settings is None else settings.shape_thresholds
    report = shape_report(sketch.stories, thresholds)
    _shape_event(ledger, 1, report)
    # The scope issues share the one re-ask - an in-scope surface the sketch leaves
    # unwritten without a decision, a `reused` decision without evidence (`scope.sketch_scope_issues`).
    issues = _scope_issues(ledger, sketch)
    if not report.findings and not issues:
        return sketch
    if ledger is not None and report.findings:
        ledger[SHAPE_REASKED_KEY] = True
    if ledger is not None and issues:
        ledger[SCOPE_DESIGN_REASKED_KEY] = True
    prompt = "\n\n".join(
        [
            *([reask_prompt(report, thresholds)] if report.findings else []),
            *([scope_reask_prompt(issues)] if issues else []),
        ]
    )
    # What the call took - `retried`, `reasoning_dropped`, `retry_error` - on both events.
    attempt = new_attempt()
    try:
        second = _answer(
            await _reask(agent, prompt, segments.sketch_model, invocation_state, attempt),
            segments.sketch_model,
        )
    except Exception as exc:  # noqa: BLE001 - a failed re-ask keeps the first sketch
        if report.findings:
            _shape_event(ledger, 2, None, taken=False, error=_why(exc), **attempt)
        if issues:
            _scope_reask_event(
                ledger,
                issues,
                taken=False,
                left=issues,
                error=_why(exc),
                **dropped_stories(ledger, sketch, None),
                previous=sketch,
                **attempt,
            )
        return sketch
    assert isinstance(second, DesignSketch)
    if report.findings:
        _shape_event(ledger, 2, shape_report(second.stories, thresholds), taken=True, **attempt)
    if not issues:
        return second
    left = _scope_issues(ledger, second)
    _scope_reask_event(
        ledger,
        issues,
        taken=True,
        left=left,
        answer=second,
        **dropped_stories(ledger, sketch, second),
        previous=sketch,
        **attempt,
    )
    # What the re-ask named and the answer still neither writes nor decides - refused once.
    named.update(issue.surface for issue in issues)
    quoted.update(issue.surface for issue in issues[:SCOPE_REASK_ISSUES_MAX])
    still = [i for i in left if i.kind == UNWRITTEN_UNDECIDED and i.surface in named]
    if not still:
        return second
    attempt = new_attempt()
    try:
        third = _answer(
            await _reask(
                agent, scope_refusal_prompt(still), segments.sketch_model, invocation_state, attempt
            ),
            segments.sketch_model,
        )
    except Exception as exc:  # noqa: BLE001 - a failed refusal keeps the second sketch
        _scope_reask_event(
            ledger,
            still,
            round_=2,
            taken=False,
            left=still,
            error=_why(exc),
            **dropped_stories(ledger, second, None),
            previous=second,
            **attempt,
        )
        return second
    assert isinstance(third, DesignSketch)
    quoted.update(issue.surface for issue in still[:SCOPE_REASK_ISSUES_MAX])
    _scope_reask_event(
        ledger,
        still,
        round_=2,
        taken=True,
        left=_scope_issues(ledger, third),
        answer=third,
        **dropped_stories(ledger, second, third),
        previous=second,
        **attempt,
    )
    return third


async def _evidence_asked(
    agent: Any,
    segments: SegmentSpec,
    sketch: DesignSketch,
    ledger: RunLedger | None,
    invocation_state: dict[str, Any] | None,
    named: set[str],
    lookup: StoreLookup | None = None,
    quoted: Iterable[str] = (),
) -> DesignSketch:
    """The one extra ask of a design's scope, after the rounds above and in the
    same conversation: each surface a taken round named that the sketch leaves unwritten under a
    stated decision with no evidence is asked for a story that writes it or for the id of the
    existing component that already delivers what the ask says there (`scope_evidence`). At most
    this one call per design; the answer is taken as it is, a failed call keeps the sketch, and what
    stays without either is recorded `open` on the event (`scope_reask`, `round: 3`, `kind:
    evidence`) - a finding of the design gate, never a halt.

    Every `reused` decision on an unwritten in-scope surface is first looked up in the
    store (`lookup`; one `reused_lookup` event with a check per surface); one the lookup does not
    bear out joins this same ask with the lookup's result, and the answer's citations are looked
    up the same way. The store calls run off the event loop.

    A surface no story writes and no decision names that no taken round put to the
    Architect (`quoted`) joins it too - a re-ask that failed, or one whose bound cut the surface.

    A decision is asked about whatever it cites unless the lookup bears
    it out, a first-sketch decision no round named too; on the answer a component counts only in
    its own surface and where it shows the outcome, and a citation that lay outside its surface may
    be answered `not needed` (`not_needed` on the event) - `scope_evidence.judge`.

    Only a citation outside its surface may be answered `not needed`, with a reason; `resolved`
    counts those under its own `not_needed` key - neither settled nor left. The surfaces
    past the ask's bound (`within_bound`) are listed under `not_asked` with the kind each would
    have had; they are not among `issues`, not judged on the answer and never `open`."""
    if ledger is None:
        return sketch
    stash = ledger.get(SCOPE_KEY)
    start_repo = multirepo_start_repository(str(ledger.get("workspace") or ""))
    try:
        writes = [s.writes_under for s in sketch.stories]
        judged = await asyncio.to_thread(
            judge, stash, writes, sketch.scope_decisions, None, start_repo, None, lookup
        )
        checks = reused_checks(judged)
        if checks:
            log_audit_event(ledger, reused_lookup_event(ARCHITECT_NODE, checks, lookup))
        issues = evidence_issues(
            stash, writes, sketch.scope_decisions, named=named, quoted=quoted, standings=judged
        )
    except Exception:  # noqa: BLE001 - a reading that fails asks nothing; the sketch stands
        return sketch
    if not issues:
        return sketch
    ledger[SCOPE_DESIGN_REASKED_KEY] = True
    # What the ask names, and what its bound cuts - not asked, so never judged `open`.
    asked, cut = within_bound(issues)
    surfaces = [i.surface for i in asked]
    event: dict[str, Any] = {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": EVIDENCE_ROUND,
        "kind": EVIDENCE_KIND,
        "issues": [i.as_dict() for i in asked],
        "not_asked": [i.as_dict() for i in cut],
    }
    attempt = new_attempt()
    try:
        answer = _answer(
            await _reask(
                agent, evidence_prompt(issues), segments.sketch_model, invocation_state, attempt
            ),
            segments.sketch_model,
        )
        assert isinstance(answer, DesignSketch)
        standings = await asyncio.to_thread(
            judge,
            stash,
            [s.writes_under for s in answer.stories],
            answer.scope_decisions,
            surfaces,
            start_repo,
            {i.surface: i.term for i in asked},
            lookup,
            None,
            asked,
            # The stories a `not needed` reason may name as carrying the outcome instead.
            [str(s.id) for s in answer.stories],
        )
    except Exception as exc:  # noqa: BLE001 - a failed ask keeps the sketch; every surface is open
        _log_scope_round(
            ledger,
            {
                **event,
                "taken": False,
                "left": event["issues"],
                "resolved": {
                    "by_story": 0,
                    "by_decision": 0,
                    "left": len(set(surfaces)),
                    "not_needed": 0,
                    "not_asked": len(cut),
                },
                "answers": [],
                "open": surfaces,
                "not_needed": [],
                "error": _why(exc),
                **dropped_stories(ledger, sketch, None),
                **attempt,
            },
            sketch,
        )
        return sketch
    still = set(open_after(standings))
    not_needed = [s.surface for s in standings if s.answered == ANSWERED_NOT_NEEDED]
    _log_scope_round(
        ledger,
        {
            **event,
            "taken": True,
            "left": [i.as_dict() for i in asked if i.surface in still],
            "resolved": {
                "by_story": sum(1 for s in standings if s.answered == ANSWERED_STORY),
                "by_decision": sum(1 for s in standings if s.answered == ANSWERED_COMPONENT),
                "left": len(still),
                # Neither settled nor left - their own keys.
                "not_needed": len(not_needed),
                "not_asked": len(cut),
            },
            # Per surface what was answered: `story`, `component` (with its id) or `none`.
            "answers": [s.as_dict() for s in standings],
            "open": [surface for surface in surfaces if surface in still],
            # The surfaces the answer states need no change for this ask, with
            # a reason - each a `scope_not_needed` finding of the gate.
            "not_needed": not_needed,
            # Whether the answer's citations could be looked up, and the calls so far.
            "lookup": LOOKUP_STORE if lookup is not None else LOOKUP_NOT_POSSIBLE,
            "lookup_calls": lookup.calls if lookup is not None else 0,
            # The surfaces settled by a citation no store could check - taken, reported.
            "unchecked": unchecked_after(standings),
            **dropped_stories(ledger, sketch, answer),
            **attempt,
        },
        sketch,
        answer,
    )
    return answer


#: What stands in for a message that held reasoning and nothing else.
REASONING_OMITTED = "(reasoning omitted)"


#: The beta value and the field the provider names in its refusal of a reasoning block whose
#: conversation prefix changed (AWS documentation, Bedrock user guide, *Preserved thinking*: "When
#: using the Converse API ... pass the beta value and `thinking.block_binding` through
#: `additionalModelRequestFields`"; the request body there carries `anthropic_beta: [<value>]` and
#: `thinking: {type: adaptive, block_binding: {prefix_mismatch_behavior: drop_block}}`).
BINDING_BETA = "thinking-binding-controls-2026-08-01"
BLOCK_BINDING: dict[str, str] = {"prefix_mismatch_behavior": "drop_block"}


def new_attempt() -> dict[str, Any]:
    """What one re-ask took, as its event records it: `retried`, `reasoning_dropped`, and
    `retry_error` once a repeated call failed. `_reask` fills it; it is filled on a raise too."""
    return {"retried": False, "reasoning_dropped": 0}


async def _reask(
    agent: Any,
    prompt: Any,
    model: type[BaseModel],
    invocation_state: dict[str, Any] | None,
    attempt: dict[str, Any] | None = None,
) -> Any:
    """`_call` for a second turn in the sketch's conversation. The provider refuses a request
    whose reasoning block is bound to a conversation prefix that changed (`Invalid signature in
    thinking block. The block is bound to a different conversation`) - as when the conversation's
    oldest messages were dropped between two invocations. A refusal that names a `thinking` block
    is answered once: the conversation is put back as it was before the call, its reasoning blocks are dropped
    (`without_reasoning`) and the call is repeated. Any other failure, and a second one, is raised
    to `_reshaped`, which keeps the sketch it has. A conversation the provider accepts is untouched.

    `Agent._run_loop` ends every invocation - a failed one too - with
    `conversation_manager.apply_management`, and a full
    sliding window may then cut the conversation down to the re-ask prompt itself.
    So the conversation is **copied before the call and put back from the copy**, whatever the
    manager did to it. A conversation the manager has trimmed carries the provider's own remedy on
    the first call (`_binding_remedy`); the repeated call never does, so a provider that refuses
    the remedy is still asked without it. `attempt` (`new_attempt`) records what happened; the
    first error is the one raised, the second is `retry_error`.
    """
    attempt = new_attempt() if attempt is None else attempt
    messages = getattr(agent, "messages", None)
    held = list(messages) if isinstance(messages, list) else None
    with _binding_remedy(agent) as remedy:
        try:
            return await _call(agent, prompt, model, invocation_state)
        except Exception as exc:
            said = str(exc)
            if held is None or not ("thinking" in said or (remedy and "beta" in said.lower())):
                raise
            first = exc
    live = getattr(agent, "messages", None)
    if not isinstance(live, list):
        raise first
    live[:] = held
    attempt["reasoning_dropped"] = without_reasoning(live)
    if not attempt["reasoning_dropped"] and not remedy:
        raise first  # the same request would be refused the same way
    attempt["retried"] = True
    try:
        return await _call(agent, prompt, model, invocation_state)
    except Exception as second:
        attempt["retry_error"] = _why(second)
        raise first from second


@contextmanager
def _binding_remedy(agent: Any) -> Iterator[bool]:
    """Run one call with the provider's remedy for a reasoning block whose prefix changed, and put
    the model back - also on a raise. Yields whether the call carries it.

    Only for a conversation its manager has trimmed (`removed_message_count`, the SDK's own count):
    a whole conversation needs none, and its request stays byte for byte what the sketch's calls
    sent. Only where the model already sends adaptive `thinking` in its additional request fields -
    the object the remedy lives in. With it the provider drops the blocks it would refuse
    (`BLOCK_BINDING`, `BINDING_BETA`) and answers. Anything unreadable: no remedy, never a raise.
    """
    update = None
    fields: Any = None
    try:
        manager = getattr(agent, "conversation_manager", None)
        model = getattr(agent, "model", None)
        setter = getattr(model, "update_config", None)
        getter = getattr(model, "get_config", None)
        config = getter() if callable(getter) else None
        fields = config.get("additional_request_fields") if isinstance(config, Mapping) else None
        thinking = fields.get("thinking") if isinstance(fields, Mapping) else None
        trimmed = int(getattr(manager, "removed_message_count", 0) or 0) > 0
        if (
            trimmed
            and isinstance(thinking, Mapping)
            and thinking.get("type") == "adaptive"
            and "block_binding" not in thinking
            and callable(setter)
        ):
            assert isinstance(fields, Mapping)
            betas = [b for b in (fields.get("anthropic_beta") or []) if b != BINDING_BETA]
            setter(
                additional_request_fields={
                    **fields,
                    "thinking": {**thinking, "block_binding": dict(BLOCK_BINDING)},
                    "anthropic_beta": [*betas, BINDING_BETA],
                }
            )
            update = setter
    except Exception:  # noqa: BLE001 - a remedy that cannot be set is a call without it
        update = None
    try:
        yield update is not None
    finally:
        if update is not None:
            update(additional_request_fields=fields)


class _HeldManager:
    """A conversation manager whose end-of-invocation trim is held off; everything else is the
    manager's own (`_whole_conversation`)."""

    def __init__(self, manager: Any) -> None:
        self._manager = manager

    def apply_management(self, agent: Any, **kwargs: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._manager, name)


@contextmanager
def _whole_conversation(agent: Any) -> Iterator[None]:
    """Keep the agent's conversation whole across the sketch and its re-asks, then let its manager
    run once.

    The provider binds every reasoning block to the system prompt, the tools and all the messages
    before it, and refuses a request that replays one after any of them changed. `Agent._run_loop`
    calls `conversation_manager.apply_management` when an invocation ends, and the default manager
    then drops the oldest messages beyond its window - so the sketch's conversation would lose its task
    and its first turns before the re-ask, and every reasoning block left would be refused. Here that one
    call is a no-op until the block ends; an overflow is still reduced by the manager
    (`reduce_context`), and afterwards the manager is the agent's again and is applied. An agent
    without a manager is left alone.
    """
    manager = getattr(agent, "conversation_manager", None)
    if manager is None or not callable(getattr(manager, "apply_management", None)):
        yield
        return
    agent.conversation_manager = _HeldManager(manager)
    try:
        yield
    finally:
        agent.conversation_manager = manager
        with suppress(Exception):  # a trim that fails must not cost the run its sketch
            manager.apply_management(agent)


def without_reasoning(messages: Any) -> int:
    """Drop every `reasoningContent` block of a conversation, in place; return how many
    (`_reask`). A message left empty keeps one text block, so the roles still alternate.
    Never raises."""
    dropped = 0
    for message in messages if isinstance(messages, list) else []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        kept = [b for b in content if not (isinstance(b, dict) and "reasoningContent" in b)]
        if len(kept) == len(content):
            continue
        dropped += len(content) - len(kept)
        message["content"] = kept or [{"text": REASONING_OMITTED}]
    return dropped


def _scope_issues(ledger: RunLedger | None, sketch: DesignSketch) -> list[ScopeIssue]:
    if ledger is None:
        return []
    return sketch_scope_issues(
        ledger.get(SCOPE_KEY),
        [s.writes_under for s in sketch.stories],
        sketch.scope_decisions,
        # An unprefixed path is the start repository's on a members root.
        start_repo=multirepo_start_repository(str(ledger.get("workspace") or "")),
    )


#: The sketch a scope ask is put to, as its `scope_reask` event keeps it under
#: `before` - at most this many bytes of JSON (the event's own budget is `activity.MAX_EVENT_BYTES`,
#: 8,192, and the extra ask's `issues`, `left` and `answers` take up to about 4,000 of it), each
#: decision's reason cut at `SCOPE_BEFORE_REASON_CHARS` and its cited component ids at
#: `SCOPE_BEFORE_CITED_MAX`.
SCOPE_BEFORE_MAX_BYTES = 3000
SCOPE_BEFORE_REASON_CHARS = 120
SCOPE_BEFORE_CITED_MAX = 2
#: What an event keeps free of its budget beside `before`: the stamp `log_audit_event` adds.
SCOPE_BEFORE_MARGIN_BYTES = 256
#: What `before` takes at its smallest (both lists cut to their `«n more»` line and the
#: note), kept free when an event over its budget is cut to it.
SCOPE_BEFORE_FLOOR_BYTES = 200


def _story_surfaces(ledger: RunLedger | None, sketch: Any) -> list[tuple[str, list[str]]]:
    """Each story of a sketch with the surfaces its `writes_under` paths lie in, sorted, in the
    sketch's order (`scope.write_surface` over the terms' surfaces)."""
    stash = ledger.get(SCOPE_KEY) if ledger is not None else None
    start_repo = (
        multirepo_start_repository(str(ledger.get("workspace") or ""))
        if ledger is not None
        else None
    )
    names = set(term_surfaces(stash))
    return [
        (
            str(story.id),
            sorted({write_surface(str(p), start_repo, names) for p in story.writes_under} - {""}),
        )
        for story in sketch.stories
    ]


def sketch_before(
    ledger: RunLedger | None, sketch: DesignSketch, max_bytes: int = SCOPE_BEFORE_MAX_BYTES
) -> dict[str, Any]:
    """The sketch a scope ask is put to, as the round's `scope_reask` event carries it under
    `before`, so a rule can be replayed on what the Architect was asked about
    without rebuilding it from the final design: `stories` - each id with the surfaces its
    `writes_under` paths lie in; `decisions` - each `scope_decisions` entry's `term`, `decision`,
    the component ids its reason cites (`cited`, the first `SCOPE_BEFORE_CITED_MAX`) and its
    `reason` cut at `SCOPE_BEFORE_REASON_CHARS`. Within `max_bytes` of JSON (the event hands the
    room its own budget leaves, `_log_scope_round`; `SCOPE_BEFORE_MAX_BYTES` otherwise): over it
    the longer list loses its last entries, ends with `«n more»`, and `truncated_here` says what
    each list kept. A record, never a refusal; never raises (`{stories: [], decisions: []}`)."""
    try:
        stories: list[Any] = [
            {"id": sid, "writes": writes} for sid, writes in _story_surfaces(ledger, sketch)
        ]
        decisions: list[Any] = [
            {
                "term": str(d.term),
                "decision": str(d.decision),
                "cited": component_ids(d.reason)[:SCOPE_BEFORE_CITED_MAX],
                "reason": truncate(
                    " ".join(str(d.reason or "").split()), SCOPE_BEFORE_REASON_CHARS
                ),
            }
            for d in sketch.scope_decisions
        ]
    except Exception:  # noqa: BLE001 - a sketch this cannot read is recorded empty
        return {"stories": [], "decisions": []}
    totals = (len(stories), len(decisions))

    def made() -> dict[str, Any]:
        cut = (totals[0] - len(stories), totals[1] - len(decisions))
        out: dict[str, Any] = {
            "stories": [*stories, *([f"«{cut[0]} more»"] if cut[0] else [])],
            "decisions": [*decisions, *([f"«{cut[1]} more»"] if cut[1] else [])],
        }
        if any(cut):
            out["truncated_here"] = (
                f"cut to {max_bytes} bytes: stories {len(stories)} of {totals[0]}, "
                f"decisions {len(decisions)} of {totals[1]}"
            )
        return out

    def size(items: list[Any]) -> int:
        return len(json.dumps(items).encode())

    while (stories or decisions) and size([made()]) > max_bytes:
        (stories if size(stories) >= size(decisions) else decisions).pop()
    return made()


def dropped_stories(
    ledger: RunLedger | None, previous: DesignSketch, answer: DesignSketch | None
) -> dict[str, Any]:
    """What an answer to a scope ask does not hold of the sketch the ask was put to,
    as the round's `scope_reask` event carries it: `dropped_stories` - the story ids of
    `previous` that `answer` does not have, in the sketch's order; `stories` - the two counts;
    `dropped_writes` - the surfaces a story of `previous` wrote that no story of `answer` writes.
    All empty for a call that failed (`answer` is `None`: the sketch was kept). A record, never a
    refusal; never raises.

    A story the answer does not have whose surfaces are **all** still written by stories
    of the answer was merged, not lost - whether or not the ask shared its call with the shape
    re-ask: it is listed under `merged_stories` (`{id, into}`: the answer's stories that write its
    surfaces), not under `dropped_stories`. One that declared no surface cannot be shown merged
    and stays dropped.

    An answered round also carries `changed` - the stories the answer added
    and changed, its decisions, and what an answer of changed entries could not have carried
    (`sketch_delta.answer_changes`); a failed call carries none.

    A surface is where a story writes, not what it delivers. A story is
    merged only when the stories that write its surfaces also carry every requirement id it had
    (and, on a design, every identifier it emitted - `scope_evidence.behaviour_lost`); one that
    keeps the surface and loses behaviour stays under `dropped_stories`, and `dropped_behaviour`
    says what was lost: `{id, into, requirement_ids?, emits?}`."""
    before = [str(s.id) for s in previous.stories]
    if answer is None:
        return {
            "dropped_stories": [],
            "merged_stories": [],
            "stories": {"before": len(before), "after": len(before)},
            "dropped_writes": [],
            "dropped_behaviour": [],
        }
    after = {str(s.id) for s in answer.stories}
    gone = [i for i in dict.fromkeys(before) if i not in after]
    merged: list[dict[str, Any]] = []
    behaviour: list[dict[str, Any]] = []
    try:
        was = dict(reversed(_story_surfaces(ledger, previous)))
        had = {str(s.id): s for s in reversed(previous.stories)}
        now = {str(s.id): s for s in answer.stories}
        writers: dict[str, list[str]] = {}
        for sid, surfaces in _story_surfaces(ledger, answer):
            for surface in surfaces:
                writers.setdefault(surface, []).append(sid)
        lost = sorted({s for surfaces in was.values() for s in surfaces} - set(writers))
        for sid in gone:
            own = was.get(sid) or []
            if own and all(surface in writers for surface in own):
                into = list(dict.fromkeys(w for surface in own for w in writers[surface]))
                # Merged only when the absorbing stories carry what it delivered.
                missing = behaviour_lost(had.get(sid), [now[w] for w in into if w in now])
                if missing:
                    behaviour.append({"id": sid, "into": into, **missing})
                else:
                    merged.append({"id": sid, "into": into})
    except Exception:  # noqa: BLE001 - the ids are the record; the surfaces are a reading of it
        lost, merged, behaviour = [], [], []
    absorbed = {m["id"] for m in merged}
    return {
        "dropped_stories": [i for i in gone if i not in absorbed],
        "merged_stories": merged,
        "stories": {"before": len(before), "after": len(answer.stories)},
        "dropped_writes": lost,
        # What else the answer changed of the sketch (`nodes/sketch_delta.py`).
        CHANGED_KEY: answer_changes(previous, answer),
        "dropped_behaviour": behaviour,
    }


def _log_scope_round(
    ledger: RunLedger | None,
    event: dict[str, Any],
    previous: DesignSketch | None,
    answer: DesignSketch | None = None,
) -> None:
    """Write one `scope_reask` event with the sketch its ask was put to under `before`:
    `sketch_before` within the room the event leaves of its own budget
    (`activity.MAX_EVENT_BYTES` less the event as it stands and `SCOPE_BEFORE_MARGIN_BYTES` for
    the stamp), so a sketch is cut only when the line would otherwise go over.

    The two sketches of the round - `previous` and `answer`, `None` when
    the call failed - are kept whole as files in the run directory and the event names them
    under `sketches` (`nodes/scope_round_files.py`)."""
    if ledger is not None and previous is not None:
        kept = keep_sketches(ledger, event.get("round") or 1, previous, answer)
        if kept is not None:
            event = {**event, SKETCHES_KEY: kept}
    if ledger is not None:
        # An event already over the budget is cut to it, not written whole -
        # with the room `before` needs at its smallest kept free.
        event = fit_scope_event(
            event, MAX_EVENT_BYTES - SCOPE_BEFORE_MARGIN_BYTES - SCOPE_BEFORE_FLOOR_BYTES
        )
    if ledger is not None and previous is not None:
        with suppress(Exception):  # the record of the sketch must never cost the event
            room = MAX_EVENT_BYTES - len(json.dumps(event).encode()) - SCOPE_BEFORE_MARGIN_BYTES
            event = {**event, "before": sketch_before(ledger, previous, max(room, 0))}
    log_audit_event(ledger, event)


def _scope_reask_event(
    ledger: RunLedger | None,
    issues: Sequence[ScopeIssue],
    *,
    taken: bool,
    left: Sequence[ScopeIssue],
    round_: int = 1,
    answer: DesignSketch | None = None,
    previous: DesignSketch | None = None,
    **extra: Any,
) -> None:
    """One `scope_reask` event. `previous` is the sketch the ask was put to,
    recorded under `before` (`_log_scope_round`). `answer` is the sketch the round was answered
    with, `None` when the call failed: `resolved` counts how the round's issues ended - by a story
    that writes the surface, by a stated decision and no story, or left (`scope.scope_resolution`).
    """
    unwritten = (
        [i.surface for i in issues]
        if answer is None or ledger is None
        else [
            i.surface
            for i in sketch_scope_issues(
                ledger.get(SCOPE_KEY),
                [s.writes_under for s in answer.stories],
                (),
                start_repo=multirepo_start_repository(str(ledger.get("workspace") or "")),
            )
        ]
    )
    _log_scope_round(
        ledger,
        {
            "node": ARCHITECT_NODE,
            "phase": SCOPE_REASK_PHASE,
            # 1 is the re-ask, 2 the one refusal of its answer.
            "round": round_,
            "issues": [i.as_dict() for i in issues],
            "taken": taken,
            "left": [i.as_dict() for i in left],
            "resolved": scope_resolution(issues, left, unwritten),
            **extra,
        },
        previous,
        answer,
    )


def _shape_event(ledger: RunLedger | None, round_: int, report: Any, **extra: Any) -> None:
    fields = (
        {}
        if report is None
        else {
            "depth": report.depth,
            "p0_count": report.p0_count,
            "p0_files": report.p0_files,
            "findings": report.findings,
        }
    )
    log_audit_event(
        ledger, {"node": ARCHITECT_NODE, "phase": SHAPE, "round": round_, **fields, **extra}
    )


def _write_set(group: Sequence[Any]) -> list[PurePosixPath] | None:
    """A batch's declared write set, or `None` when any of its stories declares none (unknown)."""
    paths: list[PurePosixPath] = []
    for item in group:
        declared = [str(p) for p in getattr(item, "writes_under", None) or () if str(p).strip()]
        if not declared:
            return None
        paths.extend(PurePosixPath(p) for p in declared)
    return paths


def prune_by_write_set(
    groups: Sequence[Sequence[Any]], declared: Mapping[int, Sequence[int]]
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """`declared` without the edges between batches whose write sets are disjoint,
    and the dropped edges `{batch: [batches not waited on]}`. Nesting is segment-wise
    (`design_backlog._nested`); a batch with an unknown write set keeps every edge."""
    sets = {number: _write_set(group) for number, group in enumerate(groups, start=1)}
    kept: dict[int, list[int]] = {}
    ignored: dict[int, list[int]] = {}
    for number, waits in declared.items():
        mine = sets.get(number)
        for other in waits:
            theirs = sets.get(other)
            disjoint = (
                mine is not None
                and theirs is not None
                and not any(_nested(p, q) for p in mine for q in theirs)
            )
            (ignored if disjoint else kept).setdefault(number, []).append(other)
        kept.setdefault(number, [])
    return kept, ignored


async def _run_pool(
    agent: Any,
    segments: SegmentSpec,
    sketch: Any,
    groups: Sequence[Sequence[Any]],
    briefs: Sequence[Mapping[str, Any]],
    *,
    width: int,
    agent_factory: Callable[[int], Any] | None,
    ledger: RunLedger | None,
    settings: Settings | None,
    invocation_state: dict[str, Any] | None,
    kept: Mapping[int, list[Any]] | None = None,
) -> list[list[Any]]:
    """Every detail batch answered, in batch order, through a pool of at most `width` calls.
    `kept` holds the batches a first attempt of the stage finished: answered already.

    `research_dispatch.dispatch`'s loop with a readiness test in front of it: `pending` is the document
    order, a batch leaves it when every batch it depends on has answered (or, at width 1, when it is
    next), `asyncio.wait(FIRST_COMPLETED)` hands back whichever finished. A failing segment cancels the
    peers still running and propagates — the partial artifact is not assembled, for `author_in_segments`'
    reason — after `_segment` has written its `failed` record. Two `segment_schedule` events bracket the
    pool (see `SCHEDULE_NODE`).
    """
    of = len(groups)
    declared = batch_dependencies(groups)
    # An edge between disjoint write sets orders nothing the authoring needs.
    dependencies, ignored = prune_by_write_set(groups, declared)
    waves, cycle = schedule_waves(dependencies)
    wave_of = {number: level for level, members in enumerate(waves, start=1) for number in members}
    log_audit_event(
        ledger,
        {
            "node": SCHEDULE_NODE,
            "phase": SEGMENT_SCHEDULE,
            "role": segments.role,
            "batches": of,
            "width": width,
            "dependencies": {str(number): dependencies[number] for number in sorted(dependencies)},
            "declared_dependencies": {str(number): declared[number] for number in sorted(declared)},
            "dependencies_ignored": {str(number): ignored[number] for number in sorted(ignored)},
            "waves": waves,
            "cycle": cycle,
        },
    )
    answered: dict[int, list[Any]] = dict(kept or {})
    pending = [number for number in range(1, of + 1) if number not in answered]
    running: dict[asyncio.Future[list[Any]], int] = {}
    max_in_flight = 0
    ordered = width <= 1
    try:
        while pending or running:
            while pending and len(running) < width:
                if ordered:
                    number = pending[0]
                else:
                    ready = [
                        candidate
                        for candidate in pending
                        if all(dep in answered for dep in dependencies[candidate])
                    ]
                    if ready:
                        number = ready[0]
                    elif running:
                        break
                    else:
                        number = pending[0]  # a cycle: released in document order, named above
                pending.remove(number)
                segment_agent = agent if agent_factory is None else agent_factory(number)
                future = asyncio.ensure_future(
                    _segment(
                        segment_agent,
                        segments,
                        sketch,
                        groups[number - 1],
                        briefs,
                        number=number,
                        of=of,
                        ledger=ledger,
                        settings=settings,
                        invocation_state=invocation_state,
                        wave=wave_of.get(number),
                        started_after=[dep for dep in dependencies[number] if dep in answered],
                    )
                )
                running[future] = number
                max_in_flight = max(max_in_flight, len(running))
            if not running:
                break
            done, _ = await asyncio.wait(list(running), return_when=asyncio.FIRST_COMPLETED)
            for finished in [future for future in list(running) if future in done]:
                number = running.pop(finished)
                answered[number] = finished.result()
                stage_keep.keep_batch(
                    ledger,
                    segments.role,
                    number,
                    of,
                    [item.id for item in groups[number - 1]],
                    answered[number],
                )
    except BaseException:
        for live in running:
            live.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
        raise
    log_audit_event(
        ledger,
        {
            "node": SCHEDULE_NODE,
            "phase": SEGMENT_SCHEDULE,
            "role": segments.role,
            "batches": of,
            "width": width,
            "max_in_flight": max_in_flight,
        },
    )
    return [answered[number] for number in range(1, of + 1)]


async def _segment(
    agent: Any,
    segments: SegmentSpec,
    sketch: Any,
    group: Sequence[Any],
    briefs: Sequence[Mapping[str, Any]],
    *,
    number: int,
    of: int,
    ledger: RunLedger | None,
    settings: Settings | None = None,
    invocation_state: dict[str, Any] | None,
    wave: int | None = None,
    started_after: Sequence[int] = (),
) -> list[Any]:
    """One batch: a fresh conversation, one call sized for one batch, one trace event either way.

    The spend is a **difference** of the agent's cumulative counters, taken across this call alone, because
    `EventLoopMetrics.accumulated_usage` is per instance and one instance makes every call here. So
    the event says which segment was carrying how much context, rather than restating the run total.
    """
    prompt = segment_prompt(sketch, group, briefs, number=number, of=of)
    ids = [item.id for item in group]
    agent.messages = []
    before = _spent(agent)
    batch_ceiling = None if settings is None else settings.segment_response_tokens(segments.role)
    retry_ceiling = None if settings is None else settings.sketch_response_tokens(segments.role)
    # This segment's over-cap answers, read by `AuthoredStory`'s validator.
    # A design's large overage is asked again with the story alone.
    cap_state = DescriptionCapState(
        order=[i for i in ids if isinstance(i, str)],
        alone=segments.details_model is StoryDetails,
    )
    cap_token = DESCRIPTION_CAP_STATE.set(cap_state)
    answered = False
    try:
        try:
            with _ceiling(agent, batch_ceiling):
                result = await _call(agent, prompt, segments.details_model, invocation_state)
            answer = _answer(result, segments.details_model)
        except (
            MaxTokensReachedException,
            StructuredOutputException,
            MissingStructuredOutput,
        ) as exc:
            # One further ask (see `SEGMENT_RETRIED`). Three shapes share it:
            # - a **cut** (`MaxTokensReachedException`) is re-asked at the sketch ceiling, and only where
            #   that is actually larger than the batch ceiling - a role configured at or below
            #   `DEFAULT_SEGMENT_MAX_TOKENS`, or no `Settings`, keeps the cut fatal;
            # - a **prose answer** (`StructuredOutputException`: the model ended its
            #   turn without the output tool and the SDK's forced re-ask - sent without the forcing
            #   `tool_choice` this provider refuses, see `roles/model.py` - ended the same way) is
            #   re-asked once at the same batch ceiling; nothing was cut, so no ceiling keys;
            # - a **missing answer** (`MissingStructuredOutput`: the call returned
            #   normally and `structured_output` was None or another model's instance - the SDK raises
            #   its exception only on a *second* `end_turn`, so a forced-phase turn that ends in a
            #   non-output tool_use comes back this way) is re-asked exactly like a prose answer:
            #   same batch ceiling, no ceiling keys. The re-ask's result goes through `_answer` again
            #   below, so a second miss is the `failed` record and the same `ValueError`.
            # The conversation is reset because the SDK appended the partial or prose message, and a
            # retry that carried it would restate it; the record lands before the second ask so a run
            # that dies inside it still shows the first failure.
            cut = isinstance(exc, MaxTokensReachedException)
            if cut and (
                batch_ceiling is None or retry_ceiling is None or retry_ceiling <= batch_ceiling
            ):
                raise
            ceilings = {"ceiling": batch_ceiling, "retry_ceiling": retry_ceiling} if cut else {}
            _record(
                ledger,
                segments,
                SEGMENT_RETRIED,
                number,
                of,
                ids,
                before,
                agent,
                why=_why(exc),
                wave=wave,
                started_after=started_after,
                **ceilings,
            )
            agent.messages = []
            with _ceiling(agent, retry_ceiling if cut else batch_ceiling):
                result = await _call(agent, prompt, segments.details_model, invocation_state)
            answer = _answer(result, segments.details_model)
        items = list(segments.items(answer))
        answered = True
        if cap_state.pending or cap_state.pending_fields:
            items = await _rewrite_alone(agent, items, cap_state, batch_ceiling, invocation_state)
        if (
            settings is not None
            and settings.description_budget_reask
            and segments.details_model is StoryDetails
        ):
            items = await _reask_over_budget(
                agent, items, cap_state, batch_ceiling, invocation_state, ledger, number
            )
        if segments.details_model is StoryDetails:
            items = await _reask_entry_points(
                agent,
                items,
                cap_state,
                batch_ceiling,
                invocation_state,
                ledger,
                number,
                budget=settings is not None and settings.description_budget_reask,
            )
    except Exception as exc:
        _record(
            ledger,
            segments,
            SEGMENT_FAILED,
            number,
            of,
            ids,
            before,
            agent,
            why=_why(exc),
            wave=wave,
            started_after=started_after,
        )
        raise
    finally:
        DESCRIPTION_CAP_STATE.reset(cap_token)
        _story_reask_event(ledger, segments, number, cap_state, answered)
        if cap_state.emits_kept or cap_state.api_kept:
            # Sentences left in `emits` after the one re-ask - loaded, recorded -
            # and the prose `api`s of `push` integration points, their rows
            # marked `field: api` - one event, as the design gate counts both under this name.
            log_audit_event(
                ledger,
                {
                    "node": TRACE_NODE,
                    "phase": SEGMENT_EMITS_NOT_IDENTIFIERS,
                    "role": segments.role,
                    "segment": number,
                    # One re-ask per story and answer (a story refused on both fields is one,
                    # refused again by the next answer is two), and `entries` counts an entry of
                    # both fields once.
                    "reasked": cap_state.stories_reasked,
                    "stories": [*cap_state.emits_kept, *cap_state.api_kept],
                    "entries": cap_state.not_identifier_entries,
                },
            )
        if cap_state.truncated:
            log_audit_event(
                ledger,
                {
                    "node": TRACE_NODE,
                    "phase": SEGMENT_DESCRIPTION_TRUNCATED,
                    "role": segments.role,
                    "segment": number,
                    "stories": list(cap_state.truncated),
                },
            )
    _record(
        ledger,
        segments,
        SEGMENT_DONE,
        number,
        of,
        ids,
        before,
        agent,
        wave=wave,
        started_after=started_after,
    )
    return items


async def _rewrite_alone(
    agent: Any,
    items: Sequence[Any],
    state: DescriptionCapState,
    ceiling: int | None,
    invocation_state: dict[str, Any] | None,
) -> list[Any]:
    """Each story held aside for its length or for an identifier field, asked again alone
    (the description, `emits` and a `push` point's `api`).

    The segment's answer is already accepted: a description over its cap is in it cut at a
    sentence end, a refused identifier field as it was written. **One call per story** in a
    **fresh conversation** on the segment's own Agent - a story refused on a field and over the
    cap is settled by that one call (`lone_fields_prompt`, `StoryFieldsRewrite`); a story over
    the cap only is asked for its description (`lone_reask_prompt`, `DescriptionRewrite`).
    The request is `LONE_SYSTEM_PROMPT`, the one output tool and that one story - for
    the length of the call the Agent holds neither the role's brief nor its tools
    (`_lone_request`; both are put back, also on a raise), and the row says what the request
    weighed by construction (`request_chars`). A rewrite within the cap replaces the cut; one
    still over it was refused once with its figures and is then cut and recorded as a cut is. A field of the lone answer
    replaces the story's; an entry of it that still is not an identifier loads as written and is
    recorded as kept (`emits_kept` / `api_kept`), exactly as a second answer inside the segment
    is - so the design gate sets it aside and nothing is lost. An ask that fails
    keeps what the first answer held and says why. Never raises for a failed ask.

    A rewritten description is **checked against the first text**. The
    identifiers the first text spells and the rewrite does not (`identifiers_lost`: backticked
    names, paths, signatures, error codes) are counted and named on the row
    (`identifiers_lost`, `identifiers_lost_names`, at most `IDENTIFIERS_LOST_NAMED`), and `took`
    says what was loaded: `rewrite`, `rewrite_cut` (a rewrite still over the cap, cut) or
    `first_cut` (the first text's sentence-end cut). The check **decides**, whatever
    the rewrite's length - a description is the contract a child builds from, and a file, a
    route, a signature or an error code gone from it is a part of the design that is not built.
    Of the rewrite (as it would load) and the first text's cut, the one that keeps more of the
    first text's identifiers is loaded, the rewrite on a tie (`cut_lost`; a cut that stood
    carries `rewrite_set_aside` on its `description_truncated` row). The names the loaded text
    still lost are appended to it within the cap as one line (`authoring.carry_lost_names`;
    `carried`, `carried_names`, `not_carried` on the row; `identifiers_lost`, `carried` on the
    cut's `description_truncated` row) - never a refusal, never another call. The asks of one
    segment run one after another, on the segment's one Agent.
    """
    rewritten: list[Any] = []
    for item in items:
        ident = getattr(item, "id", None)
        full = state.pending.pop(ident, None)
        fields = state.pending_fields.pop(ident, None) or {}
        if full is None and not fields:
            rewritten.append(item)
            continue
        state.alone_story = ident
        row: dict[str, Any] = {"story": ident}
        if full is not None:
            row.update(chars=len(full), over=len(full) - DESCRIPTION_MAX_CHARS)
        if fields:
            row["fields"] = [
                *(["description"] if full is not None else []),
                *sorted(fields, reverse=True),
            ]
            row["not_identifiers"] = sum(len(f.get("entries") or ()) for f in fields.values())
            row["refusal"] = "; ".join(str(f.get("refusal", "")) for f in fields.values())
        model: type[BaseModel] = StoryFieldsRewrite if fields else DescriptionRewrite
        request = (
            lone_fields_prompt(item, full, fields)
            if fields
            else lone_reask_prompt(item.id, item.title, full or "")
        )
        before, started = _spent(agent), time.monotonic()
        answer: Any = None
        agent.messages = []
        try:
            with _ceiling(agent, ceiling), _lone_request(agent):
                row["request_chars"] = lone_request_chars(agent, model, request)
                result = await _call(agent, request, model, invocation_state)
            answer = _answer(result, model)
        except Exception as exc:  # noqa: BLE001 - what the first answer held stands
            row["why"] = _why(exc)
        after = _spent(agent)
        row["request_tokens"] = max(0, context_tokens(after) - context_tokens(before))
        row["output_tokens"] = max(0, after.get("outputTokens", 0) - before.get("outputTokens", 0))
        row["elapsed_s"] = round(time.monotonic() - started, 3)
        taken = True
        if full is not None:
            text = (getattr(answer, "description", None) or "").strip() or None
            row["refused_again"] = ident in state.alone_refused
            fits = bool(text) and len(text or "") <= DESCRIPTION_MAX_CHARS
            # A rewrite within the cap that is under half of it - a finding, not a refusal.
            short = fits and len(text or "") < DESCRIPTION_SHORT_REWRITE_CHARS
            # What the rewrite does not spell of the first text's contract.
            lost = identifiers_lost(full, text) if text else []
            took = "rewrite" if fits else "rewrite_cut" if text else "first_cut"
            cut_row: dict[str, Any] = {"story": item.id, "from": len(text or full)}
            # The identifier check decides, whatever the rewrite's length.
            # The story holds the first text's sentence-end cut (`AuthoredStory`); the rewrite
            # is weighed as it would load (cut when still over the cap). The one that keeps
            # more of the first text's identifiers is loaded - the rewrite on a tie.
            loaded = item.description
            if text:
                candidate = text if fits else truncate_at_sentence(text)
                row["cut_lost"] = len(identifiers_lost(full, item.description))
                if row["cut_lost"] < len(identifiers_lost(full, candidate)):
                    took, fits = "first_cut", False
                    cut_row.update({"from": len(full), "rewrite_set_aside": True})
                else:
                    loaded = candidate
            # What the loaded text still lost is carried at its end, within the cap: the names
            # reach the child on the story page. No refusal, no call.
            carried = carry_lost_names(full, loaded)
            item = item.model_copy(update={"description": carried.text})
            if carried.lost:
                row["carried"] = len(carried.names)
                row["carried_names"] = carried.names[:IDENTIFIERS_LOST_NAMED]
                if carried.left:
                    row["not_carried"] = carried.left
            if took != "rewrite":
                cut_row["to"] = len(item.description)
                state.truncated.append({**cut_row, **carried_counts(carried)})
            row["to"] = len(item.description)
            row["short"] = short
            if text:
                row["identifiers_lost"] = len(lost)
                row["identifiers_lost_names"] = lost[:IDENTIFIERS_LOST_NAMED]
            row["took"] = took
            taken = fits
        if fields:
            item, left, why = _fields_rewritten(item, fields, answer, state)
            row["left"] = left
            if why and "why" not in row:
                row["why"] = why
            taken = taken and left == 0
        row["taken"] = taken
        state.alone_asks.append(row)
        rewritten.append(item)
    state.alone_story = None
    return rewritten


def _asked(ledger: RunLedger | None, node: str, phase: str) -> set[Any]:
    """The stories this run's trace holds a `node` / `phase` event for. Never raises."""
    if ledger is None:
        return set()
    try:
        return {
            e.get("story")
            for e in read_trace(ledger)
            if e.get("node") == node and e.get("phase") == phase
        }
    except Exception:  # noqa: BLE001 - an unreadable trace asks no story twice in one segment
        return set()


def _budget_asked(ledger: RunLedger | None) -> set[Any]:
    """The stories this run already asked for their budget, read from its trace. Never raises."""
    return _asked(ledger, BUDGET_REASK_NODE, BUDGET_REASK_PHASE)


async def _reask_over_budget(
    agent: Any,
    items: Sequence[Any],
    state: DescriptionCapState,
    ceiling: int | None,
    invocation_state: dict[str, Any] | None,
    ledger: RunLedger | None,
    number: int,
) -> list[Any]:
    """Each story whose description is over its budget and inside the cap, asked again alone,
    once (`budget_reask_prompt`, `DescriptionRewrite`, `_lone_request`).

    The answer is loaded **whatever its length**: one still over the budget stands, and there is
    no second ask. One over the cap follows the cap's rule for a lone rewrite - refused once with
    its figures, then cut at a sentence end - and ends there. The identifiers of the first text
    the loaded one no longer spells are appended to it within the cap
    (`authoring.carry_lost_names`), so nothing the design names is lost to a child. An ask that
    fails keeps the first answer and says why.

    A story is asked at most once per run: one the cap already refused or cut in this segment
    is left as it is, and so is one the run's trace already holds an event for. A story with
    an entry-point finding it was not yet asked about is left to that ask, which shortens it in
    the same request. One `description_budget_reask` event per ask. Never raises.
    """
    refused = {*state.description_refused, *(t.get("story") for t in state.truncated)}
    entry_asked = _asked(ledger, ENTRY_POINT_REASK_NODE, ENTRY_POINT_REASK_PHASE)
    over = [
        item
        for item in items
        if isinstance(getattr(item, "description", None), str)
        and len(item.description) > DESCRIPTION_BUDGET_CHARS
        and getattr(item, "id", None) not in refused
        # The entry-point ask that follows shortens such a story in its one request.
        and not (getattr(item, "id", None) not in entry_asked and entry_point_findings(item))
    ]
    if not over:
        return list(items)
    asked = _budget_asked(ledger)
    rewritten: list[Any] = []
    for item in items:
        if not any(item is o for o in over) or item.id in asked:
            rewritten.append(item)
            continue
        asked.add(item.id)
        full = item.description
        row: dict[str, Any] = {"story": item.id, "before": len(full), "after": len(full)}
        request = budget_reask_prompt(item.id, item.title, full)
        answer: Any = None
        state.alone_story = item.id
        agent.messages = []
        try:
            with _ceiling(agent, ceiling), _lone_request(agent):
                result = await _call(agent, request, DescriptionRewrite, invocation_state)
            answer = _answer(result, DescriptionRewrite)
        except Exception as exc:  # noqa: BLE001 - the first answer stands
            row["why"] = _why(exc)
        text = (getattr(answer, "description", None) or "").strip()
        if text:
            if len(text) > DESCRIPTION_MAX_CHARS:
                text, row["cut"] = truncate_at_sentence(text), True
            carried = carry_lost_names(full, text)
            if carried.lost:
                row["carried"] = len(carried.names)
            item = item.model_copy(update={"description": carried.text})
            row["after"] = len(carried.text)
        state.budget_asks.append(row)
        log_audit_event(
            ledger,
            {"node": BUDGET_REASK_NODE, "phase": BUDGET_REASK_PHASE, "segment": number, **row},
        )
        rewritten.append(item)
    state.alone_story = None
    return rewritten


async def _reask_entry_points(
    agent: Any,
    items: Sequence[Any],
    state: DescriptionCapState,
    ceiling: int | None,
    invocation_state: dict[str, Any] | None,
    ledger: RunLedger | None,
    number: int,
    *,
    budget: bool = False,
) -> list[Any]:
    """Each story with an entry-point finding (`design_checks.entry_point_findings`), asked
    again alone, once (`entry_point_reask_prompt`, `DescriptionRewrite`, `_lone_request`).

    With `budget`, a story that is also over its description budget, inside the cap and not yet
    asked for its budget is asked for both in this one request, and the ask is recorded as its
    budget ask too: a `description_budget_reask` event with `with: entry_point_reask`.

    The answer is the story's description with the callers of its entry points in a `Callers:`
    line - which the checks read as the points' callers - and, where the end user may call one
    that changes state, what stops a caller acting on another's record in a `Guards:` line,
    which leaves the point `guarded (stated)` and off the open findings. It is loaded **whatever
    the checks then find**: a finding still there stands for the design gate, and there is no
    second ask. An answer over the cap follows the cap's rule for a lone rewrite - refused once
    with its figures, then cut at a sentence end - with its `Callers:` and `Guards:` lines kept
    whole after the cut text. The identifiers of the first text the loaded one no longer spells are appended
    within the cap (`authoring.carry_lost_names`), ahead of those lines. An ask that fails keeps
    the first answer and says why.

    A story is asked at most once per run for this question, whatever else it was asked alone
    for: one the run's trace already holds an event for is left as it is. One
    `entry_point_reask` event per ask, with the kinds found, the open finding counts before and
    after, and the count of entry points with a stated guard. Never raises.
    """
    found = {id(item): entry_point_findings(item) for item in items}
    if not any(found.values()):
        return list(items)
    asked = _asked(ledger, ENTRY_POINT_REASK_NODE, ENTRY_POINT_REASK_PHASE)
    budget_asked = _budget_asked(ledger) if budget else set()
    refused = {*state.description_refused, *(t.get("story") for t in state.truncated)}
    rewritten: list[Any] = []
    for item in items:
        findings = found[id(item)]
        if not findings or item.id in asked:
            rewritten.append(item)
            continue
        asked.add(item.id)
        full = item.description
        over_budget = (
            budget
            and len(split_callers(full)[0]) > DESCRIPTION_BUDGET_CHARS
            and item.id not in budget_asked
            and item.id not in refused
        )
        row: dict[str, Any] = {
            "story": item.id,
            "kinds": sorted({finding.kind for finding in findings}),
            "before": len(findings),
            "after": len(findings),
            "guarded": len(guarded_entry_points(item)),
        }
        answer: Any = None
        state.alone_story = item.id
        agent.messages = []
        try:
            request = entry_point_reask_prompt(
                item.id, item.title, full, findings, entry_points(item), over_budget=over_budget
            )
            with _ceiling(agent, ceiling), _lone_request(agent):
                result = await _call(agent, request, DescriptionRewrite, invocation_state)
            answer = _answer(result, DescriptionRewrite)
        except Exception as exc:  # noqa: BLE001 - the first answer stands
            row["why"] = _why(exc)
        text = (getattr(answer, "description", None) or "").strip()
        if text:
            body, callers = split_callers(text)
            if len(callers) >= DESCRIPTION_MAX_CHARS // 2:
                body, callers = text, ""
            room = DESCRIPTION_MAX_CHARS - (len(callers) + 1 if callers else 0)
            if len(body) > room:
                body, row["cut"] = truncate_at_sentence(body, room), True
            carried = carry_lost_names(full, body, room)
            if carried.lost:
                row["carried"] = len(carried.names)
            loaded = carried.text.rstrip() + (f"\n{callers}" if callers else "")
            item = item.model_copy(update={"description": loaded})
            row["after"] = len(entry_point_findings(item))
            row["guarded"] = len(guarded_entry_points(item))
        log_audit_event(
            ledger,
            {
                "node": ENTRY_POINT_REASK_NODE,
                "phase": ENTRY_POINT_REASK_PHASE,
                "segment": number,
                **row,
            },
        )
        if over_budget:
            budget_asked.add(item.id)
            asks = {
                "story": item.id,
                "before": len(full),
                "after": len(item.description),
                "with": ENTRY_POINT_REASK_PHASE,
                **({"why": row["why"]} if "why" in row else {}),
            }
            state.budget_asks.append(asks)
            log_audit_event(
                ledger,
                {"node": BUDGET_REASK_NODE, "phase": BUDGET_REASK_PHASE, "segment": number, **asks},
            )
        rewritten.append(item)
    state.alone_story = None
    return rewritten


@contextmanager
def _lone_request(agent: Any) -> Iterator[None]:
    """Run one lone ask on `agent` with `LONE_SYSTEM_PROMPT` and none of the role's tools, and
    put both back - also on a raise.

    The call is made on the segment's own Agent, so its hooks record it under the segment's
    label and its usage counters carry it; what a request is built from is read off the Agent
    at each model call (its system prompt, its tool registry), so both are replaced for the
    length of the call. The output tool is not in the registry: the library adds it per
    invocation. Nothing else runs on this Agent meanwhile - a segment's asks run one after
    another. An agent without a readable system prompt or tool registry (a stand-in) is left
    as it is, part by part.
    """
    tools: Any = getattr(agent, "tool_registry", None)
    held = getattr(tools, "registry", None)
    swap_tools = isinstance(held, dict)
    swap_prompt = hasattr(agent, "system_prompt")
    if swap_prompt:
        content = getattr(agent, "system_prompt_content", None)
        prompt = content if isinstance(content, list) else agent.system_prompt
        agent.system_prompt = LONE_SYSTEM_PROMPT
    if swap_tools:
        tools.registry = {}
    try:
        yield
    finally:
        if swap_tools:
            tools.registry = held
        if swap_prompt:
            agent.system_prompt = prompt


def lone_request_chars(agent: Any, model: type[BaseModel], request: str) -> int:
    """What one lone request weighs by construction, in characters: the system prompt
    the Agent holds, the definitions of the tools it holds, the output tool's definition and
    the request. About four characters a token. Never raises: a size on a record."""
    total = len(request)
    with suppress(Exception):
        system = getattr(agent, "system_prompt", None)
        total += len(system) if isinstance(system, str) else 0
    with suppress(Exception):
        total += sum(len(json.dumps(spec)) for spec in agent.tool_registry.get_all_tool_specs())
    with suppress(Exception):
        from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

        total += len(json.dumps(StructuredOutputTool(model).tool_spec))
    return total


def _fields_rewritten(
    item: Any, fields: Mapping[str, Mapping[str, Any]], answer: Any, state: DescriptionCapState
) -> tuple[Any, int, str | None]:
    """`item` with the lone answer's identifier fields, how many entries still are not
    identifiers, and why a field was not replaced. A field the answer does not carry,
    or carries with the wrong number of entries, stays as the first answer wrote it; whatever
    is left that is not an identifier is recorded as kept, as a second answer's is."""
    why: str | None = None
    left = 0
    if "emits" in fields:
        emits = getattr(answer, "emits", None)
        if emits is not None:
            item = item.model_copy(update={"emits": [e.strip() for e in emits if e.strip()]})
        elif answer is not None:
            why = "the answer carried no `emits`"
        bad = [e for e in item.emits if not is_identifier(e)]
        if bad:
            state.emits_kept.append({"story": item.id, "entries": len(bad)})
            state.kept_entries.extend((item.id, e) for e in bad)
            left += len(bad)
    if "api" in fields:
        apis = getattr(answer, "apis", None)
        refused = refused_push_points(item)
        if apis is not None and len(apis) == len(refused):
            points = list(item.integration_points)
            for n, api in zip(refused, apis, strict=True):
                if api.strip():
                    points[n] = points[n].model_copy(update={"api": api.strip()})
            item = item.model_copy(update={"integration_points": points})
        elif apis is not None:
            why = f"the answer carried {len(apis)} `apis` for {len(refused)} integration points"
        elif answer is not None:
            why = why or "the answer carried no `apis`"
        bad = [item.integration_points[n].api for n in refused_push_points(item)]
        if bad:
            state.api_kept.append({"story": item.id, "entries": len(bad), "field": "api"})
            state.kept_entries.extend((item.id, e) for e in bad)
            left += len(bad)
    return item, left, why


def _story_reask_event(
    ledger: RunLedger | None,
    segments: SegmentSpec,
    number: int,
    state: DescriptionCapState,
    answered: bool,
) -> None:
    """One `segment`/`story_reask` event for a batch that refused a story: whether each
    re-ask was taken, and what was loaded or cut after it. Nothing for a batch that refused none."""
    if not state.description_refused and not state.emits_refused and not state.api_refused:
        return
    cut = {t.get("story") for t in state.truncated}
    kept = {k.get("story") for k in state.emits_kept}
    apis = {k.get("story") for k in state.api_kept}
    # The stories whose length re-ask was made alone, and each ask's size,
    # per field - a row without `fields` is a length re-ask only.
    alone = {
        (a.get("story"), name)
        for a in state.alone_asks
        for name in a.get("fields", ["description"])
    }
    stories = [
        {
            "story": story,
            "field": name,
            "taken": answered and story not in left,
            **({"alone": True} if (story, name) in alone else {}),
        }
        for name, refused, left in (
            ("description", state.description_refused, cut),
            ("emits", state.emits_refused, kept),
            # A `push` integration point's `api` that is prose.
            ("api", state.api_refused, apis),
        )
        for story in refused
    ]
    log_audit_event(
        ledger,
        {
            "node": TRACE_NODE,
            "phase": SEGMENT_STORY_REASK,
            "role": segments.role,
            "segment": number,
            "stories": stories,
            "taken": sum(1 for s in stories if s["taken"]),
            "held": list(state.merged),
            "emits_not_identifiers": sum(int(k.get("entries") or 0) for k in state.emits_kept),
            "api_not_identifiers": sum(int(k.get("entries") or 0) for k in state.api_kept),
            # Per story and per distinct entry - an entry a story both emits
            # and pushes to is in both counts above and is one here, as the design gate counts it -
            # and the stories refused, one re-ask each however many of its fields the rows name.
            "not_identifiers": state.not_identifier_entries,
            # Per (story, answer) - a story refused on another field by the next answer
            # is asked twice; the rows above are one per story and field.
            "reasked": state.reasks,
            "description_truncated": len(state.truncated),
            # The size of each description refused for its length.
            "over_cap": list(state.over_cap),
            # One row per length re-ask made with the story alone - its
            # request size (`request_tokens`), output, seconds, and whether the rewrite was taken.
            # `request_chars` - the request by construction (system prompt, tool
            # definitions, the request text), which `request_tokens` sums over the ask's calls.
            # And one per lone ask over an identifier field - `fields` (what was
            # refused), `refusal`, `not_identifiers` / `left` (entries refused / still not
            # identifiers), `taken`; `short` marks a rewrite within the cap under half of it.
            # `identifiers_lost` / `identifiers_lost_names` (what the rewrite does not
            # spell of the first text), `took` (`rewrite` | `rewrite_cut` | `first_cut`) and
            # `cut_lost` (what the first text's cut lost: every rewrite is weighed against
            # it), `carried` / `carried_names` / `not_carried` (names appended to the loaded text).
            "alone": list(state.alone_asks),
        },
    )


async def _call(
    agent: Any, prompt: Any, model: type[BaseModel], invocation_state: dict[str, Any] | None
) -> Any:
    """One invocation with the output model forced for *this* call.

    `invoke_async(..., structured_output_model=...)` rather than `structured_output_async`: the latter is
    deprecated in the pinned SDK and drops the agent's tools, and a sketch call has to search Lorekeeper.
    Per-invocation rather than at build time because the two calls of one segmented run answer with two
    different models and the agent is one instance.

    The invocation state is shallow-copied per call for `nodes/dev_pool.py::_child`'s reason: the
    SDK writes `invocation_state["agent"] = self` into whatever it is handed.
    """
    return await agent.invoke_async(
        prompt,
        invocation_state=dict(invocation_state or {}),
        structured_output_model=model,
    )


class MissingStructuredOutput(ValueError):
    """A call returned normally and carried no instance of the output model it was asked for.

    The SDK raises `StructuredOutputException` only
    when the model ends its turn a *second* time after the nudge, so a forced-phase
    turn that ends in a non-output tool_use returns a result whose `structured_output` is `None` with no
    exception at all. A `ValueError` **subclass**
    rather than a new base: `HALT.md`, the `failed` event's `why` and every reader of the refusal see
    a `ValueError` with the same words, and `_segment` can name it in its one-retry branch.
    """


def _answer[ModelT: BaseModel](result: Any, model: type[ModelT]) -> ModelT:
    """The validated artifact off one result, or a `MissingStructuredOutput` naming what came back instead.

    Only `structured_output`, with no recovery from the message text — `nodes/dev_pool.py::_plan_of` reads
    the prose as a second chance because losing it costs a child's whole plan, and here it would cost
    the same. The difference is what a recovered object would be worth: a segment's items are assembled
    against the sketch's ids, so a plausible-looking object scraped out of prose would be placed in the
    document under ids nobody checked. The refusal is raised inside `_segment`'s `try`, so it is recorded
    as that segment's failure exactly as a provider error is.
    """
    structured = getattr(result, "structured_output", None)
    if isinstance(structured, model):
        return structured
    raise MissingStructuredOutput(
        f"the segment returned no {model.__name__}; the result carried "
        f"{type(structured).__name__} instead"
    )


@contextmanager
def _ceiling(agent: Any, tokens: int | None) -> Iterator[None]:
    """Run one call under an output ceiling, and put the model back the way it was — also on a raise.

    **Only `max_tokens` can be applied here, and the other half of `Settings.segment_model` cannot**:
    `BedrockModel.update_config` validates its keyword arguments
    against `BedrockConfig`, which has no `boto_client_config`, so `read_timeout`
    is constructor-only. A segmented role's timeout is therefore resolved where its
    `BedrockModel` is built, from `Settings.built_model` / `largest_response_tokens`; this is the
    ceiling, applied per call.

    **Per call, and restored.** A ceiling left on the model would stand for the rest of the process
    and cut an implementing Developer, whose sketch loop is where its code is written, at the batch
    ceiling. Each detail call runs under `segment_response_tokens` and the
    sketch under `largest_response_tokens` — the figure the construction-time timeout covers, so
    `max_tokens / rate <= read_timeout` holds for every call by construction — and the previous ceiling
    is read first (`get_config()` where the model has one, else its `config`) and written back in
    `finally`.

    `tokens=None` (no `Settings`), an agent without a model, or a model without `update_config`: left
    alone rather than refused. The ceiling is a bound on the spend, not a contract, and a stand-in agent
    has no reason to own a `BedrockModel`. A ceiling that could not be read is not restored,
    because writing a guess back would leave a ceiling nobody set on the model.
    """
    model = getattr(agent, "model", None)
    update = getattr(model, "update_config", None)
    if tokens is None or not callable(update):
        yield
        return
    previous = _current_ceiling(model)
    update(max_tokens=tokens)
    try:
        yield
    finally:
        if previous is not None:
            update(max_tokens=previous)


def _current_ceiling(model: Any) -> int | None:
    """The live model's `max_tokens`, or `None` when it cannot be read. Cannot raise."""
    try:
        getter = getattr(model, "get_config", None)
        config = getter() if callable(getter) else getattr(model, "config", None)
        value = config.get("max_tokens") if isinstance(config, Mapping) else None
    except Exception:  # noqa: BLE001 - reading a ceiling must not cost the run its artifact
        return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _record(
    ledger: RunLedger | None,
    segments: SegmentSpec,
    phase: str,
    number: int,
    of: int,
    ids: Sequence[str],
    before: dict[str, int],
    agent: Any,
    why: str | None = None,
    wave: int | None = None,
    started_after: Sequence[int] | None = None,
    **fields: Any,
) -> None:
    """One `segment` event. Never raises — `log_audit_event` holds that end.

    `wave`/`started_after`: the batch's level and the
    batches it waited on, written on every detail event; absent on the `delegated` event, which has none.

    `fields`: the `retried` phase's two ceilings, merged in after the shape.
    """
    after = _spent(agent)
    event: dict[str, Any] = {
        "node": TRACE_NODE,
        "phase": phase,
        "role": segments.role,
        "segment": number,
        "of": of,
        "items": list(ids),
        "context_tokens": max(0, context_tokens(after) - context_tokens(before)),
        "output_tokens": max(0, after.get("outputTokens", 0) - before.get("outputTokens", 0)),
    }
    if why is not None:
        event["why"] = why
    if wave is not None:
        event["wave"] = wave
        event["started_after"] = list(started_after or ())
    event.update(fields)
    log_audit_event(ledger, event)


def _spent(agent: Any) -> dict[str, int]:
    """What this agent has spent so far, or `{}`. Cannot raise — see `dev_pool._child_usage`."""
    try:
        counts = usage_counts(
            getattr(getattr(agent, "event_loop_metrics", None), "accumulated_usage", None)
        )
    except Exception:  # noqa: BLE001 - a missing token count must not cost the run its artifact
        return {}
    return dict(counts or {})


def _why(exc: BaseException) -> str:
    """`Type: message`, flattened onto one line and bounded. Cannot raise.

    `nodes/dev_pool.py::_why` is the same three lines for the same reason — these strings are findings in
    `trace.jsonl`, read a line at a time, and a provider message can be a whole stack trace — and it is
    **not** imported: `dev_pool` pulls in `design_gate`, `handoffs` and the fan-out, and this module is a
    leaf the graph wiring imports, so borrowing one formatter would couple the sketch engine to the pool.
    `activity.truncate` is shared, so the part that can drift is one f-string.
    """
    return truncate(" ".join(f"{type(exc).__name__}: {exc}".split()))


# --- the graph node: the role's own node, authoring in segments -----------------------------------

#: The third `phase` a `segment` event can carry, beside `exit` and `failed`: the wrapper was handed
#: something that is already a graph node, so it ran it instead of segmenting it. See
#: `SegmentedAuthor._delegate` for why that is a fallback and not an error.
SEGMENT_DELEGATED = "delegated"


class SegmentedAuthor(MultiAgentBase):
    """An authoring role's node, emitting its artifact as a sketch call plus one detail call per batch.

    **It is a wrapper at `add_node`.** `graph.py` puts
    this in the role's place under the role's own id, so the node set, the edges and `execution_order` are
    the same graph with the setting on and with it off — the substitution is invisible to the topology,
    exactly as `nodes/integration.IntegrationNode` and `nodes/dev_pool.DevPool` are. What changes is the number
    of *model calls* inside the one node: each *node* still runs exactly once.

    **Nothing downstream is touched.** `invoke_async` returns one `results` entry, keyed with the node's
    id, whose payload is the assembled artifact rendered by `nodes/base._as_text` — `model_dump_json()`,
    byte for byte what an Agent node's `structured_output` produces through `payload_of`. So
    `design_gate` parses the same payload, with the same three exits and the same three keys on the
    accept payload.

    **A failed segment raises out of this node, deliberately.** An Architect that cannot
    finish its design has produced nothing correctable, and an acyclic graph has nobody to hand a
    correction to. `escalate`'s predecessors are the gates, so there is no edge a refusal from here could
    take — the generic `pipeline_error` halt is what a bare Agent's failure produces, and it is
    the same outcome. The record of *which* segment died is `_segment`'s, written before the raise.
    """

    def __init__(
        self,
        role: Any,
        segments: SegmentSpec,
        ledger: RunLedger,
        settings: Settings,
        agent_factory: Callable[[int], Any] | None = None,
    ) -> None:
        super().__init__()
        self.role = role
        self.segments = segments
        self.ledger = ledger
        self.settings = settings
        # The design fans its detail batches out on
        # per-segment Agents up to `Settings.segment_width`; the plan side stays at width 1 with no
        # factory, so `build_segmented_developer` and `DevPool` are untouched by the setting.
        design = segments.artifact == DESIGN_SEGMENTS.artifact
        self.width = max(1, int(settings.segment_width)) if design else 1
        self.agent_factory = agent_factory if design else None
        #: The role's own node id. The Graph is told the id explicitly at `add_node`, so this decides
        #: nothing about the topology; it is what this node's `results` entry and its trace events say.
        self.name = segments.role

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        """Author the artifact in segments and hand it on as the node's single result.

        `task` is passed to the sketch call **verbatim**, in whatever shape the Graph built it: it is the
        role's first call and its whole input, so it must be the same bytes a bare Agent node would have
        received — which is also what keeps the role's own `NodeInputRecorder` writing the same
        `business_to_sa.md` (first writer wins; the detail calls overflow to `handoffs/`, and this node
        records nothing itself).

        The usage figure is the **difference** across this node's calls, because
        `EventLoopMetrics.accumulated_usage` is cumulative per Agent instance: the Graph sums what each
        node reports, so a node making N calls and reporting nothing would make them all invisible
        (`nodes/base.USAGE_KEYS`, and `DevPool`'s reason for reading it off each child).
        """
        if isinstance(self.role, MultiAgentBase):
            return await self._delegate(task, invocation_state, **kwargs)
        before = _spent(self.role)
        instances: list[Any] = []
        factory: Callable[[int], Any] | None = None
        if self.agent_factory is not None:
            outer = self.agent_factory

            def factory(number: int) -> Any:
                built = outer(number)
                instances.append(built)
                return built

        async def author(handed: Any) -> Any:
            return await author_in_segments(
                self.role,
                self.segments,
                handed,
                # Never raises, which is why there is no guard here: a ledger with no stash is `[]` and
                # the detail calls then work from the sketch alone, exactly as `design_gate` degrades.
                briefs=stashed_requirements(self.ledger),
                ledger=self.ledger,
                settings=self.settings,
                invocation_state=invocation_state,
                width=self.width,
                agent_factory=factory,
            )

        def fresh() -> None:
            self.role.messages = []

        # A design stage ended by a model-service error is authored once more,
        # from a fresh conversation, with the role's earlier research digests after its task
        # (`nodes/stage_retry`); the plan side and every other failure are untouched.
        # It starts from the sketch and the detail batches the first attempt finished.
        artifact = await run_stage(
            self.name,
            self.ledger,
            task,
            author,
            reset=fresh,
            kept=lambda: stage_keep.resume(self.ledger, self.name),
        )
        # The node's figure is the primary's delta plus every segment instance's own counters: a segment
        # Agent is built for this node's calls and nothing else, so its cumulative usage is its spend here.
        usage = _delta(before, _spent(self.role))
        for instance in instances:
            usage = _add_usage(usage, _spent(instance))
        return node_result(self.name, artifact, usage=usage)

    async def _delegate(
        self, task: Any, invocation_state: dict[str, Any] | None, **kwargs: Any
    ) -> MultiAgentResult:
        """Run a role that is already a graph node as the node it is, and record that this happened.

        **Unreachable on a real run, and survivable rather than fatal is the point.** `roles.factory` builds
        every authoring role as an `Agent`, and segmenting needs exactly what an Agent has: a
        conversation to reset, per-call structured output, and metrics to difference. A `FunctionNode`
        stand-in has none of the three, so segmenting one would raise `"the segment returned no
        DesignSketch"` from the first call.

        That matters because `segment_authoring` defaults **on**: every caller that
        drives the real graph with deterministic role stand-ins would otherwise halt, and "the setting is
        invisible to the topology" would be true of the edges and false of the run. Running the node is
        the strictly better answer — "not segmenting" instead of a lost run — and the inner node's own
        `MultiAgentResult` is returned untouched, so what the Graph stores is what it would have stored
        had the node been added directly.

        Recorded, because a fallback must not be silent: one
        `segment` event whose phase is its own, so a run that did not segment cannot look like one that
        did. Written before the call, so an inner node that fails still leaves the reason behind.
        """
        _record(
            self.ledger,
            self.segments,
            SEGMENT_DELEGATED,
            # `1 of 1`, no items and no spend: the event keeps the `segment` shape rather than inventing a second
            # one, and a reader comparing it against a segmented run's six events sees a single
            # undivided call, which is what happened.
            1,
            1,
            [],
            {},
            self.role,
            why=(
                f"{type(self.role).__name__} is already a graph node, not an Agent: ran it as one "
                "rather than segmenting it"
            ),
        )
        return await self.role.invoke_async(task, invocation_state, **kwargs)


def _add_usage(total: dict[str, int] | None, more: dict[str, int]) -> dict[str, int] | None:
    """`total + more`, key by key; `None` stays `None` when both sides are empty."""
    if not more:
        return total
    merged = dict(total or {})
    for key, value in more.items():
        merged[key] = merged.get(key, 0) + value
    return merged


def _delta(before: dict[str, int], after: dict[str, int]) -> dict[str, int] | None:
    """What this node spent: `after - before`, key by key, or `None` when there is no figure.

    `None` rather than `{}` for the same reason `nodes/base.usage_counts` returns it — `node_result`
    keeps the zero it would have used anyway, and a caller can still tell "no figure" from "a figure of
    zero". Clamped at zero because a counter that went backwards is a stand-in's bookkeeping, not a
    refund.
    """
    spent = {key: max(0, value - before.get(key, 0)) for key, value in after.items()}
    return spent or None


def build_segmented_architect(
    agent: Any,
    ledger: RunLedger,
    settings: Settings,
    factory: Callable[[int], Any] | None = None,
) -> SegmentedAuthor:
    """The `architect_design` node when `settings.segment_authoring` is on.

    A fresh instance per `build_graph` call, like `build_dev_pool` and `build_integration`: the SDK rejects
    two nodes whose executors are the same object, and a node holding a previous run's ledger would write
    its events into it.

    `roles.architect_design` travels in unchanged — this holds the Agent `roles.factory` built, with its
    prompt, its tools, its retry ladder and its hooks — so an inspection of the role still reads the
    role. **One thing it cannot apply from here**: `Settings.segment_model(role)` also lowers
    `read_timeout`, and that field is constructor-only on `BedrockConfig` (see `_ceiling`), so
    a segmented Architect's timeout is decided where its `BedrockModel` is built:
    `roles.factory._model` constructs every role from `Settings.built_model`, which
    lowers `read_timeout` to the floor the largest response that role can be asked for implies,
    since every call it makes is a sketch or a detail call.
    """
    return SegmentedAuthor(agent, DESIGN_SEGMENTS, ledger, settings, agent_factory=factory)


def build_segmented_developer(agent: Any, ledger: RunLedger, settings: Settings) -> SegmentedAuthor:
    """The `developer` node when `settings.segment_authoring` is on and the fan-out is off.

    `build_segmented_architect` one role over, and everything that builder's docstring says holds here — a
    fresh instance per `build_graph` call, the role's Agent travelling in unchanged, `read_timeout` decided
    at construction. **The one figure that is not this role's the same way**: on a *plan-only* run
    the Developer's only artifact is the plan and the plan is segmented, so it is built with the
    segment floor like the Architect; on an implementing run its code-writing turns are not segments, so
    `Settings.largest_response_tokens` keeps its own ceiling and its own timeout. The three things that are
    this role's own:

    **The briefs come from the ledger, not from the node's input.** The Developer's requirement text
    arrives *inside* the `design_gate` payload, so there are two places to read it from and they are the
    same bytes: `design_gate` fills that payload key with `stashed_requirements(ledger)`. Reading the
    ledger is the one that cannot fail on a shape — the node input is a list of content blocks with a
    JSON object behind a `  - Agent: ` prefix, and parsing it here would be a second implementation of
    `dev_pool._locate_payload` whose failure mode is a detail call briefed with nothing. `REQUIREMENTS_KEY`
    is the single source for this fact; degradation is `[]` either way.

    **The plan-level records are the sketch's.** `PlanSketch` carries `implementation`, `unfinished` and
    `deviations`, so on an implementing run the Developer states the delivery account in the sketch call,
    before any batch ticks a task. The ticks arrive later from
    fresh conversations, so `assemble_plan` reconciles the account with the ticks first
    (`reconcile_unfinished`: a missing entry supplied, a surplus one dropped, one `reconciled` event) and
    hands the validator an account the ticks support. The validator
    (`TaskPlan._unfinished_matches_done`) still refuses whatever was not reconciled. A plan-only sketch
    that names entries is reconciled too - dropped, the reason kept as a finding
    (`_drop_plan_only_entries`).

    **Segmentation covers the plan; the code phase is untouched.** The same one Agent makes every call
    with the tools and the workspace path jail it was built with, so an implementing run gains no agent,
    no tool and no second jail — `implement_code` off still grants no write tool and builds no container,
    because that is decided in `roles/factory.py` and `graph.py` and nothing here touches either.
    """
    return SegmentedAuthor(agent, PLAN_SEGMENTS, ledger, settings)

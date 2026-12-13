"""The deterministic gate between the Developer and the end of the run.

The Developer produces `tasks.md` plus the structured `TaskPlan` behind it, and — only when the run
is configured to implement — the code for it. The Developer produces the `TaskPlan` and this gate
renders `tasks.md` from it (`nodes/render.py::render_tasks`): the checklist's boxes are read off
`Task.done`, so the document cannot disagree with the ticks the delivery account counts, and the
role's `markdown` is the document's Overview. An Overview over `OVERVIEW_SOFT_LIMIT_CHARS` is a
finding (`req_gate.note_overview_oversize`, one `overview_oversize` event), never a refusal. This gate is
the last place anything is checked, so it checks everything about that artifact that code can check:

1. that the Developer **delivered every story it was given** — read first, because it is a fact about
   the *run* rather than about the artifact, and because it is the account of the cause where the five
   below are accounts of the symptom. It applies only to a per-story fan-out
   (`settings.fan_out_developers`), which is off by default: with one Developer there is no fan-out
   record in the payload and this check has nothing to look at. See `fan_out_record` and
   `terminal.PARTIAL_FAN_OUT`;
2. that a `TaskPlan` is in the payload at all, and validates;
3. that **every task cites a requirement that exists**, and that **every requirement is cited by some
   task**: each task references the specific requirement it refers to, as an assertion;
4. that the stories a task claims to build are stories the architect wrote;
5. that `depends_on` describes an order a human could actually work through — a set of known ids with
   no cycle in it;
6. that the paths an attached implementation reports are files this run really produced
   (`nodes.workspace`);
7. that every story an `unfinished` entry names is one the architect wrote
   (`validate_unfinished_stories`). `deviations` are never checked: they are the Developer's disclosure
   of where the code departs from the design, and nothing here verifies the code.

**And one account, which is not a check.** On the accept path the gate reads the plan's
`done` flags against the schedule `design_gate` recorded under `ledger["delivery"]` and writes
`delivery.delivery_account` under `ledger["delivery_account"]` with one trace event
(`phase: "delivery"`): which stories were built, which were not, whether the built ones are a prefix of
the order and where the pass stopped. **Partiality is reported, never refused**: a plan that built one story of eighteen
and says so in `unfinished` is accepted exactly as a complete one is, because a partial delivery is a
legitimate outcome and honesty is the record. A ledger with no recorded schedule - one
restored by `resume` without the key - is accounted against a one-level order over `story_ids` with a finding
saying so, never against a recomputation from the design: one computation, one record.

There is no review gate after this one and no repair round: each role runs exactly once. So a failure
here has exactly two possible endings, and the split between them is `_implementation_findings`' job —
recorded as a finding in the run's report, or refused so the run halts with a `HALT.md` a human reads.
Nothing is sent back to a model, because there is no model left to send it to.

**Three reasons.** `TASKS_REJECTED` for an artifact that cannot be accepted,
`NOTHING_IMPLEMENTED` for a claim where no path checks out, and `PARTIAL_FAN_OUT` for a fan-out that did
not deliver a story. They are one edge (`tasks_rejected`) and `escalate` tells them apart by the
`halt_reason` key, so the routing needs one bit and the human still gets the specific reason. The
unknown-story check (7) adds no reason: it is a `TaskTraceError` and leaves by `TASKS_REJECTED` with the
ids quoted, like every other untraceable claim. Partiality adds none either, because it is reported and
never refused.

Like every gate in this pipeline it never raises: `should_traverse` has no exception handling in
Strands, and a raise inside a gate aborts the graph with no `HALT.md` at the exact moment a human is
needed. Failures leave here as a refusal payload — `{"halt_reason": ..., "detail": ...}` — which
`tasks_rejected` routes to `escalate`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from autonomous_agent.config import Settings
from autonomous_agent.contracts import Design, Task, TaskPlan, resolve_requirement_id
from autonomous_agent.conventions import (
    CONVENTION_UNPLANNED,
    CONVENTION_UNUSED,
    CONVENTIONS,
    plan_conventions,
    produced_by_story,
)
from autonomous_agent.grounding.blast_radius import (
    record_blast_radius,
    stashed_design_impacts,
    unrepaired_design_impacts,
)
from autonomous_agent.grounding.guidance import record_guidance
from autonomous_agent.grounding.prefetch import PREFETCH_KEY
from autonomous_agent.grounding.reach import (
    CONSUMERS_KEY,
    REACH_KEY,
    design_dismissals,
    reach_event,
    reach_record,
)
from autonomous_agent.ledger import RunLedger, append_trace, write_artifact, write_spec_artifact
from autonomous_agent.nodes.base import FunctionNode, extract_json_object
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    DELIVERY_KEY,
    PARTIAL,
    DeliverySchedule,
    delivery_account,
)

# The design backlog: on the single-Developer path this gate is the only writer of the
# rows' statuses, and it writes them from the delivery account it has just recorded. `nodes/design_backlog.py`
# is a leaf (contracts, delivery, render), so no cycle.
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DesignBacklog,
    render_design_backlog,
    render_design_task,
    set_status,
    task_document,
)
from autonomous_agent.nodes.design_backlog import (
    DONE as ROW_DONE,
)
from autonomous_agent.nodes.design_backlog import (
    NOT_BUILT as ROW_NOT_BUILT,
)
from autonomous_agent.nodes.design_backlog import (
    NOT_STARTED as ROW_NOT_STARTED,
)
from autonomous_agent.nodes.design_backlog import (
    STARTED as ROW_STARTED,
)
from autonomous_agent.nodes.design_checks import ASSUMED_DEVIATIONS_KEY, assumed_deviations
from autonomous_agent.nodes.design_gate import DESIGN_KEY

# The fan-out record's key in the dispatcher's payload, and the two keys inside it this gate *decides*
# on — imported rather than spelled, because a drift in either would silently stop the refusal below
# from firing. `nodes/dev_pool.py` imports `nodes/design_gate.py` and neither imports this module, so
# this is not a cycle; `graph.py` is the only importer of this one.
from autonomous_agent.nodes.dev_pool import (
    FAN_OUT_BUDGET_STOPPED,
    FAN_OUT_COMPLETE,
    FAN_OUT_KEY,
    FAN_OUT_MISSING,
    FAN_OUT_NOT_RUN_BUDGET,
    partial_landing_stories,
)
from autonomous_agent.nodes.render import render_tasks
from autonomous_agent.nodes.req_gate import latest_payload, note_overview_oversize, note_verbosity
from autonomous_agent.nodes.scope import SCOPE_KEY, workspace_design_surfaces
from autonomous_agent.nodes.terminal import (
    HALT_REASON_KEY,
    NOTHING_IMPLEMENTED,
    OVERLAP_KEY,
    PARTIAL_FAN_OUT,
    TASKS_REJECTED,
)
from autonomous_agent.nodes.workspace import path_findings
from autonomous_agent.overlap import OVERLAP, task_story_overlap
from autonomous_agent.shape import SHAPE, plan_shape
from autonomous_agent.standing import note_standing


class TaskTraceError(ValueError):
    """A task plan that cannot be traced back to the requirements, or cannot be worked in order.

    A `ValueError` so it lands in the same `except` as pydantic's `ValidationError` and as
    `parse_task_plan`'s "no plan found": to this gate they are one event — the Developer's artifact
    cannot be accepted — and they leave by the same door, `TASKS_REJECTED`. The type name still
    reaches the human, since the refusal detail quotes it.
    """


class _Refusal(Exception):
    """An internal signal carrying the reason and detail this gate should refuse with.

    Deliberately **not** a `ValueError`: the reasons this gate *chooses* are told apart from the ones it
    is *handed* by which `except` catches them, and a `ValueError` subclass would be swallowed by the
    clause that turns every validation failure into `TASKS_REJECTED` — which would report a run that
    implemented nothing as a plan that did not parse, and a fan-out that lost a story
    as the same thing. Three reasons travel this way: `NOTHING_IMPLEMENTED`, `PARTIAL_FAN_OUT`, and
    `TASKS_REJECTED` for the one case this gate names it deliberately rather than as a fallback (an
    implementation attached to a plan-only run).
    """

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


def _is_task_plan(data: dict[str, Any]) -> bool:
    """`tasks` is the TaskPlan's discriminating key.

    `markdown` and `guidance` are carried by all three authoring artifacts and `implemented` is
    absent from a plan that never set it, so `tasks` is the only key that identifies this artifact and
    nothing else. Matching on shape rather than on full validation keeps pydantic's field-level error
    for a genuinely malformed plan, instead of reporting it as a missing one.
    """
    return "tasks" in data


def parse_task_plan(text: str) -> TaskPlan:
    """Recover the `TaskPlan` from a node payload.

    Same reasoning as `req_gate.parse_requirement_set`: the payload also carries the design and,
    upstream of that, prose — so take the first embedded object *shaped like* a TaskPlan rather than
    the first one that decodes.
    """
    data = extract_json_object(text, _is_task_plan)
    if data is None:
        raise ValueError(f"no TaskPlan found in node payload: {text[:120]!r}")
    return TaskPlan.model_validate(data)


def _plan_if_any(text: str) -> TaskPlan | None:
    """The payload's `TaskPlan` when there is a valid one, else `None`.

    Raises nothing `parse_task_plan` raises: its own `ValueError` for a payload holding no plan, and
    pydantic's `ValidationError` (also a `ValueError`) for one that does not validate. Here the two mean
    the same thing — there is no plan to keep — and the caller is already refusing for its own reason.

    It exists for exactly one call site, `PARTIAL_FAN_OUT`: that is **the one refusal on this path where a
    valid plan usually does exist**. Every other refusal here is about a plan the gate would not accept; a
    partial fan-out's plan is a correct plan for fewer stories than the run set out to build, and throwing away the
    surviving children's whole task list because a peer's child failed would discard work already done.
    """
    try:
        return parse_task_plan(text)
    except ValueError:
        return None


def _is_fan_out_wrapper(data: dict[str, Any]) -> bool:
    """Whether a decoded object is `dev_pool.DevPool`'s wrapper rather than something quoted in prose.

    Two conditions rather than one, on `_is_task_plan`'s reasoning about discriminating keys: a
    `FAN_OUT_KEY` whose value is an object, **and** that object carrying `FAN_OUT_COMPLETE`. Every payload
    the dispatcher can emit sets that key — the merged path, the merge-failed path and both no-design paths
    — so requiring it costs nothing real and it is what stops an object that merely uses `fan_out` as a
    name from being read as the dispatcher's record.

    The surface this is guarding is already narrow and it is worth saying why, because the guard would
    otherwise look like the whole defence. `FunctionNode` hands this gate `task_text(task)`, which drops the
    `Original Task:` block, so the stakeholder's prose is not in the text at all; and a `{` inside a JSON
    string is unreachable to `raw_decode`, because a nested object literal has its quotes escaped, so a
    `fan_out` object quoted inside the merged plan's own `markdown` cannot decode either. Both are the
    routes `nodes.base.task_text` and `extract_json_object` close.

    **A run with `fan_out_developers` off cannot reach this at all through the ordinary route, and that is
    structural**: no dispatcher is constructed, so
    the developer payload is `nodes.base.payload_of`'s `structured_output.model_dump_json()` — the
    *validated* plan — and `TaskPlan`'s default `extra="ignore"` drops a model-emitted `fan_out` before it
    is ever serialised. The one route left is `payload_of`'s text fallback, which fires only when a role
    returned no structured output at all: a model whose prose then happened to contain an object with a
    `fan_out` key holding `complete` would be refused here rather than parsed. Not guarded, because the guard
    would have to out-guess model prose.
    """
    record = data.get(FAN_OUT_KEY)
    return isinstance(record, dict) and FAN_OUT_COMPLETE in record


def fan_out_record(text: str) -> dict[str, Any] | None:
    """The dispatcher's fan-out record from a node payload, or `None` when the payload carries none.

    **A second, sibling parse, apart from `parse_task_plan`.** That function returns
    the plan and discards the wrapper around it, so the merged plan satisfies this gate as a single
    Developer's does. The wrapper is read here instead, by its own
    predicate, and the two readings of one payload cannot disagree because neither is derived from the
    other.

    `None` for every payload a single Developer produces: with `fan_out_developers` off no dispatcher is
    constructed, so no wrapper exists to find.
    """
    wrapper = extract_json_object(text, _is_fan_out_wrapper)
    if wrapper is None:
        return None
    record = wrapper[FAN_OUT_KEY]
    return dict(record) if isinstance(record, dict) else None


def _names(value: Any) -> list[str]:
    """A record list as story ids. Anything unlistable reads as empty; anything unstringable is skipped.

    The record arrives through JSON, so nothing about its types is guaranteed by the time it is read
    here — and this runs while a halt is being composed, where a `TypeError` would replace the reason the
    run stopped.
    """
    if not isinstance(value, list):
        return []
    out: list[str] = []
    for item in value:
        try:
            out.append(str(item))
        except Exception:  # noqa: BLE001, S112 - a story that cannot be named is not a lost halt
            continue
    return out


def _count_of(value: Any) -> int | None:
    """A record field as a non-negative count, or `None` when it is not one. Cannot raise.

    **`bool` is excluded explicitly**, as in `activity.usage_counts`: it is an
    `int` subclass, so `isinstance(True, int)` is `True` — and without this, `declared: true` would render
    "the design declares **True** stories" and an un-assigned count of `True - len(assigned)`.

    `None` rather than `0` for anything else, so the caller can tell "no count was recorded" from "a count
    of zero" and decline rather than assert.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _partial_fan_out_detail(
    record: Mapping[str, Any], *, implementing: bool, plan_kept: bool = True
) -> str:
    """The "Why" of a `PARTIAL_FAN_OUT` halt: what was assigned, what came back, and what that costs.

    **Every key but the two named ones is read as a literal, and the bound is that a drift costs a
    sentence rather than the decision** — `dev_pool.FAN_OUT_COMPLETE` and `FAN_OUT_MISSING` are what
    `build_task_gate` refuses on, and they are imported. Each `.get` here falls back to nothing rather than
    to a guess, so a record missing a field says less instead of saying something untrue.

    `plan_kept` is a parameter rather than something derived from the record, because it is a fact about
    **this gate's own next action** and not about the fan-out: the caller has just recovered the plan or
    failed to, and only it knows. Where no plan came back at all there is nothing to keep, so the
    document says so rather than naming `tasks.rejected.json`.

    `missing` is preferred to differencing `assigned` against `produced`, because it is the dispatcher's
    own answer — `MergedPlan.missing` on the merged path — and the two can legitimately differ, which is
    the third shape below: a story that was never **assigned** is in neither list, and `declared` is the
    only field that says so.

    **`declared - len(assigned)` is computed here as well as in `DevPool._merged`, and that duplication is
    deliberate.** The dispatcher folds it into `FAN_OUT_COMPLETE`, which is what this gate *decides* on; the
    subtraction here only chooses which sentence to write. So the two are evidence and rendering rather
    than one rule in two places, and the failure direction is the safe one: if `declared` ever drifted or
    were dropped, the refusal would still fire on `complete` and the prose would fall through to the branch
    that declines to name a cause. That is why `declared` is read as a literal while
    `dev_pool.FAN_OUT_COMPLETE` and `FAN_OUT_MISSING` are imported — the rule stated at those constants,
    applied.
    """
    assigned = _names(record.get("assigned"))
    produced = _names(record.get("produced"))
    missing = _names(record.get(FAN_OUT_MISSING))
    findings = _names(record.get("findings"))
    detail = str(record.get("detail") or "").strip()
    declared = _count_of(record.get("declared"))
    unassigned = max(0, declared - len(assigned)) if declared is not None else 0

    # **Four shapes, and the fourth exists so this document can decline to claim.** The third asserts
    # that a story could not be assigned, so it fires only when the record's own numbers say one was:
    # on a "something produced, nothing missing" record without a count it would claim a story that
    # does not exist, in the one document a human is meant to act on.
    if not produced:
        opened = (
            "The Developer ran as a per-story fan-out and **no story came back with a usable plan**, so "
            "there is no merged plan at all."
        )
    elif missing:
        opened = (
            f"The Developer ran as a per-story fan-out and **{len(produced)} of "
            f"{len(assigned) or len(produced) + len(missing)} stories came back with a plan**, so the "
            f"merged plan describes less work than this run was paid for."
        )
    # `declared is not None` is redundant with `unassigned` being non-zero and is written anyway, so the
    # invariant this branch's prose depends on — there *is* a recorded count — is checked rather than
    # assumed (and the type checker narrows `declared` by it).
    elif declared is not None and unassigned:
        opened = (
            f"The Developer ran as a per-story fan-out, **every story it could assign came back with a "
            f"plan, and the design still is not delivered**: the design declares {declared} "
            f"{_plural(declared, 'story', 'stories')} and only {len(assigned)} could be assigned to a "
            f"developer at all, so the {_plural(unassigned, 'story', 'stories')} nobody was given "
            f"{_plural(unassigned, 'is', 'are')} in no slice and in no plan."
        )
    else:
        opened = (
            "The Developer ran as a per-story fan-out and **reported that it did not deliver the design, "
            "but its own record does not say which story is absent**: nothing is listed as having failed "
            "and the assignment accounts for every story the design declares. This is refused rather than "
            "reported for the reason the reason itself exists — a report built on a fan-out that says it "
            "was incomplete would describe work nothing establishes happened. Whatever the dispatcher did "
            "record is below, and `trace.jsonl` has the run's own account."
        )
    lines = [
        f"- assigned: {_or_none(assigned)}",
        f"- produced a plan: {_or_none(produced)}",
    ]
    # Listed only when there is something in it. On the third shape nothing failed, and a "produced
    # nothing: —" bullet under a halt reads as a document that cannot account for its own reason.
    if missing:
        lines.append(f"- produced nothing: {_or_none(missing)}")
    if unassigned:
        lines.append(
            f"- never assigned: {unassigned} of the {declared} "
            f"{_plural(declared or 0, 'story', 'stories')} the design declares. **The findings below name "
            f"the cause; the story cannot be named**, because a story nobody could assign has no id of "
            f"its own — the usual cause is two stories sharing one id, which nothing in this pipeline "
            f"validates."
        )
    if record.get("merge_failed"):
        lines.append(
            "- the merge itself could not produce a plan from what did come back, so even the surviving "
            "stories' work is not in a document"
        )
    # What the retrying dispatcher records — `failed`, `attempts`, `stopped` — read as literals like
    # `declared`, for the reason given above: a record without them renders without these lines, and a
    # drift costs a line, not the refusal.
    failed = _names(record.get("failed"))
    attempts = record.get("attempts")
    counted = attempts if isinstance(attempts, Mapping) else {}
    if failed:
        lines.append(
            "- failed after retries: "
            + ", ".join(_failed_story(sid, counted, findings) for sid in failed)
        )
    body = [opened, "", "\n".join(lines)]
    if record.get("stopped") is True:
        body += [
            "",
            (
                "**Dispatch stopped after the last failure:** no new Developer was started, the children "
                "already running finished and were recorded, and every story still `not-started` in "
                f"`{DESIGN_BACKLOG_DOCUMENT}` was never given a developer. The retry budget "
                "(`developer_retries`) was spent on the stories named above; the task file of each "
                "carries every attempt."
            ),
        ]
    if detail:
        body += ["", f"```\n{detail}\n```"]
    if findings:
        body += ["", "What the dispatcher recorded:", "", "\n".join(f"- {f}" for f in findings)]
    # The thing a human cannot see from the lists above, and it is why this is a halt rather than a
    # finding. Requirement coverage is checked over the *union* of the slices, so a missing story's
    # requirements are usually uncovered and the run would have been refused anyway — but not always, and
    # when they happen to be covered by the survivors the run wrote `status.md` and exited 0 with the story
    # absent. That is the outcome this reason exists for. **Only when something did come back**: there are
    # no surviving plans to defend on the shape where none did.
    absent = len(missing) or unassigned
    if produced and absent:
        not_wrong = (
            "**Nothing here says the surviving plans are wrong.** They are a correct plan for fewer "
            "stories than the design has, which is why this is refused rather than reported: `status.md`, "
            "its traceability matrix and the fulfilment markers in `requirements.md` would all describe "
            "this run as though the missing "
            f"{_plural(absent, 'story', 'stories')} had never been planned."
        )
        body += ["", not_wrong]
    elif produced:
        # **The same paragraph without the claim the branch above it just declined to make.** The
        # sentence above names "the
        # missing stories" and "fewer stories than the design has" — a set the fourth opener has said it
        # cannot identify — so on that shape it would reinstate the invention one paragraph later.
        unblamed = (
            "**Nothing here says the surviving plans are wrong** either. What is refused is the "
            "dispatcher's own report that it did not deliver the design, and this document cannot say "
            "which of them is absent because the record does not."
        )
        body += ["", unblamed]
    kept = (
        f"The merged plan is kept as `{REJECTED_PLAN_ARTIFACT}` rather than as `tasks.md`, and the whole "
        "record — the assignment, each wave, every finding and each child's failure — is in `trace.jsonl` "
        "(`node: developer`, `phase: fanout`) and in `ledger.json`."
        if plan_kept
        # Never naming the artifact on this branch, because a reader told where to look would go and find
        # nothing there. What does exist is named instead.
        else "There was no plan in the payload at all, so **no plan was kept**: `trace.jsonl` "
        "(`node: developer`, `phase: fanout`) and `ledger.json` hold the whole record — the assignment, "
        "each wave, every finding and each child's failure — and they are the only account of this run's "
        "Developer stage there is."
    )
    body += ["", kept]
    if implementing:
        workspace = (
            "This run was configured to implement code, so the workspace holds whatever the children that "
            "did finish wrote. It is a **partial** tree: nothing was rolled back, nothing was verified, "
            "and no build ran."
        )
        body += ["", workspace]
    return "\n".join(body)


def _plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


def scored_partial(
    record: Mapping[str, Any] | None, ledger: RunLedger, *, plan_present: bool
) -> list[str] | None:
    """The missing stories of a fan-out this gate accepts as `partial`, or
    `None` to keep the `PARTIAL_FAN_OUT` refusal. Accepted only when a plan came back, the merge did not
    fail, every declared story was assigned, and every missing story is `not run: budget` on a
    budget-stopped record or a `partial` landing. Every other cause is refused. Never raises.
    """
    try:
        if record is None or not plan_present or record.get("merge_failed"):
            return None
        missing = _names(record.get(FAN_OUT_MISSING))
        declared = _count_of(record.get("declared"))
        if not missing or (declared is not None and declared > len(_names(record.get("assigned")))):
            return None
        excused = set(partial_landing_stories(ledger))
        if record.get(FAN_OUT_BUDGET_STOPPED) is True:
            excused |= set(_names(record.get(FAN_OUT_NOT_RUN_BUDGET)))
        return missing if set(missing) <= excused else None
    except Exception:  # noqa: BLE001 - an unreadable record keeps the refusal
        return None


def _excused_requirements(design: Design | None, missing: Iterable[str]) -> list[str]:
    """The requirements only the `missing` stories cite in `design` (none without a design)."""
    if design is None:
        return []
    absent = set(missing)
    owed = {rid for st in design.stories if st.id in absent for rid in st.requirement_ids}
    kept = {rid for st in design.stories if st.id not in absent for rid in st.requirement_ids}
    return sorted(owed - kept)


def validate_task_traceability(
    plan: TaskPlan,
    requirement_ids: list[str],
    story_ids: list[str],
    *,
    excused: Iterable[str] = (),
) -> None:
    """Check the plan's three join claims, and raise `TaskTraceError` on the first that fails.

    Requirements are checked in **both** directions, exactly as `design_gate.validate_traceability`
    checks the design's: an unknown citation is a task tracing to nothing, and an uncited requirement
    is a requirement no task discharges. Either one breaks the chain requirement -> task the run is
    scored on, and neither is visible from the plan alone — the ids come from `ledger`, written by the
    gate that validated the artifact they belong to.

    Story ids are checked in one direction only, because `Task.story_ids` is allowed to be empty: a
    task may be plumbing that serves several stories, or none in particular. What is not allowed is a
    task citing a story the architect never wrote.

    `depends_on` is checked last and is the plan's only *structural* claim: nothing
    schedules waves from it, so its whole content is the order a human would work the tasks
    in. That makes a cycle a plan that cannot be worked through at all, which is worth refusing.

    **Citations are resolved, not matched.** A task is expected to cite an EARS acceptance criterion —
    `_Requirements: 1.4_` — because that is what the steering file instructs and what the example
    `tasks.md` shows, while a `RequirementSet` numbers its requirements `1`, `2`, `3`. Comparing the
    two by equality would refuse a plan for following the guidance it was given; see
    `contracts.resolve_requirement_id`. Coverage is therefore computed on the
    *resolved* requirement, so a task citing 1.4 covers requirement 1 — the citation is the more
    precise statement of the same fact, and the trace keeps it verbatim.
    """
    known_stories = set(story_ids)
    covered: set[str] = set()
    for task in plan.tasks:
        for rid in task.requirement_ids:
            resolved = resolve_requirement_id(rid, requirement_ids)
            if resolved is None:
                raise TaskTraceError(
                    f"task {task.id} cites unknown requirement {rid}"
                    + (
                        f" (no requirement {rid.split('.')[0]})"
                        # Named only when the citation looked like a sub-clause, because that is the
                        # case where the bare id is the useful half of the answer.
                        if "." in rid
                        else ""
                    )
                )
            covered.add(resolved)
        for sid in task.story_ids:
            if sid not in known_stories:
                raise TaskTraceError(f"task {task.id} cites unknown story {sid}")
    #: `excused`: on an accepted partial, the requirements only the unbuilt stories
    #: cite; every other requirement is still owed a task.
    uncovered = sorted(set(requirement_ids) - covered - set(excused))
    if uncovered:
        raise TaskTraceError(f"no task covers requirement(s): {', '.join(uncovered)}")
    _check_task_order(plan.tasks)


def _check_task_order(tasks: list[Task]) -> None:
    """Refuse a `depends_on` graph naming an unknown task, or containing a cycle.

    Kahn-style peeling, returning None rather than waves, because nothing schedules anything from
    this graph. Peeling is used in preference to a cheaper cycle test because the set that will not peel
    *is* the cycle, so the error can name the tasks a human has to look at.
    """
    remaining = {task.id: set(task.depends_on) for task in tasks}
    for tid, deps in remaining.items():
        unknown = deps - set(remaining)
        if unknown:
            raise TaskTraceError(f"task {tid} depends on unknown task {min(unknown)}")
    order = [task.id for task in tasks]  # preserve the Developer's own ordering
    done: set[str] = set()
    while remaining:
        ready = [tid for tid in order if tid in remaining and remaining[tid] <= done]
        if not ready:
            raise TaskTraceError(f"dependency cycle among tasks: {sorted(remaining)}")
        for tid in ready:
            del remaining[tid]
        done |= set(ready)


def validate_unfinished_stories(plan: TaskPlan, story_ids: list[str]) -> None:
    """Refuse an `unfinished` entry naming a story the design does not declare. `deviations` are never
    checked.

    The one half of the delivery contract the model cannot enforce on itself:
    `TaskPlan._unfinished_matches_done` holds the entries to the plan's own undone tasks, but only this
    gate holds `ledger["story_ids"]`, so only it can say whether the story exists at all. A
    `TaskTraceError`, like the three join claims above, so it leaves by `TASKS_REJECTED` with the ids
    quoted - and it names **every** undeclared id in one message, because the Developer has already
    run and a human re-running the story wants the whole list, not the first entry.

    On a plan that validated, `validate_task_traceability` usually reaches the same id first: the
    validator makes the entries a subset of the tasks' `story_ids`, and an undone task citing an unknown
    story is refused there. This rule is stated on its own anyway, because it is the gate's statement of
    the contract and not a consequence of two other rules staying exactly as they are - loosen either
    (the one-direction story check, or the validator's exactness) and this is what still holds.
    `deviations` are report-only: nothing here verifies the code, so drift is disclosed and
    not adjudicated, whatever the entry names.
    """
    known = set(story_ids)
    unknown = list(
        dict.fromkeys(entry.story_id for entry in plan.unfinished if entry.story_id not in known)
    )
    if unknown:
        raise TaskTraceError(
            f"unfinished names {_plural(len(unknown), 'a story', 'stories')} the design does not "
            f"declare: {', '.join(unknown)}"
        )


def _implementation_findings(
    ledger: RunLedger, settings: Settings, plan: TaskPlan
) -> dict[str, str]:
    """Check the implementation the plan attached, and decide whether anything landed.

    **Partial findings are recorded and reported; a claim where nothing at all verifies is refused.**
    Those are the same evidence read at two strengths, and choosing between them is the only
    judgement this gate makes.

    A *partial* finding is usually a report that is wrong about code that is right: a path echoed as
    added when it was an edit, a pytest node id where a file path belongs, a test file listed that
    this run never touched. The code is on disk either way, and there is no review loop or repair
    round to hand a correction to — so refusing the run would discard work
    that exists in order to punish a mislabelled field, and re-asking is not on the table. The
    finding therefore travels instead: into `ledger["unverified"]`, into this gate's trace event and
    into the run's report, where a human reads exactly which claims did not check out.

    When **every** path the implementation lists is a finding, the reading changes. There is then no
    verified file anywhere under the workspace, so there is no evidence the run produced any code —
    and a `status.md` with ticked checkboxes and a traceability matrix would be describing work that
    does not exist. That is the one outcome this pipeline treats as worse than stopping, so the run
    refuses with `NOTHING_IMPLEMENTED` and names every claimed path together with the reason it
    failed. The human is the correction channel, and this is what they are handed.

    The `implement_code=False` branch is not a judgement at all, only arithmetic: the Developer was
    built without a write tool, so an attached implementation is an artifact this run could not have
    produced.
    """
    if plan.implementation is None:
        return {}
    implementation = plan.implementation
    if not settings.implement_code:
        raise _Refusal(
            TASKS_REJECTED,
            "The task plan attached an implementation, but this run is configured not to "
            "implement code (`implement_code` is false), so the Developer was built with no write "
            "tool at all. Nothing it reports here could have reached the filesystem, which makes "
            "the implementation a claim rather than an artifact:\n\n"
            f"- `files_added`: {_or_none(implementation.files_added)}\n"
            f"- `files_modified`: {_or_none(implementation.files_modified)}\n"
            f"- `tests_added`: {_or_none(implementation.tests_added)}\n\n"
            "Either re-run with `AA_IMPLEMENT_CODE=1` (or `implement_code = true` in "
            "`autonomous_agent.toml`) if the code was meant to be written, or take the plan alone: "
            "`tasks.md` is the deliverable of a plan-only run.",
        )
    findings = path_findings(Path(ledger["workspace"]), implementation)
    # Written before the refusal check, and on purpose: it is the Developer's claim, and a human
    # opening a NOTHING_IMPLEMENTED halt needs to read what was claimed, not just which paths failed.
    write_artifact(ledger, "implementation.json", implementation.model_dump_json(indent=2))
    claimed = [
        *implementation.files_added,
        *implementation.files_modified,
        *implementation.tests_added,
    ]
    if claimed and all(path in findings for path in claimed):
        # Recorded before refusing too: `escalate` reads this key, so the halt's own account of the
        # run agrees with the trace rather than being rebuilt from the detail text.
        ledger["unverified"] = dict(findings)
        raise _Refusal(
            NOTHING_IMPLEMENTED,
            "The task plan claims an implementation, but not one of the paths it reports checks "
            "out against the run workspace, so nothing verifiable landed:\n\n"
            + "\n".join(f"- `{path}` — {findings[path]}" for path in claimed)
            + "\n\nNo `status.md` was written: a traceability matrix built on these paths would "
            "describe files that do not exist. Either the code was never written, or every path in "
            "the report is wrong — `trace.jsonl` and `implementation.json` hold what the Developer "
            "said it did.",
        )
    return findings


def _or_none(values: list[str]) -> str:
    return ", ".join(f"`{value}`" for value in values) or "—"


def _failed_story(story_id: str, attempts: Mapping[str, Any], findings: list[str]) -> str:
    """One failed story as the refusal names it: id, attempt count when recorded, last error when found.

    The last error is the dispatcher's own finding for that story — `dev_pool._merged` writes them as
    `"<story>: <why>"` — so it is looked up by that prefix and omitted when absent rather than guessed.
    """
    count = _count_of(attempts.get(story_id))
    counted = f" ({count} {_plural(count, 'attempt', 'attempts')})" if count else ""
    prefix = f"{story_id}: "
    last = next((f[len(prefix) :] for f in findings if f.startswith(prefix)), "")
    return f"`{story_id}`{counted}" + (f" — {last}" if last else "")


#: The one finding a degraded schedule carries. Fixed text, because `status.md` renders it and a reader
#: of a resumed run should meet the same sentence every time.
_NO_SCHEDULE_FINDING = (
    "no delivery schedule was recorded for this run; the order is the design's story order"
)


def _degraded_schedule(story_ids: Any) -> DeliverySchedule:
    """A one-level schedule over `ledger["story_ids"]`, for a ledger that has no recorded one.

    A ledger without `DELIVERY_KEY` was restored by `resume` from a run whose
    `design_gate` never computed a schedule - and the honest thing to account against is the design's
    own story order, said in so many words. **Never a recomputation from the design** (one
    computation, one record): `design_gate` is the one place a schedule is
    computed, and a second computation here could disagree with the one the Developer was handed. One
    level, not none, because it *is* an order - the design's - and `delivery_account` reads `prefix`
    and `stopped_at` off it. An empty `story_ids` yields no level rather than an empty one.

    Tolerant of the ledger's types the way `DeliverySchedule.from_dict` is: anything that is not a
    list of strings reads as no stories, and nothing here raises.
    """
    order = (
        [sid for sid in story_ids if isinstance(sid, str)] if isinstance(story_ids, list) else []
    )
    return DeliverySchedule(
        order=order, waves=[order] if order else [], findings=[_NO_SCHEDULE_FINDING]
    )


def _story_verification(fan_out: Mapping[str, Any] | None) -> dict[str, dict[str, Any]] | None:
    """The fan-out record's per-story `verification`, `None` on a single-Developer run or a record
    without one."""
    if not isinstance(fan_out, Mapping):
        return None
    raw = fan_out.get("verification")
    if not isinstance(raw, Mapping):
        return None
    return {
        str(story): dict(record) for story, record in raw.items() if isinstance(record, Mapping)
    }


def _record_delivery(ledger: RunLedger, plan: TaskPlan) -> None:
    """Account the accepted plan against the recorded schedule, write the account, emit one event.

    The schedule is `ledger[DELIVERY_KEY]` when the key is present - read through
    `DeliverySchedule.from_dict`, which never raises and reads a malformed record as an empty schedule
    - and `_degraded_schedule` otherwise. The account goes under `ledger[DELIVERY_ACCOUNT_KEY]` as a
    dict, like `story_ids`, so `resume` restores it; `run_report` renders it and the benchmark harness
    reads it. The trace event carries the counts and the two order facts, with `unattributed_tasks` as
    a **count** - the ids are in the account, and the event is for the reader of `trace.jsonl` who
    wants the shape of the delivery in one line.

    Inside the gate's never-raise posture without a `try` of its own: `from_dict` and
    `delivery_account` never raise by contract, `as_dict` is `dataclasses.asdict` over plain values,
    and `append_trace` is the same call the exit event below makes.
    """
    if DELIVERY_KEY in ledger:
        schedule = DeliverySchedule.from_dict(ledger[DELIVERY_KEY])
    else:
        schedule = _degraded_schedule(ledger.get("story_ids"))
    account = delivery_account(plan, schedule)
    ledger[DELIVERY_ACCOUNT_KEY] = account.as_dict()
    append_trace(
        ledger,
        {
            "node": "task_gate",
            "phase": "delivery",
            "built": account.built,
            "partial": account.partial,
            "not_built": account.not_built,
            "tasks_done": account.tasks_done,
            "tasks_total": account.tasks_total,
            "prefix": account.prefix,
            "stopped_at": account.stopped_at,
            "deviations": account.deviations,
            "unattributed_tasks": len(account.unattributed_tasks),
        },
    )


def _record_assumed_deviations(ledger: RunLedger, plan: TaskPlan) -> None:
    """Count the identifiers the stashed design's stories assumed against the plan's deviations
    (`design_checks.assumed_deviations`): the record under `ledger[ASSUMED_DEVIATIONS_KEY]` and one
    `assumed_deviations` event. Zeros without a stashed design; never a refusal, never raises."""
    record = assumed_deviations(_stashed_design(ledger), plan.deviations)
    ledger[ASSUMED_DEVIATIONS_KEY] = record
    append_trace(ledger, {"node": "task_gate", "phase": ASSUMED_DEVIATIONS_KEY, **record})


#: What the `overlap` event says when the gate had no design to measure the plan against.
OVERLAP_SKIPPED_NO_DESIGN = (
    "no design stashed under ledger['design']: task_story overlap not measured"
)


def _stashed_design(ledger: RunLedger) -> Design | None:
    """The buildable design `design_gate` stashed under `ledger[DESIGN_KEY]`, or None. Never raises.

    The stash is `model_dump(mode="json")` — a dict — and is read back with `model_validate`; a run
    without the key, or whose stash does not parse, has no design to measure against.
    """
    stashed = ledger.get(DESIGN_KEY)
    if stashed is None:
        return None
    try:
        return Design.model_validate(stashed)
    except Exception:  # noqa: BLE001 - an unmeasured plan is the worst outcome, never a lost run
        return None


def note_task_story_overlap(ledger: RunLedger, plan: TaskPlan, design: Design | None) -> None:
    """Measure the tasks' step identifiers and length against their stories, record one event, stash the
    report.

    `req_gate.note_verbosity`'s twin, right after it in the gate: **one event per accept** —
    `{"node": "task_gate", "phase": "overlap", "kind": "task_story", "matched", "total", "share",
    "ratio"}` — and the report (per story included, as plain dicts) **appended** to `ledger["overlap"]`
    after `design_gate`'s, where `terminal._overlap_lines` reads both; a stash of some other shape is
    replaced, not grown. Without a design there is nothing to measure against: the event is still written,
    with `"skipped"` naming the reason and the empty figures, and nothing is stashed — an event that says
    *not measured* is a different fact from a report that says *no overlap*.

    `task_story_overlap` never raises, so neither does this: a failure to write the trace is a broken
    run directory, not a fact about the artifact (`note_verbosity`'s rule).
    """
    event: dict[str, Any] = {"node": "task_gate", "phase": OVERLAP, "kind": "task_story"}
    if design is None:
        event.update(
            {
                "matched": 0,
                "total": 0,
                "share": None,
                "ratio": None,
                "skipped": OVERLAP_SKIPPED_NO_DESIGN,
            }
        )
        append_trace(ledger, event)
        return
    report = task_story_overlap(design, plan)
    previous = ledger.get(OVERLAP_KEY)
    stashed = list(previous) if isinstance(previous, list) else []
    ledger[OVERLAP_KEY] = stashed + [report.as_dict()]
    event.update(
        {
            "matched": report.matched,
            "total": report.total,
            "share": report.share,
            "ratio": report.ratio,
        }
    )
    append_trace(ledger, event)


CONVENTIONS_SKIPPED_NO_DESIGN = (
    "no design stashed under ledger['design']: conventions not checked against the plan"
)


#: The largest produced file the conventions check reads: a generated bundle is not evidence.
PRODUCED_FILE_MAX_BYTES = 1_000_000


def _workspace_reader(ledger: RunLedger) -> Callable[[str], str | None]:
    """`path -> text` over the run's workspace for `conventions.produced_by_story`: `None` for a path
    outside it, a missing or oversize file, or one that is not text. Never raises."""
    workspace = str(ledger.get("workspace") or "")

    def read(relative: str) -> str | None:
        if not workspace or not relative.strip():
            return None
        try:
            root = Path(workspace).resolve()
            path = (root / relative.strip()).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                return None
            if path.stat().st_size > PRODUCED_FILE_MAX_BYTES:
                return None
            return path.read_text(encoding="utf-8", errors="replace")
        except OSError, ValueError:
            return None

    return read


def note_plan_conventions(ledger: RunLedger, plan: TaskPlan, design: Design | None) -> None:
    """One `conventions` event for the merged plan: `{"node": "task_gate",
    "phase": "conventions", "role": "developer", "stories": {<id>: {"unplanned": [...], "unused":
    [...]}}, "findings", "finding_kinds"}`, the same dict stashed under `ledger["conventions"]["plan"]`
    beside the design gate's report. Without a design the event says `skipped` and nothing is stashed
    (`note_task_story_overlap`'s rule). `plan_conventions` never raises."""
    event: dict[str, Any] = {"node": "task_gate", "phase": CONVENTIONS, "role": "developer"}
    if design is None:
        event.update({"stories": {}, "findings": [], "finding_kinds": {}})
        event["skipped"] = CONVENTIONS_SKIPPED_NO_DESIGN
        append_trace(ledger, event)
        return
    # What the children produced - the plan's implementation files as they stand
    # in the workspace - is read first; a plan-only run or an unreadable workspace reads the titles.
    produced = produced_by_story(design, plan, _workspace_reader(ledger))
    by_story = plan_conventions(design, plan, produced or None)
    findings = [f for fs in by_story.values() for f in fs]
    record: dict[str, Any] = {
        "produced_files": len({t for texts in produced.values() for t in texts}),
        "stories": {
            sid: {
                "unplanned": [f.convention for f in fs if f.kind == CONVENTION_UNPLANNED],
                "unused": [f.convention for f in fs if f.kind == CONVENTION_UNUSED],
            }
            for sid, fs in by_story.items()
        },
        "findings": [f.as_dict() for f in findings],
        "finding_kinds": dict(Counter(f.kind for f in findings)),
    }
    stashed = ledger.get(CONVENTIONS)
    ledger[CONVENTIONS] = {**(stashed if isinstance(stashed, dict) else {}), "plan": record}
    event.update(record)
    append_trace(ledger, event)


def note_plan_shape(ledger: RunLedger, plan: TaskPlan, settings: Settings) -> None:
    """One `shape` event for the accepted plan:
    `{"node": "task_gate", "phase": "shape", "task_findings"}`, the tasks counted per story
    by each task's first `story_ids` entry against the P0 ids `design_gate` stashed under
    `ledger["shape"]`, merged into that stash. Never a refusal, never raises."""
    stashed = ledger.get(SHAPE)
    shape = dict(stashed) if isinstance(stashed, dict) else {}
    p0_ids = [str(i) for i in shape.get("p0_ids") or []]
    counts: Counter[str] = Counter(t.story_ids[0] for t in plan.tasks if t.story_ids)
    findings = plan_shape(dict(counts), p0_ids, settings.shape_thresholds)
    append_trace(ledger, {"node": "task_gate", "phase": SHAPE, "task_findings": findings})
    ledger[SHAPE] = shape | {"task_findings": findings}
    # The children have built by now - reported, never re-asked.
    for finding in findings:
        kind, _, text = finding.partition(": ")
        note_standing(ledger, "task_gate", kind, text or finding)


def _design_on_disk(ledger: RunLedger) -> Design | None:
    """The buildable design `design_gate` wrote as `design.json`, or None. Never raises.

    The task files (`design_tasks/<id>.md`) are rendered from the story, and the story is not in this
    gate's payload — the Developer's plan is. `design.json` is the recorded artifact, in the run directory
    `write_artifact` writes to; a missing or unreadable file means the task files keep their last
    rendering and only `DESIGN_BACKLOG.md` moves.
    """
    try:
        return Design.model_validate_json(
            (Path(ledger["run_dir"]) / "design.json").read_text(encoding="utf-8")
        )
    except Exception:  # noqa: BLE001 - a stale task file is the worst outcome, never a lost run
        return None


def _fill_design_backlog(ledger: RunLedger, plan: TaskPlan) -> None:
    """The single-Developer path's statuses, from the delivery account. Never raises.

    With no fan-out there is no dispatcher to move the rows, so the same document exists on both paths
    only if this gate writes it — from `ledger[DELIVERY_ACCOUNT_KEY]`, which `_record_delivery` has just
    written from the same plan: built → `done`; partial → `started`, the comment beginning `partial`;
    not built → `not-built`, the comment carrying the
    Developer's own `unfinished` reason. Every row's
    log gains one dated line, `DESIGN_BACKLOG.md` and the task files are re-rendered, the rows go back on
    the ledger, and one `task_gate`/`design_backlog` event carries the counts. A failure anywhere in it is
    the same event with an `error` — reported, never a halt, because nothing here is a fact about the
    plan; the plan was accepted before this was called.
    """
    raw = ledger.get(DESIGN_BACKLOG_KEY)
    if not isinstance(raw, Mapping):
        return
    try:
        backlog = DesignBacklog.from_dict(raw)
        account = ledger.get(DELIVERY_ACCOUNT_KEY)
        verdicts = account.get("stories") if isinstance(account, Mapping) else None
        for verdict in verdicts if isinstance(verdicts, list) else []:
            if not isinstance(verdict, Mapping):
                continue
            sid = str(verdict.get("story_id", ""))
            if not backlog.has(sid):
                continue
            ticked = f"{verdict.get('tasks_done', 0)}/{verdict.get('tasks_total', 0)} tasks ticked"
            reason = str(verdict.get("reason") or "").strip()
            kind = verdict.get("verdict")
            if kind == BUILT:
                status, note, comment = ROW_DONE, f"built: {ticked}", ticked
            elif kind == PARTIAL:
                status = ROW_STARTED
                note = f"partial: {ticked}" + (f" — {reason}" if reason else "")
                comment = note
            else:
                # The account's `not built` is the row's `not-built`, not `not-started`: the child
                # ran and built nothing.
                status = ROW_NOT_BUILT
                note = "not built: " + (reason or "no task of this story is ticked")
                comment = note
            backlog = set_status(backlog, sid, status, note=note, comment=comment)
        ledger[DESIGN_BACKLOG_KEY] = backlog.as_dict()
        write_artifact(
            ledger, DESIGN_BACKLOG_DOCUMENT, render_design_backlog(backlog, run_id=ledger["run_id"])
        )
        design = _design_on_disk(ledger)
        if design is not None:
            impacts = design.blast_radius.impacts
            for story in design.stories:
                if backlog.has(story.id):
                    write_artifact(
                        ledger,
                        task_document(story.id),
                        render_design_task(backlog, story, impacts, stories=design.stories),
                    )
        counts = {
            status: sum(1 for row in backlog.rows if row.status == status)
            for status in (ROW_NOT_STARTED, ROW_STARTED, ROW_DONE, ROW_NOT_BUILT, "error")
        }
        append_trace(
            ledger,
            {
                "node": "task_gate",
                "phase": "design_backlog",
                "not_started": counts[ROW_NOT_STARTED],
                "started": counts[ROW_STARTED],
                "done": counts[ROW_DONE],
                "not_built": counts[ROW_NOT_BUILT],
                "error": counts["error"],
                "task_files": design is not None,
            },
        )
    except Exception as exc:  # noqa: BLE001 - see the docstring: reported, never a halt
        append_trace(
            ledger,
            {
                "node": "task_gate",
                "phase": "design_backlog",
                "error": f"{type(exc).__name__}: {exc}",
            },
        )


def _record_plan_reach(ledger: RunLedger, plan: TaskPlan) -> None:
    if not isinstance(ledger.get(PREFETCH_KEY), dict):
        return
    named: set[str] = {impact.service for impact in plan.blast_radius.impacts}
    design = _stashed_design(ledger)
    if design is not None:
        cited = {sid for task in plan.tasks for sid in task.story_ids}
        # The stories' surfaces as the workspace reads them (`write_surface`).
        surfaces = workspace_design_surfaces(
            design, str(ledger.get("workspace") or ""), ledger.get(SCOPE_KEY)
        )
        for surface, stories in surfaces.items():
            if not cited or stories & cited:
                named.add(surface)
    reach = reach_record(
        ledger.get(PREFETCH_KEY),
        named,
        plan.blast_radius.summary,
        plan.blast_radius.changed,
        consumers=ledger.get(CONSUMERS_KEY),
        artifact="plan",
        # What the Architect dismissed at design stays dismissed for the plan.
        dismissed_at_design=design_dismissals(ledger),
    )
    append_trace(ledger, reach_event("developer", reach))
    stashed = ledger.get(REACH_KEY)
    ledger[REACH_KEY] = {
        **(stashed if isinstance(stashed, dict) else {}),
        "developer": reach.as_dict(),
    }


def build_task_gate(ledger: RunLedger, settings: Settings) -> FunctionNode:
    """The `task_gate` node: validate the Developer's plan, record it, and route the run's end."""

    def gate(task: str, invocation_state: dict[str, Any]) -> Any:
        plan: TaskPlan | None = None
        # Read before anything else and never raising, so the *cause* is available to the refusal below
        # before any of this gate's own checks can report a symptom. `None` on every run with one
        # Developer, which is every run with `fan_out_developers` off.
        fan_out = fan_out_record(task)
        partial: list[str] | None = None
        try:
            # **`is not True`, not `is False`.** A record that cannot say it completed must not be read
            # as one that did: absent, `null` and the string `"false"` are all a dispatcher whose answer
            # this gate could not establish, and the cautious direction on a run that has already
            # run is to put it in front of a human. Every payload `DevPool` emits sets this key.
            if fan_out is not None and fan_out.get(FAN_OUT_COMPLETE) is not True:
                # Bound before the raise so `_keep_the_rejected_plan` preserves the surviving stories'
                # merged plan; see `_plan_if_any`.
                plan = _plan_if_any(task)
                partial = scored_partial(fan_out, ledger, plan_present=plan is not None)
            if (
                partial is None
                and fan_out is not None
                and fan_out.get(FAN_OUT_COMPLETE) is not True
            ):
                raise _Refusal(
                    PARTIAL_FAN_OUT,
                    _partial_fan_out_detail(
                        fan_out,
                        implementing=settings.implement_code,
                        # What the handler below is about to do, so the document describes it rather than
                        # asserting a file that may not be there.
                        plan_kept=plan is not None,
                    ),
                )
            plan = parse_task_plan(task)
            # `excused` only on an accepted partial, so every other call is the three-argument one.
            excused = (
                {"excused": _excused_requirements(_stashed_design(ledger), partial)}
                if partial
                else {}
            )
            validate_task_traceability(
                plan, list(ledger["requirement_ids"]), list(ledger["story_ids"]), **excused
            )
            # The delivery contract's one gate-side rule. A `TaskTraceError` like the
            # three above, so it leaves by the same `except ValueError` below.
            validate_unfinished_stories(plan, list(ledger["story_ids"]))
            findings = _implementation_findings(ledger, settings, plan)
        except _Refusal as refusal:
            _keep_the_rejected_plan(ledger, plan)
            return _refuse(ledger, refusal.reason, refusal.detail)
        except ValueError as exc:
            _keep_the_rejected_plan(ledger, plan)
            # pydantic's ValidationError is a ValueError, so this one clause covers "no plan in the
            # payload", "the plan does not validate" and every `TaskTraceError` — three ways of
            # saying the Developer's artifact cannot be accepted. Quoting the exception is what makes
            # the detail actionable: the human is told which task cited which unknown id.
            return _refuse(
                ledger,
                TASKS_REJECTED,
                "`task_gate` could not accept the Developer's task plan.\n\n"
                f"```\n{type(exc).__name__}: {exc}\n```\n\n"
                "`tasks.md` is the run's deliverable and the only description of what the run set "
                "out to do, so a plan that cannot be read, cannot be validated, or cannot be traced "
                "to the requirements is a decision for a human rather than something to work around.",
            )

        if partial:
            _record_partial(ledger, partial)
        write_artifact(ledger, "tasks.json", plan.model_dump_json(indent=2))
        # Both roots: the run's working record *and* the artifacts directory, where the completed
        # document is saved. The second copy degrades to a
        # trace note rather than raising; see `ledger.write_spec_artifact`.
        # Rendered from the fields: the boxes are `Task.done`, the Developer's `markdown`
        # is the Overview — on a fan-out that is `dev_pool._merge_markdown`'s composed document, carried
        # as it came. `render_tasks` never raises on a validated plan. The oversize note precedes the
        # exit event, which stays the last thing this gate records (see `_record_delivery`).
        # The per-story verification from the fan-out record, when the Developers fanned out;
        # the plan's own `verification` renders either way.
        write_spec_artifact(
            ledger,
            "tasks.md",
            render_tasks(plan, story_verification=_story_verification(fan_out)),
        )
        note_overview_oversize(ledger, "task_gate", plan.markdown)
        # The per-field budgets, beside the
        # Overview finding and on the same terms: one event, before the exit event, and never a reason
        # to refuse a plan that traces. On a fan-out this is the merged plan's tasks, which is the
        # artifact `tasks.md` is rendered from.
        note_verbosity(ledger, "task_gate", plan)
        # The task-vs-story overlap, on the verbosity
        # measurement's terms and right after it: one event on every accept, the report on the ledger
        # for `status.md`, never a reason to refuse. Against the design `design_gate` stashed.
        note_task_story_overlap(ledger, plan, _stashed_design(ledger))
        # The shared conventions against the plan: per story, the owned ones no task names (`convention_unplanned`)
        # and the consumed ones (`convention_unused`); one event, the stash, never a refusal.
        note_plan_conventions(ledger, plan, _stashed_design(ledger))
        #: The tasks per story against the shape thresholds; findings only.
        note_plan_shape(ledger, plan, settings)
        ledger["task_ids"] = [task_item.id for task_item in plan.tasks]
        # Empty when nothing failed, and written either way: `run_report` and `escalate` both read
        # this key, and a key that is absent on the happy path makes both of them guess.
        ledger["unverified"] = dict(findings)
        # Never fatal. A role that mislabelled where its guidance came from has still very likely
        # written a good document, and the guidance rules report where the traceability rules halt —
        # see `grounding.guidance`. The findings ride along in this gate's trace event.
        guidance = record_guidance(ledger, "developer", plan.guidance)
        # Same rule, one artifact later: the Developer's blast-radius record is written beside its
        # guidance record, and the one gap code can see across the two artifacts - an impact the
        # architect recorded that this plan neither names nor repairs through the story assigned to it
        # - rides along as a finding. Reported, never a halt: see `grounding.blast_radius`.
        blast_radius_findings = record_blast_radius(
            ledger,
            "developer",
            plan.blast_radius,
            findings=unrepaired_design_impacts(stashed_design_impacts(ledger), plan),
        )
        # The reach check on the merged plan: the same pages and consumers as the design gate's, against the plan's
        # impacts and the surfaces of the stories its tasks cite. One `reach` event, role `developer`;
        # findings, never a refusal; nothing on a run without the pre-fetch record.
        _record_plan_reach(ledger, plan)
        # The delivery account: what this plan delivered against the schedule the
        # Developer was handed. Written before the exit event so that event stays the last thing this
        # gate records, and never a refusal - a partial delivery is reported, not halted.
        _record_delivery(ledger, plan)
        _record_assumed_deviations(ledger, plan)
        if fan_out is None:
            _fill_design_backlog(ledger, plan)
        append_trace(
            ledger,
            {
                "node": "task_gate",
                "phase": "exit",
                # The row source for the traceability matrix, which is computed from this event and
                # nothing else. Every field it renders is here, so no consumer has to re-read
                # `tasks.json` — or narrate a matrix from a model's prose.
                "tasks": [
                    {
                        "id": task_item.id,
                        "title": task_item.title,
                        "requirement_ids": task_item.requirement_ids,
                        "story_ids": task_item.story_ids,
                        "done": task_item.done,
                        "optional": task_item.optional,
                    }
                    for task_item in plan.tasks
                ],
                "implemented": plan.implemented,
                "implementation": (
                    plan.implementation.model_dump() if plan.implementation is not None else None
                ),
                # The Developers' own verification: the aggregate on a fan-out, the one plan's
                # otherwise. `nodes/test_preflight.declared_repairs` reads its `repaired` beside
                # `implementation.repaired_tests`; `status.md` reads it when there is no fan-out record.
                "verification": plan.verification.model_dump(mode="json"),
                "unverified": dict(findings),
                "guidance_findings": guidance,
                "blast_radius_findings": blast_radius_findings,
                # The Developer's two delivery lists, as dumped. They ride on this event
                # rather than in the account because `run_report` already reads it through `_joins`,
                # and a key on an existing event is checked against no consumer; the per-story
                # verdicts are in `ledger["delivery_account"]`.
                "unfinished": [entry.model_dump() for entry in plan.unfinished],
                "deviations": [entry.model_dump() for entry in plan.deviations],
            },
        )
        # What the next node and the run report both read. Task ids rather than whole tasks: the
        # next node needs to know what was planned and the report joins on the trace event above,
        # so a second full copy of the plan in the payload could only drift from it.
        return {
            "tasks": list(ledger["task_ids"]),
            "implemented": plan.implemented,
            "test_command": plan.implementation.test_command if plan.implementation else None,
            "unverified": dict(findings),
        }

    return FunctionNode(gate, name="task_gate")


#: Where a refused plan is kept. Deliberately **not** `tasks.md` or `tasks.json`: those two names are
#: the run's deliverable, and a rejected plan written under them would read as one.
REJECTED_PLAN_ARTIFACT = "tasks.rejected.json"


def _keep_the_rejected_plan(ledger: RunLedger, plan: TaskPlan | None) -> None:
    """Preserve a refused plan **and its grounding and blast-radius reports**, so a human can see what
    was refused.

    Never raises.

    The accept path is what writes `tasks.json`, and a refused run never reaches it: without this the
    Developer's whole task list would exist only inside the exception message, and a human opening
    the run could read *that* the plan was rejected and never *what* was rejected.

    `plan is None` when the payload could not be parsed into a `TaskPlan` at all - there is then no
    artifact to keep, and the refusal detail already quotes the payload's head.

    Never raises, for the reason every observational write here does not: this runs on a path where the
    run is already ending, and a failure to preserve evidence must not replace the reason the run
    stopped.
    """
    if plan is None:
        return
    try:
        write_artifact(ledger, REJECTED_PLAN_ARTIFACT, plan.model_dump_json(indent=2))
        # **Recorded on this path too, not only on the accept path.** The Developer's Lorekeeper
        # guidance search happened whatever became of its plan, and it is the one record of whether
        # the run was grounded in the organisation's conventions — the whole point of the guidance
        # step. Lost with the plan, `status.md`'s Guidance table would show the developer row as
        # `**not recorded**`, which reads as "it never searched".
        record_guidance(ledger, "developer", plan.guidance)
        # And the blast-radius record, for the same reason: the Developer traced the
        # change whatever became of its plan, and `status.md`'s Blast radius row reading
        # `**not recorded**` would say it never did.
        record_blast_radius(
            ledger,
            "developer",
            plan.blast_radius,
            findings=unrepaired_design_impacts(stashed_design_impacts(ledger), plan),
        )
    except Exception as exc:  # noqa: BLE001 - observational; the halt reason matters more
        append_trace(
            ledger,
            {
                "node": "task_gate",
                "phase": "failed",
                "what": f"keeping the rejected plan as {REJECTED_PLAN_ARTIFACT}",
                "why": f"{type(exc).__name__}: {exc}",
            },
        )


def _record_partial(ledger: RunLedger, missing: list[str]) -> None:
    """The `task_gate`/`partial` event of an accepted scored partial."""
    landing = set(partial_landing_stories(ledger))
    budget = [sid for sid in missing if sid not in landing]
    parts = []
    if budget:
        parts.append(f"{', '.join(budget)} not run: budget")
    if landing & set(missing):
        parts.append(f"{', '.join(sid for sid in missing if sid in landing)} did not land")
    append_trace(
        ledger,
        {
            "node": "task_gate",
            "phase": "partial",
            "stories": list(missing),
            "finding": f"partial: {'; '.join(parts)}; the landed stories were accepted",
        },
    )


def _refuse(ledger: RunLedger, reason: str, detail: str) -> dict[str, str]:
    """Record a refusal and return the payload `tasks_rejected` routes to `escalate`.

    `phase` is `"refused"`, not `"exit"`: the exit event is the traceability matrix's row source and
    has a fixed shape, and a second event under the same name carrying none of those keys would leave
    every consumer testing which kind of `task_gate` event it was holding.
    """
    append_trace(
        ledger, {"node": "task_gate", "phase": "refused", "reason": reason, "detail": detail}
    )
    return {HALT_REASON_KEY: reason, "detail": detail}


def _is_gate_payload(data: dict[str, Any]) -> bool:
    """Either shape this gate returns: a refusal, or an accepted plan."""
    return HALT_REASON_KEY in data or "tasks" in data


def _halt_reason(state: Any) -> str | None:
    """The reason this gate refused with, or None when it accepted the plan. Never raises.

    Reads **this node's own payload** rather than the ledger, so the two exits are decided by the
    same value `escalate` will describe, and an unreadable payload counts as refused: a run whose
    last gate cannot be read must reach a human, not the next node. Every halt is the same edge
    (`tasks_rejected`) — `escalate` tells the three reasons apart by the key this returns, so the routing
    needs one bit and the human still gets the specific one.
    """
    try:
        text = latest_payload(state, "task_gate")
    except KeyError, AttributeError, ValueError:
        return TASKS_REJECTED
    data = extract_json_object(text, _is_gate_payload)
    if data is None:
        return TASKS_REJECTED
    reason = data.get(HALT_REASON_KEY)
    return str(reason) if reason else None


def tasks_ready(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    return _halt_reason(state) is None


def tasks_rejected(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    """The exact negation of `tasks_ready`, so the gate's two exits cannot both fire or both fail."""
    return _halt_reason(state) is not None

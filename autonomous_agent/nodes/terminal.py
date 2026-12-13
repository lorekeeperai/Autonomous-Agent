"""The two ways a run ends: escalation to a human, or a status report.

Both artifacts are written by deterministic nodes. The traceability matrix in particular is
computed from the trace log — a matrix an agent narrates is a claim, not a record.

**Each role runs exactly once**, so there is no review loop for either artifact to report on:
`status.md` describes a single pass — three documents, the guidance each was written under, one row
per task, and the workspace diff when the run was configured to implement code.

`run_report` also **annotates fulfilment back into `requirements.md`**, so a reader of
the deliverable sees what was filled against each requirement instead of cross-referencing the matrix
here. It is the same join, computed the same way and resolved the same way — see
`annotate_requirements_document` — and it never claims more than the record supports: a ticked task is
the Developer's self-report, and a plan-only run's requirements are `planned, not implemented`.

`status.md`'s build line reports **eight** states. Six of them are readings of a report an
Executer wrote about a build it ran: `build_ok` alone cannot tell "the build failed" from "there was
nothing here to build", nor, inside a failure, "the code did not compile" from "the build command
exited non-zero after compiling". The seventh is the case where there is **no** such report: a
failure inside the Executer is not fatal to the run, and `nodes/integration.py` writes a report saying
the stage did not finish. The eighth is the case where the report is there and its exit status is not
readable — `{"build_ok": "false"}` is not `ok`. See `_build_state`; the four fields it reads are
`contracts.IntegrationReport.build_ok`, `.workspace_present`, `.compiled` and `.did_not_finish` — the
first three all matched against `True`/`False` by identity and all three the Executer's self-report,
the fourth the one field the pipeline writes itself, and read **first** because when it is set none of
the others is a statement about a build. Every one of the eight states carries a note. **No state's
header names a *cause***: no field in the report establishes one.

The reason a halt names is supplied by the gate that decided to halt, as `halt_reason` in its
refusal payload, rather than re-derived here from the payload's shape; see `build_escalate`.

**`HALT.md` has five writers, and only one of them is a node** — `escalate` for a routed refusal,
`write_pipeline_halt` for an exception no node could route, `write_cancellation_halt` for a run its
caller stopped, `write_incomplete_halt` for a graph that reported a non-completed status without
raising, and `write_never_ran_halt` for a graph that reported `COMPLETED` having never run a node it
was built with. The last three consult the
product's exactly-one check, `terminal_artifact_written`: any of them can land at any instant, including
after a terminal node has already written, and overwriting a document is worse than the hole being closed
— a replaced `status.md` loses a finished run's whole report, and a replaced routed `HALT.md` loses the
gate's own explanation.

**That check is only half of the property, because it is consulted by no `status.md` writer — and the
other half is `supersede_earlier_halt`.** A run that is cancelled, resumed and then completes would
otherwise hold both documents. A completing `run_report` supersedes an earlier
attempt's halt for the four run-level reasons a completion falsifies, and leaves a gate's routed verdict
alone; the enumeration is `SUPERSEDED_BY_COMPLETION` / `KEPT_THROUGH_COMPLETION` and it is data rather
than prose so every reason is in exactly one of the two. Nothing is deleted: the
document is *moved*, `status.md` names it and the reason it halted with, and `trace.jsonl` carries the
move.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal, NamedTuple

# Top level rather than deferred: `nodes.base` below imports from `strands` at *its* top level, so this
# module already pays for the SDK at import time and a lazy import would only hide where the dependency
# is. Read for `Status.COMPLETED.value` and `Status.FAILED.value` — the two status *names* — so nothing
# here hardcodes the SDK's spelling of them; see `graph_outcome`.
from strands.multiagent.base import Status

# `truncate` only, and it is the *marker* that is being shared rather than the limit — see
# `_MALFORMED_TASK_CHARS`. No cycle: `activity` imports `config`, `grounding.lorekeeper` and `ledger` and
# nothing from `nodes/`, and this module already imports `nodes/integration.py`, which imports `activity`,
# so the dependency is paid for at import time either way.
from autonomous_agent.activity import (
    PHASE_RELOCATED,
    TRACE_NODE_GUARDRAIL,
    truncate,
    usage_by_role,
)
from autonomous_agent.config import role_family
from autonomous_agent.contracts import resolve_requirement_id

# The trace phase the three gates record their per-field budget findings under.
# `autonomous_agent/verbosity.py` imports `contracts` and nothing
# from here, so this is not a cycle; the module is imported for the word rather than for the
# measurement, which is the gates' to make.
from autonomous_agent.conventions import CONVENTIONS
from autonomous_agent.grounding.blast_radius import BLAST_RADIUS_NODE
from autonomous_agent.grounding.guidance import ROLE_GUIDANCE
from autonomous_agent.grounding.reach import REACH_PHASE, reach_line

# The constants only: the key the engine stores its dispatch records under, the three job statuses,
# the family a record without a `role` key belongs to (the Architect's), and the notes budget the
# `**Over budget:**` line quotes. `_research_section` reads the `as_dict()` dicts and never the
# dataclasses, so a record the ledger persisted and one the engine just wrote render the same;
# `grounding/research.py` imports `config` and `contracts` and nothing from `nodes/`, so this is not a
# cycle.
from autonomous_agent.grounding.research import (
    FROM_TRACE,
    JOB_DONE,
    JOB_FAILED,
    JOB_NOT_STARTED,
    NOTES_BUDGET_TOKENS,
    OVERLAP_COUNTS,
    OVERLAP_FIELDS,
    RESEARCH_FAMILY,
    RESEARCH_KEY,
    UNRECORDED,
    records_from_trace,
)
from autonomous_agent.ledger import (
    RunLedger,
    append_trace,
    read_trace,
    write_artifact,
    write_spec_artifact,
)
from autonomous_agent.nodes.base import FunctionNode, extract_json_object

# The delivery account's ledger key and the three verdict words, imported rather than spelled: the
# account is written by `task_gate` under `nodes/delivery.py`'s name and rendered here, and a literal
# drifting from either would not fail — it would render **not recorded** about a run that recorded.
# `nodes/delivery.py` imports nothing from this package, so this is not a cycle.
from autonomous_agent.nodes.delivery import (
    BUILT,
    DELIVERY_ACCOUNT_KEY,
    DEPENDENCIES_KEY,
    NOT_BUILT,
    PARTIAL,
    DependencyBacking,
    dependencies_line,
)
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DESIGN_TASKS_DIR,
    DesignBacklog,
)
from autonomous_agent.nodes.design_backlog import (
    ERROR as BACKLOG_ERROR,
)
from autonomous_agent.nodes.design_backlog import (
    NOT_BUILT as BACKLOG_NOT_BUILT,
)
from autonomous_agent.nodes.design_backlog import (
    STATUSES as BACKLOG_STATUSES,
)
from autonomous_agent.nodes.design_checks import ASSUMED_DEVIATIONS_KEY, assumed_identifiers_line
from autonomous_agent.nodes.diff import DIFF_UNAVAILABLE, DiffRendering, write_diff_artifact

# The node id, imported rather than spelled, and it is `nodes/integration.py`'s fourth reader for the reason
# that constant exists: `_incomplete_detail` branches on whether the build stage is in the graph's
# `execution_order`, so a literal drifting from the id `graph.py` registers would not fail — it would
# quietly go back to asserting "no build" about a run that built. `nodes/integration.py` imports `activity`,
# `contracts`, `ledger` and `nodes/base` and nothing from here, so this is not a cycle.
from autonomous_agent.nodes.integration import INTEGRATION_NODE, PARTIAL_KEY
from autonomous_agent.nodes.left_out import (
    LEFT_OUT_KEY,
    SCOPE_LEFT_OUT_KINDS,
    SCOPE_NOT_ASKED,
    SCOPE_NOT_NEEDED,
    SCOPE_OPEN,
    UNANSWERED_KEY,
)
from autonomous_agent.nodes.reach_reask import REACH_OPEN
from autonomous_agent.nodes.render import TEST_MARK, files_once, sibling_failures_by_story
from autonomous_agent.nodes.scope import PHASE_SCOPE, SCOPE_KEY
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    FAILING_NEW_KEY,
    NO_BASELINE_KEY,
    NO_BASELINE_REPOSITORIES_KEY,
    NON_COMPILING_FROM_BASELINE,
    NON_COMPILING_FROM_KEY,
    NON_COMPILING_KEY,
    OUTCOME_FAILED,
    REPORTED_UNITS_KEY,
    TEST_REPAIRS_KEY,
    Baseline,
    _task_gate_exit,
    counted_modules,
    declared_repairs,
    leading_test_id,
    not_measured_line,
    preflight_outcome,
    report_presence,
)
from autonomous_agent.overlap import OVERLAP
from autonomous_agent.pricing import card_for, cost_usd
from autonomous_agent.shape import SHAPE
from autonomous_agent.standing import standing_findings
from autonomous_agent.verbosity import VERBOSITY

BLOCKED_REQUIREMENTS = "blocked_requirements"
MALFORMED_PAYLOAD = "malformed_payload"
DESIGN_REJECTED = "design_rejected"
TASKS_REJECTED = "tasks_rejected"
NOTHING_IMPLEMENTED = "nothing_implemented"
PIPELINE_ERROR = "pipeline_error"
#: The **caller** stopping the run: an `asyncio.wait_for` around the invocation (which is
#: how `autonomous_agent/harness/abx_harness.py` bounds an arm-X trial), an operator's first Ctrl-C — which arrives as
#: `CancelledError` and not `KeyboardInterrupt`, per `asyncio/runners.py::Runner._on_sigint` — or a
#: supervisor cancelling the task. It is nobody's *decision*: the reasons above `PIPELINE_ERROR` are
#: a gate's verdict, and `PIPELINE_ERROR` is an exception no gate could route.
#:
#: Kept apart from `PIPELINE_ERROR`: `write_pipeline_halt`'s prose calls what it reports "a defect in
#: the pipeline or an infrastructure failure" and "unhandled", and a cancelled run is none of those.
RUN_CANCELLED = "run_cancelled"
#: The graph handed back a `GraphResult` whose `status` is not `COMPLETED` **without raising
#: anything**: `GraphState.should_continue` fails (an execution timeout, for one), `_execute_graph`
#: sets `Status.FAILED` and returns, and no exception is raised. Without a halt the run directory
#: would hold neither `status.md` nor `HALT.md` while the caller returned normally.
#:
#: Kept apart from `PIPELINE_ERROR` and `RUN_CANCELLED`: nothing was unhandled (there was no
#: exception), nothing is a defect in the pipeline or an infrastructure failure (the graph did what
#: it was configured to do), and nobody cancelled anything (`cli._drive_or_halt` checks that *first*
#: so a cancellation keeps its own reason). What this reason claims is only what the object says: the
#: graph reported that it had not completed. **It does not name a cause**, because the `GraphResult`
#: carries none — see `graph_outcome`.
GRAPH_NOT_COMPLETED = "graph_not_completed"
#: The graph handed back a result whose status **is** `COMPLETED` and raised nothing, having never
#: run a node it was built with — so the run took a route through its own topology that no
#: combination of that topology's edges permits. The known mechanism: a node whose body raises
#: `asyncio.CancelledError` is absorbed by the SDK (`Graph._stream_node_to_queue` catches only
#: `Exception`, and `_execute_nodes_parallel`'s `finally` ends on
#: `asyncio.gather(*tasks, return_exceptions=True)`), the node vanishes from `execution_order`, and
#: `_find_newly_ready_nodes` runs its successors anyway. `asyncio.current_task().cancelling()` is 0
#: then, so `cli`'s absorbed-cancellation check cannot see it.
#:
#: **What the reason claims is only the observation**: a node the graph was built with never ran. It
#: does **not** name a cause: `_never_ran_detail` states the mechanism as the known one and marks the
#: step from it to a diagnosis as an inference.
#:
#: Kept apart from `GRAPH_NOT_COMPLETED`: the graph did not report a non-completed status. It reported
#: `COMPLETED`. The two halts are read off different facts (a status the object carries against a
#: route the object's own topology forbids), and `cli._drive_or_halt` checks the status **first** so
#: a run that is both keeps the stronger of the two — see there for the whole ordering.
NODE_NEVER_RAN = "node_never_ran"
#: A gate's own decision. `task_gate` refuses a `nodes/dev_pool.DevPool` payload whose fan-out
#: record says the dispatcher did not deliver every story it assigned — a child that failed, a child that
#: returned no plan, or a merge that could not produce one.
#:
#: Without it a run can report success having lost a story: with one child failing,
#: `merge_task_plans` produces a valid plan for the surviving stories, and
#: `validate_task_traceability` checks story coverage in **one direction only** — every cited story
#: must be known, not every known story cited. A partly-written workspace is not a deliverable, so
#: the run halts.
#:
#: Kept apart from `TASKS_REJECTED`: the plan this refuses is not one that failed to parse, failed to
#: validate or failed to trace. It is a **correct** plan for fewer stories than the run was asked for.
#: The two also differ in what a human does next: `tasks_rejected` is a plan to look at, this is a
#: story to re-run.
#:
#: Kept apart from `NOTHING_IMPLEMENTED`: that reason means every path the plan *claimed* failed to
#: check out against the workspace, which is a claim about work that was reported. This one fires
#: before any implementation is examined, about work that was never reported at all — and it fires
#: on a plan-only run too, where there is no workspace to check anything against.
#:
#: It covers the all-children-failed shape as well as the partial one: that payload carries no
#: `tasks` key at any depth, so it would otherwise leave by `parse_task_plan`'s "no TaskPlan found"
#: door and reach a human as `tasks_rejected`. Both shapes
#: are a dispatcher reporting it did not deliver its assignment, and `_partial_fan_out_detail` tells them
#: apart in the prose a human reads rather than in the reason a human greps.
PARTIAL_FAN_OUT = "partial_fan_out"

#: The key a deterministic gate puts its chosen reason under, in the refusal payload it returns
#: instead of raising. Named here rather than spelled at each gate, because `escalate` reads it and
#: four gates write it: a typo on either side would silently degrade a precise halt into
#: `MALFORMED_PAYLOAD`, which is the one outcome that tells a human nothing.
HALT_REASON_KEY = "halt_reason"

# Every artifact HALT.md may point a human at, in reading order. Filtered against the run directory
# before it is printed: a blocked-requirements halt happens before there is a design, and telling a
# human to look at a `design.md` that was never written wastes the one thing escalation is for.
#
# The `.md` document and its `.json` structure are listed as separate entries on purpose. The
# document is the deliverable and the JSON is what the next gate joined on, so a run that produced
# one and not the other has told the reader something — most often that the artifacts-directory copy
# failed, which `write_spec_artifact` degrades to a trace note rather than raising over.
_ARTIFACTS = (
    ("requirements", "requirements.md"),
    ("requirements (structured)", "requirements.json"),
    ("design", "design.md"),
    ("design (structured)", "design.json"),
    ("tasks", "tasks.md"),
    ("tasks (structured)", "tasks.json"),
    # Present only on a `tasks_rejected` halt, and named distinctly from the two above so a reader
    # cannot mistake a refused plan for the deliverable: it is the refused plan, kept to inspect.
    ("tasks (rejected, kept for inspection)", "tasks.rejected.json"),
    ("implementation", "implementation.json"),
    ("workspace diff", "diff.patch"),
    ("trace", "trace.jsonl"),
)


# The keys these two nodes report on: a gate's refusal payload (`halt_reason`/`detail`), a blocked
# RequirementSet, a TaskPlan, or an IntegrationReport. Anything else is not a payload a terminal node
# can describe, and is reported as raw text under MALFORMED_PAYLOAD.
_REPORTABLE_KEYS = frozenset(
    {
        HALT_REASON_KEY,
        "detail",
        "status",
        "blocked_reason",
        "tasks",
        "implemented",
        "build_ok",
        # Listed so a report is still recognisable as one if this is the only Executer key that
        # survives a mangled emission; it is *not* what says an Executer ran — `build_ok` is.
        "workspace_present",
        # `compiled` is deliberately **not** listed: `report()` renders a build line only when
        # `build_ok` is in the payload, so listing it would change no document, while `compiled` is a
        # far more generic word than `workspace_present` or `build_ok`, and `_is_reportable` is what
        # decides whether an arbitrary JSON object found in a role's prose *is* a payload — listing
        # it would let any object mentioning compilation be read as one.
        #
        # `did_not_finish` is left out too: it is written by `nodes/integration.py`, in code, always
        # beside `build_ok` — so the payload it appears in is already recognisable. Listing it would
        # change nothing except widen `_is_reportable`.
        "tests_passed",
        "tests_failed",
        "status_markdown",
        "failures",
    }
)

#: The four documents a completed run delivers, with what each one is, so `status.md`'s Documents
#: section is a reading order rather than a directory listing. `prompt.md` leads because it is the
#: reading order: it is the ask the other three descend from, and it is the run's **input** rather
#: than anything a role authored. `ledger.RUN_DOCUMENTS` is the set; the order and the
#: descriptions are this section's own, which is why this is a tuple of pairs and not a loop over it.
_DOCUMENTS = (
    ("prompt.md", "the prompt this run was given, verbatim — the input, not a deliverable"),
    ("requirements.md", "the validated business requirements, with a measurable output each"),
    ("design.md", "the solution design, its integration points and its user stories"),
    ("tasks.md", "the implementation plan, one checkbox per task, each traced to a requirement"),
)


def _is_reportable(data: dict[str, Any]) -> bool:
    return not _REPORTABLE_KEYS.isdisjoint(data)


def _payload_dict(text: str) -> dict[str, Any]:
    """An unreadable payload yields {} rather than raising: escalate must still write its HALT.md,
    and it reports the raw text under MALFORMED_PAYLOAD."""
    return extract_json_object(text, _is_reportable) or {}


#: How much of one malformed `tasks` value the report renders. Bounded at the *producer* rather than at
#: the render site because a `trace.jsonl` this pipeline did not write can carry anything at all under
#: that key, and the rendering lands in `status.md`, which is a deliverable a human reads. 160 chars is
#: enough for a whole small object and far short of a source file. The marker and the dropped-character
#: count come from `activity.truncate` rather than a second slice here, for the reason that function
#: gives for being public: this log is read with `grep`, and two spellings of "truncated here" would be
#: two things a reader has to know about.
_MALFORMED_TASK_CHARS = 160

#: How many of them `status.md` names before it says how many more there were. The **count is always
#: exact**; the renderings are a sample, because a corrupted log can hold arbitrarily many and a page of
#: junk would bury the traceability table this is a footnote to.
_MALFORMED_TASKS_NAMED = 5


class _Joins(NamedTuple):
    """The three gate exit events the report joins on, reduced to what it needs.

    Populated from `trace.jsonl` and nothing else, which is the whole point: every field here was
    written by the deterministic gate that validated the artifact carrying it, so no part of the
    matrix is an agent's account of its own work.
    """

    #: `req_gate` — every requirement id the Business Agent's validated set declared.
    requirement_ids: list[str]
    #: `design_gate` — story id -> the requirement ids that story serves.
    stories: dict[str, list[str]]
    #: `task_gate` — one dict per task: id, title, requirement_ids, story_ids, done, optional.
    tasks: list[dict[str, Any]]
    #: `task_gate` — the `Implementation` the developer attached, or {} in a plan-only run.
    implementation: dict[str, Any]
    #: `task_gate` — reported path -> why it could not be verified against the run workspace.
    unverified: dict[str, str]
    #: `task_gate` — the Developer's `deviations` (design said / built / why), one dict each, as the
    #: gate dumped them onto its exit event. The rows travel here and not in the account,
    #: which carries only their count. Accumulated across writers, identical rows once.
    deviations: list[dict[str, Any]]
    #: `design_gate` — the integration points whose `evidence` is not a Lorekeeper component id, one
    #: line each as `contracts.evidence_findings` wrote them onto the exit event. Absent on
    #: a trace without the key, which reads as `[]` here and renders nothing: an
    #: absent finding is not a sentence. Assigned, like `stories`, for the reason `_joins` gives.
    evidence_findings: list[str]
    #: `task_gate` — one bounded rendering per thing under `tasks` that was **not** a task object, in
    #: the order the log carried them. **Empty on every trace this pipeline has written**, because
    #: `task_gate` records a Pydantic-validated `TaskPlan`; a non-empty list here says the log was
    #: hand-edited, truncated or corrupted. It exists so that `tasks` above can be filtered without the
    #: filtering being silent — see `_joins` for why the exclusion is at this end, and
    #: `_malformed_tasks_note` for where a reader finds it.
    malformed_tasks: list[str]


def _joins(ledger: RunLedger) -> _Joins:
    """Reduce the trace log to the three gate exit events. `task_gate` accumulates; the other two do not.

    **The asymmetry is the point.** The graph runs each gate once, but nothing enforces a single
    writer under `task_gate`, and a last-writer-wins reduction would silently discard every other
    writer's tasks from the matrix, the uncovered list, the annotated `requirements.md` and the
    Implementation section.

    **Accumulated by id, not appended**, which is what keeps the resume case unchanged: `tasks` is
    merged into a dict keyed on `id` with the later event winning per id, so a resumed run that replays
    `task_gate` with the same plan produces the same list, while distinct plans union.
    Order follows first appearance. A task with no readable `id` cannot be keyed, so it is kept
    positionally and never deduplicated — dropping it would be a silent loss,
    and inventing a key for it would merge two of them.

    `req_gate` and `design_gate` **assign**, deliberately: neither is fanned out, and an accumulation
    there would silently union a resumed run's requirement set with an earlier attempt's.

    `implementation` is merged per key (list values union, everything else last-wins) and `unverified`
    per path. Two writers claiming the same path appear **once** here: this is a reduction of a log, and
    a contradiction between two writers' claims is `nodes/workspace.py`'s finding to report and the
    `TaskPlan` merge's to preserve, not something a join can invent from two identical strings.

    **Anything under `tasks` that is not a task object is excluded here and counted.** A non-dict
    spliced into `_Joins.tasks` would make `_discharged` call `.get` on it, so `traceability_matrix`,
    `uncovered_requirements` and `requirement_fulfilment` would raise and a run that passed all three
    gates would end with a `HALT.md` instead of its `status.md`. `task_gate` writes a validated
    `TaskPlan`, so reaching this needs a corrupted log.

    **The guard is at this end, the producer, and deliberately not in `_discharged`.** `read_trace` is
    where untrusted JSON crosses into this module and it crosses exactly once, here; `_Joins` is what
    every consumer reads, so excluding the entry here makes that field's declared type *true* and the
    consumers (`traceability_matrix`, `uncovered_requirements`, `requirement_fulfilment`,
    the last two through `_discharged`) correct without any of them knowing this happened.
    `_discharged` keeps its `dict[str, Any]` annotation and no runtime check, so mypy is what holds the
    other side of that boundary.

    **Excluded is not dropped.** Every exclusion is rendered into `malformed_tasks`, `status.md` names
    them directly under the traceability table (`_malformed_tasks_note`) and `run_report`'s exit event
    carries the count. A task missing from the matrix with nothing saying so is precisely the silent
    loss the accumulation above exists to prevent. A **dict**
    with no readable `id` is untouched by any of this and still goes to `unkeyed`: it is a task this
    report can render.

    **The whole field is checked as well as its entries**, the same shape `implementation` and
    `unverified` are checked with below: `"tasks": 5` is not iterable, and `"tasks": "T1"` would
    iterate the **characters**. One named exclusion is the honest reading of both.
    """
    requirement_ids: list[str] = []
    stories: dict[str, list[str]] = {}
    keyed: dict[str, dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    malformed: list[str] = []
    implementation: dict[str, Any] = {}
    unverified: dict[str, str] = {}
    deviations: list[dict[str, Any]] = []
    evidence_findings: list[str] = []
    for event in read_trace(ledger):
        if event.get("phase") != "exit":
            continue
        node = event.get("node")
        if node == "req_gate":
            requirement_ids = list(event.get("requirement_ids") or [])
        elif node == "design_gate":
            stories = dict(event.get("stories") or {})
            # Only a string can be a finding; anything else is excluded here, where the untrusted
            # JSON crosses in, so `_evidence_block` renders a declared type that is true.
            reported_evidence = event.get("evidence_findings")
            evidence_findings = (
                [entry for entry in reported_evidence if isinstance(entry, str)]
                if isinstance(reported_evidence, list)
                else []
            )
        elif node == "task_gate":
            reported_tasks = event.get("tasks")
            if reported_tasks is None or isinstance(reported_tasks, list):
                for task in reported_tasks or []:
                    # Three arms: a non-dict is excluded and named, a dict with a usable id is
                    # keyed, and a dict without one is kept positionally.
                    if not isinstance(task, dict):
                        malformed.append(_rendered_malformed(task))
                    elif isinstance(task.get("id"), str) and task["id"]:
                        keyed[task["id"]] = task
                    else:
                        unkeyed.append(task)
            else:
                # No backtick in the rendering: `_malformed_tasks_note` wraps each one in a code span,
                # and a nested backtick would close it early in a document a human is handed.
                malformed.append(
                    f"the whole tasks field, which was {_rendered_malformed(reported_tasks)}"
                )
            _merge_implementation(implementation, event.get("implementation"))
            reported_unverified = event.get("unverified")
            if isinstance(reported_unverified, dict):
                unverified.update(reported_unverified)
            # Accumulated like `unverified`, deduplicated on the whole row: a resumed run replaying
            # `task_gate` with the same plan yields the same rows once, distinct plans union. Only a
            # mapping can be a row; anything else is excluded here, where the untrusted JSON crosses
            # in, so `_deviations_table` renders a declared type that is true.
            reported_deviations = event.get("deviations")
            if isinstance(reported_deviations, list):
                for entry in reported_deviations:
                    if isinstance(entry, dict) and entry not in deviations:
                        deviations.append(entry)
    return _Joins(
        requirement_ids,
        stories,
        [*keyed.values(), *unkeyed],
        implementation,
        unverified,
        deviations,
        evidence_findings,
        malformed,
    )


def _rendered_malformed(value: Any) -> str:
    """One excluded `tasks` value, named by type and by content, bounded. Cannot raise.

    The type leads because it is the actionable half: `str` says a list of task **ids** was written where
    a list of task **objects** belongs, which is the corruption a reader can act on, and a bare count
    could not have said it. `repr` rather than `str` so `''` and `'0'` are visible as what they are.

    No guard around `repr`: the only route into this function is `read_trace`, which is `json.loads` per
    line, so `value` is whatever that produces and `repr` of any of those cannot raise.
    """
    return f"{type(value).__name__}: {truncate(repr(value), _MALFORMED_TASK_CHARS)}"


def _merge_implementation(into: dict[str, Any], reported: Any) -> None:
    """Fold one `task_gate` event's `Implementation` into the accumulating one. Never raises.

    **List-valued fields union and everything else takes the later value**, stated as a rule over the
    keys present rather than as a list of them, because `Implementation`'s fields are a contract that
    can grow and a join that enumerated them would silently drop the next one. The four lists today are
    `requirement_ids`, `files_added`, `files_modified` and `tests_added`; `test_command` is the scalar,
    and a second writer's command replacing the first's is the honest reading of a log where nothing
    records which of two commands runs the whole tree. (`nodes/dev_pool.py::merge_test_commands`
    composes N slices' commands into a subshell-wrapped `&&` chain, because it is merging *plans*, where
    each command is a live claim about what to run. This is a reduction of a **log**, where two commands
    under one node id mean a resumed run replayed the phase and the later one describes the run.)

    Union rather than concatenation, preserving first-seen order: a resumed run replaying `task_gate`
    reports the same paths again, and concatenating would double every one of them in the report.

    A `reported` that is not a dict — `null` on a plan-only run's event, or junk — contributes nothing
    rather than raising: `run_report` must not lose a document over a malformed field.
    """
    if not isinstance(reported, dict):
        return
    for key, value in reported.items():
        existing = into.get(key)
        if isinstance(value, list):
            into[key] = (
                existing + [item for item in value if item not in existing]
                if isinstance(existing, list)
                else list(value)
            )
        else:
            into[key] = value


# --- the build line -----------------------------------------------------------------------------
#
# `build_ok` alone would carry two conflations, so the build line reads four fields.
#
# **"The build failed" versus "there was nothing here to build."** When the run workspace is not
# mounted into the Executer's container (`roles/sandbox.py`),
# `Build: failed · Tests passed: 0 · Tests failed: 0` would read as "the generated code is broken"
# when the fact is "the Executer never saw the generated code". `IntegrationReport.workspace_present`
# is the fact that separates them, and it is three-state, so that rendering has to be four: a report
# that stayed silent is neither claim.
#
# **Inside `failed`, "the code did not compile" versus "the build command exited non-zero because
# tests failed."** These come apart on any corpus whose baseline is already red: a tree that
# compiles exits non-zero when surefire finds test failures that pre-date the change. `failed`
# names which of the two facts it is reporting, and every one of its three forms carries a note.
#
# **The bound.** This lets the pipeline *say which fact it means*. It does not
# make anything verify a compilation, let alone verify that a requirement was met — `compiled` is the
# Executer's self-report, nothing inspects the container to check it, and the note on every passing
# render says a green build is not acceptance.
#
# Nothing here may raise. `run_report` runs after every gate has passed, so a missing or malformed
# field must cost a sentence in the document and never the document — see `_workspace_presence` and
# `_compilation`.
#
# **There may be no Executer report at all.** A failure inside the Executer is not fatal to the run:
# `nodes/integration.py` catches the exception and writes the report itself, and the fields above then say
# nothing about a build because nothing observed one: `build_ok` is `False` because it is required, and
# `compiled` and `workspace_present` are `None` because the stage was cut short. `did_not_finish` is
# what distinguishes that from a build that ran and failed, and it is read **first**, ahead of every
# branch below.

#: What the Executer said about the workspace, enumerated: the four cases `_build_state` must handle,
#: spelled out in the signature so a fifth cannot be added without the reader of that function
#: noticing. `unstated` and `unreadable` are separate for the reason the whole section exists.
_Presence = Literal["present", "absent", "unstated", "unreadable"]

#: The same enumeration for compilation, and deliberately the same four shapes: a three-state field
#: read out of untrusted JSON has a fourth case whether or not anyone names it, and naming it is what
#: keeps "said nothing" distinguishable from "said something unusable".
_Compiled = Literal["compiled", "did-not-compile", "unstated", "unreadable"]

#: And the same four shapes for `build_ok`. A truthiness read would resolve an *unreadable* value
#: in the **favourable** direction: `{"build_ok": "false", "compiled": false, "workspace_present":
#: true}` would render `**Build:** ok`. The shape is reachable because the payload
#: reaching `run_report` is raw parsed JSON: `nodes.base.payload_of` returns a validated model dump only
#: when the role emitted structured output, and `_payload_dict` accepts any object carrying a reportable
#: key. So `build_ok` is matched against `True`/`False` by identity, exactly as the two fields above
#: are and for exactly the same reason.
_Exit = Literal["exited-0", "exited-non-zero", "unstated", "unreadable"]

#: The header fragment for each state. Short enough to sit in a `·`-joined line — one of them lands in
#: a markdown table cell in `autonomous_agent/harness/arm_run.py`, which greps the first line containing
#: `**Build:**` and copies it verbatim — and each one self-explanatory without the note below it,
#: because a build line is read on a skim.
#:
#: **There is deliberately no bare `failed`**: every failure says which
#: of the two facts it has. The three parenthetical forms all contain the substring `**Build:** failed`
#: when rendered, so a test distinguishing them has to assert the whole parenthetical.
#:
#: **And no form of `failed` names a *cause*.** "Tests failed" would be an inference from two facts —
#: a non-zero exit and `compiled: true` — that no field in the report establishes: a checkstyle,
#: enforcer or shade failure has the same shape with `tests_failed: 0`. The header carries only what
#: a field carries, and the counts are beside it for a reader to draw the obvious conclusion from.
BUILD_OK = "ok"
BUILD_FAILED_COMPILED = "failed (compiled)"
BUILD_FAILED_NOT_COMPILED = "failed (did not compile)"
BUILD_FAILED_COMPILATION_UNSTATED = "failed (compilation unstated)"
BUILD_NOT_ATTEMPTED = "not attempted (no workspace to build)"
#: The seventh, and a sibling of the one above it rather than of the `failed` family: in both cases
#: nothing of this run was built, and the two differ only in *why* — no workspace to build there, no
#: stage to build in here. Phrased as `not attempted` for that reason, and it must not read as a build
#: that was tried, because none was.
BUILD_STAGE_DID_NOT_FINISH = "not attempted (the integration pass did not finish)"
BUILD_UNKNOWN = "unknown (nothing to build, or a failed build)"
#: The eighth, and the only state that is about the report's *own readability* rather than about a
#: build: `build_ok` was there and was neither `True` nor `False`, or was explicitly `null`. Kept apart
#: from `BUILD_UNKNOWN` because that string enumerates the two possibilities its own silence leaves
#: ("nothing to build, or a failed build"), and neither is what this one means — here a **pass** is
#: ("nothing to build, or a failed build"), and neither is what this one means — here a **pass** is
#: still among the possibilities. Reached before the two arms that read the exit status, and after the
#: absent-workspace arm, which still wins: with no workspace there was nothing of this run to build
#: whatever the exit status said.
BUILD_UNKNOWN_EXIT = "unknown (no readable exit status)"

#: Where `run_report` records the state it rendered, so a caller does not have to read the document to
#: know which of the eight it was. `cli._report_completion` prints a note from it when the state is anything
#: but `BUILD_OK`, so a run whose Executer stage never finished is distinguishable on the console from
#: one that built and tested. The **note** is what distinguishes them and the
#: exit code deliberately does not — that run completed and **this attempt's** report is on disk,
#: which is the one thing exit 0 means (`cli._report_completion`). Absent from the ledger when no build line
#: was rendered, which is the same signal as the missing header — no Executer ran.
LEDGER_BUILD_STATE = "build_state"

#: **The fact that knows whether *this attempt* wrote the report.** Which of the two names is in the
#: run directory (`terminal_artifact_written`) cannot say it: `cli._run_id` is
#: `sha1(prompt)[:8]`-deterministic while `new_run` mkdirs `exist_ok`, so **two plain
#: `autonomous-agent run --prompt X` invocations land in one run directory**, and a `status.md` there
#: may be an earlier attempt's.
#:
#: Set **after** `write_artifact(ledger, "status.md", ...)` returns, so its presence means the write
#: happened rather than that it was attempted. Set on **every** completing run, unlike `LEDGER_BUILD_STATE`
#: above: a plan-only run renders no build line, so that key's absence is the *ordinary* case there.
#:
#: Attempt-scoped, which is the whole point, so it must never survive into a later attempt: `new_run`
#: builds a fresh dict per invocation (so a plain `run` starts clean by construction), and
#: `cli.resume_pipeline` — which rehydrates `ledger.json` from disk — drops every key in
#: `LEDGER_ATTEMPT_KEYS` before replaying.
LEDGER_REPORT_WRITTEN = "status_report_written"

#: What this attempt's `run_report` recorded about a `HALT.md` in its own directory: one of the seven
#: `SUPERSEDE_*` values, written beside the key above from the same `Supersession` the document was
#: rendered from. It exists so the console can say whether `status.md` **has** an earlier-halt section
#: instead of asserting one: `_earlier_halt_section` renders nothing for `SUPERSEDE_ABSENT` and a section
#: for the other six, so `absent` here means the report accounts for no such file.
LEDGER_REPORT_EARLIER_HALT = "status_report_earlier_halt"

#: The ledger keys that describe **one attempt** rather than the run, and are therefore stale the moment a
#: second attempt starts. A plain `run` never inherits them (`new_run` returns a fresh dict); a `resume`
#: would, because it rehydrates `ledger.json`, so `cli.resume_pipeline` drops these before replaying. Left
#: as one tuple rather than three `pop`s at the call site so that a key added here cannot be forgotten
#: there. `LEDGER_BUILD_STATE` is in the set for the same reason as the other two and not only for
#: symmetry: a resumed attempt whose Executer says nothing renders no build line, and an inherited
#: `failed` would print a note about a build this attempt never ran.
LEDGER_ATTEMPT_KEYS = (LEDGER_BUILD_STATE, LEDGER_REPORT_WRITTEN, LEDGER_REPORT_EARLIER_HALT)

#: Why the Executer's silence is unreadable, in the two ways it can be unreadable. Kept as clauses
#: rather than two near-identical paragraphs, and kept distinct because "said nothing" and "said
#: something unusable" are different facts about the report.
_UNSTATED_CLAUSE = "did not report whether the run workspace was present in its build environment"
_UNREADABLE_CLAUSE = (
    "reported an unreadable value for whether the run workspace was present in its "
    "build environment"
)

#: The same pair for `compiled`, kept separate from the two above for the same reason those two are
#: kept separate from each other. Both render the same header fragment — a report that said nothing and
#: a report that said something unusable are equally unable to tell the two failures apart — and the
#: clause below the line is what distinguishes them, which is the shape `_build_state`'s `unknown`
#: branch already uses.
_COMPILATION_UNSTATED_CLAUSE = "did not report whether the code compiled"
_COMPILATION_UNREADABLE_CLAUSE = "reported an unreadable value for whether the code compiled"

#: And the same pair for `build_ok`, for the eighth state. Same two facts kept apart for the third
#: time in this section, because there is no reading of "said nothing" that also covers "said
#: something unusable" without one of them being wrong.
_EXIT_UNSTATED_CLAUSE = "did not report whether the build command exited 0"
_EXIT_UNREADABLE_CLAUSE = "reported an unreadable value for whether the build command exited 0"

_NOT_ATTEMPTED_NOTE = (
    "**Nothing from this run was built.** The integration pass reports that the run workspace was not "
    "present in its build environment, so there was no code from this run to compile and no tests "
    "from it to run. This is not a build failure of the generated code, and the test counts above "
    "describe the build environment rather than this run."
)
_CONTRADICTION_NOTE = (
    "**The integration pass's report contradicts itself:** it reports a successful build *and* an absent run "
    "workspace. Reported as `not attempted`, because whatever was built cannot have been this run's "
    "code."
)
#: The same discipline for the other self-contradicting shape a passing build can arrive in:
#: `build_ok: true` beside `compiled: false`. The header
#: stays `ok` because the exit status is the only thing `ok` names and it is what the report claims;
#: the contradiction is stated underneath, exactly as it is one arm up.
_OK_BUT_DID_NOT_COMPILE_NOTE = (
    "**The integration pass's report contradicts itself:** it reports that the build command exited 0 *and* "
    "that the code did not compile. Reported as `ok` because the exit status is all `ok` names, but "
    "only one of the two can be true and this report does not say which — and the half this header does "
    "not carry is the one that says the generated code is broken."
)
#: Said whenever the build passed, in every presence state. A build is the only automated signal this
#: report carries about the generated code, which makes it the thing most likely to be read as more
#: than it is: nothing in this pipeline checks that a requirement was met, and the fulfilment markers
#: in `requirements.md` are the Developer's self-report (see `annotate_requirements_document`).
#:
#: `ok` says only that the build command exited 0: `build_ok` observes nothing but the build
#: command's exit status, so a tree with failing tests of its own can render `ok`.
#:
#: The last sentence covers the `**Delivery:**` line, which
#: renders beside this build line and is the Developer's self-report of *scope* (which stories it
#: built, counted from its own ticks), as the fulfilment markers are its self-report of *fulfilment*.
#: Neither is verified by anything in this pipeline, and the note says so in the one place a skim of
#: the header lands.
_GREEN_IS_NOT_ACCEPTANCE_NOTE = (
    "**A green build is not acceptance.** `ok` means the integration pass reported that the build command "
    "exited 0 — not that every test it found passed, and not that the tests it ran cover anything in "
    "particular; nothing in this pipeline checks that a requirement was met, so it is not evidence the "
    "requirements above are satisfied. The delivery line beside it is the Developer's self-report of "
    "scope, as the ticks are of fulfilment; nothing verified either."
)
#: The three notes under a failed build, one per form.
#:
#: **This one's bolded lead says only what `compiled: true` licenses.** *Broken* and *failed to
#: compile* are not the same claim: failing tests
#: of the generated code are evidence it is broken, and this state is reached with the count of them
#: printed on the line above. The bolded sentence is also the one a skim reads. The corpus clause is
#: scoped, so that "the baseline ships failing tests"
#: cannot be read as a claim about *this* run's corpus, which nothing here knows anything about.
_FAILED_COMPILED_NOTE = (
    "**The failure here is not a compilation failure.** The build command exited non-zero and the "
    "integration pass reports that the code compiled, so whatever exited non-zero happened *after* the "
    "compilation — failing tests most often, but a coverage, style or packaging step just as easily. "
    "**This report does not say which:** no field in it records what failed, and the test counts above "
    "are the integration pass's own rather than anything this pipeline observed. Whether a failing test was "
    "already failing before this run is also not something this pipeline knows — generation 5's mono "
    "control shipped 27 tests with 8 already failing, which is the measurement this state exists "
    "because of, and it says nothing about whatever corpus this run used."
)
#: The same lead for a page whose headline classifies the failures: it points at them.
_FAILED_COMPILED_CLASSIFIED_NOTE = (
    "**The failure here is not a compilation failure.** The build command exited non-zero after the "
    "code compiled. The failing tests are counted on the headline above, each against the "
    "preflight's baseline; the test counts are the integration pass's own."
)
_DID_NOT_COMPILE_NOTE = (
    "**The generated code did not compile.** This is the one build state that says so, and it is "
    "reached only when the integration pass reports the compilation itself failed rather than the tests. It is "
    "still a self-report — nothing in this pipeline inspects the build environment to check it — but it "
    "is the report's own account of a broken tree rather than an inference from an exit status."
)
#: The notes for the seventh state. The first has one job the other
#: six notes do not: in this state most of the header line is values that no build produced, and a
#: reader has no way to know that from the line itself. So it says so, and it says explicitly that this
#: is not a verdict — neither about the build, nor about the code, nor about a requirement, since
#: nothing in this pipeline checks that last one for any state.
#:
#: **It makes no claim about who wrote the report**, because this state has two producers:
#: `nodes/integration.py`'s substituted report, and the *model* setting `did_not_finish` itself — the
#: field is in the forced-output schema it fills, so it can stand beside real counts and real values
#: for the other fields. The two conditional notes below
#: carry what the fields actually say, and the one place the producers *are* distinguishable is named:
#: the `executer`/`unfinished` trace event, which only the in-code catch writes.
_STAGE_DID_NOT_FINISH_NOTE = (
    "**The integration pass did not finish, so nothing here is a build verdict.** No build was observed "
    "from this run's point of view, so a `build_ok: false` beside this is not a build that ran and "
    "failed. This says nothing about the generated code, and nothing about whether any requirement was "
    "met. Everything the run produced before the stage stopped is reported above and is unaffected by "
    "it. Which side recorded this is in `trace.jsonl` and nowhere else: an `integration`/`unfinished` "
    "event means the pipeline caught a failure inside the stage, and no such event means the integration pass's "
    "own report is what said the stage did not finish."
)
#: One of these two follows it, chosen from what `compiled` and `workspace_present` actually hold. The
#: pipeline's own substituted report leaves both unstated, so the first is the state of every report
#: this repo's code produces; the second exists because a model can write `did_not_finish` beside real
#: values for both, and a note asserting they are unstated would then be contradicted by the very
#: fields it is describing.
_STAGE_FIELDS_UNSTATED_NOTE = (
    "**Nothing checked the two facts that would qualify this.** Whether the code compiled and whether "
    "the run workspace was present are both unstated, which is what a stage that stopped before it "
    "could look leaves them as."
)
_STAGE_FIELDS_STATED_NOTE = (
    "**This report also carries build facts, and no build this pipeline knows of produced them.** It "
    "states a value for whether the code compiled, or for whether the run workspace was present, or "
    "both — read those as claims from a report that also says its stage did not finish, not as "
    "observations of a build."
)
#: And one of these two, for the test counts on the same line, chosen the same way and for the same
#: reason. `0`/`0` is what the substituted report writes; anything else was written by whatever produced
#: the report and was not observed by a build this pipeline saw.
_STAGE_COUNTS_ZERO_NOTE = (
    "**The test counts above are zeros, not counts of tests:** no tests were observed."
)
_STAGE_COUNTS_STATED_NOTE = (
    "**The test counts above are not counts from a build this pipeline observed**, because the report "
    "carrying them says its stage did not finish."
)
_STAGE_CONTRADICTION_NOTE = (
    "**The report contradicts itself:** it says the integration pass did not finish *and* reports a "
    "build that exited 0. Reported as `not attempted`, because a stage that did not finish cannot "
    "have produced a build verdict — but only one of the two can be true and this report does not say "
    "which."
)
#: What is quoted where the reason belongs when `did_not_finish` holds something that is not readable
#: text. Only a model can produce that shape — `nodes/integration.py` always writes a string — and it is
#: reported rather than downgraded to silence, because an unusable value there still says a stage did not
#: finish and only the reason is lost. See `_stage_failure` for why that asymmetry with the other two
#: fields is deliberate.
_UNREADABLE_STAGE_REASON = "(recorded, but the reason it recorded is not readable text)"


def _workspace_presence(data: dict[str, Any]) -> _Presence:
    """Whether the Executer said the run workspace was there: present, absent, unstated, unreadable.

    The payload reaching `run_report` is a JSON object, not a validated `IntegrationReport` — a role can
    emit anything and `_payload_dict` only checks that some reportable key is in it — so the value
    here may be any JSON type. It is matched against `True` and `False` **by identity**, so `1`, `0`,
    `"yes"` and `"false"` are all `unreadable` rather than guessed at: a truthiness test would read
    `0` as a claim the workspace was missing and `"false"` as a claim it was there, which is worse
    than reading nothing. Nothing in this function can raise, which is the requirement it exists
    under.
    """
    if "workspace_present" not in data:
        return "unstated"
    value = data["workspace_present"]
    if value is None:
        return "unstated"
    if value is True:
        return "present"
    if value is False:
        return "absent"
    return "unreadable"


def _compilation(data: dict[str, Any]) -> _Compiled:
    """Whether the Executer said the code compiled: compiled, did-not-compile, unstated, unreadable.

    Identical in shape to `_workspace_presence` and for the same reasons, which are worth restating
    rather than cross-referencing because the consequence of getting this one wrong is an accusation.
    The payload here is raw parsed JSON, not a validated `IntegrationReport` — `_payload_dict` only checks
    that some reportable key is in it — so the value may be any JSON type. It is matched against `True`
    and `False` **by identity**, so `1`, `0`, `"yes"` and `"false"` are all `unreadable` rather than
    guessed at: a truthiness test would read `0` as *the code did not compile*, which is the one claim
    in this report that says the generated code is broken, and `"false"` as its opposite.

    **It is symmetric with `build_ok`.** The risk a strict read protects against is
    not a third *state*, it is an unreadable *value* — see `_build_exit`, which reads that field the
    same way this one reads its own. Nothing in this function can raise, which is the requirement it
    exists under.
    """
    if "compiled" not in data:
        return "unstated"
    value = data["compiled"]
    if value is None:
        return "unstated"
    if value is True:
        return "compiled"
    if value is False:
        return "did-not-compile"
    return "unreadable"


def _build_exit(data: dict[str, Any]) -> _Exit:
    """What the Executer said about the build command's exit status. Four cases; cannot raise.

    Read by identity, like the two fields above. A truthiness test would over-claim in the
    favourable direction — `"build_ok": "false"`
    rendering `**Build:** ok` — and the mirror mistake is just as available: reading anything not `True`
    as a failure would assert `failed`, the family documented as saying the generated code is broken,
    from a value that said nothing readable. Both refusals are why there are four cases and not two.

    A missing key is `unstated` for completeness rather than because it is reachable: `build_run_report`
    renders a build line only when `build_ok` is in the payload, so on the production path the key is
    always there. `null` is the shape that does arrive — the live path serialises every field.
    """
    if "build_ok" not in data:
        return "unstated"
    value = data["build_ok"]
    if value is None:
        return "unstated"
    if value is True:
        return "exited-0"
    if value is False:
        return "exited-non-zero"
    return "unreadable"


def _no_tests_counted(data: dict[str, Any]) -> bool:
    """Whether both test counts are exactly zero (or absent), for the seventh state's note. Cannot raise.

    Zero and zero is what `nodes/integration.py`'s substituted report writes, and the note that calls the
    counts "zeros, not counts of tests" is only true of that shape. `False` is not zero here even though
    Python says it is: the counts are `int` on the model, so a boolean in that position is a report doing
    something else entirely and the safe reading is "these were stated". Types are checked rather than
    truth-tested because the payload is raw parsed JSON.
    """
    for key in ("tests_passed", "tests_failed"):
        value = data.get(key)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int | float) or value != 0:
            return False
    return True


def _stage_failure(data: dict[str, Any]) -> str | None:
    """The reason the Executer stage did not finish, or `None` if it says nothing about that.

    Read differently from the two three-state flags above, and the difference is deliberate. Those
    carry facts *about a build*, so an unusable value leaves the report unable to say anything and the
    honest render is `unknown`. This one carries the claim that there was no build to have facts about —
    so an unusable value still says a stage did not finish, and only the reason is lost. Downgrading it
    to silence would render a build verdict for a stage that reported it did not run, which is a
    stronger misreading than an unreadable reason. Hence: a non-empty string is the reason; any other
    non-`None` value is the same claim with `_UNREADABLE_STAGE_REASON` in place of the reason.

    `None`, an absent key, and a string that is empty or only whitespace all mean the field says
    nothing. `""` is grouped with `None` rather than treated as unreadable because an empty reason is
    indistinguishable in effect from silence, and every report from a stage that finished — and every
    report without the field — is in one of these shapes.

    **`False`, `0` and the empty containers are grouped with them too.** The field's *name* reads like a
    boolean — a model answering "no, it did finish" writes `false` — and treating every non-string as
    "the stage did not finish, reason unreadable" would make that answer discard the whole build
    verdict. A falsy value is the field's own
    negation, not an unusable reason. Everything else non-string keeps the unreadable-reason claim,
    which is the asymmetry the paragraph above justifies.

    The payload here is raw parsed JSON, not a validated `IntegrationReport`, so any JSON type can arrive —
    and the falsy check above is by *type* rather than by `not value`, so an object with a hostile
    `__bool__` cannot make this raise. Nothing in this function can raise, which is the requirement it
    exists under.
    """
    if "did_not_finish" not in data:
        return None
    value = data["did_not_finish"]
    if value is None or value is False:
        return None
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, int | float) and not isinstance(value, bool) and value == 0:
        return None
    if isinstance(value, list | dict | tuple) and len(value) == 0:
        return None
    return _UNREADABLE_STAGE_REASON


def _stage_failure_state(reason: str, data: dict[str, Any]) -> tuple[str, list[str]]:
    """The seventh state: no build was attempted, because the stage did not get that far.

    Reached first, ahead of every other branch, and that order is the whole point rather than a
    convenience: when the stage did not finish, `build_ok`, `compiled` and `workspace_present` are not
    statements about a build at all, so reading any of them would produce a verdict about something
    that never happened. `nodes/integration.py` writes `build_ok=False` because the field is required and
    `None` for the other two because nothing observed them.

    **What that payload renders without this branch**: `unknown (nothing to build, or a failed
    build)`, because the frame leaves
    `workspace_present` unstated and the `failed` family is only reachable with it `True`. `unknown`
    invites a reader to weigh a failed build against an absent workspace when
    neither happened; `failed (compilation unstated)` is what a *model-written* report with
    `workspace_present: true` beside `did_not_finish` would render.

    The reason is quoted as its own paragraph rather than folded into the note, so that it stays
    greppable and so that an odd or truncated value cannot wreck a sentence around it. It arrives on one
    line — `nodes/integration.py` flattens it — because a newline here would end the paragraph early.

    **The two conditional notes are chosen from the fields rather than asserted**, because this state has
    two producers: the in-code frame, and a model filling `did_not_finish` in its own forced output. The
    note that describes the frame's payload is false of the model's — see
    `_STAGE_DID_NOT_FINISH_NOTE`. The contradiction note is the same discipline
    `not attempted` applies to a claimed pass with no workspace, and only a model can produce that shape
    too: the substituted report always says `build_ok: false`.
    """
    notes = [_STAGE_DID_NOT_FINISH_NOTE, f"**Reason the stage did not finish:** {reason}"]
    if _compilation(data) == "unstated" and _workspace_presence(data) == "unstated":
        notes.append(_STAGE_FIELDS_UNSTATED_NOTE)
    else:
        notes.append(_STAGE_FIELDS_STATED_NOTE)
    notes.append(_STAGE_COUNTS_ZERO_NOTE if _no_tests_counted(data) else _STAGE_COUNTS_STATED_NOTE)
    if _build_exit(data) == "exited-0":
        notes.append(_STAGE_CONTRADICTION_NOTE)
    return BUILD_STAGE_DID_NOT_FINISH, notes


def _failed_build_state(data: dict[str, Any]) -> tuple[str, list[str]]:
    """A build the Executer says it attempted and that did not exit 0, split by whether it compiled.

    Called from exactly one arm of `_build_state` — workspace present, `build_ok` false — because that
    is the only arm where a compilation was attempted on this run's code.

    **The bound.** It lets the report *say which fact it means*: a build that
    compiled and still exited non-zero, a tree that did not compile, or a report that did not
    distinguish them. It does **not** say what failed in the first of those: `tests failed` would be
    an inference from an exit
    status and a compilation flag and the report has no field for it. Nothing here verifies a compilation
    either — `compiled` is the Executer's self-report and nothing inspects the build environment to check
    it — and nothing here comes any closer to verifying that a requirement was met, which no part of this
    pipeline does.
    """
    compilation = _compilation(data)
    if compilation == "compiled":
        return BUILD_FAILED_COMPILED, [_FAILED_COMPILED_NOTE]
    if compilation == "did-not-compile":
        return BUILD_FAILED_NOT_COMPILED, [_DID_NOT_COMPILE_NOTE]
    # The sentence about a report that cannot set `compiled` belongs to the `unstated` half only: in
    # the `unreadable` half the field was there and held something unusable, as the clause in front
    # of it says.
    if compilation == "unstated":
        clause = _COMPILATION_UNSTATED_CLAUSE
        history = (
            " A report recorded before 2026-08-19 renders this whenever it said the workspace was "
            "there and the build did not exit 0, because the field did not exist for it to set."
        )
    else:
        clause = _COMPILATION_UNREADABLE_CLAUSE
        history = ""
    unstated = (
        f"**`failed` here does not say the generated code is broken.** The integration pass {clause}, so a tree "
        f"that does not compile and a tree that compiles while tests it ran fail cannot be told apart "
        f"from here.{history}"
    )
    return BUILD_FAILED_COMPILATION_UNSTATED, [unstated]


def _build_state(data: dict[str, Any]) -> tuple[str, list[str]]:
    """One Executer report as a header fragment plus the notes it needs, and never an exception.

    `build_ok`'s `False` is only reported as a failure when the Executer also said the workspace was
    there for it to fail on, such a failure names whether the code compiled, and `build_ok` itself is
    read by identity rather than for truthiness — so a value that is neither `True` nor `False` gets
    its own state
    instead of resolving to whichever claim truthiness happened to produce. See `_build_exit`.

    **`compiled` is read in the `present` arm on both sides of the exit status, and in neither of the
    other two arms.** With the workspace absent there was nothing of this run to compile, so a
    compilation claim beside it is not a fact about this run — `not attempted` still wins even over a
    claimed pass, and still gets its self-contradiction note. With presence unstated or unreadable the
    report cannot say whether there was anything to compile, so `unknown` stays broad:
    narrowing it on a `compiled` value would be asserting through one silence on the strength of
    another. In the *passing* half of the `present`
    arm, `build_ok: true` beside `compiled: false` keeps the header `ok`, because
    the exit status is what `ok` names, and the contradiction is stated underneath — the discipline
    the absent-workspace arm applies to a claimed pass.

    **`did_not_finish` is read before any of that** and
    short-circuits, because it is not another reading of a build report — it is the case where there is
    no build report. See `_stage_failure_state` for why the order is load-bearing rather than tidy.
    """
    stage_failure = _stage_failure(data)
    if stage_failure is not None:
        return _stage_failure_state(stage_failure, data)
    presence = _workspace_presence(data)
    exited = _build_exit(data)
    if presence == "absent":
        notes = [_NOT_ATTEMPTED_NOTE]
        if exited == "exited-0":
            notes.append(_CONTRADICTION_NOTE)
        return BUILD_NOT_ATTEMPTED, notes
    # After the absent arm and before the two that read the exit status: with the workspace gone the
    # answer is the same whatever `build_ok` held, and everything below this line is a claim about a
    # build's outcome that an unreadable exit status cannot support in either direction.
    if exited in {"unstated", "unreadable"}:
        exit_clause = _EXIT_UNSTATED_CLAUSE if exited == "unstated" else _EXIT_UNREADABLE_CLAUSE
        unreadable_exit = (
            f"**Whether the build passed is unknown.** The integration pass {exit_clause}, so this is neither a "
            f"pass nor a failure: it is a report this section could not read. Do not read it as the "
            f"generated code being broken, and do not read it as a build that succeeded."
        )
        return BUILD_UNKNOWN_EXIT, [unreadable_exit]
    if presence == "present":
        if exited == "exited-0":
            notes = [_GREEN_IS_NOT_ACCEPTANCE_NOTE]
            if _compilation(data) == "did-not-compile":
                notes.append(_OK_BUT_DID_NOT_COMPILE_NOTE)
            return BUILD_OK, notes
        return _failed_build_state(data)
    clause = _UNSTATED_CLAUSE if presence == "unstated" else _UNREADABLE_CLAUSE
    if exited == "exited-0":
        # `ok` keeps its exact wording for an unstated pass: the Executer is still claiming it built
        # something. What the silence costs is said underneath instead of hedged into the header.
        unattributed = (
            f"**What was built is unattributed.** The integration pass {clause}, so `ok` describes a build "
            f"that succeeded — not necessarily a build of this run's code."
        )
        return BUILD_OK, [unattributed, _GREEN_IS_NOT_ACCEPTANCE_NOTE]
    unknown = (
        f"**The build state is unknown, not failed.** The integration pass {clause}, so a build that failed "
        f"and a build that never had this run's code to attempt cannot be told apart from here. Do "
        f"not read this as the generated code being broken."
    )
    return BUILD_UNKNOWN, [unknown]


def _task_status(task: dict[str, Any]) -> str:
    """One task's Status cell: `done`, `planned`, or `planned (optional)`.

    `done` comes from the checkbox `task_gate` recorded, which `TaskPlan` only permits when an
    `Implementation` was attached — so it cannot be ticked by a plan that implemented nothing.

    **In a plan-only run every row reads `planned`, and that is the expected output rather than a
    failure.** Implementing code is off by default (`Settings.implement_code`), and such a run's
    deliverable is the three documents; a matrix of `planned` rows is the correct record of it. The
    optional marker is carried through because a task flagged optional is one a human may drop for a
    faster MVP, and that decision is easier to see in the table than in `tasks.md`.
    """
    if task.get("done"):
        return "done"
    return "planned (optional)" if task.get("optional") else "planned"


def traceability_matrix(ledger: RunLedger) -> list[dict[str, Any]]:
    """requirement -> story -> task -> status, one row per task, joined from the trace log.

    The chain is a single pass: `req_gate` declares the requirement ids, `design_gate` maps each
    story to the requirements it serves, and `task_gate` records the tasks with the requirements and
    stories each cites. The row is keyed on the **task**, because the task is the unit a reader
    checks: `Task.requirement_ids` is `min_length=1` in the contract, so every row cites something,
    and `uncovered_requirements` reports the other direction — a requirement no task reached.

    `requirement_ids` on a row is the task's own citation and nothing more. A task's stories are
    *not* folded into it: the row is a record of what the task claimed to serve, and quietly widening
    that claim would make the table agree with itself by construction. The story requirements are
    used for coverage instead, in `uncovered_requirements`, where widening is the honest direction.

    In a plan-only run every row's status is `planned`; see `_task_status`.
    """
    joins = _joins(ledger)
    return [
        {
            "requirement_ids": list(task.get("requirement_ids") or []),
            "task_id": task.get("id", ""),
            "title": task.get("title", ""),
            "story_ids": list(task.get("story_ids") or []),
            "status": _task_status(task),
        }
        for task in joins.tasks
    ]


def uncovered_requirements(ledger: RunLedger) -> list[str]:
    """Requirement ids from `req_gate` that no task reached, in the order the requirements were made.

    Exposed beside the matrix because the matrix alone cannot show this: it has one row per task, so a
    requirement nothing was planned for produces no row and the table looks complete. That is the
    failure this pipeline is scored on — end-to-end traceability — and it must be stated, not
    inferred from a table's absences.

    Coverage counts a requirement as reached when a task cites it **or** cites a story that serves it.
    The second half is deliberate: a task that says it builds `S1` has discharged the requirements
    `S1` exists for, and demanding that it also restate them would report a bookkeeping gap as a
    coverage gap. Widening is safe here in a way it is not in the matrix rows, because this function
    only ever *removes* names from a list of things to worry about, and the row it would have hidden
    is still in the table saying which story it cites.

    **Citations are resolved, not matched**, the same way the two gates resolve them: a task citing
    EARS criterion `1.4` covers requirement `1` — the numbering convention the shipped guidance
    instructs. See `contracts.resolve_requirement_id`.
    """
    joins = _joins(ledger)
    covered: set[str] = set()
    for task in joins.tasks:
        covered |= _discharged(task, joins)
    return [rid for rid in joins.requirement_ids if rid not in covered]


def _discharged(task: dict[str, Any], joins: _Joins) -> set[str]:
    """The requirement ids one task reaches: its own citations, plus those of the stories it cites.

    Factored out of `uncovered_requirements` so that the fulfilment annotated back into
    `requirements.md` cannot grow a second, divergent notion of what a task covers. Both callers ask
    the same question of the same trace events and get the same answer by construction; a reader who
    finds `status.md` and `requirements.md` disagreeing has found a bug in one renderer, not two
    opinions about coverage.

    **Citations are resolved, not matched.** A task citing EARS criterion `1.4` discharges requirement
    `1`; see `contracts.resolve_requirement_id`. An unresolvable citation is left out rather than
    reported: `task_gate` already refuses the plan for it, so by the time this runs it cannot be a live
    case — and if it somehow is, naming the requirement it failed to cover is the honest answer.
    """
    discharged: set[str] = set()
    cited_ids = [str(cited) for cited in task.get("requirement_ids") or []]
    for story_id in task.get("story_ids") or []:
        cited_ids += [str(cited) for cited in joins.stories.get(story_id) or []]
    for cited in cited_ids:
        resolved = resolve_requirement_id(cited, joins.requirement_ids)
        if resolved is not None:
            discharged.add(resolved)
    return discharged


#: The three fulfilment verdicts, as they appear on a heading. Deliberately not the word "verified":
#: a ticked task is the Developer's own report that it wrote the code, and nothing in this pipeline
#: checks that the code satisfies the requirement — so `reported done` is the strongest honest claim
#: available, and a plan-only run cannot make even that one.
NOT_COVERED = "not covered"

#: A criterion that states a number, cited by tasks none of which names a test of it.
NOT_DEMONSTRATED = "not demonstrated"

#: How a task that cites a requirement, and none of its criteria, is listed under the requirement.
CITED_AS_A_WHOLE = "cited as a whole"

#: The ledger key of the requirement briefs `req_gate` stashes (id, statement, acceptance criteria).
#: Spelled here because `nodes/req_gate` imports this module.
_REQUIREMENTS_KEY = "requirements"

#: The longest criterion text a summary row carries; the document above the table has it in full.
_CRITERION_CELL_CHARS = 120

#: What separates a heading from its verdict. **Appended to the heading line rather than woven into
#: the title**, so removing it again is an exact string operation: `run_report` can run twice over one
#: run directory (a resumed run replays the phase) and the second pass must replace the first pass's
#: marker instead of stacking a second one behind it.
FULFILMENT_MARKER = " — **Fulfilment:** "

#: The summary section's heading. It is the last section of the annotated document.
FULFILMENT_HEADING = "## Fulfilment"

#: The last line of the summary section when criteria were recorded: the rows above it are the
#: criteria that are not reported done.
EVERY_OTHER_DONE = "Every other criterion is reported done."

#: The sub-heading of `status.md`'s traceability section over the table of every criterion.
FULFILMENT_BY_CRITERION_HEADING = "### Fulfilment by criterion"

_BY_CRITERION_INTRO = (
    "Every acceptance criterion with the tasks that cite it, from the same join as the matrix "
    "above. `requirements.md` carries the summary of each requirement and only the criteria that "
    "are not reported done. A task reads `(done)` because the Developer Agent ticked it; nothing "
    "here verifies that the code satisfies the criterion."
)

#: How the verdict of a criterion all of whose citing tasks are ticked starts.
_REPORTED_DONE = "reported done"

#: The first sentence of the summary section, and also the sentinel that identifies a section this
#: pipeline wrote: a previous annotation is only stripped when this text follows the heading, so a
#: `## Fulfilment` section the Business Agent wrote itself is prose and is left alone.
_COMPUTED_HERE = (
    "Computed by the pipeline when the run ended, from the task → requirement citations recorded in "
    "`trace.jsonl` — the same join as the traceability matrix in `status.md`, so the two cannot "
    "disagree. No agent wrote this section."
)

_SELF_REPORTED = (
    "A task reads `(done)` because the Developer Agent ticked it. That is a self-report that the code "
    "was written; it is not independently verified, and nothing in this pipeline checks that the code "
    "satisfies the requirement it cites. Read this as bookkeeping, not as acceptance."
)

_PLAN_ONLY = (
    "This run was configured to plan only and wrote no code, so every requirement a task cites is "
    "planned, not implemented. Nothing below claims any of it was built."
)

_NOT_COVERED_MEANS = (
    "A requirement reads `not covered` when no task cites it, directly or through a user story it "
    "serves. That is a gap in this specification, not a note about its wording."
)

_NOT_DEMONSTRATED_MEANS = (
    "A criterion reads `not demonstrated` when its text states a number — a duration, a percentage, a "
    "count with a bound — and no task citing it names a test of it, by the criterion's id or by the "
    "number, in its title or steps. The tasks may be ticked; nothing recorded here measures the "
    "number. A task that cites a requirement and none of its criteria is listed on the "
    "requirement's own row as `cited as a whole` and is credited to no criterion."
)

#: A figure with a unit of time or share, or a count behind a bound. Each alternative captures the
#: figure, so a task can be matched on the number itself.
_NUMBER = r"\d+(?:[.,]\d+)?"
_STATED_NUMBER = re.compile(
    rf"(?<![\w.])({_NUMBER})\s*(?:%|(?:percent|ms|milliseconds?|s|secs?|seconds?|minutes?)\b)"
    rf"|\b(?:at\s+most|at\s+least|within|no\s+later\s+than|no\s+more\s+than)\s+({_NUMBER})",
    re.IGNORECASE,
)

#: `### Requirement 1: Submit a product review` — the shape `guidance/specs/requirements.md` ships and
#: every authored document has followed. Matched permissively (any id token, an optional colon, an
#: optional title) because the document is **model-authored**: the shape is likely, not guaranteed.
#: A heading that does not match, or whose id resolves to no validated requirement, is skipped rather
#: than rewritten, and a document with no matching heading at all is left exactly as it was.
_REQUIREMENT_HEADING = re.compile(r"^###\s+Requirement\s+(?P<id>[^\s:]+)\s*:?[ \t]*(?P<title>.*)$")


class CriterionFulfilment(NamedTuple):
    """One acceptance criterion's fulfilment: the tasks that cite it and the verdict."""

    #: `<requirement id>.<position>`, positions from 1 in the order the requirement lists them.
    criterion_id: str
    text: str
    #: `(task id, done)` of the tasks citing this criterion, in the order the plan lists them.
    tasks: list[tuple[str, bool]]
    #: `not covered`, `not demonstrated`, or the verdict `_fulfilment_status` gives its tasks.
    status: str


class Fulfilment(NamedTuple):
    """One requirement's fulfilment: which tasks discharge it, whether they are ticked, the verdict."""

    requirement_id: str
    #: `(task id, done)` in the order the plan lists the tasks.
    tasks: list[tuple[str, bool]]
    #: The rendered verdict. Without recorded criteria one of `not covered`,
    #: `planned, not implemented (N tasks)`, `partly implemented (M of N tasks reported done)`,
    #: `reported done (N of N tasks)`. An implementing run whose citing tasks are none of them ticked
    #: reads `planned, not implemented` — the plan-only wording, because that is what such a
    #: requirement is. With recorded criteria a requirement some task reaches reads the summary of
    #: its criteria (`4 of 6 criteria reported done, 1 not demonstrated, 1 not covered`).
    status: str
    #: One entry per acceptance criterion; empty when the run recorded no criteria.
    criteria: list[CriterionFulfilment] = []  # noqa: RUF012
    #: The tasks that reach the requirement and cite none of its criteria.
    whole: list[tuple[str, bool]] = []  # noqa: RUF012


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _fulfilment_status(tasks: list[tuple[str, bool]], *, implementing: bool) -> str:
    """The verdict for one requirement, from its citing tasks and nothing else.

    Three states at minimum, because collapsing any pair of them would misreport a run: a requirement
    no task cites, one whose citing tasks are all ticked, and one whose citing tasks are not.

    **A plan-only run cannot reach `done` by any path here**, and the branch is on
    `settings.implement_code` rather than on the checkboxes for that reason: `TaskPlan` already refuses
    to let a plan-only run tick its own boxes, and this is the same refusal at the reporting end. A
    document saying a requirement was filled by a run that wrote no code would be exactly the false
    claim the contract exists to prevent.

    **An implementing run's marker has three states of its own**:
    every citing task ticked is `reported done`, a split is `partly implemented`, and none ticked is
    `planned, not implemented` — the plan-only wording, deliberately, because a requirement none of
    whose tasks the Developer ticked is planned and nothing more, whatever the run was configured to
    do; one string, one meaning. Every one of
    these is the Developer's self-report: the tick is counted, never checked.
    """
    if not tasks:
        return NOT_COVERED
    done = sum(1 for _, is_done in tasks if is_done)
    if not implementing or done == 0:
        return f"planned, not implemented ({_plural(len(tasks), 'task')})"
    if done == len(tasks):
        return f"reported done ({done} of {_plural(len(tasks), 'task')})"
    return f"partly implemented ({done} of {_plural(len(tasks), 'task')} reported done)"


def _recorded_criteria(ledger: RunLedger) -> dict[str, list[str]]:
    """Requirement id -> its acceptance criteria as `req_gate` stashed them. `{}` when unreadable."""
    try:
        stashed = ledger[_REQUIREMENTS_KEY]
    except KeyError, TypeError:
        return {}
    criteria: dict[str, list[str]] = {}
    for brief in stashed if isinstance(stashed, list) else []:
        if not isinstance(brief, dict) or not isinstance(brief.get("id"), str):
            continue
        texts = brief.get("acceptance_criteria")
        if isinstance(texts, list):
            criteria[brief["id"]] = [str(text) for text in texts]
    return criteria


def _recorded_steps(ledger: RunLedger) -> dict[str, str]:
    """Task id -> its steps as one text, from the run's `tasks.json`. `{}` when unreadable."""
    try:
        plan = json.loads((Path(ledger["run_dir"]) / "tasks.json").read_text(encoding="utf-8"))
        steps: dict[str, str] = {}
        for task in plan.get("tasks") or []:
            if isinstance(task, dict) and isinstance(task.get("steps"), list):
                steps[str(task.get("id", ""))] = "\n".join(str(step) for step in task["steps"])
        return steps
    # The steps only ever move a verdict from `not demonstrated`; no shape of this file costs a run.
    except Exception:  # noqa: BLE001
        return {}


def _stated_numbers(text: str) -> list[str]:
    """The figures a criterion states with a unit or behind a bound, as written."""
    return [first or second for first, second in _STATED_NUMBER.findall(text)]


def _names_a_test_of(text: str, criterion_id: str, numbers: list[str]) -> bool:
    """Whether a task's title and steps name a test of the criterion: the word and its id or figure."""
    if "test" not in text.lower():
        return False
    key = re.escape(criterion_id.lstrip("Rr"))
    if re.search(rf"(?<![\w.])R?{key}(?![\w]|\.\d)", text, re.IGNORECASE):
        return True
    return any(
        re.search(rf"(?<![\w.,]){re.escape(number)}(?![\d]|[.,]\d)", text) for number in numbers
    )


def _criteria_summary(criteria: list[CriterionFulfilment], whole: list[tuple[str, bool]]) -> str:
    """The heading marker of a requirement with recorded criteria: its criteria, counted by verdict."""
    counts = {"reported done": 0, "partly implemented": 0, "planned, not implemented": 0}
    counts |= {NOT_DEMONSTRATED: 0, NOT_COVERED: 0}
    for criterion in criteria:
        counts[next(verdict for verdict in counts if criterion.status.startswith(verdict))] += 1
    noun = "criterion" if len(criteria) == 1 else "criteria"
    parts = [f"{counts.pop('reported done')} of {len(criteria)} {noun} reported done"]
    parts += [f"{count} {verdict}" for verdict, count in counts.items() if count]
    summary = ", ".join(parts)
    if whole:
        done = sum(1 for _, is_done in whole if is_done)
        summary += f"; {CITED_AS_A_WHOLE} by {_plural(len(whole), 'task')} ({done} reported done)"
    return summary


def requirement_fulfilment(ledger: RunLedger) -> list[Fulfilment]:
    """Every validated requirement with the tasks that discharge it, in the order they were made.

    With the acceptance criteria `req_gate` recorded, each requirement also carries one entry per
    criterion. A task is credited to the criteria it cites and to no other; a task that reaches the
    requirement without citing one of its criteria is kept on the requirement as cited as a whole.
    A criterion stating a number reads `not demonstrated` until a task citing it names a test of it.

    Computed from the trace log by the same join as `traceability_matrix` and the same coverage rule as
    `uncovered_requirements` — which is called here, rather than reimplemented, so the not-covered
    verdict in `requirements.md` is by construction the one `status.md` reports. Citations are
    resolved, not matched, in `_discharged`.

    A requirement is listed even when the authored document carries no heading for it: the per-heading
    markers cannot report a requirement the document never mentioned, and the summary table can.
    """
    joins = _joins(ledger)
    uncovered = set(uncovered_requirements(ledger))
    implementing = bool(ledger.get("implement_code"))
    citing: dict[str, list[tuple[str, bool]]] = {rid: [] for rid in joins.requirement_ids}
    for task in joins.tasks:
        for rid in _discharged(task, joins):
            citing.setdefault(rid, []).append((str(task.get("id", "")), bool(task.get("done"))))
    recorded = _recorded_criteria(ledger)
    criterion_ids = {
        rid: [f"{rid}.{position}" for position in range(1, len(recorded.get(rid) or []) + 1)]
        for rid in joins.requirement_ids
    }
    # A real requirement id wins over a criterion spelled the same way.
    owner = {
        cid: rid
        for rid, cids in criterion_ids.items()
        for cid in cids
        if resolve_requirement_id(cid, joins.requirement_ids) == rid
    }
    known = [*joins.requirement_ids, *owner]
    by_criterion: dict[str, list[tuple[str, bool]]] = {cid: [] for cid in owner}
    texts: dict[str, str] = {}
    steps = _recorded_steps(ledger) if owner else {}
    for task in joins.tasks:
        tid = str(task.get("id", ""))
        texts[tid] = f"{task.get('title', '')}\n{steps.get(tid, '')}"
        cited = {resolve_requirement_id(str(c), known) for c in task.get("requirement_ids") or []}
        for cid in owner:
            if cid in cited:
                by_criterion[cid].append((tid, bool(task.get("done"))))
    fulfilment = []
    for rid in joins.requirement_ids:
        # `uncovered_requirements` is the authority for "nothing reached this": the two are derived
        # from the same `_discharged` call and cannot disagree, and saying so here keeps it that way.
        tasks = [] if rid in uncovered else citing[rid]
        status = _fulfilment_status(tasks, implementing=implementing)
        criteria = []
        for cid, text in zip(criterion_ids[rid], recorded.get(rid) or [], strict=False):
            credited = by_criterion.get(cid, []) if tasks else []
            numbers = _stated_numbers(text)
            if (
                credited
                and numbers
                and not any(_names_a_test_of(texts[tid], cid, numbers) for tid, _ in credited)
            ):
                verdict = NOT_DEMONSTRATED
            else:
                verdict = _fulfilment_status(credited, implementing=implementing)
            criteria.append(CriterionFulfilment(cid, text, credited, verdict))
        credited_ids = {tid for criterion in criteria for tid, _ in criterion.tasks}
        whole = [entry for entry in tasks if entry[0] not in credited_ids] if criteria else []
        if criteria and tasks:
            status = _criteria_summary(criteria, whole)
        fulfilment.append(Fulfilment(rid, tasks, status, criteria, whole))
    return fulfilment


def _without_previous_annotation(markdown: str) -> str:
    """The document as the Business Agent wrote it, with any earlier annotation of ours removed.

    Both halves are exact string operations rather than reformatting, because the authored document is
    the deliverable: the summary section is cut only where this pipeline's own sentinel follows the
    heading, and a heading loses only the text after `FULFILMENT_MARKER`.
    """
    sentinel = f"\n{FULFILMENT_HEADING}\n\n{_COMPUTED_HERE}"
    index = markdown.find(sentinel)
    if index != -1:
        markdown = markdown[:index] + "\n"
    lines = [
        line.split(FULFILMENT_MARKER)[0] if line.startswith("###") else line
        for line in markdown.split("\n")
    ]
    return "\n".join(lines)


def _fulfilment_rows(
    fulfilment: list[Fulfilment], titles: dict[str, str], *, every_criterion: bool
) -> list[str]:
    """The table of the fulfilment: one row per requirement, then one per criterion of it - every
    criterion, or only those that are not reported done."""

    def named_tasks(tasks: list[tuple[str, bool]]) -> str:
        return ", ".join(f"{tid} ({'done' if is_done else 'planned'})" for tid, is_done in tasks)

    lines = ["| Requirement | Tasks | Fulfilment |", "| --- | --- | --- |"]
    for item in fulfilment:
        title = titles.get(item.requirement_id, "")
        named = f"{item.requirement_id} — {title}" if title else item.requirement_id
        if item.criteria:
            tasks = f"{CITED_AS_A_WHOLE}: {named_tasks(item.whole)}" if item.whole else "—"
        else:
            tasks = named_tasks(item.tasks) or "—"
        lines.append(f"| {named} | {tasks} | {item.status} |")
        for criterion in item.criteria:
            if not every_criterion and criterion.status.startswith(_REPORTED_DONE):
                continue
            text = _cell(criterion.text)
            if len(text) > _CRITERION_CELL_CHARS:
                text = text[: _CRITERION_CELL_CHARS - 1].rstrip() + "…"
            lines.append(
                f"| {criterion.criterion_id} — {text} | {named_tasks(criterion.tasks) or '—'} "
                f"| {criterion.status} |"
            )
    return lines


def _fulfilment_section(
    fulfilment: list[Fulfilment], titles: dict[str, str], *, implementing: bool
) -> str:
    """The summary section: one row per requirement and one per criterion that is not reported
    done, its tasks, its verdict; `EVERY_OTHER_DONE` under the table when criteria were recorded."""
    lines = [
        FULFILMENT_HEADING,
        "",
        _COMPUTED_HERE,
        "",
        _SELF_REPORTED if implementing else _PLAN_ONLY,
        "",
        _NOT_COVERED_MEANS,
        "",
        _NOT_DEMONSTRATED_MEANS,
        "",
        *_fulfilment_rows(fulfilment, titles, every_criterion=False),
    ]
    if any(item.criteria for item in fulfilment):
        lines += ["", EVERY_OTHER_DONE]
    return "\n".join(lines) + "\n"


def fulfilment_by_criterion(ledger: RunLedger) -> str:
    """The block of `status.md`'s traceability section that lists every criterion with its tasks
    and verdict, under `FULFILMENT_BY_CRITERION_HEADING`; `""` when the run recorded no
    criteria. Never raises."""
    try:
        fulfilment = requirement_fulfilment(ledger)
        if not any(item.criteria for item in fulfilment):
            return ""
        rows = _fulfilment_rows(fulfilment, {}, every_criterion=True)
        return "\n".join([FULFILMENT_BY_CRITERION_HEADING, "", _BY_CRITERION_INTRO, "", *rows])
    # The table is a convenience of a run that already ended; it never costs the status page.
    except Exception:  # noqa: BLE001
        return ""


def annotate_requirements(
    markdown: str, fulfilment: list[Fulfilment], *, implementing: bool
) -> tuple[str, list[str]] | None:
    """`requirements.md` with each requirement's fulfilment on its heading, plus a summary section.

    Returns the annotated document and the requirement ids annotated, or **None when no heading could
    be anchored** — in which case the caller leaves the file exactly as it was. The document is
    model-authored, so its shape is likely rather than guaranteed, and a shape this cannot anchor on
    costs the annotation, never the deliverable.

    Nothing is regenerated or paraphrased. Every heading, criterion and sentence is carried through
    byte-for-byte; the only edits are the marker appended to a matched heading and the section appended
    at the end. Ids on headings are **resolved** against the validated requirement ids, so a document
    numbering its headings at criterion granularity still annotates the right requirement.
    """
    known = {item.requirement_id: item for item in fulfilment}
    lines = _without_previous_annotation(markdown).split("\n")
    titles: dict[str, str] = {}
    annotated: list[str] = []
    for index, line in enumerate(lines):
        match = _REQUIREMENT_HEADING.match(line)
        if match is None:
            continue
        resolved = resolve_requirement_id(match["id"], known)
        if resolved is None:
            continue
        titles.setdefault(resolved, match["title"].strip())
        lines[index] = line.rstrip() + FULFILMENT_MARKER + known[resolved].status
        annotated.append(resolved)
    if not annotated:
        return None
    body = "\n".join(lines).rstrip("\n")
    section = _fulfilment_section(fulfilment, titles, implementing=implementing)
    return f"{body}\n\n{section}", list(dict.fromkeys(annotated))


def _record_no_annotation(ledger: RunLedger, why: str, *, phase: str = "skipped") -> None:
    """Say in the trace that `requirements.md` was not annotated, and why. Never raises.

    A document left un-annotated is a finding, and this is the only place it can be recorded — but
    `run_report` is the end of every completed run, so nothing on this path may cost a finished run its
    `status.md`.
    """
    try:
        append_trace(
            ledger, {"node": "requirements_fulfilment", "phase": phase, "why": why, "annotated": []}
        )
    # The channel that would report the failure is the thing that has just failed. Same trade as
    # `ledger.write_spec_artifact`, for the same reason.
    except Exception:  # noqa: BLE001, S110
        pass


def annotate_requirements_document(ledger: RunLedger) -> list[str]:
    """Annotate the run's `requirements.md` in place, in both roots. Returns the ids annotated.

    A reader of the deliverable should see fulfilment against each requirement
    without cross-referencing the traceability matrix in `status.md`. So the fulfilment is computed
    here — from the recorded task citations, never from model output — and written back into the
    document the Business Agent authored.

    Written through `ledger.write_spec_artifact`, which is the one place a document is saved to both
    the run directory and the execution artifacts directory; the deliverable copy is the one a human is
    handed, and an annotation only the working copy carried would miss it.

    **Cannot raise.** Every failure — an unreadable document, a shape with no matching heading, a
    write that fails — degrades to a trace event and an empty list, because `run_report` is the end of
    a run that has already produced its three documents and passed all three gates. Losing the
    annotation is a finding; losing `status.md` to it would be a defect.
    """
    try:
        path = Path(ledger["run_dir"]) / "requirements.md"
        if not path.is_file():
            _record_no_annotation(
                ledger,
                "`requirements.md` is not in the run directory, so there was nothing to annotate.",
            )
            return []
        fulfilment = requirement_fulfilment(ledger)
        if not fulfilment:
            _record_no_annotation(
                ledger,
                "`req_gate` recorded no requirement ids, so no fulfilment could be computed and "
                "`requirements.md` was left untouched.",
            )
            return []
        # `encoding="utf-8"` is explicit here, and at every other text read and write in this package,
        # because the default is `locale.getpreferredencoding()` - so without it the bytes this pipeline
        # produces depend on the ambient environment of the box it ran on. **The documents are not
        # ASCII**: they carry em dashes, arrows, middle dots and text quoted out of the corpus,
        # because the text is model-authored prose about a
        # model-authored spec. Under `LC_ALL=C PYTHONCOERCECLOCALE=0 PYTHONUTF8=0` the preferred
        # encoding is `ANSI_X3.4-1968` and the round trip fails at both ends:
        #     UnicodeEncodeError: 'ascii' codec can't encode character '\u2014' in position 13
        #     UnicodeDecodeError: 'ascii' codec can't decode byte 0xe2 in position 13
        # The read below sits inside a never-raise guarantee, so a locale-dependent decode failure would
        # not be loud - it would degrade to a trace event and silently cost the deliverable
        # its fulfilment annotation.
        annotated = annotate_requirements(
            path.read_text(encoding="utf-8"),
            fulfilment,
            implementing=bool(ledger.get("implement_code")),
        )
        if annotated is None:
            _record_no_annotation(
                ledger,
                "no `### Requirement N` heading in `requirements.md` resolved to a validated "
                "requirement id, so the document was left untouched rather than rewritten on a guess.",
            )
            return []
        document, ids = annotated
        write_spec_artifact(ledger, "requirements.md", document)
        append_trace(
            ledger,
            {
                "node": "requirements_fulfilment",
                "phase": "exit",
                "annotated": ids,
                "fulfilment": {item.requirement_id: item.status for item in fulfilment},
                "criteria": {
                    criterion.criterion_id: criterion.status
                    for item in fulfilment
                    for criterion in item.criteria
                },
            },
        )
        return ids
    # Deliberately broad, for the reason in the docstring: this is the last thing a completed run
    # does, and no failure of it may turn a finished run into a halt.
    except Exception as exc:  # noqa: BLE001
        _record_no_annotation(
            ledger,
            f"annotating `requirements.md` failed on `{type(exc).__name__}: {exc}`; the document is "
            f"whatever was last written to it.",
            phase="failed",
        )
        return []


# --- the stated success tests -------------------------------------------------------------------
#
# `UserStory.measurable_done` is required of every story the Solutions-Architect writes — its own
# statement of how you would know that story succeeded. It is the closest thing this
# pipeline has to an acceptance criterion, and `status.md` is where a human sees it without opening
# `design.json`, which no deliverable points at.
#
# **It is surfaced and not evaluated, and that is a property of the pipeline rather than a choice
# about effort.** Nothing here can check whether a story's stated success test holds: the Executer's
# build is the only empirical signal a run has, it reports build and test *totals*, and it knows
# nothing about stories. A section that read as verification would be exactly the overclaim the build
# line's states above exist to prevent.
#
# Nothing in this part may raise, for the reason `_workspace_presence` does not: `run_report` ends a
# run that has already passed every gate, so a missing or malformed design costs this section and
# never the `status.md`.

SUCCESS_TESTS_HEADING = "## Stated success tests — recorded, not evaluated"

#: What a story with no readable success test renders as. Stated rather than left blank because an
#: empty cell in a table of success tests skims as a story with nothing to worry about — the same
#: misreading `**missing**` in the Documents section and `**not recorded**` in the guidance table
#: exist to prevent.
SUCCESS_TEST_NOT_STATED = "**not stated**"

_SUCCESS_TESTS_INTRO = (
    "One row per user story: the Solutions-Architect's own statement of what would show that story "
    "had succeeded, copied verbatim from the `design.json` this run recorded."
)

#: The disclaimer, and the reason the section is safe to publish at all. Three separate denials,
#: because there are three separate ways a reader could over-read the table: as something the
#: pipeline checked, as a decision the run made, and as something the build line above supports.
#:
#: Its middle clause says the line reports *what the Executer said* about a build, which is true in
#: all eight build states: three of them (`not attempted (no workspace to build)`, `not attempted
#: (the Executer stage did not finish)` and `unknown (no readable exit status)`) say no build is
#: known to have run.
_NOT_EVALUATED_NOTE = (
    "**Recorded, not evaluated.** Nothing in this pipeline checked whether any of these hold — no "
    "gate, no test and no agent — and none of them is an outcome this run reached. The build line at "
    "the top is not evidence for them either: it reports what the Executer said about a build — "
    "whether one ran at all, and what it counted — not that a story's stated success test was met. "
    'This section exists so a human reading the run can see what "done" was meant to mean per story, '
    "and judge that themselves."
)

_NOT_STATED_MEANS = (
    f"A story reads {SUCCESS_TEST_NOT_STATED} when the recorded design carried no success test for "
    f"it, in text this could render. That is a gap in the design, and it is shown rather than left as "
    f"an empty cell so that it cannot be skimmed as a story with nothing to check."
)


def _recorded_stories(ledger: RunLedger) -> list[dict[str, Any]]:
    """The stories from the run's own `design.json`, or `[]` if there is no reading them.

    **The recorded artifact rather than a re-derivation, and rather than the trace log.**
    `design_gate` writes `design.json` from the `Design` the Developer was handed, so it is the only
    place `measurable_done` survives a run — the gate's exit event records `{story id: requirement
    ids}` and nothing else, and `ledger["story_ids"]` carries the ids alone. So this needs no new
    plumbing at either end, and what it reports is what the Developer actually received.

    Every failure yields `[]`: no file, unreadable JSON, a top level that is not an object, a
    `stories` value that is not a list. Non-dict entries are dropped individually rather than
    discarding the whole list, because one mangled story should not hide the others.
    """
    try:
        path = Path(ledger["run_dir"]) / "design.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return []
        stories = data.get("stories")
        if not isinstance(stories, list):
            return []
        return [story for story in stories if isinstance(story, dict)]
    # Deliberately broad, for the reason in the section comment above: this runs at the end of a
    # completed run, and no failure of it may cost that run its `status.md`.
    except Exception:  # noqa: BLE001
        return []


def _cell(text: str) -> str:
    r"""One piece of model-authored text, safe inside a markdown table cell.

    The success tests are free prose written by a model, so they can carry anything markdown reads as
    structure. A raw `|` would end the cell and shift every column after it; a newline would end the
    *table*, taking the section after this one with it. Both are handled by escaping and flattening
    rather than by truncating, because the point of the row is the architect's exact words.
    """
    return " ".join(text.split()).replace("|", r"\|")


def _success_test_of(story: dict[str, Any]) -> str:
    """One story's success test as it will be rendered, or `SUCCESS_TEST_NOT_STATED`.

    Only a non-blank `str` is rendered. A missing field, `None`, whitespace or a value of any other
    type is `not stated`: `design.json` is written from a validated `Design`, where `measurable_done`
    is a required string, so a non-string here means the file was edited or truncated — and `str()` of
    a list is not an architect's criterion, it is this function inventing one.
    """
    stated = story.get("measurable_done")
    if not isinstance(stated, str) or not stated.strip():
        return SUCCESS_TEST_NOT_STATED
    return _cell(stated)


def _success_tests_section(ledger: RunLedger) -> str:
    """The section, or `""` when there is no design to read it from.

    Empty string rather than a section saying so: the Documents section above already marks a missing
    `design.md`, and an empty table under this heading would be a claim about the stories — that there
    are none with a success test — where the truth is that the pipeline could not tell.
    """
    stories = _recorded_stories(ledger)
    if not stories:
        return ""
    lines = [
        SUCCESS_TESTS_HEADING,
        "",
        _SUCCESS_TESTS_INTRO,
        "",
        _NOT_EVALUATED_NOTE,
        "",
        _NOT_STATED_MEANS,
        "",
        "| Story | Stated success test (recorded, not evaluated) |",
        "| --- | --- |",
    ]
    for story in stories:
        # Id and title in one cell, as in `_matrix_table` and for the same reason: the id is what
        # `tasks.md` traces on, the title is what makes the row readable without opening `design.md`,
        # and a third column would squeeze the one cell that carries a whole sentence.
        sid = _cell(str(story.get("id", "")))
        title = _cell(str(story.get("title", "")))
        named = " — ".join(part for part in (sid, title) if part) or "—"
        lines.append(f"| {named} | {_success_test_of(story)} |")
    return "\n".join(lines) + "\n\n"


def _malformed_tasks_note(malformed: list[str]) -> str:
    """What the traceability table is short by, and why — or `""` when it is short by nothing.

    `""` on every well-formed run, so `status.md` is
    **byte-identical** without one; the caller places this between the table and the coverage line, so
    the empty case adds not even whitespace. See `_joins` for why the exclusion
    happens there.

    **Directly under the table rather than in a section of its own**, because the fact a reader needs is
    that the row count is short and they need it while looking at the rows — the same reasoning as the
    superseded-halt section being placed above `## Documents` rather than at the bottom.

    **Named as well as counted.** A count alone says something is missing but not what, and the
    renderings are the only thing that can say the log holds task ids where task objects belong. What is
    *not* claimed: this note says what the join excluded, never that the excluded thing was or was not a
    real task — nothing here can know that, because the only account of it is the corrupted field.

    "Values the report could not read as a task" rather than "entries that are not objects", because
    `_joins` excludes two shapes and one of them is the whole `tasks` field: a sentence that named only
    entries would be false about the shape where there were none. Each rendering is wrapped in one code
    span and carries **no backtick of its own** — a nested one closes the span early.
    """
    if not malformed:
        return ""
    named = ", ".join(f"`{item}`" for item in malformed[:_MALFORMED_TASKS_NAMED])
    if len(malformed) > _MALFORMED_TASKS_NAMED:
        named += f", and {len(malformed) - _MALFORMED_TASKS_NAMED} more"
    one = len(malformed) == 1
    return (
        f"**Excluded from this join:** `task_gate`'s record in `trace.jsonl` carried "
        f"{'1 value' if one else f'{len(malformed)} values'} this report could not read as a task "
        f"({named}), so {'it is' if one else 'they are'} absent from the table above, from the "
        f"coverage line below, and from the fulfilment annotated into `requirements.md`. `task_gate` "
        f"records a validated plan, so a well-formed run cannot produce one: read this as a trace log "
        f"that was hand-edited, truncated or corrupted, and as the whole of what this report lost to "
        f"it.\n\n"
    )


def _matrix_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Requirement | Task | Story | Status |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        # Id and title in one cell: the id is what `tasks.md` and the requirements trace on, and the
        # title is the only thing that makes a row readable without opening `tasks.md`. Two columns
        # for them would push Story and Status off the width a terminal renders.
        task = " — ".join(part for part in (row["task_id"], row["title"]) if part) or "—"
        lines.append(
            "| {} | {} | {} | {} |".format(
                ", ".join(row["requirement_ids"]) or "—",
                task,
                ", ".join(row["story_ids"]) or "—",
                row["status"],
            )
        )
    return "\n".join(lines)


def _artifact_trail(ledger: RunLedger) -> str:
    run_dir = Path(ledger["run_dir"])
    lines = []
    for label, relative in _ARTIFACTS:
        target = run_dir / relative
        # A directory that exists but is empty is as misleading as one that does not exist.
        if target.is_dir():
            if any(target.iterdir()):
                lines.append(f"- {label}: `{relative}/`")
        elif target.exists():
            lines.append(f"- {label}: `{relative}`")
    return "\n".join(lines) if lines else "- (nothing was written before the run stopped)"


def halt_body(ledger: RunLedger, reason: str, detail: str) -> str:
    """`HALT.md`: what stopped, why, and where the work that did happen is.

    The header line carries the three facts a reader of a single-pass halt needs: which
    run this was, whether it was even configured to write code (a plan-only run halting with no
    workspace diff is expected, not a second failure to investigate), and the execution artifacts
    directory, which is where the deliverable documents were copied to and is not otherwise derivable
    from anything in this file.

    `artifacts_dir` is read defensively: a ledger without that field must still
    be able to halt, and this function is on the path every failure takes.
    """
    artifacts = ledger.get("artifacts_dir") or "(not recorded)"
    implemented = "yes" if ledger.get("implement_code") else "no (plan only)"
    # A `PARTIAL_FAN_OUT` halt is the dispatcher's own report that it stopped, so
    # the human who reads why also reads which stories were built before it did — the same body
    # `status.md` renders, from the same ledger key, and only when the ledger holds one.
    backlog = (
        f"{DESIGN_BACKLOG_HEADING}\n\n{_design_backlog_section(ledger)}\n\n"
        if reason == PARTIAL_FAN_OUT and DESIGN_BACKLOG_KEY in ledger
        else ""
    )
    return (
        f"# Run halted — {reason}\n\n"
        f"**Run:** `{ledger['run_id']}` · **Implementing code:** {implemented} · "
        f"**Execution artifacts:** `{artifacts}`\n\n"
        f"## Why\n\n{detail}\n\n"
        f"{backlog}"
        f"## Artifact trail\n\n{_artifact_trail(ledger)}\n\n"
        f"This run needs a human decision. Nothing proceeded on a guess.\n"
    )


def write_pipeline_halt(ledger: RunLedger, exc: BaseException) -> str:
    """The run-level backstop's HALT.md, for an exception no node routed around.

    A run either completes or halts with a human-readable
    explanation — never aborts silently. Every *known* failure has a routed exit; an unhandled
    exception anywhere (a `StructuredOutputException`, Bedrock throttling, a design payload a
    stakeholder's prose shadowed, an unforeseen bug) gets this document instead of a bare traceback
    with no HALT.md at all.
    """
    detail = (
        f"The run stopped on an unhandled `{type(exc).__name__}`, so no node was able to route it "
        f"to a decision:\n\n```\n{exc}\n```\n\n"
        f"This is a defect in the pipeline or an infrastructure failure, not a decision the "
        f"pipeline could make. `trace.jsonl` shows how far the run got."
    )
    write_artifact(ledger, "HALT.md", halt_body(ledger, PIPELINE_ERROR, detail))
    append_trace(
        ledger,
        {
            "node": "pipeline",
            "phase": "error",
            "reason": PIPELINE_ERROR,
            "error": f"{type(exc).__name__}: {exc}",
        },
    )
    return PIPELINE_ERROR


# --- the cancellation halt, and the exactly-one check ------------------------------------------
#
# `autonomous_agent/harness/abx_harness.py` bounds an arm-X trial with `asyncio.wait_for`, and a
# `CancelledError` is a bare `BaseException` — `__mro__` is `(CancelledError, BaseException, object)`
# and `issubclass(CancelledError, Exception)` is False — so an `except Exception` in
# `cli._drive_or_halt` never sees one. A cancelled run still ends with a `HALT.md` and a trace event
# saying why it ended.
#
# Two things live here rather than in `cli.py`, and both are here because they are statements about the
# run's *documents*: the reason's prose, which has to be as careful as every other reason's, and the
# check for a terminal artifact that already exists. `cli.py` owns the exception handling and the
# `ledger.json` rewrite; this module owns what lands in the run directory.

#: The completed run's document, named because two things have to agree about its spelling: the
#: tuple below, and the contradiction check in `write_incomplete_halt` — a run whose graph reported a
#: non-completed status while *this* file is on disk is a directory whose two records disagree, and a
#: check keyed on a misspelt literal would silently never fire.
STATUS_DOCUMENT = "status.md"
#: The halted run's document, named for the same reason and with a third reader:
#: `supersede_earlier_halt` **moves this file**, so the name has to be shared between the check below and
#: the one function that renames it. The five *writers* spell the literal — exactly as
#: `build_run_report` spells `"status.md"`.
HALT_DOCUMENT = "HALT.md"
#: The two documents a run can end with, and the whole of the "exactly one" a run guarantees:
#: `run_report` writes the first; `escalate` and the four run-level halt writers —
#: `write_pipeline_halt`, `write_cancellation_halt`, `write_incomplete_halt`, `write_never_ran_halt` —
#: write the second. Ordered as they are checked, and `status.md` is first for a reason: a
#: completed run is the case where declining to write is most obviously right.
TERMINAL_ARTIFACTS = (STATUS_DOCUMENT, HALT_DOCUMENT)

#: What `terminal_artifact_written` answers when it could not read the run directory at all. Neither
#: `None` (which would mean "nothing is there", licensing a write that might clobber `escalate`'s
#: routed halt) nor a raise (this is on the cancellation path, where nothing may raise). It is a
#: sentinel *string*, so a caller that treats any non-`None` answer as "leave the directory alone"
#: gets the cautious behaviour for free and the trace records which of the two it was.
TERMINAL_ARTIFACT_UNKNOWN = "(unknown: the run directory could not be read)"


def terminal_artifact_written(ledger: RunLedger) -> str | None:
    """Which of `status.md` / `HALT.md` is already in the run directory, or `None` if neither. Never raises.

    **This is one half of the exactly-one property, not the whole of it.** This function is
    consulted by **three of the five** `HALT.md` writers
    (`write_cancellation_halt`, `write_incomplete_halt`, `write_never_ran_halt`) and by **no**
    `status.md` writer, so on its own it can stop a run-level halt landing beside an existing document and
    cannot stop a later document landing beside one.

    **It is attempt-blind**: it reads a directory, and the directory is per run, not per attempt.
    `resume_pipeline` replays into the *same* run directory, so what it sees may belong to an earlier
    invocation, and a directory may hold both documents (the answer is then both names joined).

    **The other half is `supersede_earlier_halt`, called by `run_report`.** A completion
    *supersedes* an earlier attempt's halt for the four run-level reasons that a completion
    falsifies — moving the document aside, naming it in `status.md`, and recording the move in the trace
    — and leaves a routed `escalate` halt alone, because that document is the **only copy** of a
    deterministic refusal addressed to a human. See `SUPERSEDED_BY_COMPLETION` and
    `KEPT_THROUGH_COMPLETION` for which is which
    and why. This function is the check the halt writers consult, and it
    answers about whatever is in the directory *now*.

    `run_report`'s write (`write_artifact(ledger, "status.md", ...)`) and `escalate`'s are both
    unconditional. A cancellation can arrive at any instant including after a
    terminal node has already written: the
    invocation is still awaiting work (the `AfterMultiAgentInvocationEvent` hooks and the node
    fan-out's `asyncio.gather`) after `run_report`'s synchronous body has returned.

    Overwriting either would be worse than writing nothing. A `status.md` replaced by "cancelled"
    would lose a *finished* run's whole report; an `escalate` `HALT.md` replaced by "cancelled" would
    lose a precise routed reason (`design_rejected`, `tasks_rejected`, …) — the gate's own explanation,
    which nothing can reconstruct.

    **Deliberately not consulted by the two unconditional writers — `escalate` and
    `write_pipeline_halt`.** When the artifact already there is `status.md`, the names differ, both
    documents survive, and the directory visibly
    disagrees with itself. When it is a `HALT.md`, both writers write
    that same name — `os.rename`/`open("w")` replaces silently — so the earlier halt's *document* is gone
    from the run directory, which is the whole of where it ever was, since only the three spec
    documents are copied to the artifacts directory.

    **The bound:** what survives is `trace.jsonl`, which has one event per
    run-level halt and one per `escalate`, so the earlier *reason* is recoverable and the earlier
    *explanation* is not.
    Both documents say the run did not complete, so this is a lost record and not a contradiction, and
    exactly-one still holds. Declining instead would leave the directory
    naming an **earlier** attempt's reason for a run whose current attempt refused for its own, and
    substituting a stale reason for a live one is the worse trade of the two.
    """
    try:
        run_dir = Path(ledger["run_dir"])
        present = [name for name in TERMINAL_ARTIFACTS if (run_dir / name).exists()]
        if not present:
            return None
        # A directory can hold both: the state a resumed run can reach (above). Every caller treats
        # any non-`None` answer as "leave the directory alone", so a joined
        # name changes no behaviour and keeps the record from understating what is there.
        return " and ".join(present)
    # Never raises: this runs while a run is being cancelled, and `Path.exists()` still reaches the
    # filesystem — the checkout may be on NFS, and a ledger may be rehydrated from a deleted run
    # directory. The cautious answer is the sentinel, not `None`: see its comment.
    except Exception:  # noqa: BLE001
        return TERMINAL_ARTIFACT_UNKNOWN


def _cancellation_detail(exc: BaseException | None, *, absorbed: bool) -> str:
    """`HALT.md`'s "Why" for a cancelled run. Two shapes, because two different things are known.

    Neither claims anything was verified or accepted, per the standing invariant: the artifact trail
    below it lists what was *written*, and a written document is one that was produced, not one that
    was checked against a requirement — nothing in this pipeline checks that.

    The exception's message is quoted only when there is one. `str(CancelledError())` is the empty
    string on the overwhelmingly common path, and a fenced empty block reads as a lost message rather
    than as an exception that carries none.
    """
    named = f"`{type(exc).__name__}`" if exc is not None else "a cancellation"
    message = str(exc) if exc is not None else ""
    quoted = f"\n\n```\n{message}\n```" if message.strip() else ""
    if absorbed:
        what = (
            f"The run was **cancelled from outside**, and the cancellation was absorbed somewhere "
            f"below the entry point rather than reaching it: the graph returned a result while a "
            f"cancellation request was still pending on this task. So the graph reported that it had "
            f"finished and the run had not.{quoted}"
        )
    else:
        what = (
            f"The run was **cancelled from outside** while the graph was running, and it stopped "
            f"wherever it had got to. {named} was raised into the awaiting frame and re-raised, so "
            f"the caller that cancelled still sees the cancellation.{quoted}"
        )
    return (
        f"{what}\n\n"
        f"**Nothing in the pipeline decided this.** A cancellation arrives from the caller — an "
        f"`asyncio.wait_for` bounding the invocation, an operator's first Ctrl-C, or a supervisor "
        f"cancelling the task — so there is no gate verdict to read and no pipeline failure to fix. "
        f"The question a human is being asked is why the caller stopped waiting.\n\n"
        f"Whatever is listed below had already been written when the cancellation arrived and is "
        f"untouched. Everything after that point did not run at all: no later role, no build, no "
        f"`status.md`, no traceability matrix and no fulfilment annotation. **None of it is a "
        f"statement that any requirement was met** — nothing in this pipeline checks that, cancelled "
        f"or not. `trace.jsonl` shows how far the run got."
    )


def _record_cancellation(
    ledger: RunLedger,
    exc: BaseException | None,
    *,
    absorbed: bool,
    halt: str,
    existing: str | None,
) -> None:
    """The cancellation's trace event. Never raises, and it is the record even when no file landed.

    `node`/`phase` is `pipeline`/`cancelled`: the same `node` `write_pipeline_halt` uses, with a phase
    that says which of the two happened. Both halves are chosen against every consumer of this log:
    `phase` is **not** `exit`, so `nodes/terminal.py`'s traceability
    matrix ignores it; `node` is **not** `guidance`, so the provenance table ignores it; and `node` is
    neither `tool` nor `model`, so `activity.recount_events` ignores it and no activity counter moves.

    `halt` distinguishes the **four** outcomes rather than leaving a reader to infer them from the run
    directory: `written`, `declined` (a terminal artifact was already there — `existing` names it),
    `unknown` (the run directory could not be read, so whether one was there was never established) and
    `failed` (the write itself did not land). "Declined" and "failed" look identical on disk and mean
    opposite things.

    **`unknown` is kept apart from `declined`.** `terminal_artifact_written` answers with a sentinel
    *string* when it could not
    read the directory at all; a consumer
    counting `declined` as "the exactly-one property held, and here is the document that held it" must
    not count *could-not-tell* as a pass.
    """
    try:
        append_trace(
            ledger,
            {
                "node": "pipeline",
                "phase": "cancelled",
                "reason": RUN_CANCELLED,
                "error": type(exc).__name__ if exc is not None else None,
                # True when the SDK gave a result back with a cancellation still pending, i.e. no
                # exception ever reached the entry point. `error` is `null` on that path for the same
                # reason: there was no exception object to name.
                "absorbed": absorbed,
                "halt": halt,
                "existing": existing,
            },
        )
    # The channel that would report the failure is the thing that has just failed — the trade
    # `annotate_requirements_document` and `cli._close_sandbox` make, and a trace write is a
    # file open per call.
    except Exception:  # noqa: BLE001, S110
        pass


def write_cancellation_halt(
    ledger: RunLedger, exc: BaseException | None = None, *, absorbed: bool = False
) -> str | None:
    """`HALT.md` for a run its caller cancelled. Returns the reason if it wrote, else `None`. Never raises.

    Four properties, and each one is a way to get this wrong:

    **It declines rather than overwrites.** `terminal_artifact_written` is consulted first, so a run
    that had already completed keeps its `status.md` and a routed halt keeps its reason. Exactly one
    terminal artifact, and the one that is there is the one that is true.

    **What that costs the absorbed case.** `cli._drive_or_halt` reaches its `cancelling()` check only
    after `drive()`
    has **returned normally**, which means a terminal node ran, which means an artifact usually exists, so
    the write declines: a graph that writes `status.md` and then absorbs the
    cancellation without `uncancel()` leaves `status.md` saying the run finished, no `HALT.md`, and the
    cancellation recorded **only** in `trace.jsonl` (`absorbed: true`, `halt: "declined"`). The trace
    event is the record of that case. `supersede_earlier_halt` runs inside
    `run_report`, before that node writes, so a cancellation arriving *after* the report is written is
    later than anything it can see.

    **It is entirely synchronous, so it is safe inside a cancellation scope.** Nothing on this path
    awaits — `write_artifact` is `Path.write_text`, `append_trace` is `open(...).write`, `halt_body`
    reaches `Path.is_dir`/`iterdir`/`exists` — and that is a requirement rather than an accident:
    a fresh `await` inside an `except CancelledError:` handler is itself
    cancelled by the *next* `cancel()` (which is what `asyncio.run`'s shutdown and any supervisor do),
    while a synchronous write in the same handler completes and the file lands. `asyncio.shield` is the
    wrong reach here for the same reason: a shield has to be awaited. If this ever needs an `await`,
    move the write out of the cancel scope instead of shielding it.

    **It cannot raise, and it records the cancellation even when the document does not land.** A
    cancelled run is already losing its report; it must not also lose the one line saying why. The
    trace event is appended on all four outcomes — with one bound: `append_trace` needs
    `ledger["run_dir"]` too, so a ledger
    that has lost it records *nothing*, the write and the trace event failing for the same reason.
    That is a ledger the run could not have written any artifact from either, and the
    alternative — raising out of a handler that is unwinding a cancellation — is worse than the silence.

    **It does not swallow anything.** It returns; the caller re-raises. `asyncio.timeout.__aexit__`
    converts to `TimeoutError`
    only when a `CancelledError` is in flight, so a swallowed cancellation makes
    `asyncio.wait_for` **return the value** and a harness-killed trial journal as a scored completion.
    """
    # Both start at the cautious answer, because the first thing that can fail is finding out whether
    # anything is there: if `terminal_artifact_written` itself raised, the trace should say the state of
    # the run directory was never established rather than imply it was empty.
    existing: str | None = TERMINAL_ARTIFACT_UNKNOWN
    halt = "failed"
    try:
        existing = terminal_artifact_written(ledger)
        if existing is None:
            write_artifact(
                ledger,
                "HALT.md",
                halt_body(ledger, RUN_CANCELLED, _cancellation_detail(exc, absorbed=absorbed)),
            )
            halt = "written"
        elif existing == TERMINAL_ARTIFACT_UNKNOWN:
            # Not `declined`: nothing was observed to decline in favour of. The write is still skipped —
            # the cautious behaviour the sentinel exists for — and the label says which of the two
            # reasons it was skipped for. See `_record_cancellation`.
            halt = "unknown"
        else:
            halt = "declined"
    # Deliberately broad and deliberately not fatal: an unwritable run directory must not turn a
    # cancellation into a second exception raised out of a handler that is unwinding one already.
    except Exception:  # noqa: BLE001
        halt = "failed"
    _record_cancellation(ledger, exc, absorbed=absorbed, halt=halt, existing=existing)
    return RUN_CANCELLED if halt == "written" else None


# --- the graph-did-not-complete halt --------------------------------------------------------------
#
# `builder.set_execution_timeout(settings.execution_timeout_seconds)` in `graph.py` is the
# product's own whole-graph budget (`AA_EXECUTION_TIMEOUT`) and it **does not
# raise**. `Graph._execute_graph`'s `while ready_nodes:` loop calls
# `GraphState.should_continue(...)` before each batch and, when it says stop:
#
#     self.state.status = Status.FAILED
#     logger.debug("reason=<%s> | stopping execution", reason)
#     return
#
# Nothing raises. `stream_async` then leaves the status alone (`if self.state.failed_nodes:` is false and
# `elif self.state.status == Status.EXECUTING:` is false, because it is already FAILED), builds the
# result and yields it. So `invoke_async` **returns** `GraphResult(status=FAILED)` and every frame above
# it succeeds; without a halt written here the run directory would hold no terminal artifact.
#
# What lives here is the same split as the cancellation halt above: this module owns the prose, the
# reading of the result object, and the exactly-one check; `cli.py` owns the control flow and the exit
# code. `autonomous_agent/harness/abx_harness.py` drives `cli.drive()` directly rather than
# `run_pipeline`, so it does not go through this path.

#: What `graph_outcome` records where a status name belongs when the result object carried nothing
#: readable. A sentinel *string*, on the discipline `TERMINAL_ARTIFACT_UNKNOWN` uses: it is not
#: `Status.COMPLETED.value`, so an unreadable status halts rather than being waved through, and the trace
#: keeps "could not be read" distinguishable from any status the SDK actually has.
UNREADABLE_STATUS = "(unreadable: the result carried no readable status)"

#: How the graph stopped, as far as the `GraphResult` establishes it — four values, and none of them
#: names a *cause*. This is the machine-readable half of `_incomplete_detail`'s prose and it is what a
#: reader of `trace.jsonl` should filter on rather than grepping English.
#:
#: * `limit` — status FAILED with **no** failed node. That is reached on exactly one route,
#:   the `should_continue` check above, whose two limits are the execution timeout and
#:   `max_node_executions`. `graph.py` sets only the first and never the second, so a
#:   `limit` stop *is* the timeout — but that is an inference from two files outside the object, and the
#:   object itself says nothing, so the reason stays `graph_not_completed` and the prose says which is
#:   which.
#: * `node_failure` — status FAILED with at least one node reporting FAILED. A node that *raises* never
#:   arrives here (`Graph._execute_node` re-raises to stop the graph, and `cli._drive_or_halt`'s
#:   `except Exception` turns that into `PIPELINE_ERROR`), so this is the narrower case of a node
#:   *returning* a failed result — which only a `MultiAgentBase` executor can do, and the one this graph
#:   has (`nodes/integration.IntegrationNode`) deliberately never does.
#: * `unclassified` — status FAILED and the failed-node count was not readable, so which of the two
#:   above it was is unknown. Named rather than defaulted to either, for the reason `None` means "not
#:   said" everywhere else here.
#: * `unexpected_status` — the status was neither COMPLETED nor FAILED, or was unreadable. `INTERRUPTED`
#:   cannot reach it (`cli.drive` loops until the graph stops asking) and `PENDING`/`EXECUTING` would be
#:   an SDK contract change, so this is the branch that exists so a future status cannot be silently
#:   read as a success.
STOP_LIMIT = "limit"
STOP_NODE_FAILURE = "node_failure"
STOP_UNCLASSIFIED = "unclassified"
STOP_UNEXPECTED_STATUS = "unexpected_status"

#: How many executed / failed node ids are quoted in the halt and the trace event. The graph has few
#: nodes, so this bounds nothing that occurs normally; it is here because these lists come off an
#: object this module does not own, and an unbounded interpolation into a document is the shape
#: `activity.truncate` exists for.
_MAX_NODE_IDS = 24


class GraphOutcome(NamedTuple):
    """Everything a `GraphResult` says about not having completed, as plain data. Built by `graph_outcome`.

    A value type rather than the SDK object, for the same reason `nodes/integration.py::_refusal_facts`
    returns fields instead of prose: the writer, the trace event and the caller's exception message all
    need the same handful of facts, and re-reaching into an object whose attribute access can raise from
    three places is three chances to raise on a failure path.

    Every field is either a fact the object carried or `None` meaning **the object did not say** — the
    rule kept here because a zero would read as "no nodes failed" and that is precisely the
    distinction `limit` versus `unclassified` turns on.
    """

    #: The status *name* (`Status.<X>.value`), or `UNREADABLE_STATUS`.
    status: str
    #: Which of the four shapes above, computed by `graph_outcome` so nothing else has to.
    stop: str
    #: Node ids in `execution_order`, truncated to `_MAX_NODE_IDS`. Empty is meaningful: a graph
    #: stopped by a budget too small to run any node ran none.
    executed: tuple[str, ...]
    #: Node ids whose own `NodeResult.status` is FAILED. `()` with `failed_count` 0 means none failed;
    #: `()` with `failed_count` unreadable or non-zero means the ids could not be recovered.
    failed: tuple[str, ...]
    #: `GraphResult.failed_nodes`, the SDK's own count. `None` when it was not readable.
    failed_count: int | None
    #: `GraphResult.execution_time`, milliseconds, as the graph measured it. `None` when not readable.
    execution_time_ms: int | None
    #: The budget the *product* declared and handed to `set_execution_timeout`, in seconds — passed in
    #: by `cli.py` from `settings.execution_timeout_seconds`, **not** read off the graph. `None` when the
    #: caller did not supply it, which is what a direct call to `_drive_or_halt` in a test does.
    budget_s: int | None

    @property
    def completed(self) -> bool:
        """True only for a status that names a completed graph. Everything else halts."""
        return self.status == Status.COMPLETED.value


def _attribute(obj: Any, name: str) -> Any:
    """One attribute, or `None` even when the lookup itself raises. Cannot raise.

    The same guard `nodes/integration.py::_attr` states at length and for the same reason: `getattr(...,
    None)` covers a *missing* attribute, not a property that raises, and the objects read here come from
    the SDK rather than from this repo.
    """
    try:
        return getattr(obj, name, None)
    except Exception:  # noqa: BLE001 - see the docstring
        return None


def _readable_int(value: Any) -> int | None:
    """An `int` that is not a `bool`, or `None`. The house test, spelled once."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _node_ids(values: Any) -> tuple[str, ...]:
    """The `node_id`s of an iterable of graph nodes, bounded, and it cannot raise.

    Guarded end to end because `execution_order` is a list of SDK objects: iterating it runs their
    `__iter__`, and `node_id` is an attribute a future SDK could compute. This runs on a failure path
    whose whole purpose is to produce a document, so a missing node name must cost a name and not the
    document.

    `is None` and not `values or ()`: `or`
    truth-tests an object this module did not build, and an object whose `__bool__` raises or lies would
    turn the absence of one node name into a silently empty list.
    """
    out: list[str] = []
    if values is None:
        return ()
    try:
        for node in values:
            if len(out) >= _MAX_NODE_IDS:
                break
            name = getattr(node, "node_id", None)
            if isinstance(name, str):
                out.append(name)
    except Exception:  # noqa: BLE001 - see the docstring
        return tuple(out)
    return tuple(out)


def _failed_node_ids(result: Any) -> tuple[str, ...]:
    """The ids in `GraphResult.results` whose own `NodeResult.status` is FAILED. Cannot raise.

    Read from `results` rather than from `failed_nodes`, which is an `int` on the result object (it is
    `len(state.failed_nodes)`, the set itself never leaving the graph). The count answers "did any node
    fail"; only this answers "which one", and which one is the first thing a human reading the halt
    wants.
    """
    out: list[str] = []
    try:
        results = getattr(result, "results", None)
        if not isinstance(results, dict):
            return ()
        for name, node_result_in in results.items():
            if len(out) >= _MAX_NODE_IDS:
                break
            status = getattr(getattr(node_result_in, "status", None), "value", None)
            if isinstance(name, str) and status == Status.FAILED.value:
                out.append(name)
    except Exception:  # noqa: BLE001 - see `_node_ids`
        return tuple(out)
    return tuple(out)


def graph_outcome(result: Any, *, budget_s: int | None = None) -> GraphOutcome:
    """Read a `GraphResult` for whether the run completed, and for what it says if it did not. Never raises.

    **What the object lets us tell apart, exactly.** It carries the graph's final `status`, a count of
    failed nodes, the per-node `results` (each with its own status), the `execution_order`, and the
    graph's own `execution_time` in milliseconds. So "no node failed" and "node X reported FAILED" are
    facts, and the four `stop` shapes above are derived from them.
    **What it does not carry is the reason.** `GraphState.should_continue` returns
    `(False, "Execution timed out: 3600s")` or `(False, "Max node executions reached: N")`, and
    `_execute_graph` passes that string to `logger.debug` and drops it — it is on no attribute of the
    state and on no field of the result. A timed-out result
    is `status=FAILED, failed_nodes=0` and is **indistinguishable, on the object alone**, from a
    node-execution cap that the product never sets. Hence: `stop == STOP_LIMIT` is asserted as a fact,
    "it was the timeout" is offered as what the configuration implies, and the halt reason names neither.
    The one number that *does* corroborate is `execution_time_ms` against `budget_s`, and it is reported
    as two figures rather than folded into a verdict.

    `status` is read as `Status.<X>.value` rather than compared against the enum, so a stand-in that
    hands back a plain string works and nothing here spells `"completed"` as a literal.

    Cannot raise, and that is a requirement rather than tidiness: this is called after `drive()` has
    already returned, so anything raised here would be a brand-new exception on the one path that exists
    to stop a run ending without an explanation.
    """
    status = UNREADABLE_STATUS
    try:
        raw = getattr(result, "status", None)
        name = getattr(raw, "value", None)
        if isinstance(name, str):
            status = name
        elif isinstance(raw, str):
            status = raw
    except Exception:  # noqa: BLE001 - an arbitrary object's attribute access can raise
        status = UNREADABLE_STATUS

    failed_count = _readable_int(_attribute(result, "failed_nodes"))
    executed = _node_ids(_attribute(result, "execution_order"))
    failed = _failed_node_ids(result)
    elapsed = _readable_int(_attribute(result, "execution_time"))

    if status == Status.FAILED.value:
        if failed_count is None:
            stop = STOP_UNCLASSIFIED
        elif failed_count > 0:
            stop = STOP_NODE_FAILURE
        else:
            stop = STOP_LIMIT
    elif status == Status.COMPLETED.value:
        # Recorded for completeness and never used: the caller branches on `.completed`. Spelling it as
        # its own arm keeps `unexpected_status` meaning what its comment says instead of quietly
        # collecting the success case too.
        stop = ""
    else:
        stop = STOP_UNEXPECTED_STATUS

    return GraphOutcome(
        status=status,
        stop=stop,
        executed=executed,
        failed=failed,
        failed_count=failed_count,
        execution_time_ms=elapsed,
        budget_s=budget_s,
    )


def _quoted_ids(ids: tuple[str, ...]) -> str:
    return ", ".join(f"`{name}`" for name in ids) if ids else "(none)"


def _elapsed_against_budget(outcome: GraphOutcome) -> str:
    """The two figures, side by side, with no verdict drawn from them.

    Deliberately not "so it timed out": the comparison reproduces the arithmetic `should_continue` did,
    but `should_continue`'s own answer is not on the object (see `graph_outcome`), and a sentence that
    concluded from these two numbers would be asserting a cause the result does not carry. The numbers
    are what an operator needs anyway — the budget is the thing they would change.
    """
    seconds = (
        "not reported"
        if outcome.execution_time_ms is None
        else f"{outcome.execution_time_ms / 1000:.1f} s"
    )
    budget = "not recorded" if outcome.budget_s is None else f"{outcome.budget_s} s"
    return (
        f"The graph reported **{seconds}** of execution against the budget this run declared, "
        f"**{budget}** (`AA_EXECUTION_TIMEOUT`, handed to `set_execution_timeout` in `graph.py`)."
    )


def _incomplete_detail(outcome: GraphOutcome) -> str:
    """`HALT.md`'s "Why" for a graph that reported a non-completed status.

    Four shapes, one per `stop` value, and every one of them says what the object established and stops
    there. The shared closing paragraph carries the two things a reader of *any* of them needs: that
    nothing raised (so there is no exception to look for, and no traceback anywhere), and that whatever
    is listed in the artifact trail was written before the graph gave up and is not a statement that any
    requirement was met — nothing in this pipeline checks that, on any path.

    **The contradiction case deliberately has no shape here**, and that is a consequence of the writer
    rather than an omission: `write_incomplete_halt` only renders this when the run directory holds *no*
    terminal document, so a `status.md` that disagrees with the graph is by construction never a document
    this function is writing about. It is reported in the trace event and in the caller's one sentence
    instead — see `write_incomplete_halt`.

    **No clause draws a conclusion the facts do not carry.** The limit shape does not say "nothing in
    the pipeline went wrong": `nodes/integration.py` catches an Executer failure and substitutes a
    **completed** node result, so a run where a role raised reaches this writer with
    `failed_nodes == 0`. And the closing paragraph says neither "no build" nor "a build was
    attempted": `nodes/integration.py` catches an exception out of the stage and returns
    `_unfinished_report`
    (`build_ok=False`, `compiled=None`, `workspace_present=None`, `did_not_finish` set) with
    `Status.COMPLETED`, so the node is in `execution_order` having attempted nothing, with an
    `executer`/`unfinished` event in `trace.jsonl` saying so; and a finished stage can report
    `workspace_present: false`, i.e. nothing to build. So the list says the build **stage** ran and says
    nothing about a build, and that is all the prose claims.
    """
    if outcome.stop == STOP_LIMIT:
        what = (
            f"The graph stopped at one of its own **execution limits** and reported "
            f"`{outcome.status}` without raising anything. No node failed — the result's failed-node "
            f"count is 0 — so no node *reported* a failure, and the graph ran out of the allowance it "
            f"was built with and returned. **That is not the same as nothing having gone wrong:** a "
            f"failure inside the integration pass is caught by `nodes/integration.py` and substituted with a "
            f"completed result, recorded as an `integration`/`unfinished` event in `trace.jsonl` and "
            f"nowhere in this count, so read that log before concluding the run was healthy.\n\n"
            f"{_elapsed_against_budget(outcome)} The two limits the SDK checks are that budget and a "
            f"maximum node count; this pipeline configures **only** the budget (`graph.py` calls "
            f"`set_execution_timeout` and never `set_max_node_executions`), so the budget is what was "
            f"reached. **That last step is an inference from the configuration, not something the "
            f"result says**: the SDK logs its own reason string and puts it on no field, so a human "
            f"wanting it verbatim needs the debug log."
        )
    elif outcome.stop == STOP_NODE_FAILURE:
        what = (
            f"The graph reported `{outcome.status}` because at least one node reported a failed "
            f"result — {outcome.failed_count} of them — without raising: {_quoted_ids(outcome.failed)}. "
            f"An exception out of a node takes a different route entirely (it re-raises and this run "
            f"would have halted on `{PIPELINE_ERROR}` instead — except the integration pass, whose failures "
            f"`nodes/integration.py` catches and reports as a completed node), so what happened here is a "
            f"node that *returned* a failure. Why it did is in that node's own record, not in the "
            f"graph's.\n\n"
            f"{_elapsed_against_budget(outcome)}"
        )
    elif outcome.stop == STOP_UNCLASSIFIED:
        what = (
            f"The graph reported `{outcome.status}` without raising, and the result's failed-node "
            f"count could not be read — so whether a node failed or the graph hit one of its own "
            f"execution limits is **not established**. Both are recorded as possibilities rather than "
            f"one being picked.\n\n{_elapsed_against_budget(outcome)}"
        )
    else:
        what = (
            f"The graph returned a result whose status is `{outcome.status}`, which is neither "
            f"completed nor failed, and it raised nothing. This is not a state the pipeline has an "
            f"account of: an interrupted graph is answered and re-invoked rather than returned, so "
            f"either the SDK's contract has changed or the object handed back was not the one this "
            f"code expects. It is reported exactly as read rather than guessed at.\n\n"
            f"{_elapsed_against_budget(outcome)}"
        )

    # What did *not* run is read off the executed list rather than assumed: `executer` can be in it,
    # and on an implementing run with a container that node is the build.
    # `run_report` is the one node this branch can rule out for certain — this prose is only rendered when
    # the run directory holds no terminal document at all (see the docstring and `write_incomplete_halt`).
    #
    # **The branch withholds a claim in both directions.** Being in the
    # executed list is evidence that the build *stage* ran and no evidence about a build: the stage catches
    # its own failures and reports them as a completed node (`nodes/integration.py`), and it can also report
    # that there was no workspace to build. So neither "no build" nor "a build was attempted" is available
    # here, and the prose says what the list says and points at the log that holds the rest.
    if INTEGRATION_NODE in outcome.executed:
        after = (
            f"Nothing after the last of them ran at all. **`{INTEGRATION_NODE}` is among them, so this halt "
            f"claims neither that there was a build nor that there was none** — that node running is the "
            f"build *stage*, which is not the same fact. The stage catches its own failure and reports it "
            f"as a completed node (`build_ok: false`, `did_not_finish` set, nothing compiled), and a stage "
            f"that finished can report that there was no workspace to build, so it appears in this list "
            f"identically whether it built, failed to, or never tried. Its `IntegrationReport` died with the "
            f"result this halt was written from, so what remains of that stage is whatever names "
            f"`{INTEGRATION_NODE}` in `trace.jsonl` — its own tool calls, and an `unfinished` event if the "
            f"stage caught a failure — and that is the only account of which of the three happened. What "
            f"does not exist is the "
            f"reporting: no `{STATUS_DOCUMENT}`, no build line, no traceability matrix and no fulfilment "
            f"annotation."
        )
    else:
        after = (
            f"Nothing after the last of them ran at all — no later role, no build, no "
            f"`{STATUS_DOCUMENT}`, no traceability matrix and no fulfilment annotation."
        )
    return (
        f"{what}\n\n"
        f"**Nothing raised, which is why this needed its own halt.** The graph handed a result back and "
        f"every frame above it returned normally; before 2026-08-19 that meant a run directory with no "
        f"terminal document at all and a console reporting `run complete`. Nodes that ran, in order: "
        f"{_quoted_ids(outcome.executed)}. {after}\n\n"
        f"Whatever is listed below had already been written when the graph gave up and is untouched. "
        f"**None of it is a statement that any requirement was met** — nothing in this pipeline checks "
        f"that. `trace.jsonl` shows how far the run got."
    )


def _record_incomplete(
    ledger: RunLedger, outcome: GraphOutcome, *, halt: str, existing: str | None
) -> None:
    """The trace event for a graph that did not complete. Never raises, and it is the record when no file lands.

    `node`/`phase` is `pipeline`/`not_completed`, chosen against every consumer of this shared log
    exactly as `_record_cancellation`'s is: `phase` is **not** `exit`, so the traceability matrix
    ignores it; `node` is **not** `guidance`, so the provenance table ignores it; and `node` is neither
    `tool` nor `model`, so `activity.recount_events` ignores it and no activity counter moves.

    `halt` carries the same four outcomes the cancellation event does, and for the same reason —
    `declined` and `failed` look identical on disk and mean opposite things. `stop` is the four-way
    classification, `contradiction` is the one boolean a reader should be able to filter on without
    parsing prose, and every figure the halt quotes is here as data so a consumer never has to.
    """
    try:
        append_trace(
            ledger,
            {
                "node": "pipeline",
                "phase": "not_completed",
                "reason": GRAPH_NOT_COMPLETED,
                "status": outcome.status,
                "stop": outcome.stop,
                "failed_nodes": outcome.failed_count,
                "failed": list(outcome.failed),
                "executed": list(outcome.executed),
                "execution_time_ms": outcome.execution_time_ms,
                "budget_s": outcome.budget_s,
                "halt": halt,
                "existing": existing,
                # True only when a `status.md` is present, i.e. when the directory holds two records
                # that disagree. A routed `HALT.md` beside this does *not* contradict it — both say the
                # run did not complete — so flagging that too would make the field useless for the
                # question it exists to answer.
                "contradiction": existing is not None and STATUS_DOCUMENT in existing,
            },
        )
    # The channel that would report the failure is the thing that has just failed — the trade
    # `_record_cancellation`, `annotate_requirements_document` and `cli._close_sandbox` make.
    except Exception:  # noqa: BLE001, S110
        pass


def write_incomplete_halt(ledger: RunLedger, outcome: GraphOutcome) -> str | None:
    """`HALT.md` for a graph that reported a non-completed status. Returns the reason if it wrote, else `None`.

    A sibling of `write_cancellation_halt` in every structural respect, deliberately: same
    exactly-one check, same four `halt` labels, same never-raises guarantee, same "returns what actually
    landed so the caller's one sentence can be worded from it". The differences are the reason, the prose
    and one addition — the contradiction.

    **It declines rather than overwrites.** `terminal_artifact_written` is consulted first, so a routed
    `escalate` halt keeps its precise reason and a completed run keeps its report.

    **A `status.md` beside a non-completed status is a contradiction, and this reports it rather than
    resolving it.** The two records disagree about whether the run completed; nothing here can tell which
    is true, so the write still declines, the contradiction is stated in the trace event
    (`contradiction: true`) and in the caller's message, and both documents are left alone. Reachable
    by one route — `resume_pipeline` replays into the *same* run directory, so
    run -> complete -> resume -> stop-at-a-limit ends with a `status.md` from the first attempt and a
    graph that did not complete on the second. `terminal_artifact_written` is attempt-blind and says so.
    `supersede_earlier_halt` does not reach this case: it moves a *halt* aside when a completion
    supersedes it, and it runs inside `run_report`. Here it is the completion that is the earlier attempt
    and the non-completion that is later, so the stale document is the `status.md` — and rewriting or
    moving a finished run's whole report on the strength of a graph that gave up is a far larger claim
    than moving a halt whose own prose the directory contradicts.

    **It cannot raise**, because it is called from the frame that exists to guarantee a run explains
    itself.
    Every failure degrades to `halt: "failed"` and the trace event is still attempted.

    **It swallows nothing.** It returns; `cli._drive_or_halt` raises `RunNotCompleted`, which is what
    stops the console reporting success.
    """
    # Both start at the cautious answer for the reason `write_cancellation_halt` states: if finding out
    # what is already there is what failed, the record must say the directory's state was never
    # established rather than imply it was empty.
    existing: str | None = TERMINAL_ARTIFACT_UNKNOWN
    halt = "failed"
    try:
        existing = terminal_artifact_written(ledger)
        if existing is None:
            write_artifact(
                ledger,
                "HALT.md",
                halt_body(ledger, GRAPH_NOT_COMPLETED, _incomplete_detail(outcome)),
            )
            halt = "written"
        elif existing == TERMINAL_ARTIFACT_UNKNOWN:
            halt = "unknown"
        else:
            halt = "declined"
    # Deliberately broad and deliberately not fatal: see the docstring.
    except Exception:  # noqa: BLE001
        halt = "failed"
    _record_incomplete(ledger, outcome, halt=halt, existing=existing)
    return GRAPH_NOT_COMPLETED if halt == "written" else None


# --- the graph that completed having skipped a node -----------------------------------------------
#
# A graph can report `COMPLETED`, raise nothing and show no pending cancellation while a node it was
# built with never ran. The mechanism: with a node whose body raises `asyncio.CancelledError`,
# `Graph._stream_node_to_queue` catches only `Exception`, so the `CancelledError` leaves the node's task
# uncaught; `_execute_nodes_parallel`'s `finally` ends on
# `asyncio.gather(*tasks, return_exceptions=True)`, which absorbs it; and `_find_newly_ready_nodes` then
# treats the whole batch as completed regardless.
# So the node is missing from `execution_order` and its successors run anyway.
#
# What that leaves in the run directory depends on the node:
#
#   * **`executer` absorbed on an implementing run** — `run_report` still runs and writes a
#     `status.md` reading `**Mode:** implemented` with **no build line in it at all**.
#   * **`run_report`, or `escalate` on a run that routed to it** — the run directory holds the
#     documents produced so far and **no terminal document of any kind**. These are the shapes where
#     the halt below actually writes.
#   * **any other node** — a skipped node's successors still run, so a
#     skipped gate's *successor gate* sees no payload and refuses with a routed `HALT.md` whose
#     reason (`malformed_payload`, `design_rejected`, `tasks_rejected`) names a bad document when
#     the truth is that a node never ran.
#
# **What is checked here is a route, not a node count.** The
# node *set* is useless as an expectation: this graph has two terminal nodes and every legitimate run
# reaches exactly one, so `execution_order` is a proper subset of the node set on **every** run.
# What is checked instead is the property the SDK's own readiness rule guarantees — a node
# becomes ready only when a node with an edge into it has just finished — so on any run that followed the
# graph, every executed node other than an entry point has an executed predecessor, and every executed
# node that is not a terminal node has an executed successor. Both are read off the built graph's own
# edges, so the check knows nothing about this pipeline's node names and cannot drift from them.
#
# The split is `write_incomplete_halt`'s: this module owns the prose, the reading of the two objects and
# the exactly-one check; `cli.py` owns the control flow, the ordering against the two checks that come
# before it, and the exit code.

#: What `graph_completeness` records under `checked` when it really checked. Anything else is one of the
#: four values below and means the check **did not run** — recorded rather than defaulted to "complete",
#: because a check must be able to tell "nothing is wrong" from "I could not look".
COMPLETENESS_CHECKED = "checked"
#: The graph object carried no readable topology — no node dict, no edges, an entry point set that is
#: empty or names something absent, or an edge whose endpoints could not be read. **An empty edge set is
#: deliberately unreadable rather than "a graph with no edges"**: with no edges, every node has no
#: predecessor and no successor, so a check run against it would flag every node of every healthy run.
#: That false positive is closed by refusing to
#: check rather than by trusting an attribute name.
COMPLETENESS_SHAPE_UNREADABLE = "shape_unreadable"
#: `GraphOutcome.executed` is truncated at `_MAX_NODE_IDS`, so a graph with more nodes than that would
#: present a genuinely incomplete list as if it were the whole route. The graph has fewer nodes than
#: that, so this is a guard against a larger graph.
COMPLETENESS_EXECUTED_TRUNCATED = "executed_list_truncated"
#: A node ran that the graph does not have. The result and the topology disagree about which graph this
#: was, and neither is authoritative here, so nothing is concluded.
COMPLETENESS_UNKNOWN_NODE = "executed_node_not_in_graph"
#: The check itself failed. Distinct from `shape_unreadable`, which is a fact about the object read; this
#: one says the reading raised, which is a defect in this module.
COMPLETENESS_CHECK_FAILED = "check_failed"

#: The three shapes of "a node the graph was built with never ran", as they are recorded in
#: `trace.jsonl`. Each names an **observation** and none names a cause — see `NODE_NEVER_RAN`.
#:
#: * `missing_predecessor` — a node ran and **none** of the nodes with an edge into it ran. Nothing in
#:   the graph could have made it ready. This is the shape an absorbed `executer` takes:
#:   `run_report`'s only predecessor on an implementing graph is `executer`.
#: * `missing_successor` — a node ran, is not a terminal node, and none of the nodes it leads to ran.
#:   The run stopped at a node that had somewhere to go. This is the shape a skipped *gate* takes: the
#:   gate's predecessor ran and then nothing did.
#: * `nothing_ran` — the graph reported completing having run no node at all. A defence: a budget
#:   too small to run a node reports `FAILED`, which `cli._drive_or_halt` catches one
#:   check earlier.
GAP_MISSING_PREDECESSOR = "missing_predecessor"
GAP_MISSING_SUCCESSOR = "missing_successor"
GAP_NOTHING_RAN = "nothing_ran"

#: The trace `phase` for the halt, under `node: "pipeline"`. Chosen against every consumer of this shared
#: log exactly as `_record_cancellation`'s and `_record_incomplete`'s are: `phase` is **not** `exit`, so
#: neither `_joins` nor the traceability matrix sees it; `node` is **not** `guidance`, so the provenance
#: table ignores it; and `node` is neither `tool` nor `model`, so `activity.recount_events` ignores it and
#: no activity counter moves — a node that never ran made no tool call to count.
NEVER_RAN_PHASE = "never_ran"
#: The trace `phase` for "the check could not run", same node, same three clearances. Emitted **only** for
#: the four unchecked values and never for a healthy run, like `_record_supersession`: a line on
#: every completing run would be noise a consumer has to filter, while an unchecked run that logged
#: nothing would be indistinguishable from a checked one.
COMPLETENESS_UNCHECKED_PHASE = "completeness_unchecked"


class GraphShape(NamedTuple):
    """A built graph's topology as plain data: node ids, entry points, and both edge directions.

    **Derived from the built `Graph` object rather than declared a second time.** A literal node set
    would be the wrong shape of answer — the expectation is a set of **edges**, not a set of nodes,
    because every legitimate run omits one of the two terminal nodes — and a second declaration of the
    edges (beside the `add_edge` calls, or recomputed from `settings.implement_code`) could drift from
    the builder and make **every** healthy run halt.
    So the shape is read off the same object whose result is being checked, at the moment it is checked.
    A node or an edge added to `build_graph` is in here for free, and there is no second declaration to
    keep in step.
    **The cost:** this reads SDK attributes — `Graph.nodes`, `Graph.edges`, `Graph.entry_points`,
    `GraphNode.node_id`, `GraphEdge.from_node`/`to_node`, all public constructor parameters — as this
    module reads `GraphResult` in
    `graph_outcome`. Every read is guarded and the failure is `readable=False`, which **declines to
    check** rather than concluding anything — so an SDK that renamed one of them would disable this
    audit loudly in `trace.jsonl` rather than start halting healthy runs.
    """

    #: False when nothing below can be trusted. Every other field is then empty and no check may run.
    readable: bool
    #: Every node id in the graph.
    nodes: frozenset[str]
    #: The entry point ids. Exempt from the predecessor rule, because nothing routes to them.
    entry: frozenset[str]
    #: node id -> the ids with an edge **into** it.
    predecessors: dict[str, frozenset[str]]
    #: node id -> the ids its edges lead **to**.
    successors: dict[str, frozenset[str]]

    @property
    def sinks(self) -> frozenset[str]:
        """The terminal nodes: no outgoing edge, so reaching one legitimately ends the run.

        Computed rather than named, so `run_report` and `escalate` are not spelled anywhere in this
        section. A future third terminal node is covered without an edit here.
        """
        return frozenset(name for name in self.nodes if not self.successors.get(name))


_UNREADABLE_SHAPE = GraphShape(False, frozenset(), frozenset(), {}, {})


def graph_shape(graph: Any) -> GraphShape:
    """Read a built graph's topology. Never raises; answers `readable=False` when anything is off.

    Every rejection below is a case where checking would be worse than not checking, and they are
    rejections rather than partial reads for that reason:

    * **no node dict, or a node id that is not a string** — there is nothing to compare an execution
      order against;
    * **no edges at all** — see `COMPLETENESS_SHAPE_UNREADABLE`: with an empty edge set every node looks
      orphaned and every healthy run would be flagged;
    * **an edge whose endpoints are unreadable or name a node the graph does not have** — a partially
      read edge set is a *wrong* topology, and a wrong topology produces false positives, so one bad edge
      discards the lot;
    * **no entry points, or an entry point the node dict does not have** — the entry point is the one
      node exempt from the predecessor rule, so getting it wrong flags the first node of every run.
    """
    try:
        nodes = getattr(graph, "nodes", None)
        if not isinstance(nodes, dict) or not nodes:
            return _UNREADABLE_SHAPE
        ids = frozenset(name for name in nodes if isinstance(name, str))
        if len(ids) != len(nodes):
            return _UNREADABLE_SHAPE

        entry_points = getattr(graph, "entry_points", None)
        if entry_points is None:
            return _UNREADABLE_SHAPE
        entry = frozenset(
            name
            for name in (_attribute(node, "node_id") for node in entry_points)
            if isinstance(name, str)
        )
        if not entry or not entry <= ids:
            return _UNREADABLE_SHAPE

        edges = getattr(graph, "edges", None)
        if edges is None:
            return _UNREADABLE_SHAPE
        predecessors: dict[str, set[str]] = {name: set() for name in ids}
        successors: dict[str, set[str]] = {name: set() for name in ids}
        counted = 0
        for edge in edges:
            source = _attribute(_attribute(edge, "from_node"), "node_id")
            target = _attribute(_attribute(edge, "to_node"), "node_id")
            if not isinstance(source, str) or not isinstance(target, str):
                return _UNREADABLE_SHAPE
            if source not in ids or target not in ids:
                return _UNREADABLE_SHAPE
            successors[source].add(target)
            predecessors[target].add(source)
            counted += 1
        if not counted:
            return _UNREADABLE_SHAPE
        return GraphShape(
            readable=True,
            nodes=ids,
            entry=entry,
            predecessors={name: frozenset(values) for name, values in predecessors.items()},
            successors={name: frozenset(values) for name, values in successors.items()},
        )
    # Cannot raise: this runs after the graph has returned, on the path whose whole job is to make a run
    # explain itself. `graph.edges` is a set of SDK dataclasses and iterating it runs their `__iter__`.
    except Exception:  # noqa: BLE001 - see the docstring
        return _UNREADABLE_SHAPE


class NodeGap(NamedTuple):
    """One observation of the form "this node never ran, and the graph's edges say it should have".

    Three fields and no verdict: `kind` is which of the three shapes it is, `ran` is the node that *did*
    run and whose edges make the absence a contradiction (empty for `nothing_ran`, where no node ran at
    all), and `never_ran` names the nodes joined to it that did not. Nothing here says **why**.
    """

    kind: str
    ran: str
    never_ran: tuple[str, ...]


class Completeness(NamedTuple):
    """Whether a returned graph's `execution_order` is a route its own edges permit. Built by `graph_completeness`.

    A value type for the reason `GraphOutcome` and `Supersession` are: the halt's prose, the trace event
    and the caller's exception message need the same facts, and re-deriving them would be three chances to
    disagree.
    """

    #: `COMPLETENESS_CHECKED`, or one of the four values that mean the check did not run.
    checked: str
    #: The status the graph reported, carried so the record shows what this halt contradicts. It is
    #: normally `completed` — `cli._drive_or_halt` checks the status first, so a non-completed graph never
    #: reaches here on the shipped path.
    status: str
    #: `GraphOutcome.executed`, unchanged.
    executed: tuple[str, ...]
    #: Node ids in the graph that are not in `executed`. **Context, not a verdict**: on every legitimate
    #: run this is non-empty, because one of the two terminal nodes is always among them.
    absent: tuple[str, ...]
    #: The terminal nodes that ran. Empty means the run reached neither, so nothing wrote a document.
    reached: tuple[str, ...]
    #: The observations. Empty means the route checks out — or, with `checked` not `COMPLETENESS_CHECKED`,
    #: that nothing was looked at.
    gaps: tuple[NodeGap, ...]

    @property
    def broken(self) -> bool:
        """True only on a positive finding. An unchecked run is never broken — it is unchecked."""
        return bool(self.gaps)

    @property
    def never_ran(self) -> tuple[str, ...]:
        """Every node a gap names, deduplicated and sorted.

        **Each one really did not run** — it is absent from `execution_order` — and each is named because an
        *executed* node's edges join it. It is **not** a claim that every one of them was required: where a
        node has several predecessors, its gap names them all and the fact is that *at least one* should
        have run. `escalate` is the node this matters for, with three. Use `headline` or the `gaps`
        themselves for a sentence that claims only what a single observation supports.
        """
        return tuple(sorted({name for gap in self.gaps for name in gap.never_ran}))

    @property
    def headline(self) -> str:
        """The first observation as one precise clause, for the caller's one-line exception message.

        Built from one gap rather than from `never_ran`, for the reason that property's docstring gives: a
        union over-claims where a node has several predecessors. The exception message quotes this and
        counts the rest rather than listing a set nobody can interpret from a single line.
        """
        if not self.gaps:
            return "no observation"
        first = self.gaps[0]
        named = _quoted_ids(first.never_ran)
        if first.kind == GAP_NOTHING_RAN:
            return f"no node ran at all, so its entry point(s) {named} never ran"
        if first.kind == GAP_MISSING_PREDECESSOR:
            return f"{_quoted_ids((first.ran,))} ran and none of the nodes with an edge into it did ({named})"
        return f"{_quoted_ids((first.ran,))} ran and none of the nodes it leads to did ({named})"


def graph_completeness(graph: Any, outcome: GraphOutcome) -> Completeness:
    """Did this run take a route the graph permits? Never raises, and never guesses.

    **The two rules, and what licenses each.** Both come from the SDK's own readiness rule —
    `Graph._is_node_ready_with_conditions` requires `edge.from_node in completed_batch`, so a node runs
    only in the batch after one of its predecessors finished:

    1. *Every executed node except an entry point has an executed predecessor.* Exact for every node
       with exactly one incoming edge: if it ran and its single predecessor did not, this rule fires.
       `escalate` is the exception — three
       predecessors over four edges, `req_gate` having two of them — so any one of the three satisfies it.
    2. *Every executed node that is not a terminal node has an executed successor.* Licensed by the
       product's own invariant that **every gate's exits are exhaustive** — a gate that routed nowhere is
       itself the defect. Rule 1
       alone is not enough: `escalate` has three possible predecessors, so a run that skipped
       `design_gate` and reached `escalate` from a *different* gate's edge satisfies rule 1 and is caught
       only by rule 2 (`business, req_gate, architect_design, escalate`, where
       `architect_design` ran and its only successor did not).

    **Rule 2 is also a runtime backstop for a gate with a gap.** A gate whose exits are *both* false
    at run time leaves the Graph with an empty ready set, which Strands reports as `COMPLETED` — and
    produces exactly the executed list rule 2 flags. It is a backstop and not a replacement for
    exhaustive exits: it reports after the
    run is spent, and it names the observation rather than the gate's bug.

    **What neither rule can see.** A skipped node whose
    absence leaves no executed node dangling is invisible: on a graph with a parallel branch, one branch
    never running still leaves the join with an executed predecessor and the fork with an executed
    successor. **That does not bite on this pipeline's graph** — every node other than the two terminals has
    at least one successor, and every node other than `business` and `escalate` has exactly one predecessor,
    so skipping any of those must orphan its successor or leave its predecessor dangling; skipping
    `escalate`, whose three predecessors would each satisfy rule 1, leaves the gate that routed to it with no
    executed successor, which rule 2 catches. Adding a fan-out would change that.

    **This function does not look at the status.** It answers about the route; `GraphOutcome.completed`
    answers about the status, and `cli._drive_or_halt` reads them in that order so a graph that admitted
    to failing keeps the stronger reason. The status is carried through for the record.

    Cannot raise, for `graph_outcome`'s reason: this is called after
    `drive()` returned, so an exception here would be a brand-new failure on the one path that exists to
    stop a run ending without an explanation.
    """
    # Initialised before the guard and read inside `tuple(...)` *within* it, so nothing this function does
    # is outside its own protection.
    executed: tuple[str, ...] = ()
    try:
        executed = tuple(outcome.executed)
        shape = graph_shape(graph)
        seen = frozenset(executed)
        if not shape.readable:
            return Completeness(COMPLETENESS_SHAPE_UNREADABLE, outcome.status, executed, (), (), ())
        absent = tuple(sorted(shape.nodes - seen))
        reached = tuple(sorted(seen & shape.sinks))
        # Truncation first, because a truncated list is a *wrong* route rather than an incomplete one and
        # every rule below would flag it. See `COMPLETENESS_EXECUTED_TRUNCATED`.
        if len(executed) >= _MAX_NODE_IDS:
            return Completeness(
                COMPLETENESS_EXECUTED_TRUNCATED, outcome.status, executed, absent, reached, ()
            )
        if not seen <= shape.nodes:
            return Completeness(
                COMPLETENESS_UNKNOWN_NODE, outcome.status, executed, absent, reached, ()
            )

        gaps: list[NodeGap] = []
        if not seen:
            gaps.append(NodeGap(GAP_NOTHING_RAN, "", tuple(sorted(shape.entry))))
        sinks = shape.sinks
        # Sorted so the halt and the trace event list gaps in a stable order rather than in set order,
        # which `PYTHONHASHSEED` decides — the same reason `_free_superseded_path` iterates a range.
        for name in sorted(seen):
            predecessors = shape.predecessors.get(name, frozenset())
            if name not in shape.entry and not predecessors & seen:
                gaps.append(NodeGap(GAP_MISSING_PREDECESSOR, name, tuple(sorted(predecessors))))
            successors = shape.successors.get(name, frozenset())
            if name not in sinks and not successors & seen:
                gaps.append(NodeGap(GAP_MISSING_SUCCESSOR, name, tuple(sorted(successors))))
        return Completeness(
            COMPLETENESS_CHECKED, outcome.status, executed, absent, reached, tuple(gaps)
        )
    # Distinct from `shape_unreadable` on purpose: that is a fact about the object, this is a defect here.
    except Exception:  # noqa: BLE001 - see the docstring
        return Completeness(COMPLETENESS_CHECK_FAILED, outcome.status, executed, (), (), ())


#: The one known mechanism, explicitly not offered as the diagnosis. Quoted
#: in the halt because a reader who has just been told "a node never ran" will ask how, and the honest
#: answer is one known mechanism plus a list of other things that would read identically.
_NEVER_RAN_MECHANISM = (
    "**One mechanism is measured, and it is offered as the only one known rather than as the "
    "diagnosis.** In `strands-agents 1.52.0` a node whose body raises `asyncio.CancelledError` is "
    "absorbed: `Graph._stream_node_to_queue` catches only `Exception`, so the cancellation leaves the "
    "node's task, and `Graph._execute_nodes_parallel` ends on "
    "`asyncio.gather(*tasks, return_exceptions=True)`, which swallows it. `_find_newly_ready_nodes` then "
    'treats the whole batch as completed anyway — its comment reads "a failure would throw exception and '
    'code would not make it here" — so the node is missing from `execution_order` and its successors run. '
    "Reproduced free and offline on this checkout for every node of both graph shapes. **Other causes "
    "would read identically here** — a defect in a future SDK, a conditional edge added later whose "
    "predicates are not exhaustive, a node executor that returns without running — so nothing above "
    "claims which of them happened. `trace.jsonl` is where the difference shows: a node that ran leaves "
    "an entry and an exit event, and `activity.py` leaves one `attempt`/`result` pair per tool call."
)

#: The fact/inference boundary, spelled out, because the whole reason this halt is worded the way it is
#: rests on which of its three sentences is which. Kept as a constant so a reword cannot drop one.
_NEVER_RAN_INFERENCE = (
    "**Two facts, one inference, and one thing not established — in that order.** *Fact:* each node "
    "named above is in the graph this run built and is not in the result's `execution_order`. *Fact:* the "
    "execution order the result does carry is not producible by this graph's edges — a node becomes ready "
    "only when a node with an edge into it has just finished, so an executed node with no executed "
    "predecessor, or an executed non-terminal node with no executed successor, cannot be true of a run "
    "that followed the graph. *Inference:* therefore this run did not complete, whatever status it "
    "reported. **Not established at all: why the node did not run.** The result carries nothing about it "
    "and this halt does not guess."
)


def _gap_sentence(gap: NodeGap) -> str:
    """One bullet per observation, stating what ran, what did not, and nothing else."""
    never = _quoted_ids(gap.never_ran)
    if gap.kind == GAP_NOTHING_RAN:
        return (
            f"- **No node ran at all**, and the graph still reported completing. Its entry "
            f"point(s) — {never} — never ran."
        )
    if gap.kind == GAP_MISSING_PREDECESSOR:
        return (
            f"- `{gap.ran}` **ran, and none of the nodes with an edge into it did**: {never}. Nothing "
            f"in this graph could have made it ready by any route."
        )
    return (
        f"- `{gap.ran}` **ran, is not a terminal node, and none of the nodes it leads to did**: "
        f"{never}. The run stopped at a node that had somewhere to go."
    )


def _never_ran_detail(completeness: Completeness) -> str:
    """`HALT.md`'s "Why" for a graph that completed having skipped a node.

    **The contradiction case has no shape here, for `_incomplete_detail`'s reason**: this is rendered only
    when the run directory holds no terminal document, so a `status.md` disagreeing with it is by
    construction never a document this function is writing about. The `reached` sentence below is
    therefore worded from the executed list rather than from the directory — on the shape
    that reaches a terminal node (`executer` absorbed, `run_report` ran) the write **declines** and the
    caller's own sentence reports the contradiction instead.
    """
    gaps = "\n".join(_gap_sentence(gap) for gap in completeness.gaps)
    if completeness.reached:
        # Reachable only if that node's own write failed, since a terminal node that ran normally leaves a
        # document and this halt then declines. Worded as what the list says, claiming nothing about disk.
        reached = (
            f"The run did reach a terminal node — {_quoted_ids(completeness.reached)} — so a document "
            f"describing it may be in this directory. Such a document is rendered from the payloads that "
            f"node was handed and **cannot see the graph**, so it does not say a stage was skipped: on "
            f"the one measured shape of this kind, an implementing run's `{STATUS_DOCUMENT}` carried no "
            f"build line at all rather than reporting that the build never ran."
        )
    else:
        reached = (
            f"The run reached **neither** terminal node, so nothing else in this directory says how it "
            f"ended — no `{STATUS_DOCUMENT}`, no routed halt, no traceability matrix and no fulfilment "
            f"annotation."
        )
    return (
        f"The graph reported `{completeness.status}` and raised nothing, having **never run a node it "
        f"was built with**:\n\n{gaps}\n\n"
        f"{_NEVER_RAN_INFERENCE}\n\n"
        f"Nodes that ran, in order: {_quoted_ids(completeness.executed)}. Nodes of this graph that did "
        f"not run at all: {_quoted_ids(completeness.absent)} — that list is context and not a verdict, "
        f"because a healthy run legitimately skips one of the two terminal nodes and everything the gate "
        f"it did not take leads to. {reached}\n\n"
        f"{_NEVER_RAN_MECHANISM}\n\n"
        f"Whatever is listed below had already been written and is untouched. **None of it is a "
        f"statement that any requirement was met** — nothing in this pipeline checks that, on any path."
    )


def _completeness_event(completeness: Completeness) -> dict[str, Any]:
    """The fields both records share, as data a consumer never has to parse prose for.

    **`reason` is deliberately not in here.** The other run-level records use
    `reason` for the halt reason, and the unchecked record is not a halt — nothing stopped, nothing was
    found, the check could not look. Writing `reason: node_never_ran` on it would put a halt reason on an
    event that halted nothing. So
    `_record_never_ran` adds `reason` and `record_unchecked_completeness` adds `check`, which names *which*
    check could not run without asserting an outcome.
    """
    return {
        "node": "pipeline",
        "checked": completeness.checked,
        "status": completeness.status,
        "executed": list(completeness.executed),
        "absent": list(completeness.absent),
        "reached": list(completeness.reached),
        "never_ran": list(completeness.never_ran),
        "gaps": [
            {"kind": gap.kind, "ran": gap.ran, "never_ran": list(gap.never_ran)}
            for gap in completeness.gaps
        ],
    }


def _record_never_ran(
    ledger: RunLedger, completeness: Completeness, *, halt: str, existing: str | None
) -> None:
    """The trace event for a graph that completed having skipped a node. Never raises.

    It is the record when no file lands, which is the common case: a routed `HALT.md` or a
    `status.md` is usually already in the directory, so the write declines and
    this event is the only place the truth is written down.

    `halt` carries the same four outcomes the other two run-level records do, and for the same reason —
    `declined` and `failed` look identical on disk and mean opposite things.
    """
    try:
        append_trace(
            ledger,
            {
                **_completeness_event(completeness),
                "phase": NEVER_RAN_PHASE,
                "reason": NODE_NEVER_RAN,
                "halt": halt,
                "existing": existing,
                # True only when a `status.md` is present, i.e. when the directory holds two records that
                # disagree. A routed `HALT.md` beside this does not contradict it — both say the run needs
                # a human — even though the routed one names the wrong reason, which is what `never_ran`
                # in this event is for.
                "contradiction": existing is not None and STATUS_DOCUMENT in existing,
            },
        )
    # The channel that would report the failure is the thing that has just failed — the trade
    # `_record_cancellation`, `_record_incomplete` and `cli._close_sandbox` make.
    except Exception:  # noqa: BLE001, S110
        pass


def record_unchecked_completeness(ledger: RunLedger, completeness: Completeness) -> None:
    """Record that the route check **did not run**, and halt nothing. Never raises.

    Called instead of the halt when `checked` is not `COMPLETENESS_CHECKED`. Not fatal, deliberately: a
    check that could not look has found nothing, and halting a run over the audit's own blind spot would
    trade the deliverable for the audit trail — the same call `record_guidance` makes about provenance
    findings. What it must not do is stay silent, because then a disabled check and a healthy run produce
    the same log.
    """
    try:
        append_trace(
            ledger,
            {
                **_completeness_event(completeness),
                "phase": COMPLETENESS_UNCHECKED_PHASE,
                # `check`, not `reason`: this event halted nothing. See `_completeness_event`.
                "check": NODE_NEVER_RAN,
            },
        )
    except Exception:  # noqa: BLE001, S110
        pass


def write_never_ran_halt(ledger: RunLedger, completeness: Completeness) -> str | None:
    """`HALT.md` for a graph that completed having skipped a node. Returns the reason if it wrote, else `None`.

    A sibling of `write_incomplete_halt` in every structural respect and for the same reasons: same
    exactly-one check, same four `halt` labels, same never-raises guarantee, same "return what actually
    landed so the caller's sentence can be worded from it", same contradiction field.

    **It declines rather than overwrites, and here that is the common case rather than the rare
    one**: most shapes already hold a routed `escalate` halt or a
    `status.md`. Declining is right in both directions:

    * A routed `HALT.md` is a gate's own verdict and the only copy of its reasoning
      (`KEPT_THROUGH_COMPLETION`), so replacing it would destroy an explanation to substitute one that
      names no cause. That its **reason is wrong** — `malformed_payload` about a payload that was never
      produced, because the skipped node's successor saw nothing — is a real cost and it is paid in the
      trace event, which names the node that never ran, rather than by clobbering the document.
    * A `status.md` is the contradiction case, and this declines exactly as `write_incomplete_halt`
      declines: the directory holds two records that disagree, nothing here can pick a winner, and
      rewriting or moving a run's whole report is a larger claim than this check's two facts support.
      **The residual bound:** on that shape the run's only terminal document remains a
      report that does not mention the skipped stage. The caller's message says the directory contradicts
      itself, and `trace.jsonl` says which node never ran.

    **It cannot raise**, because it is called from the frame that exists to guarantee a run explains
    itself, and **it swallows nothing**: it returns, and `cli._drive_or_halt` raises `NodeNeverRan`, which
    is what stops the console reporting success.
    """
    existing: str | None = TERMINAL_ARTIFACT_UNKNOWN
    halt = "failed"
    try:
        existing = terminal_artifact_written(ledger)
        if existing is None:
            write_artifact(
                ledger,
                "HALT.md",
                halt_body(ledger, NODE_NEVER_RAN, _never_ran_detail(completeness)),
            )
            halt = "written"
        elif existing == TERMINAL_ARTIFACT_UNKNOWN:
            halt = "unknown"
        else:
            halt = "declined"
    # Deliberately broad and deliberately not fatal: see the docstring.
    except Exception:  # noqa: BLE001
        halt = "failed"
    _record_never_ran(ledger, completeness, halt=halt, existing=existing)
    return NODE_NEVER_RAN if halt == "written" else None


def _unverified_section(unverified: dict[str, str]) -> str:
    """The path findings, as a block appended to a halt detail or to the report.

    Labelled as claims that did not check out rather than as errors, because that is what they are:
    `nodes.workspace` compares the developer's reported paths against the run workspace, so a finding
    here says the *report* is wrong about a file, not that the code in the file is.
    """
    if not unverified:
        return ""
    findings = "\n".join(f"- `{path}` — {why}" for path, why in sorted(unverified.items()))
    return (
        "\n\nPaths the developer reported that do not check out against the run workspace. These "
        "are findings about the report, not errors found in the code:\n\n" + findings
    )


def _escalate_reason(
    ledger: RunLedger, task: str, data: dict[str, Any], invocation_state: dict[str, Any]
) -> tuple[str, str]:
    """Resolve the halt reason and its "Why", explicit key first.

    **The gate that made the decision is the thing that names it.** Every deterministic gate returns
    `{"halt_reason": ..., "detail": ...}` instead of raising, so the reason reaching `HALT.md` is the
    one the gate chose, and the explanation is the one it wrote while it still had the failure in
    hand. Re-deriving the reason from the payload's shape would be a
    second implementation of every gate's decision — one that could disagree with the gate.

    The blocked-requirements branch stays, and is second rather than first, because the Business
    Agent's own `RequirementSet` reaches this node directly: `req_gate` passes the validated artifact
    through, so a blocked set has no `halt_reason` to carry and nothing else can name it.

    Anything left is a payload no gate claimed and no contract matches, so it is reported as raw text
    under `MALFORMED_PAYLOAD` — truncated, because it may be a whole model turn, and a `HALT.md` a
    human will not read is as good as none.
    """
    reason = str(data.get(HALT_REASON_KEY) or "")
    if reason:
        detail = str(data.get("detail") or "")
    elif data.get("status") == "blocked":
        reason = BLOCKED_REQUIREMENTS
        detail = str(data.get("blocked_reason") or "")
    else:
        reason = MALFORMED_PAYLOAD
        detail = task[:500] + ("..." if len(task) > 500 else "")
    # The one piece of context the gate's own `detail` may not repeat, and the one a human needs when
    # the halt is about work that was supposed to land: which reported paths were not there.
    if reason in (NOTHING_IMPLEMENTED, TASKS_REJECTED):
        detail += _unverified_section(_unverified(ledger, invocation_state))
    return reason, detail


def _unverified(ledger: RunLedger, invocation_state: dict[str, Any]) -> dict[str, str]:
    """`task_gate`'s `{path: reason}` findings, from the invocation state or the ledger.

    Both, because they are usually the same object — `cli` hands the ledger to Strands as
    `invocation_state` — but a resumed run is driven from a rehydrated checkpoint, and a node called
    directly in a test has no invocation state at all.
    """
    found = invocation_state.get("unverified") or ledger.get("unverified") or {}
    return {str(path): str(why) for path, why in found.items()}


def build_escalate(ledger: RunLedger) -> FunctionNode:
    """The node that writes `HALT.md`. See `_escalate_reason` for how the reason is chosen."""

    def escalate(task: str, invocation_state: dict[str, Any]) -> Any:
        data = _payload_dict(task)
        reason, detail = _escalate_reason(ledger, task, data, invocation_state)
        if reason in (NOTHING_IMPLEMENTED, TASKS_REJECTED) and not detail.strip():
            detail = "The gate refused without an explanation; `trace.jsonl` has its exit event."
        write_artifact(ledger, "HALT.md", halt_body(ledger, reason, detail))
        append_trace(ledger, {"node": "escalate", "phase": "exit", "reason": reason})
        return {"halted": True, "reason": reason}

    return FunctionNode(escalate, name="escalate")


# --- the other direction of "exactly one": a completion that supersedes an earlier attempt's halt --
#
# `terminal_artifact_written` is consulted by three `HALT.md` writers and by **no**
# `status.md` writer, so on its own the property holds in one direction only. This is the other
# direction: a run that is cancelled while a role is awaiting (`HALT.md` lands, reason
# `run_cancelled`) and then resumed to completion would otherwise end with **both** documents, the
# `HALT.md` still asserting "no later role, no build, no `status.md`" about a directory that holds
# all of them, and no way for a reader to tell which describes the run.
#
# **Supersede, never silently delete.** The earlier halt is a real fact about this run and stays
# discoverable three ways at once: the document is *moved*, not removed, so its prose and its artifact
# trail survive under `HALT.superseded.md` byte-for-byte; `status.md` says the run halted, names the reason
# it halted with and names the file it was moved to; and `trace.jsonl` gets a `run_report`/`earlier_halt`
# event carrying the same facts as data.
#
# **Only a halt a completion genuinely supersedes, which is four of the ten reasons.** See
# `SUPERSEDED_BY_COMPLETION` and `KEPT_THROUGH_COMPLETION`, which are dicts rather than prose so that the
# rationale travels into the trace event and so that every reason is in exactly one of them.
#
# **Only a file that reproduces what `halt_body` writes for this run.**
# Three tests, all required before anything is moved: line 0 must be `halt_body`'s own
# `# Run halted — <reason>`, the reason must be one of the ten enumerated below, and **line 2** — the line
# `halt_body` puts it on — must carry ``**Run:** `<this run's id>` ``. Anything failing one is left exactly
# where it is and recorded as `unrecognised` or `not_a_file`. The tests are **content-based and not
# cryptographic**, and the bound is stated where the check lives (`_earlier_halt_reason`): a forgery that
# reproduces those two lines is accepted, and what that buys is a `rename` inside the run directory that
# preserves every byte and is named in two other places. What is refused is everything that got here by
# accident. A symlink is refused too, which is also what keeps "never anything outside the run directory"
# true: the only paths built here are a resolved `run_dir` joined with a literal name, and a link is
# renamed rather than followed, so refusing one removes the question entirely.
#
# **The move happens before `status.md` is written.** Wording the document from what actually landed
# requires the move to have already
# happened. The failure that ordering exposes is the move succeeding and the `status.md`
# write then failing, and it does **not** produce a directory with no terminal document: `write_artifact`
# raising propagates out of this node, `cli._drive_or_halt`'s `except Exception` catches it, and
# `write_pipeline_halt` writes `HALT.md` **unconditionally**. So that path still ends with exactly one
# terminal artifact, a true one (`pipeline_error`, about the write that failed), and the superseded halt
# still on disk under its new name. The reverse ordering has no such backstop, because a `status.md` that
# already claims "moved to X" cannot be un-claimed.
#
# **Nothing here may raise.** It runs at the end of a *successful* run, so an exception would turn a
# completed run into a failed one and lose the report it is annotating — the same trade
# `annotate_requirements_document` and `cli._close_sandbox` make, and the same reason
# `write_cancellation_halt` cannot raise. Every failure degrades to an outcome value, is stated in
# `status.md`, and is recorded in the trace.
#
# **What this does not do.** It does not touch `escalate` or `write_pipeline_halt`, which write
# `HALT.md` unconditionally and can therefore **replace** an earlier attempt's run-level halt with their own
# reason (`trace.jsonl` keeps an event for each). Both documents say the run did not complete, so that
# shape is a
# lost record rather than a contradiction, and the bound plus the reason for leaving it is stated in
# `terminal_artifact_written`. It says only a little to the console: `cli._report_completion` prints
# `run complete` and exits 0 for a superseding run exactly as for any other — the run did complete — and
# adds one line for the `kept` shape, where a second terminal document is deliberately left behind.
# Only `status.md` and the trace say a document moved.

#: Where a superseded halt goes. A sibling name in the run directory rather than a subdirectory, because
#: the point is that a human scanning the directory still sees it: it is the *previous* answer to the
#: question `status.md` answers, and it must not become findable only by someone who knew to look.
#: Deliberately **not** in `TERMINAL_ARTIFACTS` — that tuple is what `terminal_artifact_written` treats as
#: a document describing the run's outcome, and the whole purpose of the move is to stop this file being
#: one. The template exists so the plain and the collision-suffixed spellings cannot drift.
_SUPERSEDED_TEMPLATE = "HALT.superseded{suffix}.md"
SUPERSEDED_HALT = _SUPERSEDED_TEMPLATE.format(suffix="")

#: How many `HALT.superseded-N.md` names are tried before giving up, as `ledger._make_execution_dir`
#: does and for its reason: a collision must stay visible in a name rather than overwrite the record
#: it collides with. `Path.rename` is `os.rename`, which replaces its target silently on POSIX, so the
#: existence check is the only thing standing between a second supersession and the loss of the first.
#: Nearly unreachable: once `status.md` exists every later cancellation, non-completion
#: and skipped-node halt *declines* to write `HALT.md`, so there is normally no second halt to supersede,
#: and the reachable route is an operator who removed `status.md` by hand between two attempts.
_MAX_SUPERSEDED = 100

#: How much of a candidate `HALT.md` is read for the provenance tests. `halt_body` puts the header on the
#: first line and the `**Run:**` line third, so this is generous; it is a
#: bound because the file is not necessarily one this product wrote, and reading an arbitrary file whole
#: on a completing run's happy path is the shape `activity.truncate` exists for.
_HALT_HEAD_CHARS = 4096

#: Which line the `**Run:**` marker has to be on, zero-indexed. `halt_body` writes the header, a blank
#: line, then that marker, so **2** is the line every halt carries it on, whichever writer wrote it.
#:
#: **It is positional because a substring test over the whole head is satisfied by a file that merely
#: quotes the marker**: a `HALT.md` whose own `**Run:**` line names another run,
#: with `` **Run:** `r1` `` quoted inside its "Why" body. Anchoring the test to the line the writer
#: uses rejects that file and rejects **no** real halt.
_HALT_RUN_LINE = 2

#: `halt_body`'s own first line, as a pattern. The em dash is the one `halt_body` writes; a `HALT.md`
#: whose first line does not match is not one this code will move.
_HALT_HEADER = re.compile(r"^#\s+Run halted\s+—\s+(?P<reason>.+?)\s*$")

#: The **four** reasons a **completion of the same run** supersedes, each with why — the string is used, not
#: just read: it travels into `trace.jsonl` beside the outcome, so the audit record carries the rationale
#: rather than pointing at this file.
#:
#: All four share three properties, and it is the combination that licenses the move. None is anybody's
#: routed *decision* — they are written by `cli._drive_or_halt`'s run-level writers, not by a gate. Each
#: makes a claim about the run directory that a later completion **falsifies**, in as many words. And the
#: facts behind each are in `trace.jsonl` as data as well as in the moved document as prose, so a reader
#: loses nothing by the move even if they never open the moved file.
SUPERSEDED_BY_COMPLETION: dict[str, str] = {
    PIPELINE_ERROR: (
        "an exception no node routed, so nobody decided it; `trace.jsonl` carries its type and message "
        "as a `pipeline`/`error` event, and the halt's closing line — this run needs a human decision, "
        "nothing proceeded on a guess — is false of a run that went on to deliver its documents"
    ),
    RUN_CANCELLED: (
        "the caller stopped an earlier attempt; `trace.jsonl` carries it as a `pipeline`/`cancelled` "
        "event, and the halt states in as many words that no later role, no build and no `status.md` "
        "followed — which is measurably false once a resume completes"
    ),
    GRAPH_NOT_COMPLETED: (
        "the graph gave up at one of its own limits without raising; `trace.jsonl` carries every figure "
        "the halt quotes as a `pipeline`/`not_completed` event, and the halt likewise states that no "
        "`status.md` followed it"
    ),
    # In this set on all three of the properties above. It is nobody's routed decision — the check
    # runs in `cli._drive_or_halt` after the graph has returned, not in a gate. Its claim about the
    # directory is falsified word for word by a later completion: the halt states that a node the graph
    # was built with never ran and that nothing else in the directory says how the run ended, and a
    # completing attempt of the same run has run every node on its route and written a report. And every
    # figure it quotes — the executed list, the absent list, each gap, the node that never ran — is in
    # `trace.jsonl` as data in the `pipeline`/`never_ran` event, so a reader loses nothing by the move.
    NODE_NEVER_RAN: (
        "the graph reported completing having never run a node it was built with; `trace.jsonl` carries "
        "the executed list, the nodes that never ran and each gap as a `pipeline`/`never_ran` event, and "
        "the halt states that nothing else in the directory says how the run ended — which a later "
        "attempt's report falsifies"
    ),
}

#: The **six** reasons a completion does **not** supersede, each with why. Every one is a **deterministic
#: refusal recorded nowhere else**, rendered by `escalate` — so the document is the only copy of that
#: reasoning, and it is addressed to a human who is meant to act on it.
#: `MALFORMED_PAYLOAD` is no gate's verdict — `_escalate_reason`'s `else` branch names it itself for
#: a payload no gate claimed — so the keep decision does not rest on who decided; it rests on the
#: document being the only copy, which is what all of them share.
#: A later attempt completing says nothing about whether they did: the gate's refusal remains a true
#: statement about the artifact it refused.
KEPT_THROUGH_COMPLETION: dict[str, str] = {
    BLOCKED_REQUIREMENTS: (
        "the Business Agent reported that the stated requirements cannot be reconciled, and its own "
        "`blocked_reason` is quoted in no other file"
    ),
    MALFORMED_PAYLOAD: (
        "the halt quotes the unclaimed payload itself, truncated, and nothing else holds that text — the "
        "trace event carries the reason and not the payload"
    ),
    DESIGN_REJECTED: (
        "`design_gate`'s own account of what the design did not cover, which nothing can reconstruct"
    ),
    TASKS_REJECTED: (
        "`task_gate`'s own account, plus the rendered path findings naming which claimed files were not "
        "there"
    ),
    NOTHING_IMPLEMENTED: (
        "the same, for a run that was configured to implement code and whose claimed work did not check "
        "out against the workspace"
    ),
    # The only entry whose facts exist elsewhere as data — so it is worth
    # saying exactly what the document holds that they do not. `ledger[developer_fan_out]` and the
    # `developer`/`fanout` trace event carry the assignment, the stories that produced nothing and each
    # child's failure; neither says what that *means*, and neither is addressed to anybody. The halt is
    # where a human is told that the run did not deliver every story, which of them are absent,
    # that the workspace holds the others' work, and that a resume re-runs the whole node. It is kept on the
    # same grounds as the five above: a later attempt completing does not make the
    # earlier attempt's fan-out complete.
    PARTIAL_FAN_OUT: (
        "`task_gate`'s own account of which assigned stories the fan-out did not deliver and what that "
        "leaves in the workspace; `ledger.json` and `trace.jsonl` carry those facts as data, and this "
        "document is the only place they are addressed to a human"
    ),
}

#: The seven outcomes of looking for an earlier halt, and they are seven rather than four because a
#: value that cannot be told apart from a real observation is an
#: instrument defect. `absent` and `unknown` are opposite facts that look identical from outside; so are
#: `kept` (left on purpose) and `failed` (should have moved and did not).
#:
#: `not_a_file` is a `HALT.md` that is a **symlink** or a **directory**. It is not `absent` — which
#: by design records nothing and prints nothing — because `terminal_artifact_written` counts the name
#: for the same directory. It is
#: **not** folded into `unrecognised` even though the decision is the same, because the two facts are not:
#: `unrecognised` says a readable file did not prove to be this run's halt, and this says there is nothing
#: to read.
SUPERSEDE_ABSENT = "absent"
SUPERSEDE_MOVED = "superseded"
SUPERSEDE_KEPT = "kept"
SUPERSEDE_UNRECOGNISED = "unrecognised"
SUPERSEDE_NOT_A_FILE = "not_a_file"
SUPERSEDE_FAILED = "failed"
SUPERSEDE_UNKNOWN = "unknown"

#: The seven, as a value a consumer can test membership against:
#: `cli._earlier_halt_clause` needs to know whether the string it read out of the ledger is one of these
#: before naming it to an operator, so a hand-edited or unknown value is not printed as though this
#: module had produced it. Ordered as declared.
SUPERSEDE_OUTCOMES = (
    SUPERSEDE_ABSENT,
    SUPERSEDE_MOVED,
    SUPERSEDE_KEPT,
    SUPERSEDE_UNRECOGNISED,
    SUPERSEDE_NOT_A_FILE,
    SUPERSEDE_FAILED,
    SUPERSEDE_UNKNOWN,
)

#: The trace event's `phase`, under `node: "run_report"`. Chosen against every consumer of this shared
#: log exactly as `_record_cancellation`'s and `_record_incomplete`'s are: `phase` is **not** `exit`, so
#: neither `_joins` nor the traceability matrix sees it (both filter on `exit` first) and `run_report`'s
#: own exit event is untouched; `node` is **not** `guidance`, so the provenance table ignores it; and
#: `node` is neither `tool` nor `model`, so `activity.recount_events` ignores it and no activity counter
#: moves — a moved file is not a tool call.
EARLIER_HALT_PHASE = "earlier_halt"

#: The heading `status.md` carries when there was an earlier halt to say something about. One heading for
#: all six reportable outcomes, with the verdict appended, so a reader scanning for it finds it in the
#: same place whatever happened.
EARLIER_HALT_HEADING = "## Earlier halt in this run directory"

#: The claim a superseded halt makes that a completion falsifies, quoted **verbatim from `halt_body`**
#: rather than paraphrased: "nothing after the halt ran" is true of the cancellation and the
#: non-completion halts and **not** of
#: `write_pipeline_halt`, whose detail says only that no node could route the exception. So the sentence
#: quotes the one claim all five writers share — `halt_body`'s own closing line.
_HALT_CLOSING_CLAIM = "This run needs a human decision. Nothing proceeded on a guess."


class Supersession(NamedTuple):
    """What `run_report` found in the run directory and what it did about it. Built by `supersede_earlier_halt`.

    A value type rather than a bool for the reason `GraphOutcome` is one: the document's prose and the
    trace event need the same handful of facts, and re-reading a directory that has just been mutated is
    a second chance to disagree with itself.
    """

    #: One of the seven `SUPERSEDE_*` values.
    outcome: str
    #: The earlier halt's own reason, when all three provenance tests passed. `None` means it was not read —
    #: which is `absent`, `unrecognised` or `unknown`, and never a claim that the halt had no reason.
    reason: str | None
    #: The name the document was moved to, on `superseded` and never otherwise.
    moved_to: str | None


def _earlier_halt_reason(ledger: RunLedger, path: Path) -> str | None:
    """The reason in a file whose first and third lines are the ones `halt_body` writes for this run, or `None`. Cannot raise.

    **What that establishes, stated as exactly as the check performs it** — the summary line above is the
    claim, and it is deliberately narrower than "a `HALT.md` this product wrote". Three tests, all
    required, all on **content**:

    1. line 0 matches `_HALT_HEADER`, the first line `halt_body` produces;
    2. the reason it names is one of the ten this module enumerates;
    3. line `_HALT_RUN_LINE` carries ``**Run:** `<this run's id>` ``, which is where `halt_body` puts it.

    None of the three is a signature, and **this is content-based rather than cryptographic on purpose**:
    nothing records a checksum of a halt, and the only thing riding on the answer is a `rename` within the
    run directory that preserves every byte and is named in `status.md` and in `trace.jsonl`. So the honest
    statement of the bound is that a file which **reproduces** `halt_body`'s first and third lines for this
    run is treated as this product's — a hand-forged one that does so is accepted, and nothing it says is
    destroyed. What is refused is everything that got here by accident: another run's halt (both directions
    of id prefixing, because the closing backtick is inside the test), a renamed `status.md`, a reason from
    a vocabulary this module does not know, a file that merely *quotes* the marker somewhere in its body
    (see `_HALT_RUN_LINE`), and a file that cannot be read at
    all.

    Each test is necessary. The header alone would accept a halt copied in from another run — plausible on
    a machine where someone is comparing two failures. The run id alone would accept a `status.md` renamed
    by hand. And an unknown reason string fails deliberately: this answer decides whether a file gets
    moved, and a reason nothing here enumerates is a reason nothing here can classify as superseded or
    kept. That is the same "`None` means not said" rule the rest of this module runs on — which is also why
    `None` here is *not* evidence the file is foreign: a read that failed returns it too, and
    `_earlier_halt_section`'s `unrecognised` prose names that possibility rather than asserting three
    causes that may all be false.
    """
    try:
        run_id = ledger.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            return None
        if path.is_symlink() or not path.is_file():
            return None
        # `errors="replace"` rather than a bare read: this file is not necessarily one this product wrote,
        # and a binary blob should reach the header test and fail it rather than raise into the guard,
        # where it would be indistinguishable from a directory that could not be read.
        with path.open(encoding="utf-8", errors="replace") as fh:
            head = fh.read(_HALT_HEAD_CHARS)
        lines = head.splitlines()
        matched = _HALT_HEADER.match(lines[0]) if lines else None
        if matched is None:
            return None
        reason = matched.group("reason").strip()
        if reason not in SUPERSEDED_BY_COMPLETION and reason not in KEPT_THROUGH_COMPLETION:
            return None
        # On the line `halt_body` puts it on, not anywhere in the head — see `_HALT_RUN_LINE`.
        # Still a substring test *within* that line, because the marker shares it
        # with the implementing-code and artifacts fields.
        if len(lines) <= _HALT_RUN_LINE or f"**Run:** `{run_id}`" not in lines[_HALT_RUN_LINE]:
            return None
        return reason
    # Cannot raise: `run_report` calls this at the end of a successful run. See the section comment.
    except Exception:  # noqa: BLE001
        return None


def halt_reason_written(ledger: RunLedger) -> str | None:
    """The reason named by a `HALT.md` in this run's own directory, or `None`. Never raises.

    **A second reader of the same three provenance tests.** A routed `escalate` refusal and a
    delivered spec must not produce one console line: `cli._report_completion` says which of the two
    happened and names the reason, and the reason
    comes from the document rather than from a payload nothing persists.

    All **three** provenance tests are applied rather than the header alone, deliberately, because this
    string is printed to an operator as a claim about *their* run: a `HALT.md` copied in from another run
    must not have its reason read out as this one's. `None` therefore means precisely "nothing here established a reason" —
    absent, unreadable, foreign, or naming a reason this module does not enumerate — and the caller words its
    message without one instead of guessing. What it cannot do is tell those apart; the caller does not need
    to, because it has already asked `terminal_artifact_written` whether the file is there at all.
    """
    try:
        return _earlier_halt_reason(ledger, Path(ledger["run_dir"]) / HALT_DOCUMENT)
    # `_earlier_halt_reason` is itself guarded; this is the belt to that braces, for the reason every
    # never-raise wrapper in this module carries one — the ledger's `run_dir` may be missing, and a
    # `KeyError` here would replace a run's console report with an unrelated traceback.
    except Exception:  # noqa: BLE001
        return None


def _free_superseded_path(run_dir: Path) -> Path | None:
    """The first unused `HALT.superseded*.md` under `run_dir`, or `None` when all are taken.

    `exists() or is_symlink()` rather than `exists()` alone: a dangling symlink answers False to the
    first, and `os.rename` would then replace the link itself rather than fail — which is not unsafe (the
    link's target is never written through) but would silently consume a name a human had put there.
    """
    for suffix in (0, *range(2, _MAX_SUPERSEDED + 1)):
        name = _SUPERSEDED_TEMPLATE.format(suffix="" if not suffix else f"-{suffix}")
        candidate = run_dir / name
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
    return None


def _record_supersession(ledger: RunLedger, found: Supersession) -> None:
    """The trace event for an earlier halt. Never raises, and it is the record when nothing moved.

    Emitted for six of the seven outcomes and **not** for `absent`, which is the ordinary case: a run whose
    directory holds no earlier halt has nothing to record, and a line on every completing run would be
    noise a consumer has to filter. `unknown` is emitted precisely because it looks like `absent` from
    outside — see the `SUPERSEDE_*` comment — and `not_a_file` is emitted for the same reason plus a
    stronger one: the name is taken, so something is on disk that a reader of the directory will see.

    `why` carries the enumeration's own rationale for the reason involved, so a reader of `trace.jsonl`
    gets the decision *and* the grounds without opening this file.
    """
    try:
        why = SUPERSEDED_BY_COMPLETION.get(found.reason or "") or KEPT_THROUGH_COMPLETION.get(
            found.reason or ""
        )
        append_trace(
            ledger,
            {
                "node": "run_report",
                "phase": EARLIER_HALT_PHASE,
                "outcome": found.outcome,
                "reason": found.reason,
                "halt": HALT_DOCUMENT,
                "moved_to": found.moved_to,
                "why": why,
            },
        )
    # The channel that would report the failure is the thing that has just failed — the trade
    # `_record_cancellation`, `_record_incomplete` and `cli._close_sandbox` make.
    except Exception:  # noqa: BLE001, S110
        pass


def supersede_earlier_halt(ledger: RunLedger) -> Supersession:
    """Move an earlier attempt's `HALT.md` aside when a completion supersedes it. Never raises.

    Called by `run_report` **before** it writes `status.md`, so the document can be worded from what
    actually landed; the section comment above explains why that ordering is the safe one and what backs
    it up if the `status.md` write then fails.

    Returns rather than decides: the caller renders `_earlier_halt_section` from the answer, and every
    outcome including the failures is reportable. Nothing here is fatal and nothing here is silent.
    """
    outcome = SUPERSEDE_UNKNOWN
    reason: str | None = None
    moved_to: str | None = None
    try:
        # Resolved once, then joined with literal names only, which is what makes "never anything outside
        # the run directory" a property of the code rather than a claim: no component of either path comes
        # from a model, a payload or a filename found on disk.
        run_dir = Path(ledger["run_dir"]).resolve()
        halt = run_dir / HALT_DOCUMENT
        # Present under that name and not a regular file: a symlink (including a dangling one, which is why
        # `is_symlink` is asked first and separately — `exists()` follows links and answers False for it), a
        # directory, anything else. Nothing here will read it and nothing will rename it, and the answer to
        # "is there a halt of this run's here" is still no. But it is **not** `absent`: the name is taken,
        # `terminal_artifact_written` counts it, and `absent` records and prints nothing.
        # See `SUPERSEDE_NOT_A_FILE`.
        if halt.is_symlink() or (halt.exists() and not halt.is_file()):
            # Falls through to `_record_supersession` rather than returning here: `absent` is the one
            # answer this function is silent about, and this one must be recorded.
            outcome = SUPERSEDE_NOT_A_FILE
        elif not halt.is_file():
            # The ordinary case, and the one that records nothing: there is no earlier halt.
            return Supersession(SUPERSEDE_ABSENT, None, None)
        elif (reason := _earlier_halt_reason(ledger, halt)) is None:
            outcome = SUPERSEDE_UNRECOGNISED
        elif reason in KEPT_THROUGH_COMPLETION:
            outcome = SUPERSEDE_KEPT
        elif (target := _free_superseded_path(run_dir)) is None:
            outcome = SUPERSEDE_FAILED
        else:
            halt.rename(target)
            outcome, moved_to = SUPERSEDE_MOVED, target.name
    # `reason` is the discriminator, and it is exact rather than approximate: every filesystem call that
    # can still raise once it is set — `_free_superseded_path`'s probes and the rename — is on the
    # superseding branch, so a reason in hand means an earlier halt of this run was found and is still
    # there (`failed`), and no reason means the directory itself could not be read (`unknown`). The two
    # must not collapse: one says a stale document is beside the report and the other says nobody knows.
    except Exception:  # noqa: BLE001
        outcome = SUPERSEDE_FAILED if reason is not None else SUPERSEDE_UNKNOWN
    found = Supersession(outcome, reason, moved_to)
    _record_supersession(ledger, found)
    return found


def _earlier_halt_section(found: Supersession) -> str:
    """`status.md`'s account of the earlier halt, or `""` when there was none.

    Empty for `absent` alone, on `_success_tests_section`'s convention: a section reading "no earlier halt
    was found" on every ordinary run would train a reader to skip the one place this document explains why
    it is not the only record in its own directory.

    Every shape states what happened to the file, names the reason where one was read, and closes on what
    the supersession does **not** establish — nothing here re-checks the halted attempt's work, and
    nothing in this pipeline verifies that a requirement was met, on any path.

    **Each sentence claims no more than its evidence:**

    * The moved and failed shapes say "a later attempt of this run", not "resumed": `cli._run_id` is
      `sha1(prompt)[:8]`-deterministic and `new_run` mkdirs `exist_ok`, so a second plain
      `autonomous-agent run --prompt X` lands in the same run directory and reaches here without any
      resume.
    * The unrecognised shape names the possibility that the file could not be
      **read** at all: `_earlier_halt_reason` returns `None` for a read failure exactly as it does for a
      foreign document, so both arrive here.
    * The kept shape does not call every kept reason "a gate's own verdict": `MALFORMED_PAYLOAD` can be
      `escalate`'s **own** — `_escalate_reason`'s `else` branch, reached by a payload no gate
      claimed. The keep
      decision's grounds are that the halt quotes text nothing else holds, and
      that is what the sentence says.

    The `not_a_file` shape is for a `HALT.md` that is a symlink or a directory: the exactly-one check
    counts that name, so the reader is told about it.
    """
    if found.outcome == SUPERSEDE_ABSENT:
        return ""
    if found.outcome == SUPERSEDE_MOVED:
        body = (
            f"**This run halted once, with reason `{found.reason}`, and a later attempt of it completed "
            f"— and that later attempt is what this report describes.** That earlier "
            f"`{HALT_DOCUMENT}` closes, as every "
            f"halt this product writes does, on {_HALT_CLOSING_CLAIM!r} — which is no longer true of "
            f"this run directory. So it has been **moved to `{found.moved_to}`** rather than deleted: "
            f"it is byte-identical to what the halt writer wrote, artifact trail and all, and the move "
            f"is the only thing that happened to it. `trace.jsonl` records it as a "
            f"`run_report`/`{EARLIER_HALT_PHASE}` event.\n\n"
            f"That the halt belongs to an *earlier* attempt is a property of the graph rather than an "
            f"assumption: `escalate` and `run_report` are alternative terminals of an acyclic graph, and "
            f"the run-level halt writers run only after it returns, so no single invocation writes both "
            f"documents."
        )
    elif found.outcome == SUPERSEDE_KEPT:
        body = (
            f"**`{HALT_DOCUMENT}` is still in this run directory, and this report did not touch it.** It "
            f"names `{found.reason}`, a deterministic refusal of an earlier attempt of this run that is "
            f"recorded nowhere else: "
            f"{KEPT_THROUGH_COMPLETION.get(found.reason or '', '')}. A human is meant to act on that, and "
            f"a later attempt completing says nothing about whether they have — so this directory holds "
            f"two documents on purpose. This one describes the attempt that just completed; "
            f"`{HALT_DOCUMENT}` describes the one that was refused. Nothing here decided which of the two "
            f"matters more."
        )
    elif found.outcome == SUPERSEDE_UNRECOGNISED:
        body = (
            f"**A `{HALT_DOCUMENT}` is in this run directory that this pipeline cannot account for, and "
            f"it was left exactly as it is.** Either its first line is not the one this product's halt "
            f"writers produce, or the reason it names is not one of theirs, or it does not name this run, "
            f"**or it could not be read at all** — a permission, an encoding or a transient filesystem "
            f"error reaches this same answer, deliberately, because a file that cannot be read cannot be "
            f"shown to be this product's either. So nothing here can establish that this product wrote "
            f"it, and a file the product did not write is not a file it may move. The directory "
            f"therefore holds two documents; this one is the account of the run that just completed."
        )
    elif found.outcome == SUPERSEDE_NOT_A_FILE:
        body = (
            f"**Something named `{HALT_DOCUMENT}` is in this run directory that is not a regular file, and "
            f"it was left exactly as it is.** A symlink, a directory or anything else carrying that name is "
            f"not a document any halt writer here produces — all five write a plain file — so nothing was "
            f"read from it, nothing was moved and nothing was removed. It is reported rather than passed "
            f"over because the product's own exactly-one check counts that *name* as a terminal document, "
            f"so a reader of this directory sees two of them; before 2026-08-19 this shape was recorded as "
            f"an absence and the reader got no account of the second at all. This report is the account of "
            f"the run that just completed; what the other name refers to is not something this pipeline can "
            f"say."
        )
    elif found.outcome == SUPERSEDE_FAILED:
        body = (
            f"**This run halted once, with reason `{found.reason}`, a later attempt of it completed, and "
            f"the stale `{HALT_DOCUMENT}` could not be moved aside.** It closes on "
            f"{_HALT_CLOSING_CLAIM!r}, which "
            f"is no longer true of this run directory, and the move did not happen — so both documents "
            f"are here and neither was overwritten. `trace.jsonl` records the attempt as a "
            f"`run_report`/`{EARLIER_HALT_PHASE}` event with `outcome: {SUPERSEDE_FAILED}`. Read this "
            f"report as the account of the run and that one as the account of the attempt that stopped."
        )
    else:
        body = (
            f"**Whether an earlier attempt's `{HALT_DOCUMENT}` is in this run directory was not "
            f"established, and nothing was moved.** Reading the directory for one failed, so this report "
            f"can neither say there is one nor say there is not; `trace.jsonl` records the attempt as a "
            f"`run_report`/`{EARLIER_HALT_PHASE}` event with `outcome: {SUPERSEDE_UNKNOWN}`. If a "
            f"`{HALT_DOCUMENT}` is beside this file, it belongs to an earlier attempt of this run and is "
            f"stale in whatever it says about what followed it."
        )
    verdict = {
        SUPERSEDE_MOVED: "superseded",
        SUPERSEDE_KEPT: "kept, deliberately",
        SUPERSEDE_UNRECOGNISED: "not this pipeline's",
        SUPERSEDE_NOT_A_FILE: "not a regular file",
        SUPERSEDE_FAILED: "stale, and it could not be moved",
        SUPERSEDE_UNKNOWN: "not established",
    }[found.outcome]
    return (
        f"{EARLIER_HALT_HEADING} — {verdict}\n\n{body}\n\n"
        # "any earlier attempt" and not "the halted attempt": this paragraph is shared by all six
        # shapes, and three of them are rendered without anything
        # here having read a halt — `unrecognised` (the read failed, or what was read did not check out),
        # `not_a_file` (nothing was read) and `unknown` (the directory itself could not be read) — so there
        # may have been no halted attempt at all.
        f"**What none of this says.** Nothing here re-checked the work any earlier attempt of this run "
        f"had already "
        f"done, and nothing in this pipeline verifies that any requirement was met — see the "
        f"Traceability section below for what the record does support.\n\n"
    )


def _documents_section(ledger: RunLedger) -> str:
    """Where the run's four documents are, in both roots, marking any that is missing.

    The artifacts directory is named once, for the set, rather than repeated per file: it is the same
    directory for all four and it is long. A missing document is called out instead of omitted —
    `run_report` is only reachable through all three gates, so an absent file means a write failed,
    and that is worth a line rather than a gap a reader has to notice.

    That reasoning covers `prompt.md` too, by a different route: `cli.run_pipeline` writes it before
    the graph is invoked, so any run that reached this node has had it on disk since before its first
    role ran. The one shape where it can be legitimately absent is a run driven by something that
    does not go through `run_pipeline` — `autonomous_agent/harness/abx_harness.py` is such a caller,
    and it writes the document itself for exactly this reason.
    """
    run_dir = Path(ledger["run_dir"])
    lines = []
    for name, what in _DOCUMENTS:
        present = (run_dir / name).is_file()
        lines.append(f"- `{name}` — {what}" if present else f"- `{name}` — **missing** ({what})")
    artifacts = ledger.get("artifacts_dir") or "(not recorded)"
    return "\n".join(lines) + f"\n\nAlso saved, as the deliverable copy, to `{artifacts}`.\n"


#: The Guidance column when a role recorded several guidance events and they disagree about whether
#: Lorekeeper held anything. Rendered rather than resolved, because "some of this role's work was
#: grounded and some fell back" is the finding, and picking either half of it would be a claim about
#: work nobody looked at. The counts are in the string so a reader can see how lopsided it was.
_GUIDANCE_MIXED = "mixed — {fell_back} of {total} fell back to the steering file"

#: Appended to the Guidance column when a role recorded more than one event, whatever they said. The
#: table is one row per role, so without this a reader cannot tell one grounded record from five.
_GUIDANCE_RECORDS = " ({count} records)"

#: The heading of the impact-analysis section of `status.md`, after `## Guidance`. Spelled once and
#: used once, in `build_run_report`, so the tests that list the report's headings import the name.
BLAST_RADIUS_HEADING = "## Blast radius"
#: The heading of the scope section: after `## Guidance` and before `## Blast radius` — the Business
#: layer's lookups of the ask's
#: actors, surfaces and channels and both gates' findings about them; `none recorded` on a run whose
#: requirements carried no term. Same discipline as the headings around it: spelled once, imported by
#: the tests. Before `## Blast radius` because `## Research` follows that one immediately.
SCOPE_HEADING = "## Scope"

#: The heading of the research section, immediately
#: after `## Blast radius` on every run: what the Architect asked its researchers, what came back and what
#: two answers both reached — the same kind of fact as the impact analysis above it, which is what the
#: research was for. Same discipline as `BLAST_RADIUS_HEADING`: spelled once, imported by the tests.
RESEARCH_HEADING = "## Research"
#: The heading of the guardrail section: after
#: `## Research`, before the verbosity findings, and **only when at least one read was relocated** -
#: as `_verbosity_section` does, so a run without one renders no section.
#: Same discipline as the headings around it: spelled once, imported by the tests.
GUARDRAIL_HEADING = "## Guardrail"
#: How many relocations the section names before it says `N more`.
GUARDRAIL_LINES = 10
#: `status.md`'s containers section: after
#: `## Guardrail`'s slot and before `## Verbosity`'s, rendered from the run's `containers.jsonl`
#: (`dispatcher.CONTAINERS_FILE`, spelled here too so this module imports no launcher) and `""` -
#: not even whitespace - on a run that launched no container, so every in-process `status.md` is
#: byte-identical. Every figure is the dispatcher's own record of what it launched: reported, never
#: verified.
CONTAINERS_HEADING = "## Containers"
CONTAINERS_FILE = "containers.jsonl"

#: The heading of the delivery section, after `## Traceability` and the success-tests
#: section, before `## Implementation`, on every run. Same discipline as `BLAST_RADIUS_HEADING`.
DELIVERY_HEADING = "## Delivery"
#: `status.md`'s design-backlog section: after `## Delivery`, before `## Implementation`,
#: on every run — and the same body in a `PARTIAL_FAN_OUT` `HALT.md`. Same discipline as the two above: the
#: heading is a constant so the tests that check the order name it rather than retype it.
DESIGN_BACKLOG_HEADING = "## Design backlog"

#: The authoring roles that owe a blast-radius record, in the order the pipeline runs them — not
#: every `ROLE_GUIDANCE` role, because the Business Agent authors requirements and changes no code.
_BLAST_RADIUS_ROLES = ("architect_design", "developer")

#: The standing limitation, rendered unconditionally at the end of the section:
#: a repair here is the role's own account of where the fix lives, and nothing checks that it works.
_BLAST_RADIUS_UNVERIFIED = (
    "A repair listed here is recorded, never verified: nothing in this pipeline checks that it "
    "works."
)

#: The headline of the evidence finding:
#: `design_gate` does not refuse an integration point whose `evidence` is not a Lorekeeper component
#: id, it records the points, and this is where a reader learns of them. `{n}` is the count, the
#: bullets follow, and nothing at all is rendered when there are none.
_EVIDENCE_LINE = (
    "**Evidence:** {n} integration point(s) cite evidence that is not a Lorekeeper component id:"
)

#: The heading of the verbosity section,
#: after `## Blast radius` and before `## Traceability`: it is the same kind of fact as the two
#: findings above it — what the gates measured about the artifacts — and it is read before the matrix,
#: which is about what was planned rather than how it was written. Spelled once, like
#: `BLAST_RADIUS_HEADING`, so the tests that list the report's headings import the name.
VERBOSITY_HEADING = "## Verbosity"

#: What each role spent: the
#: table `_tokens_section` renders before `## Verbosity`. Same discipline as `BLAST_RADIUS_HEADING`:
#: spelled once, imported by the tests.
TOKENS_HEADING = "## Tokens per role"

#: Strands' four counters in the order the table shows them; `totalTokens` is their sum and not a column.
_TOKEN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("inputTokens", "input"),
    ("outputTokens", "output"),
    ("cacheReadInputTokens", "cache read"),
    ("cacheWriteInputTokens", "cache write"),
)

#: The standing note under the table: where the figures and the prices come from.
_TOKENS_MEASURED = (
    "Counted by the recorder as each model call completed (`activity.usage_by_role`); `$` at the "
    "product card for the role's model id (`autonomous_agent/pricing.py`), `n/a` where no card "
    "matches."
)

#: Ledger key the three gates stash their `verbosity.verbosity_findings` under, one list for the run in
#: gate order — `req_gate.note_verbosity` appends to it, this module reads it. **The same spelling as
#: the trace phase** (`verbosity.VERBOSITY`), deliberately: one word for one fact, so a reader who
#: greps `verbosity` finds the events and the stash together.
VERBOSITY_KEY = VERBOSITY

#: One line per over-budget field: where it is, how long it is, and what the budget was. `{chars}` is
#: plain digits and not grouped, because a reader compares it with `{budget}` and the two must read the
#: same way.
_VERBOSITY_LINE = "{path} — {chars} chars (budget {budget})"

#: The headline, stating what a finding here is and — as plainly as the section can — what it is not.
#: Read together with `_VERBOSITY_MEASURED` below: the budgets are the *terse* size of a field.
_VERBOSITY_INTRO = (
    "{n} field(s) of this run's artifacts are longer than the terse size their field's budget "
    "states. The budget is a **measurement**, not a contract: no gate refused any of these and no "
    "schema was tightened for them — the roles' prompts are what shorten a field, and this section "
    "is how the prompts' effect is visible run over run."
)

#: The standing note, rendered whenever the section is: nothing here is a defect in the artifact, and
#: nothing about it changed the run. Stated so the section cannot be read as a list of failures.
_VERBOSITY_MEASURED = (
    "Measured, never refused: a run whose every field is over budget completes exactly as one "
    "inside them does."
)

#: Ledger key `design_gate` and `task_gate` stash their `overlap.OverlapReport.as_dict()` under,
#: one list for the run in gate order — story vs notes, then task
#: vs story. **The same spelling as the trace phase** (`overlap.OVERLAP`), on `VERBOSITY_KEY`'s terms.
OVERLAP_KEY = OVERLAP

#: Ledger key the two gates stash their conventions reports under: the same
#: spelling as the trace phase (`conventions.CONVENTIONS`), on `OVERLAP_KEY`'s terms.
CONVENTIONS_KEY = CONVENTIONS

#: The two overlap lines of `## Verbosity`, one per report kind: the overall figure, then one entry per
#: story after the dash. `{share}` is a whole-number percentage or `n/a`; `{ratio}` two decimals or
#: `n/a`.
_OVERLAP_STORY_NOTES_LINE = (
    "**Story vs notes:** {share} ({matched} of {total} fragments) — {stories}"
)
_OVERLAP_STORY_NOTES_STORY = "{story_id} {share} ({matched} of {total})"
_OVERLAP_TASK_STORY_LINE = (
    "**Task vs story:** {share} of identifiers, tasks/story length {ratio} — {stories}"
)
_OVERLAP_TASK_STORY_STORY = "{story_id} {share} / {ratio}"
#: What a `None` share or ratio renders as: nothing to measure, which `0%` would misstate.
_OVERLAP_NONE = "n/a"


def _guidance_section(ledger: RunLedger) -> str:
    """One row per authoring role: what it searched, where the guidance came from, what was wrong.

    This is the record of whether the run was grounded in the organisation's own conventions or fell
    back to the checked-in steering files, which is the entire purpose of the guidance step — so it
    gets its own section near the top rather than a mention inside a document nobody re-reads. A
    reader comparing two runs of the same task should be able to see, here, that one of them had
    Lorekeeper and the other did not.

    Read from the `guidance` trace events written by `grounding.guidance.record_guidance`, so it
    reports what the gate recorded rather than what the role said about itself. Roles are listed in
    `ROLE_GUIDANCE` order and a role with no event is shown as such: the absence of a guidance record
    is itself a finding.

    **Grouped by `config.role_family` and merged**, never keyed on the role with the last writer
    winning. A labelled instance (`developer[S1]`) would otherwise find **no** row at all,
    because `ROLE_GUIDANCE` is keyed on the bare role, so its Lorekeeper searches would
    render as `**not recorded**`; and under one name a last-writer-wins join keeps one record of N,
    leaving the other records' provenance unattributable.

    **The table stays one row per authoring role**, and that is a constraint rather than a preference:
    `ROLE_GUIDANCE` is joined positionally against `ledger.SPEC_ARTIFACTS` (one role, one document), so a
    row per instance would be a row whose Artifact column claims five `tasks.md`. Sources and findings
    are therefore unioned, first-seen order preserved so a reader sees them in the order they were
    recorded, and the record count is stated whenever it is more than one.

    **A resumed run** can replay a gate, so `record_guidance` can write a second
    record for the same role; both sources render with
    `(2 records)` beside them. Both searches happened, and this section is the *provenance* record.
    Unlike `_joins`, there is no id to key on here — the role **is** the key — so union is the only
    non-discarding option available.
    """
    merged: dict[str, list[dict[str, Any]]] = {}
    for event in read_trace(ledger):
        if event.get("node") == "guidance" and event.get("phase") == "exit":
            merged.setdefault(role_family(str(event.get("role"))), []).append(event)
    lines = [
        "| Role | Artifact | Guidance | Sources | Findings |",
        "| --- | --- | --- | --- | --- |",
    ]
    for role, guidance in ROLE_GUIDANCE.items():
        events = merged.get(role) or []
        if not events:
            lines.append(f"| {role} | `{guidance.artifact}` | **not recorded** | — | — |")
            continue
        lines.append(
            "| {} | `{}` | {} | {} | {} |".format(
                role,
                guidance.artifact,
                _guidance_source(events),
                ", ".join(_union(events, "sources")) or "—",
                "; ".join(_union(events, "findings")) or "—",
            )
        )
    return "\n".join(lines)


def _union(events: list[dict[str, Any]], key: str) -> list[str]:
    """Every value under `key` across `events`, first-seen order, no duplicate.

    Deduplicated because N instances of one role search Lorekeeper for the same conventions and will
    cite the same page: a row listing one source five times reads as five findings. Order is first-seen
    rather than sorted so the column follows the order the records were written, which is the order the
    work happened in.
    """
    out: list[str] = []
    for event in events:
        for value in event.get(key) or []:
            text = str(value)
            if text not in out:
                out.append(text)
    return out


def _guidance_source(events: list[dict[str, Any]]) -> str:
    """The Guidance column for one role's records: Lorekeeper, a steering file, or both.

    A single record renders its source, including `(unnamed)` for a fallback that named
    no file. Several records that agree render that same string with the count appended; several that
    disagree render `_GUIDANCE_MIXED`, because a role some of whose work was grounded and some of which
    fell back has no single answer and inventing one would misattribute whichever half lost.

    A fallback naming two different files is folded into one string, listing both: it is a provenance
    finding either way and `guidance_findings` is what reports it as one.
    """
    fell_back = [event for event in events if event.get("fallback_used")]
    if fell_back and len(fell_back) < len(events):
        source = _GUIDANCE_MIXED.format(fell_back=len(fell_back), total=len(events))
    elif fell_back:
        files = _seen(event.get("fallback_file") or "(unnamed)" for event in fell_back)
        source = "steering file " + ", ".join(f"`{name}`" for name in files)
    else:
        source = "Lorekeeper"
    if len(events) > 1:
        source += _GUIDANCE_RECORDS.format(count=len(events))
    return source


def _seen(values: Any) -> list[str]:
    """`values` as strings, first-seen order, no duplicate. The scalar sibling of `_union`."""
    out: list[str] = []
    for value in values:
        text = str(value)
        if text not in out:
            out.append(text)
    return out


def _scope_section(ledger: RunLedger) -> str:
    """The `## Scope` body: one row per term the requirements carried — the
    requirement, the term, its kind, its resolution, the evidence, the reason — then the findings of
    `req_gate` (from the stash) and of `design_gate` (from its `scope` event), one bullet each with its
    kind; `none recorded` when the ledger holds no record. Never raises on a ledger's shape."""
    stash = ledger.get(SCOPE_KEY) if isinstance(ledger, Mapping) else None
    terms = stash.get("terms") if isinstance(stash, Mapping) else None
    if not isinstance(terms, list) or not terms:
        return "none recorded"
    lines = [
        "| Requirement | Term | Kind | Resolution | Evidence | Reason |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for t in terms:
        if not isinstance(t, Mapping):
            continue
        evidence = t.get("evidence")
        lines.append(
            "| {} | {} | {} | {} | {} | {} |".format(
                _cell(str(t.get("requirement", ""))),
                _cell(str(t.get("term", ""))),
                _cell(str(t.get("kind", ""))),
                _cell(str(t.get("resolution", ""))),
                _cell(
                    ", ".join(str(e) for e in evidence)
                    if isinstance(evidence, list) and evidence
                    else "—"
                ),
                _cell(str(t.get("reason", "")) or "—"),
            )
        )
    findings: list[str] = []
    stashed = stash.get("findings") if isinstance(stash, Mapping) else None
    for f in stashed if isinstance(stashed, list) else []:
        if isinstance(f, Mapping):
            findings.append(f"- `{f.get('kind', '')}` — {f.get('text', '')}")
    for event in read_trace(ledger):
        if event.get("node") == "design_gate" and event.get("phase") == PHASE_SCOPE:
            for f in event.get("findings") or []:
                if isinstance(f, Mapping):
                    findings.append(f"- `{f.get('kind', '')}` — {f.get('text', '')}")
    # What the design left out about its scope (`nodes/left_out.py`), from the
    # ledger the design gate stashed it on.
    left_out = ledger.get(LEFT_OUT_KEY) if isinstance(ledger, Mapping) else None
    for f in left_out if isinstance(left_out, list) else []:
        if isinstance(f, Mapping) and f.get("kind") in SCOPE_LEFT_OUT_KINDS:
            findings.append(f"- `{f.get('kind', '')}` — {f.get('text', '')}")
    body = "\n".join(lines)
    body += "\n\n**Findings:**\n\n" + ("\n".join(findings) if findings else "none")
    return body


def open_scope_block(ledger: Any) -> str:
    """The first lines of `status.md` when the design left an in-scope surface open:
    the count, then one line per surface with what the ask needs there - the design
    gate's `scope_open` findings, from the ledger it stashed them on. Directly after them, each
    under its own count line: the surfaces answered `not needed` (`scope_not_needed`) and
    the ones the extra ask's bound cut (`scope_not_asked`). `""` when there is none, so
    a run without one starts its page with the header. Never raises on a ledger's shape."""
    left_out = ledger.get(LEFT_OUT_KEY) if isinstance(ledger, Mapping) else None

    def lines_of(kind: str) -> list[str]:
        return [
            f"- {' '.join(str(f.get('text', '')).split())}"
            for f in (left_out if isinstance(left_out, list) else [])
            if isinstance(f, Mapping) and f.get("kind") == kind
        ]

    heads = {
        SCOPE_OPEN: "**Open in-scope surfaces:** {n} — in scope by the ask, written by no story "
        "and backed by no existing component; read these before the delivery line",
        SCOPE_NOT_NEEDED: "**Answered `not needed`:** {n} — in scope by the ask, left unwritten "
        "on a stated reason; read each reason against the ask",
        SCOPE_NOT_ASKED: "**Not asked for the ask's bound:** {n} — in scope and unwritten; the "
        "one extra scope ask could not name them",
        # The parts the one look at the finished design named and left without an answer.
        REACH_OPEN: "**Open consumer parts:** {n} — their code mentions an identifier the design "
        "emits, no story writes them and the one ask about them got no answer",
    }
    block: list[str] = []
    for kind, head in heads.items():
        lines = lines_of(kind)
        if lines:
            block += [head.format(n=len(lines)), *lines]
    return "\n".join(block)


def _blast_radius_section(ledger: RunLedger, joins: _Joins) -> str:
    """One row per authoring role that owes an impact analysis, then the impacts each recorded, then
    the evidence finding when there is one.

    Read from the `blast_radius` trace events `grounding.blast_radius.record_blast_radius` writes at
    `design_gate` and `task_gate`, so — like the guidance table above it — this reports
    what the gate recorded rather than what the role said about itself. Grouped by `config.role_family`
    and merged, for the reason `_guidance_section` gives: a record written under `developer[S1]`
    belongs to the developer's row rather than rendering it `**not recorded**`, and N records for one
    role are unioned rather than the last one winning. The counts are over distinct ids.

    Below the table, one block per role that recorded anything, because the rows of one table cannot
    carry bullets: one line per impact — component, service, effect and the story or task that
    `repaired_by` names — deduplicated on component + repair, since N fan-out children tracing the same
    shared component would list the same dependent N times; *purely additive* when the role recorded
    an empty `changed`, which is the schema's way of saying no existing component is touched; and no
    block at all for a role with no event, whose row already says so — the absence of the record is
    the finding, as it is for guidance.

    Below the blocks, the evidence finding: the integration points `design_gate` recorded
    as citing something other than a Lorekeeper component id, read back off its exit event through
    `joins` — the same route the deviations take — and rendered by `_evidence_block`, which is `""`
    when there are none or the trace holds no such key. Here rather than in its own section because it
    is the same kind of fact: what the gate recorded about how the design is grounded.

    Never raises on a ledger's shape: an impact that is not a mapping is skipped rather than rendered
    as its `str`, and a missing field renders as a marker, because this section is a convenience and a
    completed run must not be lost to it. The closing sentence is the standing limitation and is not
    conditional on anything: nothing in this pipeline verifies that a repair works.
    """
    merged: dict[str, list[dict[str, Any]]] = {}
    for event in read_trace(ledger):
        if event.get("node") == BLAST_RADIUS_NODE and event.get("phase") == "exit":
            merged.setdefault(role_family(str(event.get("role"))), []).append(event)
    lines = [
        "| Role | Artifact | Changed | Traced | Impacts | Findings |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    blocks: list[str] = []
    for role in _BLAST_RADIUS_ROLES:
        artifact = ROLE_GUIDANCE[role].artifact
        events = merged.get(role) or []
        if not events:
            lines.append(f"| {role} | `{artifact}` | **not recorded** | — | — | — |")
            continue
        changed = _union(events, "changed")
        impacts = _impact_lines(events)
        lines.append(
            "| {} | `{}` | {} | {} | {} | {} |".format(
                role,
                artifact,
                len(changed),
                len(_union(events, "traced")),
                len(impacts),
                "; ".join(_union(events, "findings")) or "—",
            )
        )
        lead = f"**{role}** — `{artifact}`:"
        if impacts:
            blocks.append(lead + "\n\n" + "\n".join(impacts))
        elif not changed:
            blocks.append(f"{lead} *purely additive: no existing component changed*")
        else:
            blocks.append(f"{lead} *no impact recorded against the changed components*")
    evidence = _evidence_block(joins.evidence_findings)
    reach = _reach_lines(ledger)
    return "\n\n".join(
        [
            "\n".join(lines),
            *blocks,
            *reach,
            *([evidence] if evidence else []),
            _BLAST_RADIUS_UNVERIFIED,
        ]
    )


def _reach_lines(ledger: RunLedger) -> list[str]:
    """One `**Reach (<role>):**` line per gate that recorded a `reach` event:
    `affected n · covered n · dismissed n · unaddressed n`, then the unaddressed services by name and
    the changed components outside every fetched page. `[]` on a run without the event."""
    out: list[str] = []
    for event in read_trace(ledger):
        if event.get("node") != BLAST_RADIUS_NODE or event.get("phase") != REACH_PHASE:
            continue
        line = f"**Reach ({event.get('role', '?')}):** {reach_line(event)}"
        unaddressed = [
            str(e.get("service"))
            for e in (event.get("unaddressed") or [])
            if isinstance(e, Mapping)
        ]
        if unaddressed:
            line += " — unaddressed: " + ", ".join(unaddressed)
        outside = event.get("changed_outside_pages") or []
        if outside:
            line += " — changed outside every fetched page: " + ", ".join(f"`{c}`" for c in outside)
        out.append(line)
    return out


def _evidence_block(findings: list[str]) -> str:
    """The evidence finding, or `""` when there is none to state.

    `design_gate` records every integration point whose `evidence` is not a Lorekeeper component id
    rather than refusing the whole `Design` for one such string.
    One headline with the count, then one bullet per point as the gate wrote it:
    `<story id> / <service> <api>: <evidence!r>`, so the point can be found in `design.md`. `""` — no
    line, not an empty list — for a clean design and for a trace without the key, as
    `_malformed_tasks_note` does: an absent finding is not a sentence.
    """
    if not findings:
        return ""
    return "\n".join([_EVIDENCE_LINE.format(n=len(findings)), *(f"- {f}" for f in findings)])


def _verbosity_lines(ledger: RunLedger) -> list[str]:
    """One rendered line per stashed finding, and **never raises on the ledger's shape**.

    The stash is `req_gate.note_verbosity`'s: a list of `{"path", "chars", "budget"}` dicts, one per
    over-budget field, in gate order. Anything else is skipped rather than rendered as its `str` — a
    resumed `ledger.json` without the key, a value of some other shape, an entry
    missing a field — on `_impact_lines`' terms: this section is a convenience and a completed run must
    not be lost to it.
    """
    stashed = ledger.get(VERBOSITY_KEY)
    if not isinstance(stashed, list):
        return []
    lines: list[str] = []
    for finding in stashed:
        if not isinstance(finding, Mapping):
            continue
        path, chars, budget = finding.get("path"), finding.get("chars"), finding.get("budget")
        if not isinstance(path, str) or not _is_count(chars) or not _is_count(budget):
            continue
        lines.append(_VERBOSITY_LINE.format(path=path, chars=chars, budget=budget))
    return lines


def _overlap_share(value: Any) -> str:
    """`44%` for a share in `[0, 1]`, `n/a` for `None` or anything that is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _OVERLAP_NONE
    return f"{value:.0%}"


def _overlap_ratio(value: Any) -> str:
    """`1.41` for a ratio, `n/a` for `None` or anything that is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return _OVERLAP_NONE
    return f"{value:.2f}"


def _overlap_lines(ledger: RunLedger) -> list[str]:
    """One rendered line per stashed overlap report, and **never raises on the ledger's shape**.

    The stash is the two gates' `OverlapReport.as_dict()`
    in gate order: `story_notes` from `design_gate`, `task_story` from `task_gate`. An entry of some other
    shape — a `kind` this module does not render, a non-mapping, counts that are not counts — is skipped
    on `_verbosity_lines`' terms, and a per-story entry that is not readable is left out of its line.
    """
    stashed = ledger.get(OVERLAP_KEY)
    if not isinstance(stashed, list):
        return []
    lines: list[str] = []
    for report in stashed:
        if not isinstance(report, Mapping):
            continue
        kind, matched, total = report.get("kind"), report.get("matched"), report.get("total")
        if not _is_count(matched) or not _is_count(total):
            continue
        per_story = report.get("per_story")
        stories = [
            story
            for story in (per_story if isinstance(per_story, list) else [])
            if isinstance(story, Mapping)
            and isinstance(story.get("story_id"), str)
            and _is_count(story.get("matched"))
            and _is_count(story.get("total"))
        ]
        if kind == "story_notes":
            lines.append(
                _OVERLAP_STORY_NOTES_LINE.format(
                    share=_overlap_share(report.get("share")),
                    matched=matched,
                    total=total,
                    stories=", ".join(
                        _OVERLAP_STORY_NOTES_STORY.format(
                            story_id=story["story_id"],
                            share=_overlap_share(story.get("share")),
                            matched=story["matched"],
                            total=story["total"],
                        )
                        for story in stories
                    )
                    or _OVERLAP_NONE,
                )
            )
        elif kind == "task_story":
            lines.append(
                _OVERLAP_TASK_STORY_LINE.format(
                    share=_overlap_share(report.get("share")),
                    ratio=_overlap_ratio(report.get("ratio")),
                    stories=", ".join(
                        _OVERLAP_TASK_STORY_STORY.format(
                            story_id=story["story_id"],
                            share=_overlap_share(story.get("share")),
                            ratio=_overlap_ratio(story.get("ratio")),
                        )
                        for story in stories
                    )
                    or _OVERLAP_NONE,
                )
            )
    return lines


def _role_model_ids(ledger: RunLedger) -> dict[str, str]:
    """`{role label: model id}` from the `role`/`settings` trace events `roles/factory.py` writes per
    built agent - the one place the ledger records which model a role ran on. The
    last event per label wins (a rebuilt role is the one whose calls were counted last); junk shapes are
    skipped rather than raised on, because the report never raises."""
    ids: dict[str, str] = {}
    for event in read_trace(ledger):
        if event.get("node") != "role" or event.get("phase") != "settings":
            continue
        role, model_id = event.get("role"), event.get("model_id")
        if isinstance(role, str) and isinstance(model_id, str) and model_id:
            ids[role] = model_id
    return ids


def _tokens_section(ledger: RunLedger) -> str:
    """The `## Tokens per role` table, or `""` when nothing was harvested.

    One row per recorder in `activity.usage_by_role(ledger)` - the ledger's own order, which is the order
    the roles first reported, and the labelled instances (`developer[S1]`) kept apart, because which story
    cost what is the question a reader of this table asks - then a total row. `$` prices the row at
    `pricing.card_for(<the role's model id>)`, the id coming from the role's `role`/`settings` trace
    event (`_role_model_ids`), falling back to the event of the role's family (a child built under a
    label the factory recorded under its family name); `n/a` when neither names a card, and the total
    sums only the priced rows. Numbers are grouped with thousands separators, dollars carry two decimals.

    `""` and not a section saying "none", as `_verbosity_section` does: a ledger from a run that
    built no recorder measured nothing, and a heading over an empty table would read as a fact about the
    run.
    """
    by_role = usage_by_role(ledger)
    if not by_role:
        return ""
    model_ids = _role_model_ids(ledger)
    header = "| role | " + " | ".join(name for _, name in _TOKEN_COLUMNS) + " | $ |"
    rows = [header, "|" + "---|" * (len(_TOKEN_COLUMNS) + 2)]
    totals = dict.fromkeys((key for key, _ in _TOKEN_COLUMNS), 0)
    total_usd = 0.0
    for role, counts in by_role.items():
        model_id = model_ids.get(role) or model_ids.get(role_family(role), "")
        card = card_for(model_id) if model_id else None
        cells = []
        for key, _ in _TOKEN_COLUMNS:
            count = counts.get(key, 0)
            totals[key] += count
            cells.append(f"{count:,}")
        if card is None:
            price = "n/a"
        else:
            usd = cost_usd(counts, card)
            total_usd += usd
            price = f"${usd:,.2f}"
        rows.append(f"| {role} | " + " | ".join(cells) + f" | {price} |")
    total_cells = " | ".join(f"{totals[key]:,}" for key, _ in _TOKEN_COLUMNS)
    rows.append(f"| **total** | {total_cells} | ${total_usd:,.2f} |")
    return "\n".join([TOKENS_HEADING, "", *rows, "", _TOKENS_MEASURED]) + "\n\n"


def _verbosity_section(ledger: RunLedger) -> str:
    """The `## Verbosity` section, or `""` when this run has neither a field over its budget nor an
    overlap report.

    Read from `ledger[VERBOSITY_KEY]` — the three gates' own measurement of the artifacts they
    validated — rather than from the trace, because the events carry the counts and the ledger carries
    the fields; the count is what `trace.jsonl` is for and the paths are what a human needs. The two
    overlap lines (`ledger[OVERLAP_KEY]`) follow the
    findings and precede the standing note: the same kind of fact — how the artifacts were *written* —
    measured by the same gates, so they share the section rather than add one.

    `""` and not a section saying "none", as `_evidence_block` does: an absent finding is not a
    sentence, and a heading over an empty list reads as a fact about the artifacts where the truth is
    that there was nothing to state. A ledger without either key renders the same nothing.
    """
    lines = _verbosity_lines(ledger)
    overlap = _overlap_lines(ledger)
    if not lines and not overlap:
        return ""
    body = [VERBOSITY_HEADING, ""]
    if lines:
        body += [_VERBOSITY_INTRO.format(n=len(lines)), "", *(f"- {line}" for line in lines), ""]
    if overlap:
        body += [*overlap, ""]
    body.append(_VERBOSITY_MEASURED)
    return "\n".join(body) + "\n\n"


#: The heading of the conventions section, after `## Verbosity`; spelled once
#: like `VERBOSITY_HEADING`, imported by the tests.
CONVENTIONS_HEADING = "## Conventions"

_CONVENTIONS_MEASURED = (
    "Measured, never refused: a conflict, an orphan owner or an unplanned convention is a design fact "
    "the FLOW quotes beside recall; the integration pass has `design/conventions.md` to settle it."
)


def _conventions_section(ledger: RunLedger) -> str:
    """The `## Conventions` section, or `""` when the design gate stashed no report
    (`ledger["conventions"]["design"]`; `task_gate` adds `"plan"`). One `**Declared:**` line of counts,
    then one bullet per finding kind across both reports - `- <kind> ×n: <name> (<story>), …` - and
    the standing note. Never raises on the ledger's shape: a non-mapping stash renders nothing, a
    malformed finding is left out of its line.
    """
    stashed = ledger.get(CONVENTIONS_KEY)
    if not isinstance(stashed, Mapping) or not isinstance(stashed.get("design"), Mapping):
        return ""
    design: Mapping[str, Any] = stashed["design"]
    plan_stash = stashed.get("plan")
    plan: Mapping[str, Any] = plan_stash if isinstance(plan_stash, Mapping) else {}
    n = design.get("conventions")
    owners = design.get("owners")
    links = design.get("consumers")

    def plural(count: Any, one: str, many: str) -> str:
        return f"{count} {one if count == 1 else many}"

    declared = (
        f"**Declared:** {plural(n, 'convention', 'conventions')} · "
        f"{plural(owners, 'owner', 'owners')} · {plural(links, 'consumer link', 'consumer links')}"
    )
    by_kind: dict[str, list[str]] = {}
    for report in (design, plan):
        for finding in report.get("findings") or []:
            if not isinstance(finding, Mapping) or not isinstance(finding.get("kind"), str):
                continue
            name = str(finding.get("convention") or "").strip()
            story = str(finding.get("story") or "").strip()
            by_kind.setdefault(finding["kind"], []).append(f"{name} ({story})" if story else name)
    bullets = [f"- {kind} ×{len(items)}: {', '.join(items)}" for kind, items in by_kind.items()]
    body = [CONVENTIONS_HEADING, "", declared, ""]
    if bullets:
        body += [*bullets, ""]
    body.append(_CONVENTIONS_MEASURED)
    return "\n".join(body) + "\n\n"


#: The heading of the shape section, after `## Conventions`.
SHAPE_HEADING = "## Shape"


def _shape_section(ledger: RunLedger) -> str:
    """The `## Shape` section, or `""` when `design_gate` stashed no `ledger["shape"]`: one line
    `depth n · P0 n · P0 files n · re-asked yes|no`, then the design's findings and the task gate's
    `task_findings` as bullets. Never raises on the stash's shape."""
    stashed = ledger.get(SHAPE)
    if not isinstance(stashed, Mapping):
        return ""
    line = (
        f"depth {stashed.get('depth')} · P0 {stashed.get('p0_count')} · "
        f"P0 files {stashed.get('p0_files')} · "
        f"re-asked {'yes' if stashed.get('reasked') else 'no'}"
    )
    findings = [
        str(f)
        for key in ("findings", "task_findings")
        if isinstance(stashed.get(key), list)
        for f in stashed[key]
    ]
    body = [SHAPE_HEADING, "", line, ""]
    if findings:
        body += [f"- {f}" for f in findings] + [""]
    return "\n".join(body) + "\n"


#: The standing-findings section, after `## Shape`.
STANDING_HEADING = "## Findings left standing"

_STANDING_INTRO = (
    "Recorded by the gates and not re-asked: the plan is judged after the children built, and a "
    "length is a quality signal - facts to read beside the result, never a refusal."
)


def _standing_section(ledger: RunLedger) -> str:
    """`## Findings left standing`, or `""` when no gate noted one (`standing.note_standing`): one
    bullet per finding - `- <node> `<kind>`: <text>` - in the order they were noted. Never raises.
    """
    findings = standing_findings(ledger)
    if not findings:
        return ""
    body = [STANDING_HEADING, "", _STANDING_INTRO, ""]
    body += [f"- {f['node']} `{f['kind']}`: {f['text']}" for f in findings]
    return "\n".join(body) + "\n\n"


#: The partial section's heading, after `## Shape`, and the completeness line a
#: partial run's header carries.
PARTIAL_HEADING = "## Partial"
PARTIAL_COMPLETE_LINE = "**complete: no (partial)**"


def _partial_of(ledger: RunLedger) -> Mapping[str, Any] | None:
    raw = ledger.get(PARTIAL_KEY)
    return raw if isinstance(raw, Mapping) else None


def _partial_section(ledger: RunLedger) -> str:
    """`## Partial`, or `""` without `ledger["partial"]`: the stories not built with why, then the
    stories whose patch did not apply with the first line of the error. Never raises on its shape.
    """
    partial = _partial_of(ledger)
    if partial is None:
        return ""
    why = partial.get("why") or "unknown"
    stories = [str(s) for s in partial.get("stories") or ()]
    landing = [e for e in partial.get("landing") or () if isinstance(e, Mapping)]
    # Stories whose failed landing a later patch delivered.
    recovered = [
        f"- {e.get('story')}: its patch did not apply, a later patch delivered it ({e.get('by')})"
        for e in partial.get("recovered") or ()
        if isinstance(e, Mapping)
    ]
    if not stories and not landing and not partial.get("why"):
        if not recovered:
            return ""
        return (
            "\n".join([PARTIAL_HEADING, "", "complete: yes (recovered)", "", *recovered]) + "\n\n"
        )
    body = [PARTIAL_HEADING, "", "complete: no (partial)", ""]
    body += [f"- {sid}: not built ({why})" for sid in stories]
    for entry in landing:
        lines = [ln for ln in str(entry.get("error") or "").splitlines() if ln.strip()]
        first = lines[0].strip() if lines else "no error recorded"
        body.append(f"- {entry.get('story')}: the patch did not apply — {first}")
    body += recovered
    return "\n".join(body) + "\n\n"


def _impact_lines(events: list[dict[str, Any]]) -> list[str]:
    """One bullet per distinct impact across one role's records, first-seen order.

    Distinct on component + `repaired_by`: the same dependent repaired by the same story or task is one
    fact however many children recorded it, while the same dependent repaired in two places is two
    lines a reader should see. The `impacts` value and each entry are shape-checked rather than
    trusted, because a resumed ledger can hold anything and the report never raises.
    """
    seen: set[tuple[str, str]] = set()
    out: list[str] = []
    for event in events:
        impacts = event.get("impacts") or []
        if not isinstance(impacts, list):
            continue
        for impact in impacts:
            if not isinstance(impact, dict):
                continue
            component = str(impact.get("component") or "").strip() or "(unnamed component)"
            repaired_by = str(impact.get("repaired_by") or "").strip() or "(no repair named)"
            key = (component, repaired_by)
            if key in seen:
                continue
            seen.add(key)
            service = str(impact.get("service") or "").strip()
            effect = str(impact.get("effect") or "").strip() or "(no effect stated)"
            where = f" in {service}" if service else ""
            out.append(f"- {component}{where}: {effect} — repaired by {repaired_by}")
    return out


# --- the delivery --------------------------------------------------------------------------------
#
# The Architect-to-Developer handover carries a delivery contract: `design_gate` records the stories'
# build order, `task_gate` accounts the accepted plan against it from the plan's own `done` flags and
# writes `ledger[DELIVERY_ACCOUNT_KEY]` (`nodes/delivery.py`), and this report renders that record.
# Nothing here recomputes anything: the account is read as the dict `resume` restores, and the
# deviation rows come from `task_gate`'s exit event through `_joins`. A run that built only some of
# its stories ends with a status report and exit 0; the headline and the section below are where a
# reader learns how many were built.
#
# Everything rendered here is the Developer's self-report of *scope* — a story is `built` when the
# Developer ticked every task naming it — exactly as the fulfilment markers are its self-report of
# *fulfilment*. **Reported, never verified**, and the section's closing sentence says so on every run.

#: The plan-only section body: the run was configured to write no code, so the per-story table would
#: read `not built` on every row and say nothing the mode line has not already said.
_DELIVERY_PLAN_ONLY = (
    "Nothing was built by configuration (plan only): every story is planned, not built."
)
#: The implementing-run body when the ledger holds no account (a run resumed from a ledger without
#: the key). The words the guidance and blast-radius tables use for the same fact.
_DELIVERY_NOT_RECORDED = "**not recorded** — the ledger carries no delivery account for this run."
#: The standing limitation, rendered unconditionally at the end of the section, as
#: `_BLAST_RADIUS_UNVERIFIED` is at the end of its own.
_DELIVERY_UNVERIFIED = (
    "The delivery above is the Developer's self-report of scope, computed from its ticks: a story is "
    "built when every task naming it is ticked, and nothing in this pipeline verifies that a ticked "
    "task does what it says."
)
#: The verdict constants as words in the table; `not_built` loses its underscore for a reader.
_VERDICT_WORDS = {BUILT: "built", PARTIAL: "partial", NOT_BUILT: "not built"}


def _is_count(value: Any) -> bool:
    """A non-negative `int` — and not a `bool`, which `isinstance` would otherwise let through."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _figure(value: Any) -> str:
    """A count for a table cell, or `?` for a value that is not one; never a `str(garbage)`."""
    return str(value) if _is_count(value) else "?"


def _built_after(stories: Any, stopped_at: str) -> str:
    """The first story built *after* `stopped_at` in the account's order, or `""`.

    This is the pair the out-of-order form names: the reader is told the order the contract asked for
    (`stopped_at` should have come first) and the order the pass took. Shape-checked throughout,
    because the account is a resumed ledger's dict and this must not raise.
    """
    if not isinstance(stories, list):
        return ""
    passed_stop = False
    for story in stories:
        if not isinstance(story, Mapping):
            continue
        sid = story.get("story_id")
        if not isinstance(sid, str):
            continue
        if passed_stop and story.get("verdict") == BUILT:
            return sid
        if sid == stopped_at:
            passed_stop = True
    return ""


def _delivery_headline(account: Any) -> str:
    """The `**Delivery:**` line of an implementing run's header, in one of three fixed forms, or `""`.

    - every story built: `**Delivery:** complete — 18 of 18 stories, 117 of 117 tasks · 0 deviations`;
    - stopped in order: `**Delivery:** 2 of 18 stories built · 24 of 117 tasks done · stopped in order
      at S-3 · 16 unfinished with reasons · 2 deviations`;
    - stopped out of order: `… · stopped out of order (built S-4 after S-3 unfinished) · …`.

    *Unfinished with reasons* counts every story whose verdict is not `built` — the partial ones
    among them, because `built` counts only `built` — and every such story carries the Developer's
    reason by the `TaskPlan` validator. The forms are fixed strings.

    `""` — no headline — when `account` is not a mapping whose six counts are all readable integers:
    the headline is a claim about figures, and a claim rendered from a value this cannot read would be
    false precision. The section beside it still says what it can
    (**not recorded**, or a table with `?` where a figure is unreadable), so the absence is not silent.
    Never raises: the caller is the end of a run that has passed every gate.
    """
    if not isinstance(account, Mapping):
        return ""
    counts = [
        account.get(key)
        for key in ("built", "partial", "not_built", "tasks_done", "tasks_total", "deviations")
    ]
    if not all(_is_count(value) for value in counts):
        return ""
    # The `isinstance` filter is for the type-checker: `Mapping.get` types as `Any | None`, and
    # `_is_count` has already refused anything that is not a non-negative `int`, so it drops nothing.
    built, partial, not_built, tasks_done, tasks_total, deviations = (
        v for v in counts if isinstance(v, int)
    )
    total = built + partial + not_built
    stories = f"{total} story" if total == 1 else f"{total} stories"
    tasks = _plural(tasks_total, "task")
    deviation_clause = _plural(deviations, "deviation")
    if partial == 0 and not_built == 0:
        return (
            f"**Delivery:** complete — {built} of {stories}, {tasks_done} of {tasks} · "
            f"{deviation_clause}"
        )
    stopped_at = account.get("stopped_at")
    stopped_at = stopped_at if isinstance(stopped_at, str) and stopped_at else "?"
    prefix = account.get("prefix")
    if prefix is True:
        stop = f"stopped in order at {stopped_at}"
    elif prefix is False:
        after = _built_after(account.get("stories"), stopped_at)
        pair = f" (built {after} after {stopped_at} unfinished)" if after else ""
        stop = f"stopped out of order{pair}"
    else:
        # `prefix` is neither boolean: a malformed record. Neither order claim is made.
        stop = f"stopped at {stopped_at}"
    return (
        f"**Delivery:** {built} of {stories} built · {tasks_done} of {tasks} done · {stop} · "
        f"{partial + not_built} unfinished with reasons · {deviation_clause}"
    )


def _order_sentence(account: Mapping[str, Any]) -> str:
    """Whether the built stories form a prefix of the recorded order, and where the pass stopped."""
    prefix = account.get("prefix")
    stopped_at = account.get("stopped_at")
    stopped = _cell(stopped_at) if isinstance(stopped_at, str) else ""
    if prefix is True and not stopped:
        return "Every story in the recorded order is built."
    if prefix is True:
        return (
            f"The built stories are a prefix of the recorded order; the pass stopped at {stopped}."
        )
    if prefix is False and stopped:
        after = _built_after(account.get("stories"), stopped)
        if after:
            return (
                f"The built stories are not a prefix of the recorded order: {_cell(after)} was "
                f"built after {stopped} was left unfinished."
            )
        return (
            f"The built stories are not a prefix of the recorded order; the pass stopped at "
            f"{stopped}."
        )
    return (
        "Whether the built stories form a prefix of the recorded order is not readable from the "
        "account."
    )


def _delivery_table(account: Mapping[str, Any]) -> str:
    """One row per story in the account's order, then the order sentence, then any unattributed tasks.

    The order is the account's — the schedule `design_gate` recorded and the Developer was told to
    build in — never a sort. A story that is not a mapping is skipped rather than rendered as its
    `str`; an unreadable figure renders `?`; the reason is model-authored and goes through `_cell`,
    so a `|` in it cannot shift the columns. A task naming no story is counted in the totals and can
    sit in no row, so it is named under the table rather than left to be a discrepancy a reader
    finds by arithmetic.
    """
    lines = ["| Story | Verdict | Tasks done | Reason |", "| --- | --- | --- | --- |"]
    rows = 0
    stories = account.get("stories")
    for story in stories if isinstance(stories, list) else []:
        if not isinstance(story, Mapping):
            continue
        sid = story.get("story_id")
        verdict = story.get("verdict")
        reason = story.get("reason")
        word = _VERDICT_WORDS.get(verdict) if isinstance(verdict, str) else None
        if word is None:
            word = _cell(verdict) if isinstance(verdict, str) and verdict else "?"
        lines.append(
            "| {} | {} | {} / {} | {} |".format(
                (_cell(sid) if isinstance(sid, str) else "") or "(unnamed story)",
                word,
                _figure(story.get("tasks_done")),
                _figure(story.get("tasks_total")),
                (_cell(reason) if isinstance(reason, str) else "") or "—",
            )
        )
        rows += 1
    table = "\n".join(lines) if rows else "The account records no story."
    parts = [table, _order_sentence(account)]
    unattributed = account.get("unattributed_tasks")
    names = [
        _cell(t)
        for t in (unattributed if isinstance(unattributed, list) else [])
        if isinstance(t, str)
    ]
    if names:
        parts.append(
            "Tasks that name no story, counted in the totals and in no row above: "
            + ", ".join(f"`{name}`" for name in names)
            + "."
        )
    return "\n\n".join(parts)


def _deviations_table(deviations: list[dict[str, Any]]) -> str:
    """`| Design said | Built | Why |` over the rows `_joins` carried, or the line that says none were.

    The three cells are the Developer's words and go through `_cell`; a missing one renders `—`, so
    a row with a field the gate's schema would have refused still shows as a row and not as a crash.
    """
    rows = []
    for entry in deviations:
        cells = []
        for key in ("design_said", "built", "why"):
            value = entry.get(key)
            cells.append((_cell(value) if isinstance(value, str) else "") or "—")
        rows.append("| {} | {} | {} |".format(*cells))
    if not rows:
        return "No deviations recorded."
    return "\n".join(["| Design said | Built | Why |", "| --- | --- | --- |", *rows])


def _delivery_section(ledger: RunLedger, joins: _Joins) -> str:
    """The `## Delivery` body, on every run: what was delivered against the schedule, and the deviations.

    Three bodies, one per state the ledger can be in. A plan-only run says nothing was built by
    configuration — the table would read `not built` on every row and add nothing to the mode line —
    and still lists deviations, because the plan-only Developer may record contradictions it found
    while planning. An implementing run renders the account `task_gate` wrote, or **not recorded**
    when the ledger holds none. Then `### Deviations` from the exit event, the assumed-identifiers
    line when a story assumed one, and the standing sentence.

    Never raises on a ledger's shape, like `_blast_radius_section` and for its reason: this
    is a convenience at the end of a run that has already passed every gate, and a completed run must
    not be lost to it. The account is read through `.get` and type checks only.
    """
    if not ledger.get("implement_code"):
        body = _DELIVERY_PLAN_ONLY
    else:
        account = ledger.get(DELIVERY_ACCOUNT_KEY)
        body = _delivery_table(account) if isinstance(account, Mapping) else _DELIVERY_NOT_RECORDED
    # The declared edges and what backs them, first, on both paths: the schedule
    # the account is read against was shaped by them, and an unbacked edge is a cost the reader should
    # see beside the waves. Absent on a ledger without the key.
    dependencies = dependencies_status_line(ledger)
    # The identifiers the stories assumed against the deviations that correct them: under the
    # table it reads beside. Absent when no story assumed one.
    assumed = assumed_identifiers_line(ledger.get(ASSUMED_DEVIATIONS_KEY))
    return "\n\n".join(
        [
            *([dependencies] if dependencies else []),
            body,
            "### Deviations",
            _deviations_table(joins.deviations),
            *([assumed] if assumed else []),
            _DELIVERY_UNVERIFIED,
        ]
    )


_DEPENDENCIES_UNBACKED = (
    " — an unbacked edge is honoured by the schedule and costs its dependent a later wave; nothing in "
    "the record backs it"
)


def dependencies_status_line(ledger: Mapping[str, Any]) -> str:
    """`**Dependencies:** 2 declared · 1 unbacked (S-2→S-1) — …`, from `ledger["dependencies"]`;
    `""` when the ledger has no readable record. Never raises."""
    raw = ledger.get(DEPENDENCIES_KEY) if isinstance(ledger, Mapping) else None
    if not isinstance(raw, Mapping):
        return ""
    backing = DependencyBacking.from_dict(raw)
    line = f"**Dependencies:** {dependencies_line(backing)}"
    return line + (_DEPENDENCIES_UNBACKED if backing.unbacked else "")


_DESIGN_BACKLOG_NOT_RECORDED = (
    "**not recorded** — the ledger carries no design backlog for this run: it did not reach "
    "`design_gate`, or it predates the backlog (22/09/2026)."
)
_DESIGN_BACKLOG_UNVERIFIED = (
    "Nothing here is verified — a `done` row is the Developer's own report, a `started` row on a "
    "single-Developer run is a story whose tasks are partly ticked, and an `error` row is a child that "
    "failed every attempt it was given."
)


def _design_backlog_section(ledger: RunLedger) -> str:
    """The `## Design backlog` body: counts per status, the failed and the not-built stories, the pointer. Never raises.

    Read from `ledger[DESIGN_BACKLOG_KEY]` — the structured backlog the dispatcher (or `task_gate` on a
    single-Developer run) last stored — through `DesignBacklog.from_dict`, so this is the same source
    `DESIGN_BACKLOG.md` was rendered from and the two cannot disagree. A failed story is named with its
    row's comment verbatim, which is where the dispatcher wrote `failed after N attempts: <why>`
    (`dev_pool._Board`); no fan-out record is read here, so the section is the same on both paths and
    needs nothing this module does not already import. Three bodies, like `_delivery_section`:
    no backlog on the ledger, a backlog that cannot be read, or the summary.
    """
    raw = ledger.get(DESIGN_BACKLOG_KEY)
    if raw is None:
        return _DESIGN_BACKLOG_NOT_RECORDED
    try:
        backlog = DesignBacklog.from_dict(raw)
    except Exception as exc:  # noqa: BLE001 - reported, never fatal after the gates
        return (
            "**unreadable** — the ledger's design backlog could not be read: "
            f"`{type(exc).__name__}: {exc}`. `DESIGN_BACKLOG.md` in the run directory is the last "
            "rendering that did land."
        )
    counts = {
        status: sum(1 for row in backlog.rows if row.status == status)
        for status in BACKLOG_STATUSES
    }
    headline = f"**Stories:** {len(backlog.rows)} · " + " · ".join(
        f"{status} {counts[status]}" for status in BACKLOG_STATUSES
    )
    failed = [row for row in backlog.rows if row.status == BACKLOG_ERROR]
    if failed:
        named = "\n".join(
            f"- `{row.id}` — {row.comment or 'failed; the task file carries the attempts'}"
            for row in failed
        )
        failures = f"**Failed:**\n\n{named}"
    else:
        failures = "**Failed:** none."
    # A `not-built` row is a story whose child returned a plan and built nothing; the
    # comment is the dispatcher's count (`0/15 tasks ticked · 0 files`), the Developer's own report.
    unbuilt = [row for row in backlog.rows if row.status == BACKLOG_NOT_BUILT]
    if unbuilt:
        listed = "\n".join(
            f"- `{row.id}` — {row.comment or 'the child returned a plan and built nothing'}"
            for row in unbuilt
        )
        not_built = f"**Not built:**\n\n{listed}"
    else:
        not_built = "**Not built:** none."
    pointer = (
        f"The table with every row's date and comment is `{DESIGN_BACKLOG_DOCUMENT}`; each row's dated "
        f"log is `{DESIGN_TASKS_DIR}/<story>.md`."
    )
    return f"{headline}\n\n{failures}\n\n{not_built}\n\n{pointer}\n\n{_DESIGN_BACKLOG_UNVERIFIED}"


_RESEARCH_NOT_RECORDED = (
    "**not recorded** — no role dispatched research on this run, or the run predates the "
    "feature (23/09/2026)."
)
_RESEARCH_UNVERIFIED = (
    "Nothing here is verified — a digest is the researcher's own report, and the dispatching role's artifact "
    "is where an overlap becomes a story or an ordering."
)
_RESEARCH_NO_OVERLAP = "**Overlap:** none — no resource was named by two jobs."
#: The `**Over budget:**` line when no job of the role's dispatches exceeded the notes budget — also
#: what a record without the measure reads, because the report reads the record's flag and never
#: re-measures a digest.
_RESEARCH_NO_OVER_BUDGET = (
    "**Over budget:** none — every digest's notes were within the "
    f"{NOTES_BUDGET_TOKENS:,}-token budget."
)
#: The four maps of a record's `overlap`, each with the singular noun its lines read; the order is
#: `research.OVERLAP_FIELDS`, so the section lists them in the order the record does.
_OVERLAP_NOUNS = {
    "components": "component",
    "services": "service",
    "files": "file",
    "shared_resources": "shared resource",
}
#: The three statuses in the order the headline counts them — `research.JOB_*`, spelled there.
_RESEARCH_STATUSES = (JOB_DONE, JOB_FAILED, JOB_NOT_STARTED)
#: The dispatching roles in run order — the Business Agent's block first, then the Architect's; a role
#: neither names follows alphabetically. A record's `role` key is the role that dispatched
#: it; a record without one is the Architect's, `RESEARCH_FAMILY`.
_RESEARCH_ROLE_ORDER = ("business", RESEARCH_FAMILY)


def _guardrail_section(ledger: RunLedger) -> str:
    """The `## Guardrail` section, heading included, or `""` when no read was relocated. Never raises.

    Read from the `guardrail`/`relocated` events of `trace.jsonl` - the record the
    `Guardrail` wrote as it corrected a read-only tool call's path from outside the run workspace to
    the file's location inside it. One line per relocation, at
    most `GUARDRAIL_LINES`, then `N more`; the closing sentence says what this does not establish:
    nothing verified that the relocated file was the one the model meant. `""` rather than a `none`
    body, as `_verbosity_section` does: an absent finding is not a sentence.
    """
    try:
        events = [
            e
            for e in read_trace(ledger)
            if isinstance(e, dict)
            and e.get("node") == TRACE_NODE_GUARDRAIL
            and e.get("phase") == PHASE_RELOCATED
        ]
    except Exception:  # noqa: BLE001 - reported, never fatal after the gates
        return ""
    if not events:
        return ""
    lines = []
    for e in events[:GUARDRAIL_LINES]:
        command = e.get("command")
        tool = f"{e.get('tool')} {command}" if command else str(e.get("tool"))
        lines.append(f"- `{e.get('from')}` → `{e.get('to')}` ({e.get('role')}, {tool})")
    if len(events) > GUARDRAIL_LINES:
        lines.append(f"- {len(events) - GUARDRAIL_LINES} more in `trace.jsonl`")
    return (
        f"{GUARDRAIL_HEADING}\n\n"
        f"**Relocated reads:** {len(events)} — a read-only tool call named a path outside the run "
        "workspace and the guardrail corrected it to the file's location inside the worktree instead "
        "of refusing (26/09/2026). Reported, never verified: nothing checked that the relocated file "
        "was the one the model meant.\n\n" + "\n".join(lines) + "\n\n"
    )


def _containers_section(ledger: RunLedger) -> str:
    """The agent containers this run launched, by kind, from `containers.jsonl`; `""` when none."""
    try:
        path = Path(ledger["run_dir"]) / CONTAINERS_FILE
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except Exception:  # noqa: BLE001 - reported, never fatal after the gates
        return ""
    rows = [r for r in rows if isinstance(r, dict)]
    if not rows:
        return ""
    kinds: dict[str, dict[str, Any]] = {}
    for row in rows:
        kind = str(row.get("kind") or "?")
        bucket = kinds.setdefault(
            kind,
            {
                "launched": 0,
                "ok": 0,
                "failed": 0,
                "killed": 0,
                "timeout": 0,
                "wall": 0.0,
                "images": set(),
            },
        )
        status = row.get("status")
        if status == "launched":
            bucket["launched"] += 1
            if row.get("image"):
                bucket["images"].add(str(row["image"]))
            continue
        bucket["wall"] += float(row.get("elapsed_s") or 0.0)
        if status == "exited":
            bucket["ok" if row.get("exit_code") == 0 else "failed"] += 1
        elif status in ("killed", "timeout"):
            bucket[status] += 1
    total = sum(b["launched"] for b in kinds.values())
    ended = {k: sum(b[k] for b in kinds.values()) for k in ("ok", "failed", "killed", "timeout")}
    lines = [
        "| Kind | Launched | Exited 0 | Exited ≠0 | Killed | Timed out | Wall clock | Image(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for kind in sorted(kinds):
        b = kinds[kind]
        wall = int(b["wall"])
        clock = f"{wall // 3600}:{wall % 3600 // 60:02d}:{wall % 60:02d}"
        images = ", ".join(f"`{i}`" for i in sorted(b["images"])) or "—"
        lines.append(
            f"| {kind} | {b['launched']} | {b['ok']} | {b['failed']} | {b['killed']} | "
            f"{b['timeout']} | {clock} | {images} |"
        )
    return (
        f"{CONTAINERS_HEADING}\n\n"
        f"**Agent containers:** {total} launched — {ended['ok']} exited 0, {ended['failed']} exited "
        f"non-zero, {ended['killed']} killed, {ended['timeout']} timed out. Every role, fan-out child "
        "and researcher ran in its own container (27/09/2026); what bounded each was its mount set. "
        "Reported, never verified: this is the dispatcher's record of what it launched, not a check of "
        "what happened inside.\n\n" + "\n".join(lines) + "\n\n"
    )


def _research_section(ledger: RunLedger) -> str:
    """The `## Research` body: one block per dispatching role — dispatches and jobs by status, the bounds,
    the failed, not-started and found-nothing jobs, the overlap — then the unverified sentence once. Never
    raises.

    Read from `ledger[RESEARCH_KEY]` — the list of dispatch records the `dispatch_research` engine stored,
    one per call, each `DispatchRecord.as_dict()` — through `.get` and type checks only, never the
    dataclasses: the same dicts a resumed run reads back, so `status.md` is the same on both. The records
    are grouped by their `role` key (a record without one is the Architect's, `RESEARCH_FAMILY`) and the
    blocks follow `_RESEARCH_ROLE_ORDER`; dispatch numbers are per role, so the role line is what tells
    `dispatch 1` of one apart from `dispatch 1` of the other. A failed job is named with its query and
    reason verbatim, which is where the engine wrote the last attempt's error; a not-started job with the
    stop's reason; a `done` job whose digest names no component is listed under `**Found nothing:**` —
    what Lorekeeper answered with nothing, which is not evidence of absence; a job whose record flags
    `notes_over_budget` is listed under `**Over budget:**` with its characters, its estimated tokens and
    the budget (measured, reported, never
    refused: the job is `done` and its digest reached the dispatching role whole), or the line reads
    `none`. The bounds are the role's first record's, and every record's when they differ. Three bodies,
    like `_design_backlog_section`: no records on the ledger, records that cannot be read, or
    the summary. Nothing here verifies a digest, and the closing sentence says so.
    """
    # The questions no attempt answered, one line under any of the three bodies -
    # the design gate wrote them from the ledger and the trace, so a role whose dispatch record never
    # reached this ledger is still named.
    unanswered = _research_unanswered_line(ledger)
    raw = ledger.get(RESEARCH_KEY)
    # A dispatch the trace holds and this ledger does not - its role wrote another
    # ledger, or it was cut before its record was stored - is rebuilt from its events and listed
    # beside the ledger's own; an unreadable ledger value stays the **unreadable** body.
    if raw is None or isinstance(raw, list):
        from_trace = _research_from_trace(ledger, raw)
        if from_trace:
            raw = [*(raw or []), *from_trace]
    if raw is None:
        return _RESEARCH_NOT_RECORDED + unanswered
    try:
        return _research_summary(raw) + unanswered
    except Exception as exc:  # noqa: BLE001 - reported, never fatal after the gates
        return (
            "**unreadable** — the ledger's research records could not be read: "
            f"`{type(exc).__name__}: {exc}`. The `research` events in `trace.jsonl` are the record that "
            "did land." + unanswered
        )


def _research_from_trace(ledger: RunLedger, raw: object) -> list[dict[str, Any]]:
    """The dispatch records `trace.jsonl` holds and the ledger does not
    (`research.records_from_trace`); `[]` without a run directory or a trace. Never raises."""
    try:
        return records_from_trace(read_trace(ledger), raw if isinstance(raw, list) else ())
    except Exception:  # noqa: BLE001 - reported, never fatal after the gates
        return []


def _research_read_from_trace(records: list[Mapping[str, Any]]) -> str:
    """`**Read from the trace:** dispatch d (n job(s) without a recorded outcome), ... — why` for the
    role's records rebuilt from the trace; `""` when the ledger held them all."""
    named = []
    for record in records:
        if record.get(FROM_TRACE) is not True:
            continue
        missing = record.get(UNRECORDED)
        named.append(
            f"dispatch {record.get('dispatch')}"
            + (
                f" ({missing} job(s) without a recorded outcome)"
                if isinstance(missing, int) and missing > 0
                else ""
            )
        )
    if not named:
        return ""
    return (
        f"**Read from the trace:** {', '.join(named)} — the dispatch record did not reach this "
        "run's ledger; the jobs are the `research` events of `trace.jsonl`, their queries and "
        "reasons the events' bounded copies, and the overlap is the count the dispatch wrote."
    )


def _research_unanswered_line(ledger: RunLedger) -> str:
    """`**Unanswered:** n — <role> job j: <query> — <why>; ...` as one line, `""` for none:
    the research questions the design was written without. Never raises."""
    try:
        rows = ledger.get(UNANSWERED_KEY)
        items = [row for row in rows if isinstance(row, Mapping)] if isinstance(rows, list) else []
        if not items:
            return ""
        named = "; ".join(
            f"{row.get('role') or 'a role'} job {row.get('job')}: "
            f"{_cell(truncate(' '.join(str(row.get('query') or '').split()), 160))} — "
            f"{_cell(truncate(' '.join(str(row.get('why') or '').split()), 160)) or 'no reason recorded'}"
            for row in items
        )
        return (
            f"\n\n**Unanswered:** {len(items)} research question(s) the design was written "
            f"without — {named}"
        )
    except Exception:  # noqa: BLE001 - reported, never fatal after the gates
        return ""


def _research_summary(raw: object) -> str:
    """The summary body of `_research_section`; raises on a shape that is not a list of record dicts."""
    if isinstance(raw, str | bytes) or not isinstance(raw, list):
        raise TypeError(f"expected a list of dispatch records, got {type(raw).__name__}")
    records: list[Mapping[str, Any]] = []
    for record in raw:
        if not isinstance(record, Mapping):
            raise TypeError(f"expected a dispatch record, got {type(record).__name__}")
        records.append(record)
    if not records:
        return _RESEARCH_NOT_RECORDED
    by_role: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        by_role.setdefault(_research_role(record), []).append(record)
    blocks = [
        _research_role_block(role, by_role[role])
        for role in sorted(by_role, key=_research_role_rank)
    ]
    blocks.append(_RESEARCH_UNVERIFIED)
    return "\n\n".join(blocks)


def _research_role(record: Mapping[str, Any]) -> str:
    """The role that dispatched the record: its `role` key, or `RESEARCH_FAMILY` (the Architect) when the
    key is absent or empty."""
    role = record.get("role")
    return role if isinstance(role, str) and role else RESEARCH_FAMILY


def _research_role_rank(role: str) -> tuple[int, str]:
    """Sort key for the blocks: `_RESEARCH_ROLE_ORDER` first, in that order, then any other role by name."""
    rank = (
        _RESEARCH_ROLE_ORDER.index(role)
        if role in _RESEARCH_ROLE_ORDER
        else len(_RESEARCH_ROLE_ORDER)
    )
    return rank, role


def _research_role_block(role: str, records: list[Mapping[str, Any]]) -> str:
    """One role's block: the bold role line, the headline over that role's records, `**Failed:**`,
    `**Not started:**` and `**Found nothing:**` when any, `**Over budget:**` (the flagged jobs, or
    `none`), and the overlap of each of its dispatches.
    """
    jobs = [(record, job) for record in records for job in _research_jobs(record)]
    counts = {
        status: sum(1 for _, job in jobs if job.get("status") == status)
        for status in _RESEARCH_STATUSES
    }
    headline = (
        f"**Dispatches:** {len(records)} · **jobs:** {len(jobs)} · "
        + " · ".join(f"{status} {counts[status]}" for status in _RESEARCH_STATUSES)
        + f" · {_research_bounds(records)}"
    )
    failed = _research_job_lines(jobs, JOB_FAILED)
    failures = f"**Failed:**\n\n{failed}" if failed else "**Failed:** none."
    not_started = _research_job_lines(jobs, JOB_NOT_STARTED)
    blocks = [f"**{role}**", headline]
    read_from_trace = _research_read_from_trace(records)
    if read_from_trace:
        blocks.append(read_from_trace)
    blocks.append(failures)
    if not_started:
        blocks.append(f"**Not started:**\n\n{not_started}")
    found_nothing = _research_found_nothing(jobs)
    if found_nothing:
        blocks.append(f"**Found nothing:**\n\n{found_nothing}")
    over_budget = _research_over_budget(jobs)
    blocks.append(f"**Over budget:**\n\n{over_budget}" if over_budget else _RESEARCH_NO_OVER_BUDGET)
    blocks.append(_research_overlap(records))
    return "\n\n".join(blocks)


def _research_jobs(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """The record's `jobs`, each a dict; raises on any other shape so the section reads **unreadable**."""
    jobs = record.get("jobs")
    if not isinstance(jobs, list) or not all(isinstance(job, Mapping) for job in jobs):
        raise TypeError(f"dispatch {record.get('dispatch')!r}: `jobs` is not a list of job records")
    return jobs


def _research_bounds(records: list[Mapping[str, Any]]) -> str:
    """`cap X · retries Y · timeout Z s` — one set when every record agrees, otherwise each record's
    values in dispatch order, comma-separated, so a run whose dispatches ran under different bounds
    (a settings change between resumes) shows every bound that applied."""
    keys = ("cap", "retries", "timeout_s")
    values = {key: [record.get(key) for record in records] for key in keys}
    if all(len({str(v) for v in values[key]}) == 1 for key in keys):
        first = records[0]
        return f"cap {first.get('cap')} · retries {first.get('retries')} · timeout {first.get('timeout_s')} s"
    return (
        f"cap {', '.join(str(v) for v in values['cap'])} · "
        f"retries {', '.join(str(v) for v in values['retries'])} · "
        f"timeout {', '.join(str(v) for v in values['timeout_s'])} s (per dispatch, in order)"
    )


def _research_job_lines(
    jobs: list[tuple[Mapping[str, Any], Mapping[str, Any]]], status: str
) -> str:
    """`- dispatch d job j — <query> — <why>` for every job of `status`, in record order; `""` for none."""
    return "\n".join(
        f"- dispatch {record.get('dispatch')} job {job.get('job')} — {job.get('query')} — "
        f"{job.get('why') or 'no reason recorded'}"
        for record, job in jobs
        if job.get("status") == status
    )


def _research_found_nothing(jobs: list[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> str:
    """`- dispatch d job j — <query>` for every `done` job whose digest names no component, in record
    order; `""` for none. A failed or not-started job has no digest and is listed under its own block.
    """
    return "\n".join(
        f"- dispatch {record.get('dispatch')} job {job.get('job')} — {job.get('query')}"
        for record, job in jobs
        if job.get("status") == JOB_DONE and _research_components(job) == 0
    )


def _research_over_budget(jobs: list[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> str:
    """`- dispatch d · job j — N chars (~T tokens; budget B)` for every job whose record flags
    `notes_over_budget`, in record order; `""` for none.

    The flag is the record's own — `notes_measure`, taken once by the dispatcher where the digest landed —
    and is never re-derived here from the digest's text, so the report and the ledger agree; a record
    without the field flags nothing and reads `none`. The figures are the
    record's `notes_chars` and `notes_tokens_est` (an estimate at 4 characters per token, which is why the
    line reads `~`); one the record does not carry reads `not recorded`. A report, not a verdict: the job
    is `done`, nothing was refused or truncated.
    """
    return "\n".join(
        f"- dispatch {record.get('dispatch')} · job {job.get('job')} — "
        f"{_research_figure(job.get('notes_chars'))} chars "
        f"(~{_research_figure(job.get('notes_tokens_est'))} tokens; budget {NOTES_BUDGET_TOKENS:,})"
        for record, job in jobs
        if job.get("notes_over_budget") is True
    )


def _research_figure(value: object) -> str:
    """A record's integer, thousands-separated; `not recorded` for anything else (a bool included)."""
    if isinstance(value, int) and not isinstance(value, bool):
        return f"{value:,}"
    return "not recorded"


def _research_components(job: Mapping[str, Any]) -> int | None:
    """How many components the job's digest names: `digest_counts.components` when the record carries the
    counts, else the length of the `digest` dict's `components` list; `None` when neither can be read (no
    digest, or a shape this reader does not know), which is not a "found nothing"."""
    counts = job.get("digest_counts")
    if isinstance(counts, Mapping):
        named = counts.get("components")
        return named if isinstance(named, int) and not isinstance(named, bool) else None
    digest = job.get("digest")
    if isinstance(digest, Mapping):
        components = digest.get("components")
        return len(components) if isinstance(components, list) else None
    return None


def _research_overlap(records: list[Mapping[str, Any]]) -> str:
    """The `**Overlap:**` block: per dispatch, every shared name under the four maps with the numbers of
    the jobs that named it — or the one-line `none` when no record holds any."""
    lines: list[str] = []
    for record in records:
        shared = record.get("overlap")
        counted = record.get(OVERLAP_COUNTS) if record.get(FROM_TRACE) is True else None
        if isinstance(counted, Mapping):
            # A record rebuilt from the trace holds the counts and not the names.
            parts = [
                f"{counted[name]} {_OVERLAP_NOUNS[name]}(s)"
                for name in OVERLAP_FIELDS
                if isinstance(counted.get(name), int) and counted[name] > 0
            ]
            if parts:
                lines.append(
                    f"- dispatch {record.get('dispatch')} · {', '.join(parts)} named by two jobs "
                    "(counted in the trace; the names were on the record that did not land)"
                )
            continue
        if record.get(FROM_TRACE) is True:
            lines.append(
                f"- dispatch {record.get('dispatch')} · not recorded: the dispatch ended before "
                "it counted its overlap"
            )
            continue
        if not isinstance(shared, Mapping):
            continue
        for name in OVERLAP_FIELDS:
            entries = shared.get(name)
            if not isinstance(entries, Mapping):
                continue
            for resource, numbers in entries.items():
                named = (
                    ", ".join(str(n) for n in numbers)
                    if isinstance(numbers, list)
                    else str(numbers)
                )
                lines.append(
                    f"- dispatch {record.get('dispatch')} · {_OVERLAP_NOUNS[name]} `{resource}` — "
                    f"jobs {named}"
                )
    if not lines:
        return _RESEARCH_NO_OVERLAP
    return "**Overlap:**\n\n" + "\n".join(lines)


#: How many test classes the declared-repairs clause names before counting the rest.
_DECLARED_CLASSES_NAMED = 8


def declared_by_class(declared: Iterable[Mapping[str, Any]]) -> list[tuple[str, int]]:
    """The Developers' declared repairs counted per test class - `FooServiceImplTest`, the last dotted
    segment before `#` - most first, then by name. The merged `Implementation` carries no story
    attribution, so the class is the finest honest grouping."""
    counts: dict[str, int] = {}
    for item in declared:
        test = str(item.get("test") or "") if isinstance(item, Mapping) else ""
        if not test:
            continue
        cls = test.split("#", 1)[0].rsplit(".", 1)[-1] or test
        counts[cls] = counts.get(cls, 0) + 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


def _declared_clause(declared: Iterable[Mapping[str, Any]]) -> str:
    """`the Developers declared <n> repaired pre-existing test(s), unverified by the integration pass: `Class`
    ×k, … (+m more classes)` - or `the Developers declared none.`."""
    groups = declared_by_class(declared)
    total = sum(n for _, n in groups)
    if not total:
        return "the Developers declared none."
    named = ", ".join(f"`{cls}` ×{n}" for cls, n in groups[:_DECLARED_CLASSES_NAMED])
    rest = len(groups) - _DECLARED_CLASSES_NAMED
    more = f" (+{rest} more classes)" if rest > 0 else ""
    noun = "test" if total == 1 else "tests"
    return (
        f"the Developers declared {total} repaired pre-existing {noun}, unverified by the integration pass: "
        f"{named}{more}"
    )


def _story_verification_line(ledger: RunLedger) -> str:
    """`**Story verification:** n of m stories built and tested by their Developers · k repairs declared by
    children` from the fan-out record's per-story `verification`; on a single-Developer run the
    plan's own record off the task gate's exit event (`the Developer built and tested its modules (n tests
    run, k failed) · r repairs declared`); `""` when neither recorded anything. Reported, never verified:
    the build line above it is the verdict."""
    fan_out = ledger.get("developer_fan_out")
    records = fan_out.get("verification") if isinstance(fan_out, Mapping) else None
    if isinstance(records, Mapping) and records:
        stories = [r for r in records.values() if isinstance(r, Mapping)]
        built = sum(1 for r in stories if r.get("built") is True)
        repairs = sum(len(r.get("repaired") or []) for r in stories)
        noun = "story" if len(stories) == 1 else "stories"
        # Failures a child saw in files a sibling story of its tree writes.
        siblings = sibling_failures_by_story(records)
        marked = sum(sum(counts.values()) for counts in siblings.values())
        sibling_note = (
            f" · {_plural(marked, 'failure')} in a sibling story's files ({', '.join(siblings)})"
            if marked
            else ""
        )
        return (
            f"**Story verification:** {built} of {len(stories)} {noun} built and tested by their "
            f"Developers · {_plural(repairs, 'repair')} declared by children{sibling_note}"
        )
    event = _task_gate_exit(ledger)
    record = event.get("verification") if event is not None else None
    if not isinstance(record, Mapping):
        return ""
    verdict_flag = record.get("built")
    declared = len(record.get("repaired") or [])
    if verdict_flag is None and not record.get("tests_run") and not record.get("module_scope"):
        return ""
    verdict = (
        "built and tested"
        if verdict_flag
        else ("ran a build that failed in" if verdict_flag is False else "ran")
    )
    return (
        f"**Story verification:** the Developer {verdict} its modules "
        f"({record.get('tests_run', 0)} tests run, {record.get('tests_failed', 0)} failed) · "
        f"{_plural(declared, 'repair')} declared"
    )


#: The header line for the paths ordered stories both list.
EDITED_IN_ORDER_LABEL = "**Edits made in order:**"


def _edited_in_order_line(ledger: RunLedger) -> str:
    """`**Edits made in order:** n paths a later story edited after an earlier one (expected, not a
    finding)` from the fan-out record's `path_edited_in_order` (the paths two ordered stories
    both list - never under `## Findings left standing`); `""` when the count is zero or the record
    has none. Never raises."""
    fan_out = ledger.get("developer_fan_out")
    count = fan_out.get("path_edited_in_order") if isinstance(fan_out, Mapping) else None
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        return ""
    return (
        f"{EDITED_IN_ORDER_LABEL} {_plural(count, 'path')} a later story edited after an earlier one "
        "(expected, not a finding)"
    )


def no_baseline_failures(record: Any) -> list[str]:
    """The entries of the record's `failing_new` that sit in a repository the preflight holds no
    report for (`failing_no_baseline`); `[]` for a record without the list. Never raises."""
    if not isinstance(record, Mapping):
        return []
    listed, new = record.get(NO_BASELINE_KEY), record.get(FAILING_NEW_KEY)
    if not isinstance(listed, list) or not isinstance(new, list):
        return []
    return [entry for entry in new if entry in listed]


#: The integration pass's own words for a failure it reproduced before the run's changes.
_FAILS_AT_IMPORT = re.compile(
    r"\bfail(?:s|ed|ing)?\s+(?:identically|the\s+same\s+way)\s+at\b"
    r"|\balso\s+fail(?:s|ed|ing)?\s+(?:on|at)\b"
    r"|\bidentical(?:ly)?\s+(?:on|at)\b"
    r"|(?<!not )\bpre-existing\b",
    re.IGNORECASE,
)


def _report_failure_lines(data: Mapping[str, Any]) -> list[str]:
    """The integration report's failure lines: its own `failures`, then each repository's."""
    lines = _names(data.get("failures"))
    repositories = data.get("by_repository")
    for raw in repositories.values() if isinstance(repositories, Mapping) else []:
        if isinstance(raw, Mapping):
            lines += _names(raw.get("failures")) + _names(raw.get("failing"))
    return lines


def predating_failures(data: Any, record: Any) -> list[str]:
    """The entries of the record's `failing_new` the integration pass itself says fail
    identically, or the same way, at the import commit: the entry carries the words, or a
    failure line of the report that carries them names the entry's test id (its `Class#method`
    without the package). Sorted; `[]` for a record without the list. Never raises."""
    try:
        new = record.get(FAILING_NEW_KEY) if isinstance(record, Mapping) else None
        if not isinstance(new, list):
            return []
        said = [
            line
            for line in (_report_failure_lines(data) if isinstance(data, Mapping) else [])
            if _FAILS_AT_IMPORT.search(line)
        ]
        found = []
        for entry in (str(item) for item in new):
            lead = leading_test_id(entry)
            name = lead.rsplit(".", 1)[-1] if "#" in lead and "::" not in lead else lead
            if _FAILS_AT_IMPORT.search(entry) or (name and any(name in line for line in said)):
                found.append(entry)
        return sorted(found)
    except Exception:  # noqa: BLE001 - see the docstring
        return []


def _new_cell(record: Mapping[str, Any], new: list[Any], predating: list[str] | None = None) -> str:
    """`<m> new`, and `, <k> no baseline` when the record files some of them so or the
    integration pass says they fail identically at the import commit (`predating`)."""
    unmeasured = len({*no_baseline_failures(record), *(predating or [])})
    cell = f"{len(new) - unmeasured} new"
    return f"{cell}, {unmeasured} no baseline" if unmeasured else cell


def _all_predate(new: list[Any], predating: list[str]) -> bool:
    """Whether something fails beyond the baseline's failures and the integration pass says
    of every such failure that it fails identically at the import commit."""
    return bool(new) and {str(entry) for entry in new} <= set(predating)


#: What the build cell adds after its state when no failing test is this run's.
NO_FAILURE_FROM_CHANGE = "no failure from this change ({count} predate the run)"

#: The failed figure of a re-issued plan whose failing tests all predate the run.
ALL_PREDATING = "{count} failed, all predating this run"

#: What a repository's row reads when the names come from the classification record.
SEE_STILL_FAILING = "see still failing"


def classified_failures(record: Any) -> list[str]:
    """The failing tests the classification record names, each once: the baseline's that still
    fail, then the ones beyond it. `[]` for a record without both lists. Never raises."""
    if not isinstance(record, Mapping):
        return []
    at_baseline, new = record.get("baseline_failing_now"), record.get(FAILING_NEW_KEY)
    if not isinstance(at_baseline, list) or not isinstance(new, list):
        return []
    return _names([*at_baseline, *new])


def failures_predating_the_run(data: Any, record: Any) -> int:
    """How many tests fail when every one of them predates the run: at baseline, in a
    repository the preflight holds no report for, or said by the integration pass to fail
    identically at the import commit. 0 when nothing fails, when one failure is none of these,
    or without a classification record. Never raises."""
    try:
        if not isinstance(record, Mapping):
            return 0
        at_baseline, new = record.get("baseline_failing_now"), record.get(FAILING_NEW_KEY)
        if not isinstance(at_baseline, list) or not isinstance(new, list):
            return 0
        before = {*no_baseline_failures(record), *predating_failures(data, record)}
        if any(entry not in before for entry in new):
            return 0
        return len(at_baseline) + len(new)
    except Exception:  # noqa: BLE001 - see the docstring
        return 0


def no_baseline_note(ledger: RunLedger, data: Mapping[str, Any] | None = None) -> str:
    """One line for `status.md` naming the repositories whose failing tests the headline counts
    as `no baseline` with nothing saying whether they failed before the run; `""` when the
    classification files none so, or the integration pass says of each that it fails
    identically at the import commit (`predating_note`). Never raises."""
    record = ledger.get(TEST_REPAIRS_KEY)
    predating = set(predating_failures(data, record))
    count = len([entry for entry in no_baseline_failures(record) if entry not in predating])
    if not count or not isinstance(record, Mapping):
        return ""
    listed = record.get(NO_BASELINE_REPOSITORIES_KEY)
    names = [str(name) for name in (listed if isinstance(listed, list) else [])]
    one = len(names) == 1
    where = ", ".join(f"`{name}`" for name in names) or "not recorded"
    return (
        f"**No baseline: {where}.** The test preflight holds no test report for "
        f"{'this repository' if one else 'these repositories'} - cloned after it ran, or not "
        f"compiling then - so the {_plural(count, 'failing test')} there "
        f"{'is' if count == 1 else 'are'} neither at baseline nor new: nothing says whether "
        f"{'it' if count == 1 else 'they'} failed before the run."
    )


def predating_note(data: Mapping[str, Any], ledger: RunLedger) -> str:
    """One line for `status.md` on the failing tests the headline counts as `no baseline`
    because the integration pass says they fail identically at the import commit: how many,
    the repositories the preflight held no report for, and - when the report's own count is
    exactly these - that it leaves the baseline's failures out. `""` without such a test.
    Never raises."""
    record = ledger.get(TEST_REPAIRS_KEY)
    predating = predating_failures(data, record)
    if not predating or not isinstance(record, Mapping):
        return ""
    count = len(predating)
    one = count == 1
    note = (
        f"**Predating this run: {_plural(count, 'failing test')}.** The integration pass reports "
        f"that {'it fails' if one else 'they fail'} identically at the import commit, before "
        f"this run changed anything, so {'it is' if one else 'they are'} counted as predating "
        f"the run - `no baseline` on the headline - and not as new."
    )
    listed = record.get(NO_BASELINE_REPOSITORIES_KEY)
    names = [str(name) for name in (listed if isinstance(listed, list) else [])]
    if names and set(predating) & set(no_baseline_failures(record)):
        note += (
            " The test preflight holds no test report for "
            + ", ".join(f"`{name}`" for name in names)
            + "."
        )
    if _report_leaves_the_baseline_out(data, record):
        note += (
            f" The integration report counts {'this one' if one else f'these {count}'} and "
            "leaves the failures at baseline out."
        )
    return note


def _report_leaves_the_baseline_out(data: Mapping[str, Any], record: Any) -> bool:
    """Whether every failure beyond the baseline's predates the run and the integration report's
    `tests_failed` is exactly their number, with at least one failure at baseline beside them."""
    if not isinstance(record, Mapping):
        return False
    at_baseline, new = record.get("baseline_failing_now"), record.get(FAILING_NEW_KEY)
    reported = data.get("tests_failed")
    if not isinstance(at_baseline, list) or not isinstance(new, list) or not at_baseline:
        return False
    if not isinstance(reported, int) or isinstance(reported, bool) or reported != len(new):
        return False
    return _all_predate(new, predating_failures(data, record))


def failed_tests_cell(data: Mapping[str, Any], ledger: RunLedger) -> str:
    """The headline's `Tests failed` figure: `<n> (<b> at baseline, <m> new)`
    from the repair classification's record - `baseline_failing_now` and `failing_new`, the lists the
    journal carries - so pre-existing failures still failing are counted and stated apart. The
    integration
    report's own `tests_failed` when the ledger holds no such record (no preflight, a classification
    that never ran, a record without `failing_new`).

    A failure of a repository the preflight holds no report for is counted apart from the new
    ones: `<n> (<b> at baseline, <m> new, <k> no baseline)`. So is a failure the integration
    pass says fails identically at the import commit (`predating_failures`), whatever the
    preflight held; when every failure beyond the baseline's is one of those the cell reads
    `<n> (all predate this run: <b> at baseline, <k> no baseline)` and holds no `new`.

    When the classification counted modules that do not compile and the
    integration report's own `tests_failed` is another figure, the cell prints both and names the
    modules - `<n> (<b> at baseline, <m> new; the integration report counts <r> - it does not count
    <k> module(s) that do(es) not compile, counted here as one failed test each (<names>))` when
    they are the whole difference, `...counts <r> - a difference of <d> not explained by the <k>
    module(s) ...` otherwise. Agreeing figures,
    and a difference with no module counted (a report that leaves the baseline's
    failures out), print nothing more; the benchmark dump carries every difference. Never raises."""
    reported = str(data.get("tests_failed", 0))
    record = ledger.get(TEST_REPAIRS_KEY)
    if not isinstance(record, Mapping):
        return reported
    at_baseline, new = record.get("baseline_failing_now"), record.get(FAILING_NEW_KEY)
    if not isinstance(at_baseline, list) or not isinstance(new, list):
        return reported
    total = len(at_baseline) + len(new)
    predating = predating_failures(data, record)
    # A report that counts the predating failures alone left the baseline's out: no gap to name.
    clause = (
        ""
        if _report_leaves_the_baseline_out(data, record)
        else _reported_count_clause(total, data.get("tests_failed"), counted_modules(record))
    )
    if _all_predate(new, predating):
        return (
            f"{total} (all predate this run: {len(at_baseline)} at baseline, "
            f"{len(new)} no baseline{clause})"
        )
    return f"{total} ({len(at_baseline)} at baseline, {_new_cell(record, new, predating)}{clause})"


def _reported_count_clause(total: int, reported: Any, modules: list[str]) -> str:
    """The tail of the `Tests failed` cell when modules that do not compile are counted and the
    report's figure is not the headline's; `""` when no module is counted, the figures
    agree or the report holds no integer. Never holds the cells' separator."""
    if not modules or not isinstance(reported, int) or isinstance(reported, bool):
        return ""
    if reported == total:
        return ""
    clause = f"; the integration report counts {reported}"
    names = ", ".join(f"`{module}`" for module in modules)
    one = len(modules) == 1
    counted = (
        f"{_plural(len(modules), 'module')} that {'does' if one else 'do'} not compile, counted "
        f"here as one failed test each ({names})"
    )
    if total - reported == len(modules):
        return f"{clause} - it does not count {counted}"
    # A gap the modules do not account for is not laid at their door.
    return f"{clause} - a difference of {abs(total - reported)} not explained by the {counted}"


def failed_count_difference_note(data: Mapping[str, Any], ledger: RunLedger) -> str:
    """One line for `status.md` when the integration report's `tests_failed` is not the headline's
    count and the `Tests failed` cell does not say so itself: both figures and
    that no non-compiling module is behind the difference. `""` when the figures agree, when the
    cell already names them (a module counted), when the ledger holds no classification
    or the report no integer. Never raises."""
    reported = data.get("tests_failed")
    record = ledger.get(TEST_REPAIRS_KEY)
    if not isinstance(record, Mapping) or not isinstance(reported, int):
        return ""
    at_baseline, new = record.get("baseline_failing_now"), record.get(FAILING_NEW_KEY)
    if isinstance(reported, bool) or not isinstance(at_baseline, list) or not isinstance(new, list):
        return ""
    total = len(at_baseline) + len(new)
    if total == reported or counted_modules(record):
        return ""
    # Said by `predating_note`: the report counts the predating failures and no other.
    if _report_leaves_the_baseline_out(data, record):
        return ""
    counted = _new_cell(record, new, predating_failures(data, record))
    return (
        f"**Failure counts differ.** The headline counts {total} ({len(at_baseline)} still failing "
        f"from the baseline, {counted}); the integration report counts {reported}. "
        "No module "
        "that does not compile is counted, so the difference is in which tests each side lists - "
        "the headline's figure is the classification's."
    )


def _report_counts_more(data: Mapping[str, Any], ledger: RunLedger) -> bool:
    """Whether the integration report counts more failed tests than the classification holds.
    False when either figure is missing. Never raises."""
    reported, record = data.get("tests_failed"), ledger.get(TEST_REPAIRS_KEY)
    if (
        not isinstance(record, Mapping)
        or not isinstance(reported, int)
        or isinstance(reported, bool)
    ):
        return False
    at_baseline, new = record.get("baseline_failing_now"), record.get(FAILING_NEW_KEY)
    if not isinstance(at_baseline, list) or not isinstance(new, list):
        return False
    return reported > len(at_baseline) + len(new)


def untouched_baseline_modules(data: Mapping[str, Any], ledger: RunLedger) -> list[str]:
    """The modules behind a `compiled: false` that are not this run's: the
    classification's `untouched_baseline` list when the report says the tree did not compile and the
    record names no non-compiling module the run touched. `[]` otherwise - a report that did not say
    `false`, no record, a record without the field, a touched module - so the report's own word
    stands whenever the split cannot clear it. Never raises."""
    if data.get("compiled") is not False:
        return []
    record = ledger.get(TEST_REPAIRS_KEY)
    split = record.get(NON_COMPILING_KEY) if isinstance(record, Mapping) else None
    if not isinstance(split, Mapping):
        return []
    touched, untouched = split.get("touched"), split.get("untouched_baseline")
    if not isinstance(touched, list) or not isinstance(untouched, list) or touched:
        return []
    # A module the patch did not touch and no baseline holds keeps the report's verdict.
    if split.get("untouched_off_baseline"):
        return []
    return [str(module) for module in untouched]


def _classified(record: Any) -> bool:
    """Whether the classification record lists the run's failures against the baseline."""
    return isinstance(record, Mapping) and (
        isinstance(record.get(FAILING_NEW_KEY), list)
        or isinstance(record.get("baseline_failing_now"), list)
    )


def build_headline(data: Mapping[str, Any], ledger: RunLedger) -> tuple[str, str, list[str]]:
    """The build state, the headline's cells and the notes under them.

    The build verdict is over the modules the run touched: when the only modules that do not compile
    are untouched and failed to compile at the baseline, `compiled` reads true for the state - `ok`
    or `failed (compiled)` by the exit status - and the headline names them apart
    (`<n> baseline module(s) do(es) not compile`). In the counts such a module is
    still one failed test.

    The state is the build tool's. When it is `failed (compiled)` and every failing test
    predates the run (`failures_predating_the_run`), the cell adds `NO_FAILURE_FROM_CHANGE`
    after the state; the returned state stays the build tool's. Not added when the integration
    report counts more failures than the classification holds. With a classification on the
    ledger, the note under a build that compiled points at the headline's counts."""
    untouched = untouched_baseline_modules(data, ledger)
    judged = {**data, "compiled": True} if untouched else dict(data)
    state, notes = _build_state(judged)
    if _classified(ledger.get(TEST_REPAIRS_KEY)):
        notes = [
            _FAILED_COMPILED_CLASSIFIED_NOTE if note == _FAILED_COMPILED_NOTE else note
            for note in notes
        ]
    predate = (
        failures_predating_the_run(data, ledger.get(TEST_REPAIRS_KEY))
        if state == BUILD_FAILED_COMPILED and not _report_counts_more(data, ledger)
        else 0
    )
    judgement = f" - {NO_FAILURE_FROM_CHANGE.format(count=predate)}" if predate else ""
    cells = (
        f" · **Build:** {state}{judgement}"
        f" · **Tests passed:** {data.get('tests_passed', 0)}"
        f" · **Tests failed:** {failed_tests_cell(data, ledger)}"
    )
    # A count the classification does not hold is said on the headline, not
    # only in the paragraph under it (`failed_count_difference_note`) - and only when the report
    # counts more: a report that counts fewer names nothing
    # the classification lacks.
    if failed_count_difference_note(data, ledger) and _report_counts_more(data, ledger):
        cells += f" · {data.get('tests_failed')} reported by the integration pass, not classified"
    if untouched:
        names = ", ".join(f"`{module}`" for module in untouched)
        verb = "does" if len(untouched) == 1 else "do"
        count = f"{_plural(len(untouched), 'baseline module')} {verb} not compile"
        cells += f" · **Baseline:** {count} ({names})"
        record = ledger.get(TEST_REPAIRS_KEY)
        inferred = (
            isinstance(record, Mapping)
            and record.get(NON_COMPILING_FROM_KEY) == NON_COMPILING_FROM_BASELINE
        )
        # A report that named no module is not quoted as having given the reason.
        reason = (
            "The integration pass reported `compiled: false` and named no module; the modules "
            "read here are the ones the preflight recorded, and the patch holds no path under any "
            "of them, so"
            if inferred
            else "The integration pass reported `compiled: false` for that reason alone, so"
        )
        note = (
            f"**{count}: {names}.** This run did not touch "
            f"{'it' if len(untouched) == 1 else 'them'}, and the preflight recorded the same "
            f"failure before the run changed anything. {reason} the build state above is over "
            f"the modules this run touched; each such module still counts as one failed test."
        )
        notes = [*notes, note]
    for line in (no_baseline_note(ledger, data), predating_note(data, ledger)):
        if line:
            notes = [*notes, line]
    # A difference of the two failure counts the cell does not name gets one line.
    difference = failed_count_difference_note(data, ledger)
    if difference:
        notes = [*notes, difference]
    return state, cells, notes


def _still_failing_tail(still: list[str], baseline: Baseline, units: Any) -> str:
    """The end of the `**Baseline repairs:**` line: tests against tests.

    `baseline_failing_now` holds the baseline's test ids that still fail and one
    entry per module that did not compile before the run and still does not, so its length is not
    a count of tests. `<n> of the <m> pre-existing failures still fail.` is over
    the entries that are baseline test ids, then the modules named apart, then - when the
    integration report's own `baseline_failing` is not a list of test ids (`reported_units`) - what
    that list holds, so its length is not read as a count of tests. `""` without baseline tests.
    """
    known = set(baseline.failed)
    if not known:
        return ""
    tests = [entry for entry in still if entry in known]
    modules = [entry for entry in still if entry not in known]
    tail = f" — {len(tests)} of the {len(known)} pre-existing failures still fail."
    if modules:
        one = len(modules) == 1
        tail += (
            f" Beside them, {len(modules)} module{'' if one else 's'} that did not compile before "
            f"the run still do{'es' if one else ''} not ("
            + ", ".join(f"`{module}`" for module in modules)
            + "), counted as one failed test each in the headline."
        )
    if isinstance(units, Mapping):
        entries, in_tests = units.get("entries"), units.get("tests")
        rest = [
            (units.get("classes"), "class", "classes"),
            (units.get("modules"), "module", "modules"),
            (units.get("other"), "other line", "other lines"),
        ]
        named = [
            f"{count} {single if count == 1 else many}"
            for count, single, many in rest
            if isinstance(count, int) and count
        ]
        not_ids = isinstance(units.get("classes"), int) and isinstance(units.get("other"), int)
        if not_ids and (units["classes"] or units["other"]) and isinstance(entries, int):
            ids = f"{in_tests} test id{'' if in_tests == 1 else 's'}" if in_tests else "no test id"
            tail += (
                f" The integration report's own `baseline_failing` holds {entries} entries - "
                + ", ".join(named)
                + f" and {ids} - so its length is not a count of tests."
            )
    return tail


def _test_repair_lines(ledger: RunLedger) -> list[str]:
    """The two lines of the test-repair policy for `status.md`'s header, or `[]`.

    `[]` when the ledger holds no `baseline_tests` - a run without a preflight, a preflight that
    measured nothing - because `None` is not a zero and a line saying `0` would be a claim. With a
    baseline: the `PREFLIGHT_FAILED_TESTS: <n> — <ids>` line every arm logs, then `**Baseline repairs:**`
    - `not classified` when the Executer stage never reached the classification (with the Developers'
    declarations read from the trace), `unverified` when the classification ran but no
    `IntegrationReport` stood behind it (a stage that verified nothing must not render `none`), `none`
    when no pre-existing failure changed hands, else the three counts with the unrelated ids named as
    the policy violation they are - and how many of the pre-existing failures still fail.
    """
    raw = ledger.get(BASELINE_KEY)
    if not isinstance(raw, dict):
        # A preflight that failed is said - `not measured`, never a count - so the header does not
        # read like a run without one.
        outcome = preflight_outcome(ledger)
        return [not_measured_line(outcome)] if outcome.get("status") == OUTCOME_FAILED else []
    baseline = Baseline.from_dict(raw)
    lines = [baseline.preflight_line()]
    repairs = ledger.get(TEST_REPAIRS_KEY)
    if not isinstance(repairs, dict):
        lines.append(
            "**Baseline repairs:** not classified — the integration pass did not reach the classification, "
            "so whether a pre-existing failure was repaired is not known from here; "
            + _declared_clause(declared_repairs(ledger))
        )
        return lines
    declared = [d for d in (repairs.get("declared") or []) if isinstance(d, Mapping)]
    if report_presence(repairs) == "missing":
        lines.append(
            "**Baseline repairs:** unverified — the integration pass produced no report, so no build verdict "
            "says which pre-existing failures still fail; " + _declared_clause(declared)
        )
        return lines
    related = [str(t) for t in repairs.get("related") or []]
    unrelated = [str(t) for t in repairs.get("unrelated") or []]
    incidental = [str(t) for t in repairs.get("incidental") or []]
    still = [str(t) for t in repairs.get("baseline_failing_now") or []]
    tail = _still_failing_tail(still, baseline, repairs.get(REPORTED_UNITS_KEY))
    if not (related or unrelated or incidental):
        lines.append(f"**Baseline repairs:** none{tail}")
        return lines
    violation = (
        " (policy violation: " + ", ".join(f"`{t}`" for t in unrelated) + ")" if unrelated else ""
    )
    lines.append(
        f"**Baseline repairs:** {len(related)} related · {len(unrelated)} unrelated{violation} · "
        f"{len(incidental)} incidental{tail}"
    )
    return lines


def _paths(value: Any) -> list[str]:
    """The strings of a recorded path list; anything else is left out."""
    return [entry for entry in value if isinstance(entry, str)] if isinstance(value, list) else []


def _listed_file(entry: str) -> str:
    """One file of the implementation in a code span, its test marker after the span."""
    suffix = f" {TEST_MARK}"
    if entry.endswith(suffix):
        return f"`{entry[: -len(suffix)]}`{suffix}"
    return f"`{entry}`"


def _implementation_section(ledger: RunLedger, joins: _Joins) -> str:
    """What landed, from `task_gate`'s recorded `Implementation`, plus the path findings.

    Taken from the trace rather than from the payload reaching `run_report` for the same reason the
    matrix is: the payload is whatever the last node emitted, and in an implementing run that is the
    Executer, which never saw the `Implementation`.
    """
    if not ledger.get("implement_code"):
        return (
            "No code was written. This run was configured to plan only — the default — so its "
            "deliverable is the three documents above, and every task is `planned`."
        )
    impl = joins.implementation
    if not impl:
        return (
            "The run was configured to implement code, but `task_gate` recorded no "
            "`Implementation`. Nothing landed; the plan above is the whole output."
        )
    added, modified = files_once(
        _paths(impl.get("files_added")),
        _paths(impl.get("files_modified")),
        _paths(impl.get("tests_added")),
    )
    lines = [
        "- **Files added:** " + (", ".join(_listed_file(entry) for entry in added) or "—"),
        "- **Files modified:** " + (", ".join(_listed_file(entry) for entry in modified) or "—"),
        f"- **Test command:** `{impl.get('test_command', '')}`",
        # The Developer's declared repairs of pre-existing failing tests: test, the
        # changed file that made it permitted, the reason. `—` when none were declared.
        "- **Repaired pre-existing tests:** "
        + (
            "; ".join(
                f"`{r.get('test', '')}` — related to `{r.get('related_file', '')}`"
                + (f": {r.get('reason')}" if r.get("reason") else "")
                for r in impl.get("repaired_tests") or []
                if isinstance(r, dict)
            )
            or "—"
        ),
    ]
    return "\n".join(lines) + _unverified_section(joins.unverified)


#: The file the complete patch is banked as, beside `status.md` in the run directory.
PATCH_FILE = "diff.patch"
#: The heading the rendering's hunks start at; everything before it is the preamble and the list of
#: changed files.
HUNKS_HEADING = "### Hunks"
#: The line that stands where the hunks were when the patch file is beside the page.
HUNKS_IN_PATCH = f"The hunks are in `{PATCH_FILE}` beside this page"
#: The rendering's sentences about the hunk line budgets, which describe hunks the page no longer
#: holds; the inventory sentence between them is kept.
_HUNK_BUDGET_WORDING = re.compile(
    r"Bounded rendering\. (?P<inventory>.*?) Hunks are capped at .*?judge only what you can see\.",
    re.DOTALL,
)


def hunks_pointer(lines: int | None) -> str:
    """The one line that replaces the hunks: where they are, and how many lines when that is known."""
    if lines is None:
        return f"{HUNKS_IN_PATCH}."
    return f"{HUNKS_IN_PATCH} ({lines:,} {'line' if lines == 1 else 'lines'})."


def _patch_lines(run_dir: Path) -> tuple[bool, int | None]:
    """Whether the run directory holds the patch file, and its line count when it can be read."""
    patch = run_dir / PATCH_FILE
    try:
        if not patch.is_file():
            return False, None
    except OSError:
        return False, None
    try:
        return True, len(patch.read_text(encoding="utf-8", errors="replace").splitlines())
    except OSError:
        return True, None


def _diff_section_of(rendering: DiffRendering, run_dir: Path) -> str:
    """The workspace-diff section of the page for one rendering.

    The heading, the preamble and the list of changed files are the rendering's own text, unchanged.
    When the run directory holds the patch file the hunks are left to it and one line points there;
    when it does not, or the rendering has no hunks to move, the rendering is placed whole, so the
    hunks are never in neither place.
    """
    head, heading, _hunks = rendering.shown.partition(f"\n{HUNKS_HEADING}\n")
    present, lines = _patch_lines(run_dir) if heading else (False, None)
    if not present:
        return (
            f"{rendering.shown}\n"
            f"The complete patch, with nothing withheld against the line budgets above, is "
            f"`{PATCH_FILE}` in the run directory.\n"
        )
    head = _HUNK_BUDGET_WORDING.sub(lambda match: match["inventory"], head, count=1)
    return (
        f"{head.rstrip()}\n\n"
        f"{hunks_pointer(lines)}\n\n"
        f"The complete patch, with nothing withheld, is `{PATCH_FILE}` in the run directory.\n"
    )


def _diff_section(ledger: RunLedger) -> str:
    """The files the run changed, and a pointer to the complete patch.

    `write_diff_artifact` returns None when it could not render, and then the heading here is a plain
    `## Workspace diff` rather than the rendering's own `## Workspace diff — authoritative`: a
    rendering that failed is the one thing in this report that must not claim authority, and
    `DIFF_UNAVAILABLE` is said verbatim so it cannot be read as an empty diff.
    """
    rendering = write_diff_artifact(ledger)
    if rendering is None:
        return (
            f"## Workspace diff\n\n{DIFF_UNAVAILABLE}: the pipeline could not render the workspace "
            f"diff, and `trace.jsonl` carries the reason as a `diff` event in phase `failed`. This "
            f"is not the same as an empty diff — the change cannot be seen from here, so do not "
            f"read it as nothing having been written."
        )
    return _diff_section_of(rendering, Path(ledger["run_dir"]))


# --- the plan's verification, re-issued from the integration pass -----------------------------
#
# `task_gate` writes `tasks.md` before the integration pass runs, so its `## Verification` header is
# the Developers' own figures. When the pass reported, the header is replaced by the pass's result
# per repository and the stories' own table is kept under a sub-heading that says what it is.
# Text operations on the rendered section only: every other byte of the document is carried through.

VERIFICATION_HEADING = "## Verification"

#: The first words of a re-issued header.
INTEGRATION_PASS_LABEL = "**Integration pass:**"

#: The sub-heading the stories' own table stands under after the re-issue.
STORIES_OWN_RUNS = "### Stories' own runs (self-reported, may overlap)"

#: What stands for a figure or a list the pass did not give for a build that is not ok.
NOT_ITEMISED = "failed - not itemised by the pass"

#: The node name of the re-issue's trace events.
TASKS_VERIFICATION_NODE = "tasks_verification"

_REPOSITORY_TABLE_HEAD = "| Repository | Build | Tests run | Failed | Failing tests |"
_STORY_TABLE_HEAD = "| Story |"

#: The blocks of a verification section the re-issue writes or replaces; the rest is carried.
_REPLACED_BLOCKS = (
    "**Built:**",
    "**Still failing:**",
    INTEGRATION_PASS_LABEL,
    _REPOSITORY_TABLE_HEAD,
    STORIES_OWN_RUNS,
)


def _count(value: Any) -> int:
    """A reported count, or 0 for anything that is not one."""
    return value if _is_count(value) else 0


def _names(value: Any) -> list[str]:
    """The reported failure names, each once, as one line each."""
    entries = value if isinstance(value, list) else []
    return list(dict.fromkeys(" ".join(str(entry).split()) for entry in entries if entry))


def _code_list(names: list[str]) -> str:
    return ", ".join(f"`{name}`" for name in names)


def _failed_cells(ok: bool, failed: int, names: list[str]) -> tuple[str, str]:
    """The failed figure and the failing names of one result; neither reads clean when it is not ok."""
    if ok:
        return str(failed), _code_list(names)
    figure = str(failed or len(names)) if failed or names else NOT_ITEMISED
    return figure, _code_list(names) or NOT_ITEMISED


def _pass_header(data: Mapping[str, Any], state: str, record: Any = None) -> list[str]:
    """The blocks of the re-issued header: the pass's line, its repositories, what still fails.

    When the build is not ok and the pass lists no failure, the names are the classification
    record's (`classified_failures`); when all of them predate the run the failed figure reads
    `ALL_PREDATING`. A repository's row the pass did not itemise then points at the list."""
    ok = state == BUILD_OK
    repositories = data.get("by_repository")
    repositories = repositories if isinstance(repositories, Mapping) else {}
    names = _names(data.get("failures"))
    for raw in repositories.values():
        if isinstance(raw, Mapping):
            names += [name for name in _names(raw.get("failures")) if name not in names]
    classified = [] if ok or names else classified_failures(record)
    rows = []
    for repository, raw in repositories.items():
        result: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        failed = _count(result.get("tests_failed"))
        failing = _names(result.get("failures"))
        names += [name for name in failing if name not in names]
        figure, listed = _failed_cells(result.get("build_ok") is True, failed, failing)
        if classified:
            figure = SEE_STILL_FAILING if figure == NOT_ITEMISED else figure
            listed = SEE_STILL_FAILING if listed == NOT_ITEMISED else listed
        rows.append(
            f"| {_cell(str(repository))} | {'ok' if result.get('build_ok') is True else 'failed'} "
            f"| {_count(result.get('tests_passed')) + failed} | {figure} | {_cell(listed) or '—'} |"
        )
    failed = _count(data.get("tests_failed"))
    figure, listed = _failed_cells(ok, failed, names or classified)
    if classified and failures_predating_the_run(data, record):
        figure = ALL_PREDATING.format(count=len(classified))
    tests_run = _count(data.get("tests_passed")) + failed
    blocks = [
        f"{INTEGRATION_PASS_LABEL} {state} · **Tests run:** {tests_run} · **Failed:** {figure}"
    ]
    if rows:
        blocks.append("\n".join([_REPOSITORY_TABLE_HEAD, "| --- | --- | --- | --- | --- |", *rows]))
    blocks.append(f"**Still failing:** {listed or 'none'}")
    return blocks


def reissue_tasks(
    markdown: str, data: Mapping[str, Any], state: str, record: Any = None
) -> str | None:
    """`tasks.md` with its verification header replaced by the integration pass's result.

    The header reads `**Integration pass:** <state> · **Tests run:** N · **Failed:** M`, one row
    per repository of the report follows, and the stories' own table stands under
    `STORIES_OWN_RUNS`. A state other than `ok` never reads a clean figure: it prints the failures
    the report lists, else the ones the classification `record` names (`N failed, all predating
    this run` when all of them do), or `NOT_ITEMISED` when neither names one. A document without the section gains one before
    `## Implementation`. Applying it twice gives the same document. None when the document has
    no heading to place the section by.
    """
    marker = f"\n{VERIFICATION_HEADING}\n"
    start = markdown.rfind(marker)
    if start != -1:
        body_start = start + len(marker)
        end = markdown.find("\n## ", body_start)
        end = len(markdown) if end == -1 else end
        head, body, tail = markdown[:start], markdown[body_start:end], markdown[end:]
    else:
        places = [
            markdown.rfind(f"\n{heading}\n") for heading in ("## Implementation", "## Guidance")
        ]
        end = next((place for place in places if place != -1), -1)
        if end == -1:
            return None
        head, body, tail = markdown[:end].rstrip("\n") + "\n", "", markdown[end:]
    carried: list[str] = []
    own: list[str] = []
    for block in (part.strip("\n") for part in body.split("\n\n")):
        if not block or block.startswith(_REPLACED_BLOCKS):
            continue
        (own if own or block.startswith(_STORY_TABLE_HEAD) else carried).append(block)
    blocks = [*_pass_header(data, state, record), *carried]
    if own:
        blocks += [STORIES_OWN_RUNS, *own]
    section = "\n\n".join(blocks)
    return f"{head}{marker}\n{section}\n{tail if tail else ''}"


def reissue_tasks_document(ledger: RunLedger, data: Mapping[str, Any], state: str) -> bool:
    """Re-issue the run's `tasks.md` in both roots from the integration report. Never raises.

    True when the document was written. A run without the document is left alone and says so in
    the trace; any failure costs the re-issue and is recorded, never the run report.
    """
    try:
        path = Path(ledger["run_dir"]) / "tasks.md"
        if not path.exists():
            append_trace(
                ledger,
                {
                    "node": TASKS_VERIFICATION_NODE,
                    "phase": "skipped",
                    "why": "`tasks.md` is not in the run directory.",
                },
            )
            return False
        original = path.read_text(encoding="utf-8")
        reissued = reissue_tasks(original, data, state, ledger.get(TEST_REPAIRS_KEY))
        if reissued is None:
            append_trace(
                ledger,
                {
                    "node": TASKS_VERIFICATION_NODE,
                    "phase": "skipped",
                    "why": "`tasks.md` has no heading to place the verification section by.",
                },
            )
            return False
        if reissued != original:
            write_spec_artifact(ledger, "tasks.md", reissued)
        repositories = data.get("by_repository")
        append_trace(
            ledger,
            {
                "node": TASKS_VERIFICATION_NODE,
                "phase": "exit",
                "build_state": state,
                "repositories": list(repositories) if isinstance(repositories, Mapping) else [],
            },
        )
        return True
    except Exception as exc:  # noqa: BLE001
        try:
            append_trace(
                ledger,
                {
                    "node": TASKS_VERIFICATION_NODE,
                    "phase": "failed",
                    "why": f"{type(exc).__name__}: {exc}",
                },
            )
        # The trace is the channel that would report this failure.
        except Exception:  # noqa: BLE001, S110
            pass
        return False


def build_run_report(ledger: RunLedger) -> FunctionNode:
    """The node that writes `status.md` for a run that reached the end.

    Every section is computed — from `trace.jsonl`, from the run directory, or from the workspace
    itself. The incoming payload is used for exactly one thing, the Executer's own build and test
    counts, because those are facts only the Executer has — and it is read for *how much* it knows as
    well as what it says, which is `_build_state`.
    """

    def report(task: str, invocation_state: dict[str, Any]) -> Any:
        data = _payload_dict(task)
        # **First, and before the document is built**: an earlier attempt of this run may have left a
        # `HALT.md`, and a completion supersedes four of the ten reasons one can name. It runs here
        # rather than after the write so the section below can be worded from what actually landed, and it
        # cannot raise — see the section comment above `supersede_earlier_halt` for both, and for why a
        # failed `status.md` write after a successful move still leaves exactly one terminal document.
        earlier = supersede_earlier_halt(ledger)
        joins = _joins(ledger)
        rows = traceability_matrix(ledger)
        uncovered = uncovered_requirements(ledger)
        mode = "implemented" if ledger.get("implement_code") else "plan only"
        header = f"**Mode:** {mode}"
        # `build_ok` is required on an IntegrationReport, so its presence is what says an Executer ran —
        # rather than `implement_code`, which says only that one was built into the graph.
        # `workspace_present` and `compiled` are facts *about* a
        # build that was reported, so neither is a second signal that one was, and `did_not_finish` is
        # written by the pipeline, so letting it conjure a build line would let a stage that never ran be
        # reported on. A payload carrying any of the three alone still gets no build line.
        notes: list[str] = []
        if "build_ok" in data:
            # What `build_ok` alone could not say — see `_build_state`. The notes go under the header
            # rather than into it so the states a reader must not confuse stay one glance apart.
            # Every state carries at least one note: the `failed` family
            # names which fact it means and says what that does *not* establish — nothing here
            # verifies a compilation, and nothing in this pipeline verifies that a
            # requirement was met.
            # The verdict is over the modules the run touched - see `build_headline`.
            state, cells, notes = build_headline(data, ledger)
            # Recorded in the ledger as well as in the document, so a caller that never opens
            # `status.md` can still tell the eight states apart. A plain assignment into the ledger,
            # on the path
            # `activity.py`'s counters and token harvest use: it cannot raise, and
            # `run_pipeline` persists the ledger after the graph, so it lands on disk too. Set only when
            # a build line was actually rendered, so its absence keeps meaning "no Executer ran".
            ledger[LEDGER_BUILD_STATE] = state
            header += cells
            # The plan's verification header follows the pass: see `reissue_tasks`. Never fatal.
            reissue_tasks_document(ledger, data, state)
        # The delivery: implementing runs only, because it qualifies the build line — a
        # plan-only run has no build line and its `## Delivery` section says what there is to say.
        # Its own paragraph after the header line rather than a fifth field of it: the benchmark
        # harness quotes the `**Build:**` line as *the build, as the Executer reported it*, and the
        # delivery is the Developer's account, not the Executer's. Before the build notes, so the note
        # that calls it "the delivery line beside it" follows both lines it qualifies. `""` — no line —
        # when the ledger holds no readable account (see `_delivery_headline`), which is when the
        # section below reads **not recorded**.
        if ledger.get("implement_code"):
            headline = _delivery_headline(ledger.get(DELIVERY_ACCOUNT_KEY))
            if headline:
                header += f"\n\n{headline}"
        for note in notes:
            header += f"\n\n{note}"
        if _partial_of(ledger) is not None:
            #: A partial run says so in its header.
            header += f"\n\n{PARTIAL_COMPLETE_LINE}"
        # The test-repair policy: the preflight's
        # marker line and the classification of every repaired pre-existing test, under the build line
        # they qualify. `[]` - not even whitespace - on a run without a baseline;
        # see `_test_repair_lines`.
        # The Developers' own verification: n of m stories built and tested by
        # their Developers and the repairs they declared, from the fan-out record; the one plan's own
        # record when there was no fan-out; no line when nothing was recorded.
        story_verification = _story_verification_line(ledger)
        if story_verification:
            header += f"\n\n{story_verification}"
        # The paths ordered stories both list: one line when there are any.
        edited_in_order = _edited_in_order_line(ledger)
        if edited_in_order:
            header += f"\n\n{edited_in_order}"
        for line in _test_repair_lines(ledger):
            header += f"\n\n{line}"
        coverage = (
            "**Uncovered requirements:** " + ", ".join(uncovered) + " — no task cites them."
            if uncovered
            else "Every requirement is cited by at least one task."
        )
        # The same join, written back into the deliverable itself, so a reader of `requirements.md`
        # does not have to come here to see what was filled. Never fatal: see the function.
        if annotate_requirements_document(ledger):
            coverage += (
                "\n\nFulfilment against each requirement is annotated back into `requirements.md` "
                "from this same join, so the deliverable states it without a cross-reference."
            )
        by_criterion = fulfilment_by_criterion(ledger)
        if by_criterion:
            by_criterion += "\n\n"
        open_scope = open_scope_block(ledger)
        open_block = f"{open_scope}\n\n" if open_scope else ""
        body = (
            f"# Run status — `{ledger['run_id']}`\n\n"
            # An in-scope surface left open is said before anything else.
            f"{open_block}"
            f"{header}\n\n"
            # Above `## Documents` and everything after it, because it changes how the whole report should
            # be read: this directory may hold a second document, and a reader who finds that out at the
            # bottom has already drawn a conclusion. `""` on the ordinary run, which is every run whose
            # directory holds no earlier halt.
            f"{_earlier_halt_section(earlier)}"
            f"## Documents\n\n{_documents_section(ledger)}\n"
            f"## Guidance\n\n{_guidance_section(ledger)}\n\n"
            # The impact analysis both authoring roles owe: after the provenance table,
            # because it is the same kind of fact — what the gates recorded about how the work was
            # grounded — and before the matrix, which is about what was planned rather than what it
            # touches. Never `""`: a run that recorded nothing says **not recorded** twice.
            # The ask's looked-up terms and the two gates' scope findings: the
            # Business layer's fact about what the estate holds, before the Architect's impact analysis.
            f"{SCOPE_HEADING}\n\n{_scope_section(ledger)}\n\n"
            f"{BLAST_RADIUS_HEADING}\n\n{_blast_radius_section(ledger, joins)}\n\n"
            # What the Architect's researchers were asked and reported:
            # right after the impact analysis, because the research is
            # what the Architect traced its blast radius with, and before the verbosity findings and the
            # matrix. Never `""`: a run with no record says **not recorded**. Never fatal: see the
            # function.
            f"{RESEARCH_HEADING}\n\n{_research_section(ledger)}\n\n"
            # The reads the guardrail corrected into the worktree: beside the
            # provenance facts above, and `""` — not even whitespace — on a run that relocated nothing;
            # see `_guardrail_section`.
            f"{_guardrail_section(ledger)}"
            # The agent containers this run launched: beside the guardrail facts,
            # because it is the same kind of provenance - where the roles ran - and `""` on a run that
            # launched none; see `_containers_section`.
            f"{_containers_section(ledger)}"
            # What each role spent and what it cost: beside the provenance facts
            # above and before the verbosity findings, and `""` on a run that harvested nothing;
            # see `_tokens_section`.
            f"{_tokens_section(ledger)}"
            # What the gates measured about how the artifacts were *written*:
            # beside the evidence finding above, because it is the
            # same kind of fact, and before the matrix, which is about what was planned. `""` — not
            # even whitespace — on a run with no field over its budget; see `_verbosity_section`.
            f"{_verbosity_section(ledger)}"
            # What the gates found about the design's shared conventions:
            # after the verbosity findings, the same
            # kind of fact; `""` on a run without a conventions report;
            # see `_conventions_section`.
            f"{_conventions_section(ledger)}"
            # The design's shape: `""` without a stash.
            f"{_shape_section(ledger)}"
            # The gate findings nobody re-asked: `""` when none was noted.
            f"{_standing_section(ledger)}"
            #: The scored partial: `""` without `ledger["partial"]`.
            f"{_partial_section(ledger)}"
            # `_malformed_tasks_note` is `""` on every well-formed trace,
            # so only a corrupted
            # log puts a sentence between the table and the coverage line. See `_joins`.
            f"## Traceability\n\n{_matrix_table(rows)}\n\n"
            f"{_malformed_tasks_note(joins.malformed_tasks)}{coverage}\n\n"
            # Every criterion with its tasks and verdict; `""` on a run that recorded no criteria.
            f"{by_criterion}"
            # Beside the traceability information, because it is the same question from the other
            # end: the matrix says what was planned against each requirement, and this says what the
            # architect claimed would show each story worked. `""` when there is no readable design —
            # the section is a convenience and a completed run must not be lost to it.
            f"{_success_tests_section(ledger)}"
            # What was delivered against the schedule: after the traceability
            # information, because it answers the next question — of what was planned against each
            # requirement, which stories did the pass build — and before the implementation, which
            # lists the files that work touched. On every run; never `""`.
            f"{DELIVERY_HEADING}\n\n{_delivery_section(ledger, joins)}\n\n"
            f"{DESIGN_BACKLOG_HEADING}\n\n{_design_backlog_section(ledger)}\n\n"
            f"## Implementation\n\n{_implementation_section(ledger, joins)}\n"
        )
        if ledger.get("implement_code"):
            body += f"\n{_diff_section(ledger)}"
        if data.get("status_markdown"):
            body += f"\n## Integration report\n\n{data['status_markdown']}\n"
        if data.get("failures"):
            body += "\n## Failures\n\n" + "\n".join(f"- {f}" for f in data["failures"]) + "\n"
        write_artifact(ledger, "status.md", body)
        # **After the write, and this is the fact `cli._report_completion` gates exit 0 on.**
        # The returned payload cannot serve: `run_pipeline` discards the
        # `GraphResult` and hands the console the *ledger*, so `{"status_written": True}` below is read by
        # nothing outside the graph. Two keys rather than one because they are two facts and each is asked
        # on its own: that this attempt wrote the report, and what that report says about a `HALT.md` in the
        # directory. After the write, so presence means the document landed; a `write_artifact` that raises
        # leaves both absent and the run halts through `_drive_or_halt` instead.
        ledger[LEDGER_REPORT_WRITTEN] = True
        ledger[LEDGER_REPORT_EARLIER_HALT] = earlier.outcome
        # A **key** on the existing event rather than a new kind of event: a key is read by
        # no consumer that tests key presence, while a kind must be cleared against every consumer.
        # **Omitted rather than sent as `0`**, so its presence alone means the join
        # excluded something — the same reason the rest of this log omits a field with nothing to say.
        # The count and not the renderings, because the excluded entries are already in this very file:
        # the fact is that the report saw them and left them out, and `status.md` is where they are
        # named for a human.
        exit_event: dict[str, Any] = {"node": "run_report", "phase": "exit", "rows": len(rows)}
        if joins.malformed_tasks:
            exit_event["malformed_tasks"] = len(joins.malformed_tasks)
        append_trace(ledger, exit_event)
        return {"status_written": True, "rows": len(rows)}

    return FunctionNode(report, name="run_report")

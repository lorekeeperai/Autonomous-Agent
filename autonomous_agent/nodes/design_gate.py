"""The deterministic gate between the Solutions-Architect and the Developer.

Two checks, one repair, one refusal:

- **Traceability.** Every story cites requirement ids that exist, and every requirement the Business
  Agent produced is covered by at least one story. It is checked against `ledger["requirement_ids"]`,
  the list `req_gate` wrote, rather than against anything the design says about its own coverage.
- **Deliverability.** A test-plan item that can only be discharged by looking at the finished change
  — a git command, the diff, another checkout, a running service, mutate-then-restore — is deferred
  out of the story the Developer is handed, and recorded verbatim. See `REVIEW_TIME_PATTERNS` and
  `defer_review_time_items`.
- **Refusal.** A payload with no readable `Design`, a requirement no story covers, or a story whose
  entire test plan was review-time verification is returned as the refusal payload
  `{"halt_reason": DESIGN_REJECTED, "detail": ...}` and routed to `escalate`. The gate never raises,
  because an edge predicate cannot and a raise out of a node aborts the graph with no `HALT.md`.

**Why these two are code and not a model's judgement.** Coverage is a set difference over ids, and
deliverability is a property of the item's own words; a model call cannot be more right about either
than the comparison is, and it could disagree with itself between runs on the one event the run
report joins every traceability row on. Each role runs exactly once, so there is no later reviewer
to discover what this gate lets through — the Developer receives whatever this node returns.

The gate is also where `design.md` becomes a deliverable: `write_spec_artifact` puts the document in
the run directory *and* the execution artifacts directory. The document is
`nodes/render.py::render_design(design)` — rendered from the structured fields, with the architect's
`markdown` as its Overview. An Overview over `OVERVIEW_SOFT_LIMIT_CHARS` is a finding
(`req_gate.note_overview_oversize`, one `overview_oversize` event), never a refusal.

**The delivery contract.** `ledger[DELIVERY_KEY]` carries `delivery.delivery_schedule(design)` — the
scope (the literal `"every story"`), the stories' dependency levels as `waves`, the levels flattened
as `order`, and the `findings` the layering could not decide — computed on the design as the
architect wrote it, written once and announced once in the trace as `design_gate`/`delivery`. One
computation, one record, identical for a single Developer and a fan-out; `task_gate`, `run_report`
and the harness read the ledger copy and none recomputes it. It is never a refusal reason — an
undeclared dependency or a cycle is a finding in band, like `dev_pool.partition_stories`' — so the
three refusals above are the only three.

**Evidence.** An `IntegrationPoint.evidence` that is not a Lorekeeper component id is a finding in
band on the same terms. `contracts.evidence_findings` names every such point; the list rides the
exit event as `evidence_findings` for `run_report`, and the count is one `design_gate`/`evidence`
event after `delivery`.

**The design backlog.** The gate writes the schedule as a backlog (`nodes/design_backlog.py`):
`DESIGN_BACKLOG.md`, one `design_tasks/<story id>.md` per story, `ledger["design_backlog"]`, and one
`design_gate`/`design_backlog` event with three counts (`tasks`, `ready`, `p0`), after `delivery`.
Written right after `ledger["delivery"]` and before the exit event, through `write_artifact` (the
names are not in `RUN_DOCUMENTS`, and the customer's artifacts directory gets `design.md`, not the
dispatcher's working table). A rendering failure is a finding on the backlog, never a refusal.

**The accept payload is a hand-off note, and the design is files.** On accept the gate writes
`shared/design/overview.md`, `design/blast_radius.md`, `design/guidance.md`, `delivery.md`,
`stories.md` and one `stories/<id>.md` per story (`nodes/shared_pages.py`'s renderers, on the
*buildable* design like `design.json`), stashes the buildable design under `ledger[DESIGN_KEY]`
beside `ledger[DELIVERY_KEY]` and `ledger[DESIGN_BACKLOG_KEY]` — the dispatcher and the single
Developer's segmenter read the ledger, not the payload — and returns
`shared_pages.handoff_note(...)`: heading, verdict, three sentences of guidance, the file index and
the two directory sentences. One `design_gate`/`shared_pages` event carries the count and the files
(never `exit`). A ledger without `shared` skips the pages, never invents the directory, and still
accepts — the event says `0` and why. `_halt_reason` recognises the note by its heading. The
requirement text does not travel in the payload: `req_gate` writes `shared/requirements/<id>.md`
and the note names the directory.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from autonomous_agent.config import (
    DEFAULT_EMITS_LOOKUP_DESIGN_MAX,
    DEFAULT_EMITS_LOOKUP_MAX,
    Settings,
    ShapeThresholds,
)
from autonomous_agent.contracts import Design, UserStory, evidence_findings, resolve_requirement_id
from autonomous_agent.conventions import CONVENTIONS, ConventionsReport, conventions_report
from autonomous_agent.grounding import consumers_lookup
from autonomous_agent.grounding.blast_radius import (
    BLAST_RADIUS_NODE,
    DESIGN_IMPACTS_KEY,
    record_blast_radius,
)
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    EMITS_NOT_IDENTIFIERS,
    EMITS_OVERSIZE,
    REACH_CONSUMER_UNADDRESSED,
    SINGLE_SURFACE_DESIGN,
    SKIPPED_NO_CALLER,
    SearchCaller,
    corpus_space_ids,
    emits_findings,
    emitted_identifiers,
    prose_entries,
    render_consumers_page,
    unaddressed_consumers,
)
from autonomous_agent.grounding.guidance import guidance_answer, record_guidance
from autonomous_agent.grounding.prefetch import (
    PREFETCH_KEY,
    RepositoriesCaller,
    late_fetch_written_seeds,
    prefetch_lines,
)
from autonomous_agent.grounding.reach import (
    CONSUMERS_KEY,
    REACH_KEY,
    reach_event,
    reach_record,
)
from autonomous_agent.grounding.reach import (
    stashed_reach as _stashed_reach,
)
from autonomous_agent.grounding.run_spaces import RUN_SPACES_KEY, run_space_ids, space_ids_lines
from autonomous_agent.grounding.space_blast_radius import Caller as BlastCaller
from autonomous_agent.ledger import (
    RunLedger,
    append_trace,
    read_trace,
    shared_dir,
    write_artifact,
    write_shared,
    write_spec_artifact,
)
from autonomous_agent.nodes.base import FunctionNode, extract_json_object
from autonomous_agent.nodes.delivery import (
    DELIVERY_KEY,
    DEPENDENCIES_KEY,
    DeliverySchedule,
    delivery_schedule,
    dependencies_line,
    dependency_backing,
)
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DESIGN_TASKS_DIR,
    DesignBacklog,
    design_backlog,
    ready,
    render_design_backlog,
    render_design_task,
    task_document,
)
from autonomous_agent.nodes.design_checks import design_check_findings, design_checks_event
from autonomous_agent.nodes.left_out import (
    LEFT_OUT_KEY,
    SCOPE_OPEN,
    UNANSWERED_KEY,
    delivery_sentences,
    left_out_event,
    left_out_findings,
    open_first,
    unanswered_research,
)
from autonomous_agent.nodes.reach_reask import findings as reach_reask_findings
from autonomous_agent.nodes.reach_reask import open_first as reach_open_first
from autonomous_agent.nodes.render import render_design
from autonomous_agent.nodes.req_gate import (
    latest_payload,
    note_overview_oversize,
    note_verbosity,
    stashed_requirements,
)
from autonomous_agent.nodes.scope import (
    SCOPE_DESIGN_REASKED_KEY,
    SCOPE_KEY,
    SCOPE_REASK_PHASE,
    assumed_exclusion_event,
    decision_counts,
    design_scope_findings,
    design_surfaces,
    in_scope_surfaces,
    multirepo_start_repository,
    open_surfaces,
    scope_event,
    story_writes,
    surface_of,
    term_surfaces,
    unwritten_event,
    workspace_design_surfaces,
)
from autonomous_agent.nodes.scope_evidence import (
    LOOKUP_STORE,
    StoreLookup,
    judge_design,
    reused_checks,
    reused_lookup,
    reused_lookup_event,
)
from autonomous_agent.nodes.shared_pages import (
    SHARED_PATHS,
    blast_radius_page,
    conventions_page,
    delivery_page,
    design_overview_page,
    guidance_page,
    handoff_note,
    stories_index,
    story_page,
    story_path,
)
from autonomous_agent.nodes.terminal import DESIGN_REJECTED, HALT_REASON_KEY, OVERLAP_KEY
from autonomous_agent.overlap import OVERLAP, story_notes_overlap
from autonomous_agent.shape import SHAPE, shape_report
from autonomous_agent.standing import note_standing

#: Where the accepted design lives on the ledger: `ledger[DESIGN_KEY]` is the *buildable*
#: design as `model_dump(mode="json")`, written beside `ledger[DELIVERY_KEY]` and read back by
#: `dev_pool.DevPool`. `dev_pool._locate_payload` also parses a payload that carries the design
#: under this key beside `req_gate.REQUIREMENTS_KEY` and `delivery.DELIVERY_KEY`.
DESIGN_KEY = "design"

#: The `source` the accept payload's note is written under, and the first line of that note — the one
#: thing `_halt_reason` needs in order to tell the accept payload from an unreadable one without reading
#: the note's body. It is what `shared_pages.handoff_note` renders as the note's heading.
NOTE_SOURCE = "design_gate"
HANDOFF_NOTE_HEADING = f"# Hand-off from {NOTE_SOURCE}"
#: The note as `_halt_reason` sees it. `req_gate.latest_payload` reads the node's result through
#: `nodes.base.payload_of`, and for a `FunctionNode` that is `str(NodeResult)` — the SDK renders it as
#: `design_gate: <text>`, so the heading sits after an optional `<node>: ` prefix rather than at offset
#: zero (`'design_gate: # Hand-off from design_gate\n…'`).
_NOTE_AT_START = re.compile(r"\s*(?:[\w.-]+:\s*)?" + re.escape(HANDOFF_NOTE_HEADING))

#: The trace `phase` of the one pages event: `{"node": "design_gate", "phase": "shared_pages", "count",
#: "files"}`, plus `skipped` when the ledger records no shared directory and `findings` when a page could
#: not be rendered. Not `exit`, for the reason every other `design_gate` phase gives (`terminal._joins`).
PHASE_SHARED_PAGES = "shared_pages"


class TraceabilityError(ValueError):
    """A design that cannot be traced end to end."""


class UndeliverableTestPlan(TraceabilityError):
    """A story whose whole test plan is review-time verification, so there is nothing to build.

    A subclass rather than a bare `TraceabilityError` for one concrete reason: the name is what
    reaches the human. `build_design_gate` puts `type(exc).__name__` in the refusal payload's
    `detail`, `escalate` renders that as `HALT.md`'s "Why" section, and a human reading
    "UndeliverableTestPlan" learns what to fix, where "TraceabilityError" sends them looking for a
    missing requirement id.
    """


def _is_design(data: dict[str, Any]) -> bool:
    """`stories` is the Design's discriminating key: `markdown` alone would match too much."""
    return "stories" in data


def parse_design(text: str) -> Design:
    data = extract_json_object(text, _is_design)
    if data is None:
        raise ValueError(f"no Design found in node payload: {text[:120]!r}")
    return Design.model_validate(data)


def validate_traceability(design: Design, requirement_ids: list[str]) -> None:
    """Every requirement covered by a story, and every story citing a requirement that exists.

    **Citations are resolved rather than matched**, with the same helper `task_gate` resolves them
    with: `requirements.md` is authored in EARS style, so requirement 1's acceptance criteria are
    `1.1`, `1.2`, ..., and a story that says it delivers criterion 1.4 is being more precise than
    one that says it delivers requirement 1 - it covers requirement 1. See
    `contracts.resolve_requirement_id`.
    """
    covered: set[str] = set()
    for story in design.stories:
        for rid in story.requirement_ids:
            resolved = resolve_requirement_id(rid, requirement_ids)
            if resolved is None:
                raise TraceabilityError(f"story {story.id} cites unknown requirement {rid}")
            covered.add(resolved)
    uncovered = sorted(set(requirement_ids) - covered)
    if uncovered:
        raise TraceabilityError(f"no story covers requirement(s): {', '.join(uncovered)}")


#: In-process test harnesses, which bring a framework context up *inside the test runner*.
#: Scoped to `booted_service` alone, because it is the only pattern whose subject is how the code
#: under test is started; an item that names one of these is describing a test, not a deployment.
#: Deliberately excludes bare "mock": in *Boot the service (or invoke InitData.run against a
#: mocked store)*, "mocked" qualifies a collaborator, not the boot.
_IN_PROCESS_HARNESS = re.compile(
    r"@?springboottest|mockmvc|testcontainers?|\bembedded\b|\bstandalone\b|\bin-process\b",
    re.IGNORECASE,
)

#: Test-plan items a developer cannot discharge and a runner cannot execute inside the module.
#:
#: The architect, obliged by traceability to cover a *containment* requirement ("a diff whose
#: changed-file list lies entirely within the ts-station-service repository"), writes a story for
#: it; `UserStory.test_plan` and `Implementation.tests_added` are both `min_length=1`, so the
#: developer cannot answer "verified, nothing to write" and would commit a test that reads `.git`
#: and `../ts-*` instead. Containment is a property of the diff, not a committed test depending on
#: `.git`. An item that slips past these patterns is committed as a test nobody rejects.
#:
#: Each pattern lists example items it matches. They are narrow on purpose: a false
#: positive silently removes a test a story genuinely needed, which is worse than the under-catch
#: it buys. `architect_design.md` is the primary control — this is the backstop for when the model
#: writes one anyway.
REVIEW_TIME_PATTERNS: dict[str, re.Pattern[str]] = {
    # A shell verb against version control. The developer has no shell, and the run workspace's
    # HEAD is the corpus, not "before this story".
    #   "git diff --name-only: every path starts inside the ts-station-service repository;
    #    assert zero entries under ts-common"
    #   "Confirm via git status that ts-admin-basic-info-service has zero modified files"
    "vcs_command": re.compile(
        r"\bgit\s+(?:diff|status|log|show|ls-files|rev-parse|stash|apply)\b", re.IGNORECASE
    ),
    # The diff itself as the subject of the assertion. Never the bare word "diff": a test *about*
    # diffing is legitimate, so the diff has to be pointed into ("in the diff") or used as the
    # label the assertion hangs off ("Station.java diff:", "Diff check:").
    #   "Inspect Station.java diff: unchanged, no @NotBlank/@NotNull ... additions"
    #   "Diff check: StationRepository, Station, StationController ... are unchanged"
    #   "Confirm StationServiceImpl.update and the PUT /stations route are absent from the
    #    diff"
    #   "A diff whose changed-file list lies entirely within the ts-station-service
    #    repository"
    "diff_shape": re.compile(
        r"\b(?:in|from|on|of|against)\s+the\s+(?:diff|changed-file\s+list|working\s+tree)\b"
        r"|^\s*diff\s+(?:check|review|inspection)\b"
        r"|\bdiff\s*:"
        r"|\bdiff\s+(?:--\S+|on\b|of\b)"
        r"|\bchanged-file\s+list\b",
        re.IGNORECASE,
    ),
    # Another checkout's state. A developer is jailed to one run workspace, so a sibling repository
    # is not merely unbuilt, it is unreachable.
    #   "mvn -q test in ts-admin-basic-info-service: green with no source edits"
    #   "... pass with no source change in that repo"
    #   "Run the ts-admin-basic-info-service test suite unchanged to confirm no cross-repo
    #    breakage"
    # The containment alternative requires a *named* repository ("inside the ts-station-service
    # repository"), so "the repository is never touched" — a Spring DAO, in nearly every real
    # item — cannot trip it.
    "repository_scope": re.compile(
        r"\bcross-repo\b"
        r"|\bno source (?:edits?|changes?)\b"
        r"|\b(?:inside|outside|within|under|into)\s+(?:the\s+|any\s+|each\s+)?"
        r"[\w.]*[-_/][\w.-]*\s+(?:repos?|repositor(?:y|ies))\b"
        r"|\b(?:another|other|sibling|dependent|different)\s+(?:repos?|repositor(?:y|ies))\b",
        re.IGNORECASE,
    ),
    # A running service. Nothing in the pipeline can start one: the run workspace is not mounted
    # into the Executer's container, and the developer has no runtime at all.
    #   "Boot the service (or exercise the seeder path)"
    #   "Start the application (or exercise the InitData path in a local run)"
    #   "... against the running ts-station-service and assert ..."
    "booted_service": re.compile(
        r"\bboot(?:s|ing)?\s+(?:up\s+)?the\s+(?:service|app|application)\b"
        r"|\bstart(?:s|ing)?\s+the\s+(?:service|application)\b"
        r"|\bagainst\s+the\s+running\b"
        r"|\bdeploy(?:s|ed|ing)?\s+the\s+(?:service|app|application)\b",
        re.IGNORECASE,
    ),
    # Mutate production code, observe, put it back. The developer has no shell to do it with, and
    # the "before" tree it wants does not exist: the run workspace's HEAD is the corpus, so a
    # "pre-S1" build is not a state anything can check out.
    #   "Temporarily revert the guard in StationServiceImpl.create: all three new tests
    #    fail ..., then restore"
    #   "... verify by temporarily reordering locally, then restoring"
    #   "Run the new tests against the pre-S1 code (or a stubbed no-guard build)"
    "mutate_then_restore": re.compile(
        r"\btemporar(?:ily|y)\s+"
        r"(?:revert|remov|delet|disabl|modif|chang|edit|reorder|comment|patch|stub|undo)"
        r"|\bthen\s+restor(?:e|ing)\b"
        r"|\bagainst\s+the\s+pre-\S+\s+(?:code|build|tree|implementation|version)\b"
        r"|\brevert(?:s|ed|ing)?\b[^.;]{0,60}\brestor",
        re.IGNORECASE,
    ),
}


def review_time_items(test_plan: list[str]) -> list[tuple[str, str]]:
    """`(item, pattern name)` for every test-plan item that is a review-time verification.

    One finding per item, first pattern wins: the patterns overlap by design (a containment claim
    usually names both a diff and a repository) and a reader needs the reason, not all the reasons.
    """
    found = []
    for item in test_plan:
        for name, pattern in REVIEW_TIME_PATTERNS.items():
            if not pattern.search(item):
                continue
            if name == "booted_service" and _IN_PROCESS_HARNESS.search(item):
                break
            found.append((item, name))
            break
    return found


def defer_review_time_items(design: Design) -> tuple[Design, dict[str, list[str]]]:
    """Split each story's test plan into what a developer can build and what it cannot.

    **A hit is repaired here rather than refused.** The offending item is a recoverable flaw in one
    field of one story: the rest of the story — its guard, its unit assertions, its dependency
    edges — is sound. So the recoverable failure is a value, handled in band and costing nothing,
    and only the case that cannot be repaired reaches a human.

    Repair is not a third outcome, either. The run still ends in `status.md` or `HALT.md`; every
    deferred item is recorded verbatim in `trace.jsonl` and on the ledger, and the architect's own
    `design.md` still states them in full — that document is never rewritten, so the deferral removes
    nothing from what a human is handed. `status.md` does not list them: the ledger key and the trace
    event are the only machine-readable records and `design.md` is the only human-readable one.

    Nobody downstream re-verifies a deferred item: each role runs exactly once, so a deferred item is
    *reported, not discharged* — written down for the human who reads the run's documents. The item
    is taken out of the story because no developer can commit a test that expresses it.

    The unrepairable case is a story left with an empty test plan — the design gave a requirement no
    in-module work at all, which `UserStory.test_plan`'s `min_length=1` says is not a story. That is
    a design decision a human owns, so it raises `UndeliverableTestPlan`, which `build_design_gate`
    turns into a named refusal routed to `escalate`.
    """
    deferred: dict[str, list[str]] = {}
    stories: list[UserStory] = []
    for story in design.stories:
        findings = review_time_items(story.test_plan)
        if not findings:
            stories.append(story)
            continue
        review_time = [item for item, _ in findings]
        buildable = [item for item in story.test_plan if item not in review_time]
        if not buildable:
            raise UndeliverableTestPlan(
                f"story {story.id} has no test a developer can write: every item is a "
                "review-time verification — "
                + "; ".join(f"{item!r} ({name})" for item, name in findings)
            )
        deferred[story.id] = review_time
        stories.append(story.model_copy(update={"test_plan": buildable}))
    return design.model_copy(update={"stories": stories}), deferred


def _rejection_detail(exc: ValueError) -> str:
    """The `detail` a human acts on: which check failed, the exception, and what to do about it.

    Self-contained on purpose — `escalate` renders it as `HALT.md`'s "Why" section, where the
    traceback and this module are both out of reach.
    """
    if isinstance(exc, UndeliverableTestPlan):
        which = (
            "**a story with no test a developer could write** — every item in its test plan is a "
            "verification that can only be performed against the finished change (see "
            "`REVIEW_TIME_PATTERNS`), so there is nothing in the module for the Developer to build. "
            "The design needs an in-module obligation for that requirement, or the requirement "
            "needs to move to a story that has one."
        )
    elif isinstance(exc, TraceabilityError):
        which = (
            "**traceability** — a story cites a requirement id that does not exist, or a "
            "requirement the Business Agent produced is covered by no story. Requirement ids come "
            "from `requirements.json`; the design must cite those ids and cover all of them."
        )
    else:
        which = (
            "**an unreadable payload** — the Solutions-Architect's output did not contain a "
            "`Design` this gate could parse and validate against `contracts.Design`."
        )
    return (
        f"`design_gate` refused the Solutions-Architect's design: {which}\n\n"
        f"Reported as `{type(exc).__name__}`: {exc}"
    )


def _finding(what: str, exc: BaseException) -> str:
    """One line a reader of `## Findings` acts on: what was being rendered, and the exception by name."""
    return f"{what} could not be rendered: {type(exc).__name__}: {exc}"


def _backlog_stand_in(backlog: DesignBacklog, *, run_id: str) -> str:
    """`DESIGN_BACKLOG.md` when `render_design_backlog` itself failed: the rows by id and status, and the
    findings — so the document exists and says why it is not the table, rather than being absent."""
    lines = [f"# Design backlog — run `{run_id}`", ""]
    lines += [f"- {row.id}: {row.status}" for row in backlog.rows] or ["- (no rows)"]
    lines += ["", "## Findings", ""] + [f"- {finding}" for finding in backlog.findings]
    return "\n".join(lines) + "\n"


def _record_design_backlog(
    ledger: RunLedger,
    design: Design,
    schedule: DeliverySchedule,
    *,
    dependencies: str | None = None,
) -> DesignBacklog:
    """The design backlog: built, written, stored on the ledger — and never a refusal.

    One row per story in the schedule's order, one `design_tasks/<id>.md` per row, the table as
    `DESIGN_BACKLOG.md`, and the structured backlog under `ledger[DESIGN_BACKLOG_KEY]` so `resume`
    restores it with the ledger and the dispatcher (or `task_gate`) moves statuses through it. The
    module's functions are total over a validated `Design`, and this guards them anyway: a rendering
    failure lands in the backlog's `findings` — in the document's `## Findings` and on the ledger — and
    the design the run has already paid for is still accepted. A story id that is not one file name
    under `design_tasks/` (a separator, a `..` segment) is a finding on the same terms: `write_artifact`
    refuses an escape from the run directory, and this refuses a wander inside it. The writes themselves
    are *not* guarded, like `design.json`'s: a failed write is a broken run directory, which belongs to
    `cli._drive_or_halt`.
    """
    findings: list[str] = []
    try:
        backlog = design_backlog(design, schedule)
    except Exception as exc:  # noqa: BLE001 - a finding, never a refusal; see the docstring
        backlog = DesignBacklog()
        findings.append(_finding("the design backlog", exc))
    stories = {story.id: story for story in design.stories}
    for row in backlog.rows:
        relative = task_document(row.id)
        if Path(relative).parts != (DESIGN_TASKS_DIR, f"{row.id}.md"):
            findings.append(f"{relative} is not one file under {DESIGN_TASKS_DIR}/; not written")
            continue
        try:
            text = render_design_task(
                backlog, stories[row.id], design.blast_radius.impacts, stories=design.stories
            )
        except Exception as exc:  # noqa: BLE001 - a finding, never a refusal; see the docstring
            findings.append(_finding(relative, exc))
            continue
        write_artifact(ledger, relative, text)
    if findings:
        backlog = backlog.model_copy(update={"findings": [*backlog.findings, *findings]})
    if dependencies is not None:
        # On the backlog itself, so the document stays the rendering of the backlog the
        # ledger holds - one shape, two places - and `resume` restores the bullet with the rest.
        backlog = backlog.model_copy(update={"dependencies": dependencies})
    run_id = str(ledger.get("run_id") or "—")
    try:
        document = render_design_backlog(backlog, run_id=run_id)
    except Exception as exc:  # noqa: BLE001 - a finding, never a refusal; see the docstring
        backlog = backlog.model_copy(
            update={"findings": [*backlog.findings, _finding(DESIGN_BACKLOG_DOCUMENT, exc)]}
        )
        document = _backlog_stand_in(backlog, run_id=run_id)
    write_artifact(ledger, DESIGN_BACKLOG_DOCUMENT, document)
    ledger[DESIGN_BACKLOG_KEY] = backlog.as_dict()
    return backlog


#: Where the architect's notes live under `shared/`, as `architect_design.md` tells the role:
#: `design/notes/<subject>.md`, one file per subject. Not a `SharedPaths` entry because the gate writes
#: nothing there — the role does — and this gate only reads it.
NOTES_DIR = "design/notes"


def note_conventions(ledger: RunLedger, report: ConventionsReport) -> None:
    """One `conventions` event and the stash: `{"node": "design_gate", "phase": "conventions",
    "conventions", "owners", "consumers", "findings", "finding_kinds"}`; the report under
    `ledger["conventions"]["design"]`, where `task_gate` adds `"plan"` and
    `terminal._conventions_section` reads both. Never a refusal.
    """
    append_trace(ledger, {"node": "design_gate", "phase": CONVENTIONS, **report.as_dict()})
    stashed = ledger.get(CONVENTIONS)
    ledger[CONVENTIONS] = {
        **(stashed if isinstance(stashed, dict) else {}),
        "design": report.as_dict(),
    }


#: Set by the sketch re-ask when the Architect was asked once more for its shape.
SHAPE_REASKED_KEY = "shape_reasked"


def note_shape(ledger: RunLedger, design: Design, thresholds: ShapeThresholds) -> None:
    """One `shape` event and the stash: `{"node": "design_gate", "phase": "shape", "depth",
    "p0_count", "p0_files", "findings", "reasked"}`; the report under `ledger["shape"]`, where
    `task_gate` adds `task_findings`. Never a refusal."""
    report = shape_report(design.stories, thresholds)
    reasked = bool(ledger.get(SHAPE_REASKED_KEY, False))
    append_trace(
        ledger,
        {
            "node": "design_gate",
            "phase": SHAPE,
            "depth": report.depth,
            "p0_count": report.p0_count,
            "p0_files": report.p0_files,
            "findings": report.findings,
            "reasked": reasked,
        },
    )
    ledger[SHAPE] = report.as_dict() | {"reasked": reasked}


def note_story_notes_overlap(ledger: RunLedger, design: Design) -> None:
    """Measure the stories' backticked fragments against the notes under `shared/design/notes/*.md`,
    record one event, stash the report.

    `req_gate.note_verbosity`'s twin, right after it in the gate: **one event per accept** —
    `{"node": "design_gate", "phase": "overlap", "kind": "story_notes", "matched", "total", "share",
    "ratio"}` — so a run with no notes says `matched 0` rather than nothing, and the report (per story
    included, as plain dicts) is **appended** to `ledger["overlap"]`, where `task_gate` adds its own and
    `terminal._overlap_lines` reads both; a stash of some other shape is replaced, not grown.

    The notes are read sorted by file name so the joined haystack is the same on every run of the same
    tree; a ledger without `shared` (`shared_dir` raises `KeyError`) or without the directory has no
    notes, which is a measurement — every fragment unmatched — and not a reason to skip. A note that
    cannot be read is skipped. `story_notes_overlap` never raises, so neither does this: a failure to
    write the trace is a broken run directory, not a fact about the artifact (`note_verbosity`'s rule).
    """
    notes: list[str] = []
    try:
        notes_dir = shared_dir(ledger) / NOTES_DIR
    except KeyError:
        notes_dir = None
    if notes_dir is not None and notes_dir.is_dir():
        for path in sorted(notes_dir.glob("*.md")):
            try:
                notes.append(path.read_text(encoding="utf-8"))
            except OSError:
                continue
    report = story_notes_overlap(design, notes)
    previous = ledger.get(OVERLAP_KEY)
    stashed = list(previous) if isinstance(previous, list) else []
    ledger[OVERLAP_KEY] = stashed + [report.as_dict()]
    append_trace(
        ledger,
        {
            "node": "design_gate",
            "phase": OVERLAP,
            "kind": report.kind,
            "matched": report.matched,
            "total": report.total,
            "share": report.share,
            "ratio": report.ratio,
        },
    )


def _shared_pages(
    ledger: RunLedger, design: Design, schedule: DeliverySchedule
) -> tuple[list[str], list[str], str | None]:
    """The design as pages under `shared/`: what was written, what could not be
    rendered, and why nothing was — `(files, findings, skipped)`.

    Rendered by `nodes/shared_pages.py` from the *buildable* design, for `design.json`'s reason: a page
    describing a test plan no Developer was handed would be a claim, not a record (`design.md` keeps the
    architect's plan whole). One page per story, **first occurrence wins** on a duplicated id — the
    reading `dev_pool.partition_stories` takes, so the page under `stories/<id>.md` is the story the
    dispatcher assigns. The renderers are total over a validated design and are guarded anyway: a
    rendering failure is a finding on the event, never a refusal (`_record_design_backlog`'s rule); the
    writes (`ledger.write_shared`: jailed to `shared/`, parents created, atomic replace) are *not*
    guarded, like `design.json`'s — a failed write is a broken run directory.

    A ledger that records no `shared` directory gets no pages and no invented directory
    (`shared_dir`'s rule); the reason is returned so the event can say `0` and why, which an absent
    event could not.
    """
    try:
        shared_dir(ledger)
    except KeyError as exc:
        return [], [], str(exc)
    pages: list[tuple[str, Any]] = [
        (SHARED_PATHS.design_overview, lambda: design_overview_page(design)),
        (
            SHARED_PATHS.blast_radius,
            lambda: blast_radius_page(
                design.blast_radius,
                prefetch=ledger.get(PREFETCH_KEY),
                reach=_stashed_reach(ledger, "architect_design"),
            ),
        ),
        (
            SHARED_PATHS.design_guidance,
            # A record that fell back is the run's answer for the stories' Developers too,
            # carried here once.
            lambda: guidance_page(
                design.guidance,
                "architect",
                answer=guidance_answer(design.guidance, page=SHARED_PATHS.design_guidance),
            ),
        ),
        # The shared conventions grouped by owner, beside the Overview.
        (SHARED_PATHS.design_conventions, lambda: conventions_page(design)),
        (SHARED_PATHS.delivery, lambda: delivery_page(schedule)),
        (SHARED_PATHS.stories_index, lambda: stories_index(design)),
    ]
    seen: set[str] = set()
    for story in design.stories:
        if story.id in seen:
            continue
        seen.add(story.id)
        pages.append(
            (
                story_path(story.id),
                lambda s=story: story_page(s, design.blast_radius, design=design),  # type: ignore[misc]
            )
        )
    files: list[str] = []
    findings: list[str] = []
    for relative, render in pages:
        try:
            text = render()
        except Exception as exc:  # noqa: BLE001 - a finding, never a refusal; see the docstring
            findings.append(_finding(relative, exc))
            continue
        write_shared(ledger, relative, text)
        files.append(relative)
    return files, findings, None


def _handoff_note(
    design: Design,
    requirement_ids: list[str],
    *,
    in_scope: Sequence[str] = (),
    prefetch: Any = None,
    run_spaces: Any = None,
) -> str:
    """The accept payload: `shared_pages.handoff_note` for this gate — the verdict as a
    count, three sentences the Developer acts on, the five files and the two directories with the first
    story and the first requirement as the example ids. Contents are never pasted; the size is the list's.
    """
    stories = len(design.stories)
    if requirement_ids:
        covered = (
            requirement_ids[0]
            if len(requirement_ids) == 1
            else f"{requirement_ids[0]}–{requirement_ids[-1]}"
        )
        verdict = f"{stories} {'story' if stories == 1 else 'stories'} accepted, {covered} covered"
    else:
        verdict = f"{stories} {'story' if stories == 1 else 'stories'} accepted"
    return handoff_note(
        source=NOTE_SOURCE,
        verdict=verdict,
        guidance=[
            (
                f"Build every story, in the order recorded in `{SHARED_PATHS.delivery}`; the scope "
                "is every story, and a story you leave unfinished is accounted for, never silently "
                "dropped."
            ),
            (
                f"Keep the blast radius (`{SHARED_PATHS.blast_radius}`): repair every dependent you "
                "change, as a task ordered with the change."
            ),
            (
                "Read your story page first, then the requirement pages it cites; plan from the "
                "pages, not from this note."
            ),
            # The Business Agent's lookups: the surfaces its in-scope terms name,
            # one line, so a child reads the estate's reach without opening every requirement page.
            *(
                [
                    "These surfaces are in scope by the Business Agent's lookups: "
                    + ", ".join(in_scope)
                    + " — your story page says which of them your story reaches."
                ]
                if in_scope
                else []
            ),
            # The pre-fetched pages: one line each.
            *prefetch_lines(prefetch),
            # The run's spaces: one line.
            *space_ids_lines(run_spaces),
        ],
        files=[
            (
                SHARED_PATHS.design_overview,
                "the Architect's Overview — the prose the fields do not carry",
            ),
            (
                SHARED_PATHS.blast_radius,
                (
                    "the design's blast radius: changed, traced, one impact per row with the story "
                    "that repairs it"
                ),
            ),
            (
                SHARED_PATHS.design_guidance,
                "the Architect's guidance record: what it searched and where the guidance came from",
            ),
            (SHARED_PATHS.delivery, "the delivery contract: scope, build order, waves"),
            (
                SHARED_PATHS.stories_index,
                "the story index: id, title, priority, requirement ids, dependencies",
            ),
        ],
        directories=[
            (SHARED_PATHS.stories_dir, "story", design.stories[0].id if design.stories else ""),
            (
                SHARED_PATHS.requirements_dir,
                "requirement",
                requirement_ids[0] if requirement_ids else "",
            ),
        ],
    )


def _consumers_lookup(
    ledger: RunLedger,
    design: Design,
    caller: SearchCaller | None,
    cap: int,
    in_scope: Sequence[str],
    scope_stash: Any = None,
    estate_source: str | None = None,
    design_cap: int | None = None,
    estate_names_file: str | None = None,
    repositories: RepositoriesCaller | None = None,
) -> list[str]:
    """Run the consumers-by-name lookup, write its page, record its event; return the finding kinds.

    The lookups name the run's spaces - the corpus names resolved once against `repositories` (the
    store's `list_repositories`), bound to the caller (`consumers.scoped_caller`). The event carries
    `space_ids` (how many were resolved), `spaces_unmatched` (corpus names no space carries) and
    `space_filtered` (whether the calls named them). An unknown corpus, no listing, a caller that
    does not take the ids, or a listing that holds none of the design's own surfaces keep the
    unfiltered call; hits outside the corpus are dropped behind it all the same.

    The names the design introduces (`consumers.introduced_identifiers` over the ledger's workspace)
    are recorded as `introduced` and not looked up; `design_cap` bounds the design
    (`truncated_design`); the calls run `LOOKUP_WIDTH` at a time through the one caller; the event
    carries `calls` (distinct terms searched), `design_cap` and `lookup_s` (the scan and the calls).

    The hits are kept to the run's corpus (`consumers.run_corpus` over the ledger's workspace and
    `estate_source`); the event counts the dropped ones as `consumers_outside_corpus`.

    Never raises: a ledger without `shared/`, a caller that fails, or a page that cannot be written
    are each recorded on the event (`skipped`, `errors`), and the design goes on to the Developer
    exactly as it would have.
    """
    identifiers = emitted_identifiers(design)
    emits = emits_findings(design)
    oversize = [f for f in emits if f.startswith(EMITS_OVERSIZE)]
    prose = [f for f in emits if f.startswith(EMITS_NOT_IDENTIFIERS)]
    event: dict[str, Any] = {
        "node": BLAST_RADIUS_NODE,
        "phase": CONSUMERS_PHASE,
        "role": "architect_design",
        "identifiers": len(identifiers),
        "looked_up": 0,
        "truncated": [],
        "consumers": {},
        # The entries that are sentences - counted, never looked up; prose `push` apis and
        # oversize sentences are counted too.
        EMITS_NOT_IDENTIFIERS: len(prose_entries(design)),
        "findings": [
            *({"kind": EMITS_OVERSIZE, "text": f} for f in oversize),
            *({"kind": EMITS_NOT_IDENTIFIERS, "text": f} for f in prose),
        ],
    }
    kinds = ([EMITS_OVERSIZE] if oversize else []) + ([EMITS_NOT_IDENTIFIERS] if prose else [])
    if caller is None:
        event["skipped"] = SKIPPED_NO_CALLER
    elif identifiers:
        # The one lookup (`consumers_lookup.lookup`) the design role makes too; its record, when
        # one travelled with the design, answers every term it searched under the same space
        # scope, so the gate searches only what is new. The inputs are the gate's own: the
        # surfaces as the workspace reads them, the corpus from the host-readable listing first,
        # the introduced names.
        role_record = consumers_lookup.read_record(ledger)
        found = consumers_lookup.lookup(
            design,
            ledger,
            caller,
            cap=cap,
            design_cap=design_cap,
            estate_source=estate_source,
            estate_names_file=estate_names_file,
            scope_stash=scope_stash,
            spaces=lambda corpus: _run_space_ids(
                corpus, repositories, caller, ledger.get(RUN_SPACES_KEY)
            ),
            record=role_record,
        )
        report, own = found.report, found.own
        space_ids, unmatched, listing_error = found.space_ids, found.unmatched, found.listing_error
        event.update(
            lookup_s=found.lookup_s,
            calls=report.calls,
            design_cap=design_cap,
            truncated_design=report.truncated_design,
            introduced=report.introduced,
            consumers_outside_corpus=report.outside_corpus,
            looked_up=report.looked_up,
            truncated=report.truncated,
            consumers={s: sorted(by_id) for s, by_id in report.consumers.items()},
            inside_hits=report.inside_hits,
            space_ids=len(space_ids),
            spaces_unmatched=len(unmatched),
            space_filtered=found.space_filtered,
            # Whether the role's record was read, and whether the two name the same parts.
            role_lookup=consumers_lookup.role_lookup(role_record, design, found),
        )
        if listing_error:
            event["spaces_error"] = listing_error
        if report.errors:
            event["errors"] = report.errors
        for surface, names in unaddressed_consumers(report, [*own, *in_scope]):
            event["findings"].append(
                {
                    "kind": REACH_CONSUMER_UNADDRESSED,
                    "text": (
                        f"{surface} consumes {', '.join(names)} and no story or in-scope term names it: "
                        "a reach the call graph did not show - a fact to read beside recall"
                    ),
                }
            )
            if REACH_CONSUMER_UNADDRESSED not in kinds:
                kinds.append(REACH_CONSUMER_UNADDRESSED)
        try:
            write_shared(
                ledger, SHARED_PATHS.design_consumers, render_consumers_page(report, identifiers)
            )
            event["page"] = SHARED_PATHS.design_consumers
        except Exception as exc:  # noqa: BLE001 - a page that cannot be written is a finding
            event["skipped"] = f"page not written: {type(exc).__name__}: {exc}"
    # A single-surface design is a declared choice: every story on one surface while the
    # Business Agent's terms or the consumers lookup name others. The finding quotes the Business
    # Agent's own assumptions on the excluded surfaces and the surfaces left unaddressed — a fact to
    # read beside recall, not a prompt to add stories (overreach is the opposite failure).
    single = _single_surface_finding(
        design, scope_stash, event.get("consumers") or {}, str(ledger.get("workspace") or "")
    )
    if single is not None:
        event["findings"].append({"kind": SINGLE_SURFACE_DESIGN, "text": single})
        kinds.append(SINGLE_SURFACE_DESIGN)
    append_trace(ledger, event)
    ledger[CONSUMERS_KEY] = dict(event.get("consumers") or {})
    return kinds


def _reused_looked_up(
    ledger: RunLedger, design: Design, start_repo: str | None, caller: SearchCaller | None
) -> dict[str, str]:
    """The gate's own lookup of a design's `reused` scope decisions, made only
    when the trace holds no `reused_lookup` event that asked the store - the Architect's sketch
    did not look them up, or had no caller to do it with.
    Each `reused` decision on an unwritten in-scope surface is checked against the store
    (`scope_evidence.check_reused`) through `caller`; one `design_gate`/`reused_lookup` event when
    there is such a decision. Returns `surface -> why` for the ones the store does not bear out:
    the surface is reported open, never refused. Without a caller the checks read `not_looked_up`
    and the decisions stand."""
    earlier = reused_lookup(read_trace(ledger))
    # A sketch that could not reach the store is looked up here when the gate can.
    if earlier is not None and (earlier.get("lookup") == LOOKUP_STORE or caller is None):
        return {}
    lookup = StoreLookup(caller) if caller is not None else None
    judged = judge_design(ledger.get(SCOPE_KEY), design, start_repo, lookup)
    checks = reused_checks(judged)
    if checks:
        append_trace(ledger, reused_lookup_event("design_gate", checks, lookup))
    return {s.surface: s.detail for s in judged if s.check is not None and not s.check.passes}


def _run_space_ids(
    corpus: Collection[str] | None,
    repositories: RepositoriesCaller | None,
    caller: Any,
    resolved: Any = None,
) -> tuple[list[str], list[str], str | None]:
    """`(space ids, unmatched corpus names, listing error)` for one gate: the listing is
    read once, and only when it can be used - a corpus is known and the caller takes the ids.

    The ids the run already resolved (`run_spaces.resolve_run_spaces`, the
    ledger's record) are used as they are and the listing is not read again; a run without them
    (no record, or one that holds no id) resolves here."""
    if not corpus or not getattr(caller, "accepts_space_ids", False):
        return [], [], None
    known = run_space_ids(resolved)
    if known:
        unmatched = resolved.get("unmatched") if isinstance(resolved, Mapping) else None
        return known, [str(n) for n in unmatched or []], None
    if repositories is None:
        return [], [], None
    try:
        listed = list(repositories())
    except Exception as exc:  # noqa: BLE001 - a listing that fails leaves the lookup unfiltered
        return [], [], f"{type(exc).__name__}: {exc}"
    ids, unmatched = corpus_space_ids(corpus, listed)
    return ids, unmatched, None


def _single_surface_finding(
    design: Design, scope_stash: Any, consumers: Mapping[str, Any], workspace: str | None = None
) -> str | None:
    # The surfaces as the workspace reads them - two directories of the start
    # repository of a members root are one surface.
    surfaces = sorted(workspace_design_surfaces(design, workspace, scope_stash))
    if len(surfaces) != 1:
        return None
    [surface] = surfaces
    others = {s: terms for s, terms in term_surfaces(scope_stash).items() if s != surface}
    consumer_surfaces = sorted(s for s in consumers if s != surface)
    if not others and not consumer_surfaces:
        return None
    parts = [f"every story sits on {surface}"]
    if others:
        clauses = []
        for other, terms in sorted(others.items()):
            words = []
            for t in terms:
                resolution = str(t.get("resolution", ""))
                quote = str(t.get("assumption") or t.get("reason") or "").strip()
                words.append(
                    f"{resolution} by {t.get('requirement', '?')} '{t.get('term', '')}'"
                    + (f' — "{quote}"' if quote else "")
                )
            clauses.append(f"{other} ({'; '.join(words)})")
        parts.append("the Business Agent's terms name " + ", ".join(clauses))
    if consumer_surfaces:
        parts.append("the emitted identifiers reach " + ", ".join(consumer_surfaces))
    return (
        "; ".join(parts)
        + ": a single-surface design is a declared choice — the Overview says why, or it is the quiet "
        "narrowing"
    )


def build_design_gate(
    ledger: RunLedger,
    *,
    search_caller: SearchCaller | None = None,
    repositories: RepositoriesCaller | None = None,
    emits_lookup_max: int = DEFAULT_EMITS_LOOKUP_MAX,
    emits_lookup_design_max: int = DEFAULT_EMITS_LOOKUP_DESIGN_MAX,
    settings: Settings | None = None,
    blast_caller: BlastCaller | None = None,
) -> FunctionNode:
    """The gate. `blast_caller` is the `space_blast_radius` caller the pre-fetch
    ran through (`space_blast_radius.caller_for`); with it the gate fetches the pages of a seed the
    pre-fetch's cap cut and a story writes. `search_caller` is the `search_code` caller the
    consumers-by-name lookup runs through — `grounding.consumers.search_caller_for` over the
    Architect's tools, wired by `graph.build_graph`; `None` records the lookup as skipped.
    `emits_lookup_max` bounds it. `repositories` is the store's `list_repositories` caller the
    lookup resolves the run's space ids with; `None` keeps the lookup unfiltered.
    `settings` carries the shape thresholds and the longest wait inside a request; `None` takes the
    defaults."""

    def gate(task: str, invocation_state: dict[str, Any]) -> Any:
        try:
            design = parse_design(task)
            # Before deferral, and on the design as the architect wrote it: deferral never adds or
            # removes a story, so coverage is judged on what the architect actually produced.
            validate_traceability(design, list(ledger["requirement_ids"]))
            buildable, review_time = defer_review_time_items(design)
        except ValueError as exc:
            # The refusal is returned, not raised: the halt is a decision the graph makes — a
            # named reason, an artifact trail, and an `escalate` node that runs. pydantic's
            # `ValidationError` is a `ValueError`, so this covers "no Design found" and "Design
            # does not validate" alike.
            detail = _rejection_detail(exc)
            append_trace(
                ledger,
                # `phase` is deliberately not "exit": the exit event below is the one the run
                # report joins its traceability rows on, and a refusal has no stories to offer it.
                {
                    "node": "design_gate",
                    "phase": "rejected",
                    HALT_REASON_KEY: DESIGN_REJECTED,
                    "why": detail,
                },
            )
            return {HALT_REASON_KEY: DESIGN_REJECTED, "detail": detail}

        # Outside the try, and not by oversight: a failed artifact write is a broken run directory,
        # not a design this gate can refuse, so it belongs to `cli._drive_or_halt`.
        #
        # `design.md` is the architect's design as written and is never rewritten — the deferred
        # verifications belong in it, and it is what a human is handed. `design.json` is the
        # structured design the Developer receives, so it records the *buildable* test plans: an
        # artifact describing a design no developer was given would be a claim, not a record.
        write_artifact(ledger, "design.json", buildable.model_dump_json(indent=2))
        # Both roots: the run's own record, and the execution artifacts directory the customer is
        # handed. `write_spec_artifact` owns that pairing so no gate has to know the second path.
        # Rendered from the fields of the *original* design, so every test-plan item the
        # architect wrote — deferred or not — is stated in the document; the architect's `markdown`
        # is its Overview. `render_design` never raises on a validated design.
        write_spec_artifact(ledger, "design.md", render_design(design))
        ledger["story_ids"] = [s.id for s in design.stories]
        # The delivery contract, beside the story ids it orders. On the design as
        # the architect wrote it, like `story_ids` and the traceability check above: deferral trims a
        # test plan and never a story or a dependency, so `buildable` would give the same schedule, and
        # the original is the one a reader of `design.md` can check the order against. Written once,
        # here, and read back by `task_gate`, `run_report` and the harness — none recomputes it, so a
        # single Developer and a fan-out are handed the identical order. `delivery_schedule`
        # never raises: an undeclared dependency or a cycle is a `findings` entry, not a refusal.
        schedule = delivery_schedule(design)
        # What the design left out (`nodes/left_out.py`): an unanswered
        # research question, said beside what the layering could not decide - so `delivery.md` and the
        # design backlog carry it to the Developer. Findings, never a refusal; a fault in the reading
        # costs the findings and nothing else.
        try:
            # The in-scope surfaces neither written nor decided, for `scope_open_unasked`.
            left_out_repo = multirepo_start_repository(str(ledger.get("workspace") or ""))
            still_open = open_surfaces(ledger.get(SCOPE_KEY), design, left_out_repo)
            # A design whose `reused` decisions no sketch looked up (the unsegmented
            # Architect) is looked up here, through the caller the consumers lookup uses.
            unsupported = _reused_looked_up(ledger, design, left_out_repo, search_caller)
            # With the stash, the surfaces left open come first (`scope_open`).
            left_out = left_out_findings(
                ledger,
                design,
                read_trace(ledger),
                still_open,
                stash=ledger.get(SCOPE_KEY),
                start_repo=left_out_repo,
                unsupported=unsupported,
            )
            unanswered = unanswered_research(ledger, read_trace(ledger))
        except Exception:  # noqa: BLE001 - reported findings must never cost a paid design
            left_out, unanswered = [], []
        if unanswered:
            ledger[UNANSWERED_KEY] = unanswered
        # What the one look at the finished design left open, and its `not needed` answers.
        reach_asked = reach_reask_findings(read_trace(ledger))
        ledger[LEFT_OUT_KEY] = [f.as_dict() for f in [*left_out, *reach_asked]]
        if left_out or reach_asked:
            # An open in-scope surface is the page's first finding, not one among dozens.
            schedule = replace(
                schedule,
                findings=reach_open_first(open_first(schedule.findings, left_out), reach_asked),
            )
            left_out = [*left_out, *reach_asked]
        # Callers of new entry points, the failure between two writes, a wait held inside a request
        # and the producers no story writes (`nodes/design_checks.py`): after everything the schedule already holds, and left
        # standing - never a refusal.
        checks = design_check_findings(
            design,
            stashed_requirements(ledger),
            settings.held_request_seconds if settings is not None else None,
        )
        if checks:
            schedule = replace(schedule, findings=[*schedule.findings, *delivery_sentences(checks)])
        for check in checks:
            note_standing(ledger, "design_gate", check.kind, check.text)
        ledger[DELIVERY_KEY] = schedule.as_dict()
        # The dependency backing, beside the schedule it reads: which declared
        # edges the design's own record backs (shared files, a named path, an introduced identifier)
        # and what each unbacked edge costs in waves. `dependency_backing` never raises and never
        # refuses - the schedule above is unchanged, an unbacked edge is still honoured.
        backing = dependency_backing(design, schedule)
        ledger[DEPENDENCIES_KEY] = backing.as_dict()
        # The design backlog, right after the schedule it
        # is a view of: `DESIGN_BACKLOG.md`, one `design_tasks/<id>.md` per story, and the structured
        # backlog under `ledger[DESIGN_BACKLOG_KEY]`. On `design` as the architect wrote it, like the
        # schedule. Never a refusal: a rendering failure is a finding on the backlog (see the helper),
        # and only the writes can raise — on `design.json`'s terms, stated above the `try`.
        backlog = _record_design_backlog(
            ledger, design, schedule, dependencies=dependencies_line(backing)
        )
        ledger["review_time_verifications"] = review_time
        # Recorded, never fatal: whether the architect grounded its design in Lorekeeper guidance is
        # a finding about the run, not a reason to refuse a design that traces and is buildable.
        guidance_findings = record_guidance(ledger, "architect_design", design.guidance)
        # Recorded beside it, and on the same terms: the architect's impact analysis is a fact about
        # the run for the report and a human, never a reason to refuse a design that validated - the
        # schema has already refused an untraced change or an impact no story repairs. The impacts are
        # stashed for `task_gate`, which reports (never halts on) any the plan does not carry; see
        # `grounding.blast_radius`.
        blast_radius_findings = record_blast_radius(ledger, "architect_design", design.blast_radius)
        ledger[DESIGN_IMPACTS_KEY] = [impact.model_dump() for impact in design.blast_radius.impacts]
        # The scope cross-check: the design's surfaces against the terms `req_gate` stashed — an
        # excluded surface a story reaches, an in-scope surface no story names. One event,
        # findings only, and none at all on a run whose requirements carried no term.
        scope_stash = ledger.get(SCOPE_KEY)
        in_scope = in_scope_surfaces(scope_stash)
        # On a members root an unprefixed write path is the start repository's.
        start_repo = multirepo_start_repository(str(ledger.get("workspace") or ""))
        if isinstance(scope_stash, dict) and scope_stash.get("terms"):
            append_trace(
                ledger,
                scope_event(
                    "design_gate",
                    surfaces=sorted(
                        design_surfaces(design, start_repo, set(term_surfaces(scope_stash)))
                    ),
                    in_scope=in_scope,
                    # The Architect's decisions counted, `reused` among them.
                    decisions=decision_counts(design.scope_decisions),
                    findings=design_scope_findings(scope_stash, design, start_repo),
                ),
            )
        # The Architect's decision on every exclusion the Business Agent assumed - stated beside
        # observed. None without one.
        assumed_event = assumed_exclusion_event(scope_stash, design, start_repo)
        if assumed_event is not None:
            append_trace(ledger, assumed_event)
        # Every in-scope surface the design only calls, with the Architect's stated decision.
        # None without one.
        unwritten = unwritten_event(scope_stash, design, start_repo)
        if unwritten is not None:
            # Whether the sketch was asked once about its scope: the ledger's flag, or its
            # round's event when the Architect ran in a container - the flag is set on the
            # ledger of the process that asked.
            unwritten["reasked"] = bool(ledger.get(SCOPE_DESIGN_REASKED_KEY, False)) or any(
                e.get("node") == "architect_design" and e.get("phase") == SCOPE_REASK_PHASE
                for e in read_trace(ledger)
            )
            # The surfaces still neither written nor decided, from the same list.
            unwritten["open"] = open_surfaces(scope_stash, design, start_repo)
            # The surfaces the one extra ask left without a story or a
            # component id (`scope_open`), beside the undecided ones above.
            undecided = set(unwritten["open"])
            unwritten["evidence_open"] = [
                f.text.split(" ", 1)[0]
                for f in left_out
                if f.kind == SCOPE_OPEN and f.text.split(" ", 1)[0] not in undecided
            ]
            append_trace(ledger, unwritten)
        # The evidence finding, on the same terms as the two records above: an integration point
        # whose `evidence` is not a Lorekeeper component id is reported, not refused. Provenance
        # reports; traceability halts. Named on `buildable`, which carries every
        # integration point the architect wrote (deferral trims test plans and nothing else), so the
        # list is about the design the Developer is handed. It rides the exit event for `run_report`.
        malformed_evidence = evidence_findings(buildable)
        # Consumers by name: the
        # identifiers the stories emit, looked up across the estate through the Architect's own client;
        # the page, one event under `node: blast_radius`, and the finding kinds on the exit event.
        # Findings only - a consumer the graph cannot show is a fact beside the blast radius, never a
        # reason to refuse a design that traces and is buildable, and never an order to touch it.
        consumers_findings = _consumers_lookup(
            ledger,
            design,
            search_caller,
            emits_lookup_max,
            in_scope,
            scope_stash,
            estate_source=settings.estate_source if settings is not None else None,
            design_cap=emits_lookup_design_max,
            estate_names_file=settings.estate_names_file if settings is not None else None,
            repositories=repositories,
        )
        # The reach check: the pre-fetched pages' affected services and the consumers lookup's
        # surfaces - the third
        # direction - against what the design names and what its summary dismisses. One `reach` event,
        # the record stashed for the page and the task gate; findings, never a refusal.
        reach_findings: list[str] = []
        if isinstance(ledger.get(PREFETCH_KEY), dict):
            # A seed the pre-fetch's cap cut and a story writes is fetched now,
            # through the same writer, so the record below reads its pages. At most the cut seeds.
            cut = ledger[PREFETCH_KEY].get("truncated_seeds") or []
            if cut and blast_caller is not None:
                known = set(term_surfaces(scope_stash)) | {surface_of(str(s)) for s in cut}
                late_fetch_written_seeds(
                    ledger, story_writes(design, start_repo, known), blast_caller
                )
            reach = reach_record(
                ledger.get(PREFETCH_KEY),
                # The start repository is named by its unprefixed write paths.
                workspace_design_surfaces(design, str(ledger.get("workspace") or ""), scope_stash),
                design.blast_radius.summary,
                design.blast_radius.changed,
                consumers=ledger.get(CONSUMERS_KEY),
                artifact="design",
            )
            append_trace(ledger, reach_event("architect_design", reach))
            stashed_reach = ledger.get(REACH_KEY)
            ledger[REACH_KEY] = {
                **(stashed_reach if isinstance(stashed_reach, dict) else {}),
                "architect_design": reach.as_dict(),
            }
            reach_findings = [f["kind"] for f in reach.findings]
        # The shared conventions' report, computed here so the exit event names
        # the finding kinds; the event and the stash are written after the overlap note (the exit event
        # stays the first `design_gate` event in the log).
        conventions = conventions_report(design)
        conventions_findings = [f.kind for f in conventions.findings]
        append_trace(
            ledger,
            {
                "node": "design_gate",
                "phase": "exit",
                "stories": {s.id: s.requirement_ids for s in design.stories},
                # Verbatim, so a human can see what was taken out of a story rather than
                # reconstructing it by diffing design.md against design.json.
                "review_time_verifications": review_time,
                "guidance_findings": guidance_findings,
                "blast_radius_findings": blast_radius_findings,
                "evidence_findings": malformed_evidence,
                "consumers_findings": consumers_findings,
                "reach_findings": reach_findings,
                "conventions_findings": conventions_findings,
            },
        )
        # The one delivery event: counts, not the lists — the lists are on the ledger and in
        # the payload, and a reader of the trace wants the shape of the schedule at a glance. Its
        # `phase` value is read by three consumers of the trace:
        # `terminal._joins` keeps `phase == "exit"` only (and reads `stories` as a map, where this
        # carries a count — the filter is load-bearing, not cosmetic), the provenance table keys on
        # `node == "guidance"`, and `recount_events` counts `model`/`tool` nodes only. After the exit
        # event, deliberately: the exit event stays the first `design_gate` event in the log, which is
        # how a reader finds the node's exit without filtering on phase.
        append_trace(
            ledger,
            {
                "node": "design_gate",
                "phase": "delivery",
                "stories": len(schedule.order),
                "waves": len(schedule.waves),
                "width": max((len(wave) for wave in schedule.waves), default=0),
                "findings": len(schedule.findings),
            },
        )
        # The one dependencies event, on the delivery event's terms and right after
        # it: the counts, the unbacked edges with their wave cost, and the width the schedule would have
        # without them. A reader of the trace sees what the edges cost beside the waves they made.
        append_trace(
            ledger,
            {
                "node": "design_gate",
                "phase": "dependencies",
                "edges": backing.declared,
                "backed": len(backing.backed),
                "unbacked": [
                    {"from": e.from_id, "to": e.to_id, "waves_cost": e.waves_cost}
                    for e in backing.unbacked
                ],
                "widest_without_unbacked": backing.widest_without_unbacked,
                "skipped": len(backing.skipped),
            },
        )
        # The one design-backlog event, on the delivery event's terms and right after
        # it: three counts — the rows, the rows `ready` offers now, the `P0` rows — and nothing the
        # ledger already holds. After the exit event for the same reason the delivery event is.
        append_trace(
            ledger,
            {
                "node": "design_gate",
                "phase": "design_backlog",
                "tasks": len(backlog.rows),
                "ready": len(ready(backlog)),
                "p0": sum(1 for row in backlog.rows if row.priority == "P0"),
            },
        )
        # The one evidence event: the count, on the delivery event's terms (the list is on the exit
        # event) and after it for the same reason. On every accept, so `0` says "checked, none" —
        # which an absent event could not.
        append_trace(
            ledger,
            {"node": "design_gate", "phase": "evidence", "findings": len(malformed_evidence)},
        )
        # The one `left_out` event, on the evidence event's terms: on every accept, the
        # count per kind, so `0` says "checked, none".
        append_trace(ledger, left_out_event(left_out))
        append_trace(ledger, design_checks_event(checks))
        # An Overview over the soft limit is a finding on the same terms as the delivery findings:
        # one event, after the exit event for the same reason the delivery event is,
        # and never a reason to refuse a design that traces and is buildable.
        note_overview_oversize(ledger, "design_gate", design.markdown)
        # The per-field budgets, on the
        # Overview finding's terms: one event after the exit event, and never a reason to refuse a
        # design that traces and is buildable. On `design` and not `buildable`, because the measurement
        # is of what the *architect wrote* — deferral removes test-plan items the architect is still the
        # author of, and the document a reader checks the paths against is rendered from `design`.
        note_verbosity(ledger, "design_gate", design)
        # The story-vs-notes overlap, on the verbosity
        # measurement's terms and right after it: one event on every accept, the report on the ledger
        # for `status.md`, never a reason to refuse. On `design` for the reason `note_verbosity` is.
        note_story_notes_overlap(ledger, design)
        # The shared conventions: one `conventions` event on every accept, the report stashed
        # for the task gate and `status.md`; findings, never a refusal.
        note_conventions(ledger, conventions)
        #: The design's shape: depth, P0 size; findings, never a refusal.
        note_shape(
            ledger,
            design,
            settings.shape_thresholds if settings is not None else ShapeThresholds(),
        )
        # **The design goes to the ledger and to pages; the payload is a note.**
        # `ledger[DESIGN_KEY]` is the *buildable* design as JSON — the dict
        # `design.json` holds, beside `ledger[DELIVERY_KEY]` and `ledger[DESIGN_BACKLOG_KEY]` — and is what
        # `dev_pool.DevPool` fans out over; `model_dump(mode="json")` so the ledger stays serialisable for
        # the graph checkpoint. The pages are the same design rendered once, for the Developer and its
        # children to `shared_read`; the stash and the pages cannot disagree because both are `buildable`.
        ledger[DESIGN_KEY] = buildable.model_dump(mode="json")
        files, page_findings, skipped = _shared_pages(ledger, buildable, schedule)
        # The one pages event, on the delivery event's terms and after the exit event for the same
        # reason: the count and the files, `skipped` only when a ledger without `shared` skipped them,
        # `findings` only when a page could not be rendered. `0` therefore says "wrote none" with the
        # reason beside it, which an absent event could not.
        pages_event: dict[str, Any] = {
            "node": "design_gate",
            "phase": PHASE_SHARED_PAGES,
            "count": len(files),
            "files": files,
        }
        if skipped is not None:
            pages_event["skipped"] = skipped
        if page_findings:
            pages_event["findings"] = page_findings
        append_trace(ledger, pages_event)
        # **This return value is the Developer's entire input**: a hand-off note — guidance for
        # the next agent and the index of the files, never their contents.
        #
        # The requirement text and the delivery contract reach the Developer through this payload's
        # file index rather than by a second edge into `developer`: two incoming edges would make
        # whether a design-rejected run still invokes the Developer depend on whether Strands fires
        # a node on *all* or *any* satisfied edge, on the run's most important safety path. The
        # contract is computed here and not by the Developer: one computation, one record — the same
        # `ledger[DELIVERY_KEY]` `task_gate` accounts against and `run_report` renders, and the
        # fan-out runs the very order a single Developer is handed. The requirement text is
        # `req_gate`'s pages, the design is the pages above and the ledger, the contract is
        # `delivery.md` and the ledger, and the payload names them; a ledger without the brief costs
        # the note nothing.
        #
        # `_halt_reason` recognises this payload by its first line (`HANDOFF_NOTE_HEADING`) and the
        # refusal by its `halt_reason` key, so the accept payload's shape is free of the routing: a
        # payload that is neither is still a refusal, the safe side.
        return _handoff_note(
            buildable,
            [str(rid) for rid in ledger.get("requirement_ids") or []],
            in_scope=in_scope,
            prefetch=ledger.get(PREFETCH_KEY),
            run_spaces=ledger.get(RUN_SPACES_KEY),
        )

    return FunctionNode(gate, name="design_gate")


def _halt_reason(state: Any) -> str | None:
    """This node's own `halt_reason`, or None if it accepted the design — and never raises.

    Same reason as `req_gate.gate_status`: `should_traverse` has no exception handling and neither do
    its callers, so an exception from here would end the run at `Status.FAILED` with no `escalate`,
    no `HALT.md` and no explanation.

    The accept payload is the hand-off **note** — markdown, no JSON in it — so it is recognised
    first, by its first line `HANDOFF_NOTE_HEADING` behind the `<node>: ` prefix `payload_of` renders
    (`_NOTE_AT_START`), before any decoding.

    Otherwise `extract_json_object` is called without a shape predicate on purpose. This node is
    deterministic, so a JSON payload is exactly one object — the refusal dict, or a three-key
    `{design, requirements, delivery}` wrapper, which routes as accepted — and the first decodable
    object at offset zero is therefore the payload itself. A predicate looking for `halt_reason`
    anywhere would instead keep scanning *into* the design's markdown, where a quoted JSON snippet
    could name the key and turn an accepted design into a refusal.

    A payload that is neither a note nor JSON is a refusal — the safe side.
    """
    try:
        payload = latest_payload(state, "design_gate")
        if _NOTE_AT_START.match(payload):
            return None
        data = extract_json_object(payload)
    # Blind on purpose: an unreadable payload is treated as a refusal, which is the safe side (the
    # run reaches `escalate` and a human) and is a backstop rather than a live path — a
    # deterministic node always emits valid JSON. `noqa` because the alternative is enumerating
    # the failures of a payload that by construction does not have any.
    except Exception:  # noqa: BLE001
        return DESIGN_REJECTED
    if data is None:
        return DESIGN_REJECTED
    reason = data.get(HALT_REASON_KEY)
    return None if reason is None else str(reason)


def design_ready(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    return _halt_reason(state) is None


def design_rejected(state: Any, *, invocation_state: dict[str, Any], **kwargs: Any) -> bool:
    """The exact negation of `design_ready`, written as one so the pair cannot drift.

    Two exits, exhaustive and mutually exclusive by construction: the gate can neither stall (some
    predicate is always true) nor fork (never both).
    """
    return not design_ready(state, invocation_state=invocation_state, **kwargs)

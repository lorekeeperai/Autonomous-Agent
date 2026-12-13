"""The per-story fan-out: the split, the check, the merge — and the dispatcher that drives them.

**Off by default, and off means absent.** `settings.fan_out_developers` decides at `build_graph` time
whether the `developer` node is `DevPool` or the single Developer `Agent`, so a run that did not ask
for a fan-out has no dispatcher in its graph rather than a dispatcher that declined to fan out.

Four entry points:

1. `partition_stories` — one concurrent wave of dependency-free stories, then a dependency-ordered tail.
2. `check_wave_disjoint` — whether the stories in that wave can be written without treading on each
   other, from the `UserStory.writes_under` declaration.
3. `merge_task_plans` — N per-story plans folded into the one plan `task_gate` expects.
4. `DevPool` / `build_dev_pool` — the graph node that calls the other three.

**The three pure functions stay pure and independently testable.** `DevPool` reimplements none of
them: it recovers the design from its own input, runs one `Agent` per story, and asks (3) for the one
plan `task_gate` expects. The fan-out buys per-story context isolation and per-story attribution.

**None of the three raises for a decision.** `escalate`'s only predecessors are gates — there is no
`developer -> escalate` edge — so a raise from a dispatcher node cannot become a named refusal: it
reaches `cli._drive_or_halt`'s broad `except` and lands as a generic `pipeline_error` halt naming
nothing. So the partition and the disjointness check return **verdicts**, and the dispatcher records
them. `merge_task_plans` raises only for a caller's own broken input, never for anything a model
produced.

**One recorded fact has a halt behind it: `task_gate` refuses a payload whose `FAN_OUT_COMPLETE` is
not `True`, with `terminal.PARTIAL_FAN_OUT`.** A `PARTITION_CYCLE` still assigns every story and a
`DISJOINT_OVERLAPPING` pair is never written at the same time, so neither loses a story and neither is
a partial fan-out.

**Scheduling is a `ready` loop.** The dispatcher builds a `nodes/design_backlog.DesignBacklog` from the
design and the delivery schedule — or takes the one `design_gate` recorded under
`ledger["design_backlog"]` — and at every step starts the stories `ready()` offers (not started, every
dependency `done`, the P0 gate) that do not overlap a **running** story's `writes_under`, until
`settings.max_concurrent_developers` children are in flight; a finishing child frees a slot for the
next. A story with no declared write set runs alone. `WAVE_LIMIT` is that setting's default and the cap
a `DevPool` built without `Settings` applies. The width read is `Settings.developer_concurrency` — the
validated cap under `docker`, **`None` under `agentcore`**, where no slot check runs: every ready,
disjoint, P0-gated story starts at once and `max_concurrent` carries the word `"unbounded"`
(`config.width_label`), never a number. In the record `wave` means "started in the first round" and
`tail` "started later". `partition_stories` and `check_wave_disjoint` are computed for the record's
verdicts and findings and do not decide who runs beside whom. A story whose dependency produced no
plan is never `done`, so its dependents are never ready — they get a `not run` outcome and the record
names them under `missing`, which `task_gate` refuses. A story the schedule could not order (a cycle,
a dependency the design does not declare) is still built rather than dropped: it is started once
nothing is ready and nothing is running, with a finding.

**The exit criterion is the gate.** A merged plan has to pass `nodes/task_gate.py` *unmodified*: every
requirement covered over the union, every cited story known, every task id unique, every `depends_on`
resolving, and the dependency graph acyclic. So most of what is below is the arithmetic that keeps a
downstream check satisfiable.

Two facts about the code downstream that the merge rules depend on:

1. **A duplicate task id crashes the gate rather than being refused.**
   `task_gate._check_task_order` builds `remaining = {task.id: set(task.depends_on) for task in tasks}`
   (collapsing duplicates, last `depends_on` winning) but peels over `order`, a *list* that keeps both
   — so `ready` names the id twice and the second `del remaining[tid]` raises **`KeyError`**, which
   the gate's own `ValueError` handler never sees. **Id uniqueness is therefore a hard postcondition
   of `merge_task_plans`.**

2. **Nothing downstream reports a path claimed by two slices.** `nodes/workspace.py` contains no
   duplicate detection, and on a plain run `runs/<id>/workspace/` is not a git checkout, so
   `prior_workspace` reports `known=False` and every history check stands down. The union therefore
   deduplicates and **the contradiction becomes a finding the merge returns**.

What the shape of real plans makes necessary:

- **Task ids are bare decimals** — `"1"`, `"2"`, and sub-tasks `"2.1"`, never `T1` — so *every* slice
  restarts at `"1"` and a naive concatenation collides on almost every id.
- **`depends_on` edges cross stories**, so a per-story slice is *not* a closed subgraph and
  cross-slice dependency resolution is required.
- **A task may cite no story at all**, so `story_ids` cannot be assumed present.
- **Story ids come in several spellings** (`S1`, `STORY-1`, `ST-1`, `S-001`), consistent within a run,
  so nothing here may assume a format — and `UserStory.id` is validated nowhere, has no uniqueness
  guarantee and no pattern.

See `merge_test_commands` for the rule that merges `test_command`.

**The disjointness check is scoped to the stories that run together.** Two stories of one design
commonly share a file or a directory when one depends on the other; stories that are ready at the same
time are the ones that must not, so `check_wave_disjoint` compares only those. A story that declares
no `writes_under` makes the check **decline** rather than refuse.

**A child is handed a story note.** The `design_gate` payload is a hand-off note, and the design it
accepted is on the ledger (`ledger["design"]`, `Design.model_validate`d here) and in pages under
`shared/`. The dispatcher takes the design from the ledger first and falls back to `_locate_payload`'s
JSON scan only for a recorded input without the stash. Each child's task is the node's input with the
JSON block replaced, in place, by `shared_pages.story_note`: its own story page, the pages of the
requirements it cites (a criterion-level citation resolved to its requirement), `delivery.md`,
`design/blast_radius.md`, `design/guidance.md`, and the instruction to `shared_read` them before
planning. With no JSON block — the note payload — the story note is appended as one more block after
the hand-off note. `record_slice_inputs` records the notes.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import json
import os
import posixpath
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple

from strands.multiagent.base import MultiAgentBase, MultiAgentResult

from autonomous_agent.activity import MAX_EVENT_BYTES, log_audit_event, truncate
from autonomous_agent.budget import budget_for, fanout_budget_s
from autonomous_agent.config import UNBOUNDED, Settings, width_label
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Impact,
    Implementation,
    Task,
    TaskPlan,
    Unfinished,
    UserStory,
    Verification,
    VerifiedRepair,
    resolve_requirement_id,
)
from autonomous_agent.grounding.guidance import guidance_answer
from autonomous_agent.grounding.prefetch import PREFETCH_KEY, prefetch_lines, story_prefetch_lines
from autonomous_agent.grounding.run_spaces import RUN_SPACES_KEY, space_ids_lines
from autonomous_agent.guardrails.tool_breaker import withdrawn_sentence, withdrawn_tools
from autonomous_agent.handoffs import (
    DEVELOPER_PROMPT_FILE,
    SA_TO_DEV,
    record_node_input,
    record_slice_inputs,
)
from autonomous_agent.ledger import RunLedger, write_artifact
from autonomous_agent.nodes.base import NODE_SECTION_RE, node_result, usage_counts
from autonomous_agent.nodes.delivery import (
    DELIVERY_KEY,
    PARTIAL_PREFIX,
    DeliverySchedule,
    delivery_schedule,
)
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    DESIGN_BACKLOG_KEY,
    DONE,
    ERROR,
    HELD_CAP,
    HELD_P0_GATE_GLOBAL,
    HELD_WRITE_SET,
    NOT_BUILT,
    NOT_STARTED,
    STARTED,
    DesignBacklog,
    _nested,
    _prefixes,
    design_backlog,
    p0_hold_reasons,
    ready_with_reasons,
    render_design_backlog,
    render_design_task,
    set_status,
    settled,
    task_document,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY
from autonomous_agent.nodes.integration import PARTIAL_KEY
from autonomous_agent.nodes.render import is_selection, repositories_of
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY, stashed_requirements
from autonomous_agent.nodes.scope import SCOPE_KEY, workspace_design_surfaces
from autonomous_agent.nodes.segments import PLAN_SEGMENTS, author_in_segments
from autonomous_agent.nodes.shared_pages import SHARED_PATHS, story_note
from autonomous_agent.nodes.test_preflight import (
    BASELINE_KEY,
    BLOCK_HEADING,
    BLOCK_MAX_TESTS,
    BLOCK_WHERE,
    BUILD_RECIPE_KEY,
    DEVELOPER_RULE,
    PREFLIGHT_MARK,
    Baseline,
    classes_under_test,
    own_file_of,
    recipe_block,
)
from autonomous_agent.shape import SHAPE, shape_report
from autonomous_agent.standing import PATH_CLAIMED_TWICE, note_standing

#: What separates a story id from the task id it owns: `S1/1`, `STORY-1/2.1`, `S-001/7`.
#:
#: `/` rather than `.` or `-`, because of the shapes ids take. Real task ids are
#: dotted decimals (`2.1`) and real story ids carry hyphens (`STORY-1`, `S-001`), so either of those
#: separators would produce a merged id indistinguishable from an id a model could have written —
#: `S1.1` reads as either "story S1, task 1" or "sub-task 1 of task S1". No id of either kind observed
#: on disk contains `/`, and nothing downstream treats a task id as a path: it is a dict key in
#: `_check_task_order`, a `depends_on` entry, a cell in the traceability matrix and an entry in
#: `ledger["task_ids"]`.
ID_SEPARATOR = "/"

#: Appended when prefixing alone does not make an id unique — which needs two tasks in **one** slice
#: sharing an id, i.e. that slice's own defect. `~2`, `~3`, … Deliberately a character no observed id
#: uses, so a reader can tell a machine-disambiguated id from an authored one, on the same reasoning as
#: `activity.REDACTED`'s guillemets.
ID_DISAMBIGUATOR = "~"

#: A heading line outside a fenced block, for `demote_headings`. Up to five `#` because six is
#: markdown's maximum and a sixth-level heading has nowhere to go.
_HEADING = re.compile(r"^(#{1,5})(\s)")

#: A fence opener or closer. Both spellings, because a model writes either, and the *length* is not
#: tracked: this only has to know whether it is inside a block, and a nested fence is not a shape any
#: artifact on disk contains.
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")


#: The verdict when a peel could not order every story, and the reason it is a *value* rather than an
#: exception. `partition_stories` runs on a design that has **already passed `design_gate`**, and there is
#: no `developer -> escalate` edge — `escalate`'s only three predecessors are gates — so a raise from a
#: dispatcher node cannot become a named refusal at all: it reaches `cli._drive_or_halt`'s broad `except`
#: and lands as a generic `pipeline_error` halt with no reason naming what happened. So it is recorded
#: instead, in the payload, the ledger and the trace.
#:
#: **No halt is derived from this verdict.** `task_gate` refuses a fan-out that did not deliver a story;
#: a cycle loses none — `unordered` members are appended to `tail` rather than withheld, so every story
#: is still assigned and still written. What a cycle costs is an arbitrary order among its members,
#: which is a finding.
PARTITION_ORDERED = "ordered"
PARTITION_CYCLE = "cycle"


class StoryPartition(NamedTuple):
    """Which stories a fan-out could write concurrently, and the order for the rest.

    **`wave + tail` is a permutation of the distinct story ids, always** — that is the property the
    dispatcher depends on, because it has to assign *every* story and `merge_task_plans` reports any it
    was not handed a plan for. Nothing here drops a story: a dependency that cannot be honoured is
    dropped, never the story that declared it.
    """

    #: Dependency-free stories, in the design's own order. What one `asyncio.gather` would cover.
    wave: list[str]
    #: Everything else, in dependency order, with any story a cycle left unorderable at the end.
    tail: list[str]
    #: The full peel. `levels[0]` is `wave`; later entries are what became ready as it proceeded: the
    #: number of levels is the depth of the critical path.
    levels: list[list[str]]
    #: Stories the peel could not place, because each waits on another that waits on it. In design order.
    #: They are appended to `tail` rather than withheld — see `PARTITION_CYCLE`.
    unordered: list[str]
    #: `ordered`, or `cycle` when `unordered` is non-empty.
    verdict: str
    #: Dropped dependencies, duplicate ids and cycle members, human-readable. Recorded, never fatal.
    findings: list[str]


def partition_stories(stories: Sequence[Any]) -> StoryPartition:
    """Split stories into one concurrent wave and a dependency-ordered tail. **Never raises.**

    Kahn-style peeling, the same algorithm `task_gate._check_task_order` uses for *tasks*. That
    function validates and returns `None`, raising `TaskTraceError` on a cycle; here the levels are the
    entire output and a cycle must not raise. A level is not chunked by a maximum width.

    **Every pathology is repaired in band and recorded, because `UserStory.depends_on` is validated
    nowhere**: no format, no uniqueness on `UserStory.id`, no cross-story check in `design_gate`, and
    the `Design` model has no model validator — so a design that reached this point may declare a
    dependency on a story that does not exist, on itself, or in a cycle. The order only decides which
    story is built first, so an arbitrary order for a cycle's members is survivable where losing the
    run is not.

    - a dependency naming a story this design does not contain is **dropped**;
    - a dependency on the story itself is **dropped** — it is a one-cycle that means nothing, and
      keeping it would strand an otherwise orderable story in `unordered`;
    - a **duplicate story id** yields one entry, because a fan-out assigns per id and
      `merge_task_plans` refuses an assignment naming one twice. The extra story is unassignable and
      that is the finding;
    - a genuine **cycle** leaves its members in `unordered`, appended to `tail` in design order.

    `Sequence[Any]` rather than `Sequence[UserStory]`: this reads `.id` and `.depends_on` and nothing
    else, so a caller with any story-shaped object can use it; every attribute read below is guarded.
    """
    findings: list[str] = []
    order, depends = _story_graph(stories, findings)
    levels: list[list[str]] = []
    placed: set[str] = set()
    remaining = dict(depends)
    while remaining:
        ready = [sid for sid in order if sid in remaining and remaining[sid] <= placed]
        if not ready:
            break
        for sid in ready:
            del remaining[sid]
        placed |= set(ready)
        levels.append(ready)
    unordered = [sid for sid in order if sid in remaining]
    if unordered:
        findings.append(
            f"{len(unordered)} stories wait on each other and could not be ordered "
            f"({', '.join(unordered)}); they are appended in the order the design lists them"
        )
    wave = levels[0] if levels else []
    tail = [sid for level in levels[1:] for sid in level] + unordered
    return StoryPartition(
        wave=wave,
        tail=tail,
        levels=levels,
        unordered=unordered,
        verdict=PARTITION_CYCLE if unordered else PARTITION_ORDERED,
        findings=findings,
    )


def _story_graph(
    stories: Sequence[Any], findings: list[str]
) -> tuple[list[str], dict[str, set[str]]]:
    """`([story id, in design order], {story id: the dependencies it can actually have})`.

    One pass to learn the id set, a second to resolve dependencies against it — because a dependency may
    name a story declared later, which is legitimate and which a single pass would call dangling.
    """
    order: list[str] = []
    for story in stories:
        sid = str(getattr(story, "id", "") or "")
        if not sid:
            findings.append("a story declares no id and cannot be assigned; it is left out")
            continue
        if sid in order:
            findings.append(
                f"story id {sid!r} is declared more than once; a fan-out assigns per story id, so the "
                f"later story is unassignable and is left out"
            )
            continue
        order.append(sid)

    known = set(order)
    depends: dict[str, set[str]] = {}
    seen: set[str] = set()
    for story in stories:
        sid = str(getattr(story, "id", "") or "")
        if sid not in known or sid in seen:
            continue
        seen.add(sid)
        mine: set[str] = set()
        for raw in getattr(story, "depends_on", None) or []:
            dep = str(raw)
            if dep == sid:
                findings.append(f"story {sid} depends on itself; the dependency is dropped")
            elif dep not in known:
                findings.append(
                    f"story {sid} depends on {dep!r}, which this design does not contain; the "
                    f"dependency is dropped"
                )
            else:
                mine.add(dep)
        depends[sid] = mine
    return order, depends


#: The three verdicts of the write-disjointness check, and each is a *value* for `PARTITION_ORDERED`'s
#: reason: a dispatcher cannot raise a named refusal.
#:
#: **`DISJOINT_OVERLAPPING` does not halt the run.** Two stories claiming one path are a hazard only
#: when something writes both *at once*: `_held_by` keeps a ready story waiting while a running story's
#: write set overlaps its own, and it starts the moment that story is done, beside whatever else is
#: disjoint. No story is lost, so this is not the partial fan-out `terminal.PARTIAL_FAN_OUT` names. The
#: verdict and every overlap are still recorded.
#:
#: `DISJOINT_UNDECLARED`: a story may declare no `writes_under`, and refusing it would make the fan-out
#: unreachable rather than safe; declining is the "the check could not look" outcome, and it keeps
#: "nothing overlapped" distinguishable from "nothing was examined".
DISJOINT_CHECKED = "checked"
DISJOINT_OVERLAPPING = "overlapping"
DISJOINT_UNDECLARED = "undeclared"


class Disjointness(NamedTuple):
    """Whether the stories a fan-out would write **at the same time** can be written independently."""

    #: One of the three `DISJOINT_*` values.
    verdict: str
    #: `[(story a, story b, the path they both claim)]`, in wave order. Empty unless `overlapping`.
    overlaps: list[tuple[str, str, str]]
    #: Wave stories that declared nothing, so nothing about them was checked. In wave order.
    undeclared: list[str]
    #: Human-readable, in the order found. Recorded, never fatal.
    findings: list[str]


def check_wave_disjoint(wave: Sequence[str], declared: Mapping[str, Sequence[str]]) -> Disjointness:
    """Refuse two concurrently-written stories that claim overlapping paths. **Never raises.**

    **Scoped to the wave.** Two stories that share a file are only a hazard when something writes both
    at once; stories that run one after another may share a path, and commonly do when one depends on
    the other.

    **File granularity, not directory.** Two *distinct new test files* landing in one package directory
    are not a conflict.

    **Comparison is segment-wise, never `startswith`.** `'src/ab'.startswith('src/a')` is `True` and
    wrong; `PurePosixPath('src/ab').is_relative_to('src/a')` is `False` and right. `PurePosixPath`
    collapses `./` and a trailing slash, which is why a declared `a/b` and `a/b/` are one thing.
    """
    findings: list[str] = []
    prefixes: dict[str, list[PurePosixPath]] = {}
    undeclared: list[str] = []
    for story in wave:
        cleaned = _prefixes(story, declared.get(story) or (), findings)
        if cleaned:
            prefixes[story] = cleaned
        else:
            undeclared.append(story)

    overlaps: list[tuple[str, str, str]] = []
    checked = [story for story in wave if story in prefixes]
    for index, first in enumerate(checked):
        for second in checked[index + 1 :]:
            for one in prefixes[first]:
                for other in prefixes[second]:
                    if _nested(one, other):
                        shared = one if len(one.parts) >= len(other.parts) else other
                        overlaps.append((first, second, shared.as_posix()))
    if overlaps:
        findings += [
            f"stories {first} and {second} would be written at the same time and both claim "
            f"{path!r}; concurrent writes to one path lose each other's edits and no gate sees it"
            for first, second, path in overlaps
        ]
    if undeclared:
        findings.append(
            f"{len(undeclared)} of the {len(wave)} stories in the wave declared no paths "
            f"({', '.join(undeclared)}), so nothing was established about {'it' if len(undeclared) == 1 else 'them'}"
        )
    return Disjointness(
        verdict=(
            DISJOINT_OVERLAPPING
            if overlaps
            else DISJOINT_UNDECLARED if undeclared else DISJOINT_CHECKED
        ),
        overlaps=overlaps,
        undeclared=undeclared,
        findings=findings,
    )


class MergedPlan(NamedTuple):
    """One merged plan, plus everything a caller has to record about how it was made.

    `.plan` is the merged `TaskPlan`. A bare `TaskPlan` cannot carry the other things a dispatcher
    needs — the per-slice `test_command`s the merge rule requires be recorded, the stories that were
    assigned and produced nothing, and the repairs made in band. Returning them here keeps the merge
    pure and keeps the caller from re-deriving any of it.
    """

    #: The merged plan. Fully validated: constructing it ran `TaskPlan._coherent`.
    plan: TaskPlan
    #: `{story id: {original task id: merged task id}}`, so a caller can trace a merged id back.
    id_map: dict[str, dict[str, str]]
    #: Each slice's own `test_command`, in assignment order, deduplicated — the record the merge rule
    #: requires. Empty when no slice attached an implementation.
    test_commands: list[str]
    #: Assigned stories that produced no plan. **A report: the merge has no opinion about whether it
    #: halts a run.** `DevPool` folds it into the record's `FAN_OUT_COMPLETE` and `task_gate` refuses on
    #: that with `terminal.PARTIAL_FAN_OUT`.
    missing: list[str]
    #: What was repaired or dropped in band, human-readable, in the order it was found. Empty is the
    #: ordinary case. Recorded, never fatal.
    findings: list[str]
    #: Each present story's own `verification`, dumped: what that child built and tested itself. The
    #: merged plan carries the aggregate (`_merge_verification`); this keeps the per-story account for
    #: the fan-out record, the backlog rows, `tasks.md` and `status.md`.
    verification: dict[str, dict[str, Any]]


def demote_headings(markdown: str) -> str:
    """Shift every ATX heading down one level, leaving fenced code blocks alone.

    Each slice's `markdown` is a whole document with its own `# ` title. Concatenating N of them would
    produce a file with N titles, which reads as N documents rather than as the one deliverable
    `tasks.md` is. Demoting makes them sections.

    **Fence-aware.** A `#` at the start of a line inside a fenced block is a shell comment or a
    markdown example, not a heading, and plans do carry fenced blocks (```json``` for the dependency
    graph, ```mermaid``` for the flowchart).

    Sixth-level headings are left alone: markdown has no seventh, so there is nowhere to shift them to,
    and `#######` would render as literal text. Nothing else about the line is touched — not trailing
    `#`s, not indentation, not a setext heading (`===` underlining), which is not looked for.
    """
    out: list[str] = []
    in_fence = False
    for line in markdown.split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
            out.append(line)
            continue
        out.append(line if in_fence else _HEADING.sub(r"#\1\2", line))
    return "\n".join(out)


def merge_test_commands(commands: Sequence[str]) -> str:
    """Compose N slices' `test_command` into one.

    The rule: **deduplicate, then join with `&&`, wrapping each in a subshell — unless there is exactly
    one, which is passed through byte-for-byte.**

    `&&`: a merged plan's tests have all passed only if every slice's have. The subshell contains a
    leading `cd`: a plain `&&` chain leaves the second command running in the first's directory —
    `cd scratch/ts-config-service && mvn test && mvn -pl ts-station-service -am test` runs that `-pl`
    from inside `ts-config-service`.

    Nothing in Python runs the field — `task_gate` puts it in the payload — but the model that reads
    the payload may run the string, so a wrong string can reach a real invocation in a container.

    A value that is not a command at all — free prose — is wrapped like any other and fails loudly if
    anything runs it; nothing here tries to recognise prose.

    Deduplication keeps the common case clean: two slices of one run plausibly emit the same command.
    Order is first-seen, so the result is deterministic. `""` for no commands at all — the caller only
    asks when an implementation was attached.
    """
    unique = _first_seen(commands)
    if not unique:
        return ""
    if len(unique) == 1:
        return unique[0]
    return " && ".join(f"({command})" for command in unique)


def merge_task_plans(
    plans: Mapping[str, TaskPlan],
    assignment: Sequence[str],
) -> MergedPlan:
    """Merge one `TaskPlan` per story into the single plan `task_gate` expects.

    `assignment` is the ordered story ids a dispatcher handed out — order decides the order sections
    appear in the merged `markdown` and tasks in the merged list. `plans` maps a story id to the plan
    that came back; a story in `assignment` with no entry produced nothing and is reported in
    `MergedPlan.missing`.

    **Two things are refused rather than repaired**, and both are the caller's bug rather than a model's:

    - an `assignment` naming the same story twice, because then nothing establishes which plan belongs to
      which story and every rule below depends on knowing that. `UserStory.id` is validated nowhere and
      has no uniqueness guarantee, so this is reachable from real data;
    - an `assignment` from which no plan at all came back, because `TaskPlan.tasks` is `min_length=1` and
      there is no honest empty plan to return. A *partial* result is not refused **here**: that is the
      point of `missing`, and the halt is `task_gate`'s, from the record `DevPool` puts beside the plan.
      Both shapes reach a human under one reason — this refusal by leaving no `tasks` key for the gate
      to find, a partial merge by the record.

    **Everything else is repaired in band and recorded**: a fan-out that refuses on a dropped
    dependency is strictly worse than not fanning out at all.
    """
    _refuse_a_broken_assignment(plans, assignment)
    present = [story for story in assignment if story in plans]
    missing = [story for story in assignment if story not in plans]
    findings: list[str] = []
    if missing:
        findings.append(
            f"{len(missing)} assigned {_plural(len(missing), 'story', 'stories')} produced no plan: "
            + ", ".join(missing)
        )

    numbering = _renumber(plans, present, findings)
    tasks = _merge_tasks(plans, present, numbering, findings)
    implementation, commands = _merge_implementations(plans, present, findings)
    plan = TaskPlan(
        markdown=_merge_markdown(plans, present, missing),
        tasks=tasks,
        guidance=_merge_guidance(plans, present),
        blast_radius=_merge_blast_radius(plans, present, numbering),
        implementation=implementation,
        unfinished=_merge_unfinished(plans, present, tasks, implementation is not None, findings),
        deviations=[entry for story in present for entry in plans[story].deviations],
        verification=_merge_verification(plans, present),
    )
    # **A postcondition, not a check on the input.** Uniqueness is what stops `_check_task_order`
    # raising `KeyError` out of the gate — see the module docstring — so it is asserted on the way out
    # rather than trusted from the renumbering that produced it.
    _assert_ids_are_usable(plan.tasks)
    return MergedPlan(
        plan=plan,
        id_map=numbering.resolve,
        test_commands=commands,
        missing=missing,
        findings=findings,
        verification={
            story: plans[story].verification.model_dump(mode="json") for story in present
        },
    )


#: The directory whose children are an estate's clones (`<workspace>/scratch/<repo>/`), as
#: `nodes/diff._ESTATE_SCRATCH` spells it.
_SCRATCH = "scratch"
#: What separates a test id's file or class from the test's own name: `Class#method`,
#: `path/to/file#name`, `<repository>::<suite>::<name>`.
_TEST_ID_SEPARATORS = re.compile(r"#|::")


def tree_of(path: str) -> str:
    """The repository tree a write path lies in: `scratch/<repo>` for a clone of the estate,
    else the path's first directory - the start repository on a workspace of several, a module of a
    reactor on one; `""` for an empty path."""
    parts = [
        part for part in PurePosixPath(path.replace("\\", "/")).parts if part not in ("/", ".")
    ]
    if not parts:
        return ""
    if parts[0] == _SCRATCH and len(parts) > 1:
        return f"{_SCRATCH}/{parts[1]}"
    return parts[0]


def _claims(write: str, test_id: str) -> bool:
    """Whether a write-set entry names the file a failing test id is in: the id's file as written
    (`test/unit/a.test.js#name`, relative to its tree), its class as a path (`com.x.FooTest#m` ->
    `com/x/FooTest`), against the entry itself, the entry without its extension, or - for a directory
    entry - the files under it."""
    entry = write.replace("\\", "/").strip()
    directory = entry.endswith("/")
    entry = entry.strip("/")
    if not entry:
        return False
    tree = tree_of(entry)
    inside = entry[len(tree) :].strip("/")  # the entry as its own tree reads it
    stem = entry.rsplit(".", 1)[0] if "." in entry.rsplit("/", 1)[-1] else entry
    for token in _TEST_ID_SEPARATORS.split(test_id):
        token = token.strip().lstrip("./")
        if not token or " " in token:
            continue
        if directory:
            if inside and f"{token}/".startswith(f"{inside}/"):
                return True
            continue
        for form in (token, token.replace(".", "/")):
            if any(whole == form or whole.endswith(f"/{form}") for whole in (entry, stem)):
                return True
    return False


def mark_sibling_failures(
    verification: Mapping[str, Any], write_sets: Mapping[str, Sequence[str]]
) -> dict[str, Any]:
    """Each story's verification record with whose failures it saw: beside the
    child's own fields, `shared_tree_with` - the other stories of `write_sets` whose write set lies in
    a tree (`tree_of`) this story writes, in `write_sets`' order - and `sibling` - one
    `{"test", "story"}` per entry of `failing` whose file one of those stories writes and this story
    does not (`_claims`; the first such story). A child that shares a tree with stories still writing
    reports their failing tests as its own. Nothing the child reported is
    changed or removed - `failing` and `tests_failed` stay what it wrote, the story's own failures and
    those in nobody's files unmarked; a story that shared no tree carries neither key; a record that
    is not a mapping is carried as it is. A new mapping; the input is not changed.
    """
    trees = {story: {tree_of(path) for path in paths} - {""} for story, paths in write_sets.items()}
    out: dict[str, Any] = {}
    for story, record in verification.items():
        if not isinstance(record, Mapping):
            out[story] = record
            continue
        own = list(write_sets.get(story) or [])
        mates = [
            other
            for other in write_sets
            if other != story and trees.get(story, set()) & trees.get(other, set())
        ]
        sibling: list[dict[str, str]] = []
        for test in record.get("failing") or []:
            if any(_claims(path, str(test)) for path in own):
                continue
            owner = next(
                (
                    other
                    for other in mates
                    if any(_claims(path, str(test)) for path in write_sets[other])
                ),
                None,
            )
            if owner is not None:
                sibling.append({"test": str(test), "story": owner})
        # A story that shared no tree carries neither key: the trace line of a wide fan-out is capped
        # by bytes, and "absent" reads as "shared with nobody".
        out[story] = (
            {**record, "shared_tree_with": mates, "sibling": sibling} if mates else dict(record)
        )
    return out


def _written_repository(plan: TaskPlan) -> str:
    """The one repository a plan's implementation wrote in (`tree_of` of every path it lists), or
    `""` when it lists none or they lie in several."""
    impl = plan.implementation
    trees = {
        tree_of(str(path))
        for field in sorted(_PATH_FIELDS)
        for path in getattr(impl, field, None) or ()
    }
    return trees.pop() if len(trees) == 1 else ""


def suite_runs(plans: Mapping[str, TaskPlan], present: Sequence[str]) -> dict[str, list[str]]:
    """The stories whose test run stands for a repository, with the repositories each stands for,
    so that no repository is counted twice: `{story: [repository, ...]}`.

    A story's repositories are the ones its `verification.module_scope` names, else the one its
    implementation wrote in, else `""` - the workspace itself. Among the stories that ran any test,
    a whole-suite run goes before one marked a selection, then the run with the most tests, then
    the later story; a run is kept when none of its repositories is already stood for. Pure."""
    candidates: list[tuple[bool, int, int, str, list[str]]] = []
    for index, story in enumerate(present):
        record = plans[story].verification
        if record.tests_run <= 0:
            continue
        repositories = repositories_of(record.module_scope) or [_written_repository(plans[story])]
        candidates.append(
            (not is_selection(record.module_scope), record.tests_run, index, story, repositories)
        )
    kept: dict[str, list[str]] = {}
    covered: set[str] = set()
    for _, _, _, story, repositories in sorted(candidates, reverse=True):
        if covered.isdisjoint(repositories):
            kept[story] = repositories
            covered.update(repositories)
    return {story: kept[story] for story in present if story in kept}


def _merge_verification(plans: Mapping[str, TaskPlan], present: Sequence[str]) -> Verification:
    """The children's `verification` records as one: `built` is `None` when no child
    built, `False` when any reported a failed build, else `True`; `repaired` is a union by test, the
    first declaration kept. The test figures are never a sum of runs of one repository's suite:
    `tests_run`, `tests_failed` and `failing` come from the runs `suite_runs` keeps - one per
    repository - and `failing` from every record when no child ran a test. `module_scope` is the
    first-seen union, and a kept run that named no module adds the repository it wrote in. An
    aggregate, not a verdict - the gate and the integration pass are those."""
    records = [plans[story].verification for story in present]
    verdicts = [record.built for record in records if record.built is not None]
    built: bool | None = None if not verdicts else all(verdicts)
    repaired: dict[str, VerifiedRepair] = {}
    for record in records:
        for repair in record.repaired:
            repaired.setdefault(repair.test, repair)
    runs = suite_runs(plans, present)
    kept = [plans[story].verification for story in runs]
    unnamed = [
        repository
        for story, repositories in runs.items()
        if not plans[story].verification.module_scope
        for repository in repositories
    ]
    return Verification(
        built=built,
        tests_run=sum(record.tests_run for record in kept),
        tests_failed=sum(record.tests_failed for record in kept),
        failing=_first_seen(test for record in kept or records for test in record.failing),
        repaired=list(repaired.values()),
        module_scope=_first_seen(
            [module for record in records for module in record.module_scope] + unnamed
        ),
    )


# --- refusals -----------------------------------------------------------------------------------


def _refuse_a_broken_assignment(plans: Mapping[str, TaskPlan], assignment: Sequence[str]) -> None:
    if not assignment:
        raise ValueError("merging needs at least one assigned story; the assignment is empty")
    duplicates = _first_seen(story for story in assignment if _count(assignment, story) > 1)
    if duplicates:
        raise ValueError(
            "the assignment names a story more than once, so which plan belongs to which story is "
            f"not established: {', '.join(duplicates)}"
        )
    if not any(story in plans for story in assignment):
        raise ValueError(
            f"no plan came back for any of the {len(assignment)} assigned "
            f"{_plural(len(assignment), 'story', 'stories')}, and a TaskPlan needs at least one task"
        )


# --- ids, and the dependency rewrite that has to be atomic with them ----------------------------


class _Renumbering(NamedTuple):
    """The two views of the new ids, and they are **not** the same mapping.

    A per-task list is the only thing that can distinguish two tasks that share an id, because the id
    is what a map keys on: looking the new id up by original id would give both tasks of a duplicated
    id the *same* merged id.
    """

    #: `{story: [merged id, ...]}`, positionally parallel to that slice's own `tasks`. The authority on
    #: what each task is called.
    assigned: dict[str, list[str]]
    #: `{story: {original id: merged id of its FIRST occurrence}}`, for resolving `depends_on`. First
    #: rather than last because a dependency on a duplicated id cannot say which it meant, and the first
    #: is the one a reader of the plan encounters.
    resolve: dict[str, dict[str, str]]


def _renumber(
    plans: Mapping[str, TaskPlan], present: Sequence[str], findings: list[str]
) -> _Renumbering:
    """New ids for every task of every slice, built **before** anything is rewritten.

    Atomic with the `depends_on` rewrite in the sense that matters: every id exists before a single
    dependency is resolved, so a dependency can be looked up against ids that have all already been
    assigned. Renumbering one slice at a time would lose a cross-slice edge.

    A collision after prefixing needs two tasks in **one** slice sharing an id — the slice's own defect,
    which would crash `task_gate` with a `KeyError`. It is disambiguated rather than refused, and
    recorded.
    """
    taken: set[str] = set()
    assigned: dict[str, list[str]] = {}
    resolve: dict[str, dict[str, str]] = {}
    for story in present:
        mine: list[str] = []
        mapping: dict[str, str] = {}
        for task in plans[story].tasks:
            merged = f"{story}{ID_SEPARATOR}{task.id}"
            if merged in taken:
                merged = _next_free(merged, taken)
                findings.append(
                    f"story {story} used the task id {task.id!r} more than once; the later one is "
                    f"{merged!r} so the merged plan has no duplicate id"
                )
            taken.add(merged)
            mine.append(merged)
            # `setdefault`, so the *first* occurrence is what a `depends_on` naming this id resolves to.
            mapping.setdefault(task.id, merged)
        assigned[story] = mine
        resolve[story] = mapping
    return _Renumbering(assigned=assigned, resolve=resolve)


def _next_free(candidate: str, taken: set[str]) -> str:
    for suffix in range(2, len(taken) + 3):
        attempt = f"{candidate}{ID_DISAMBIGUATOR}{suffix}"
        if attempt not in taken:
            return attempt
    # Unreachable: the loop tries more suffixes than there are taken ids.
    raise ValueError(f"could not find a free task id for {candidate!r}")


def _resolve_dependency(
    dep: str, story: str, id_map: Mapping[str, Mapping[str, str]]
) -> tuple[str | None, str]:
    """One `depends_on` entry as a merged id, plus why not when it is `None`. Never raises.

    Three cases, in order, and the order is the rule:

    1. **The owning slice's own map wins.** A slice numbered its own tasks and its dependencies mean its
       own ids, so a local match is never ambiguous however many other slices reuse the number — and
       they all do, because ids restart at `"1"` in every slice.
    2. **Exactly one other slice has it** — a cross-slice dependency, resolved to that slice's merged
       id.
    3. **Several other slices have it, or none does** — dropped, with a reason. Guessing between
       equally-plausible slices would invent an ordering constraint nobody wrote, and a dependency on an
       id no slice holds is unresolvable by construction. Dropping loses an ordering claim; *keeping* it
       makes the merged plan fail `_check_task_order` and takes the whole run with it.
    """
    own = id_map.get(story) or {}
    if dep in own:
        return own[dep], ""
    elsewhere = [other for other, mapping in id_map.items() if other != story and dep in mapping]
    if len(elsewhere) == 1:
        return id_map[elsewhere[0]][dep], ""
    if elsewhere:
        return None, (
            f"task in story {story} depends on {dep!r}, which {len(elsewhere)} other stories also "
            f"use ({', '.join(sorted(elsewhere))}); the dependency is dropped rather than guessed"
        )
    return None, (
        f"task in story {story} depends on {dep!r}, which no slice of this run holds; the dependency "
        f"is dropped so the merged plan still resolves"
    )


# --- the tasks ----------------------------------------------------------------------------------


def _merge_tasks(
    plans: Mapping[str, TaskPlan],
    present: Sequence[str],
    numbering: _Renumbering,
    findings: list[str],
) -> list[Task]:
    """Every slice's tasks, renumbered, dependencies rewritten, `story_ids` led by the owning slice.

    **`story_ids` is the owning story first, then any other story it claimed that was actually
    assigned.** A model does write a task serving two stories, and replacing the claim with the owner
    alone would narrow coverage: `terminal._discharged` credits a requirement through a task's story,
    and reverse coverage over the union is what the merged plan has to satisfy. Widening cannot break
    the gate, which checks `story_ids ⊆ ledger["story_ids"]` in one direction only.

    A claim on a story that is **not** in the assignment is dropped with a finding: a child was handed
    one story and cannot have learned another's id legitimately, so the claim is unfounded — and
    `task_gate` would refuse an unknown story id outright, taking the whole run with it.

    The owning story is put **first** so a reader of the merged plan can see which slice wrote the task.

    `model_copy(update=...)` rather than reconstruction, so a field this function has no rule for is
    carried through untouched.
    """
    known_stories = set(numbering.resolve)
    merged: list[Task] = []
    for story in present:
        for index, task in enumerate(plans[story].tasks):
            deps: list[str] = []
            for dep in task.depends_on:
                resolved, why = _resolve_dependency(dep, story, numbering.resolve)
                if resolved is None:
                    findings.append(why)
                elif resolved not in deps:
                    deps.append(resolved)
            others = [sid for sid in task.story_ids if sid != story]
            unfounded = [sid for sid in others if sid not in known_stories]
            if unfounded:
                findings.append(
                    f"task {task.id!r} of story {story} claimed "
                    f"{', '.join(repr(sid) for sid in _first_seen(unfounded))}, which no slice of this "
                    f"run was assigned; the claim is dropped rather than refused"
                )
            merged.append(
                task.model_copy(
                    update={
                        # Positional, **not** a lookup by original id: two tasks of one slice that share
                        # an id must not come back with one merged id, which is what a map would give.
                        "id": numbering.assigned[story][index],
                        "depends_on": deps,
                        "story_ids": _first_seen(
                            [story, *(s for s in others if s in known_stories)]
                        ),
                    }
                )
            )
    return merged


def _assert_ids_are_usable(tasks: Sequence[Task]) -> None:
    """Every id distinct, and every dependency naming one that exists. Raises otherwise.

    The first half is the postcondition the module docstring is about. The second: `_check_task_order`
    reports an unknown dependency as a clean refusal, but a merge that produced one has a defect in
    *this* file and says so where it happened.
    """
    ids = [task.id for task in tasks]
    duplicates = _first_seen(tid for tid in ids if _count(ids, tid) > 1)
    if duplicates:
        raise ValueError(
            f"the merged plan has duplicate task ids, which crashes `task_gate._check_task_order` "
            f"with a KeyError rather than refusing: {', '.join(duplicates)}"
        )
    known = set(ids)
    for task in tasks:
        unknown = sorted(dep for dep in task.depends_on if dep not in known)
        if unknown:
            raise ValueError(
                f"merged task {task.id!r} depends on {', '.join(unknown)}, which the merged plan does "
                f"not contain"
            )


# --- the document -------------------------------------------------------------------------------


def _merge_markdown(
    plans: Mapping[str, TaskPlan], present: Sequence[str], missing: Sequence[str]
) -> str:
    """One `tasks.md` from N: a composed preamble, then each slice under its own heading.

    **Nothing parses this file**: every consumer of `tasks.md` tests existence or size only. So the
    layout is free: the preamble says the document was composed and that no role authored it as one
    document.

    Each slice's own document is included with its headings demoted one level so the merged file has a
    single title (see `demote_headings`), and nothing else about it is altered. A story that produced no
    plan gets a line saying so rather than being omitted.
    """
    assigned = ", ".join(f"`{story}`" for story in present)
    lines = [
        (
            "# Implementation Plan — merged from "
            f"{len(present)} per-story {_plural(len(present), 'plan', 'plans')}"
        ),
        "",
        (
            "**This document was composed by the pipeline, not authored.** Each section below is one "
            "story's own plan, written by its own Developer agent against that story alone, with its "
            "heading levels shifted down one so this file has a single title. Nothing else in them "
            "was changed. No agent saw the whole of this document, and no agent wrote this preamble."
        ),
        "",
        f"Stories in this plan, in the order they were assigned: {assigned}.",
        "",
    ]
    if missing:
        absent = ", ".join(f"`{story}`" for story in missing)
        lines += [
            (
                f"**{len(missing)} assigned "
                f"{_plural(len(missing), 'story has', 'stories have')} no section below**, because no "
                f"plan came back for {'it' if len(missing) == 1 else 'them'}: {absent}. This document "
                f"is therefore not a plan for the whole design."
            ),
            "",
        ]
    for story in present:
        lines += [
            f"## Story `{story}`",
            "",
            demote_headings(plans[story].markdown).strip("\n"),
            "",
        ]
    return "\n".join(lines)


# --- guidance and the implementation ------------------------------------------------------------


def _merge_guidance(plans: Mapping[str, TaskPlan], present: Sequence[str]) -> GuidanceRecord:
    """One `GuidanceRecord` from N, and `GuidanceRecord._coherent` is what constrains it.

    That validator raises two ways — a fallback naming no file, and a non-fallback citing no source —
    and both are satisfied by construction, which is why this function has no error path. Every input
    record already passed the same validator: so a slice with `fallback_used` true already named a file
    (the union of those files is non-empty), and a slice with it false already cited a source (the union
    of sources is non-empty). If *any* slice fell back the merged record says so, because "some of this
    run's guidance came from the steering file" is the finding, and reporting the majority would hide
    it.

    `queries` and `sources` go through `_union`, not `_first_seen`: `_first_seen` drops empty strings,
    and `min_length` constrains a *list* rather than the strings in it — so a slice whose `queries` is
    `[""]` is valid input that `_first_seen` would reduce to `[]`, an invalid merged record. `_union`
    falls back to an order-preserving dedupe that keeps the empties, so the merged list can only be
    empty if every child's list was, which their own validators forbid.

    `fallback_file` names the first faller's file. The summary is composed rather than concatenated: N
    summaries run together read as one role's account of a search it did not do. When every story
    fell back to the same file the summary is one sentence naming the file and the stories.
    """
    records = [plans[story].guidance for story in present]
    fell_back = [record for record in records if record.fallback_used]
    files = _first_seen(record.fallback_file or "" for record in fell_back)
    return GuidanceRecord(
        queries=_union(query for record in records for query in record.queries),
        sources=_union(source for record in records for source in record.sources),
        fallback_used=bool(fell_back),
        fallback_file=files[0] if files else None,
        summary=_guidance_summary(present, records, len(fell_back), files),
    )


def _guidance_summary(
    present: Sequence[str],
    records: Sequence[GuidanceRecord],
    fell_back: int,
    fallback_files: Sequence[str] = (),
) -> str:
    grounded = len(records) - fell_back
    if not grounded and len(records) > 1 and len(fallback_files) == 1:
        stories = ", ".join(f"`{story}`" for story in present)
        return (
            f"All {len(records)} of this run's per-story plans fell back to the steering file "
            f"`{fallback_files[0]}`: {stories}. "
            "Composed by the pipeline from each story's own record."
        )
    if not fell_back:
        head = f"All {len(records)} of this run's per-story plans were grounded in Lorekeeper."
    elif not grounded:
        head = f"All {len(records)} of this run's per-story plans fell back to the steering file."
    else:
        head = (
            f"{grounded} of this run's {len(records)} per-story plans were grounded in Lorekeeper and "
            f"{fell_back} fell back to the steering file."
        )
    per_story = " ".join(
        f"`{story}`: {record.summary.strip()}"
        for story, record in zip(present, records, strict=True)
    )
    return f"{head} Composed by the pipeline from each story's own record. {per_story}"


def _merge_blast_radius(
    plans: Mapping[str, TaskPlan], present: Sequence[str], numbering: _Renumbering
) -> BlastRadius:
    """One `BlastRadius` from N: `changed`, `traced` and `impacts` unioned first-seen, each `repaired_by`
    renumbered through the same map `depends_on` resolves against, and a composed summary.

    Neither validator the merged record faces can fire here, by construction, which is why this function
    has no error path. `BlastRadius._every_change_was_traced`: every child's record passed it, `_first_seen`
    drops only blank ids, and a blank traced id covers nothing (`contracts.id_covered`), so dropping one
    uncovers nothing. `TaskPlan`'s repaired-by check: a child's `repaired_by` names one of its own tasks
    (its own validator), and `_renumber` mapped every task id of every slice before this runs. The lookup
    still falls back to the original id rather than indexing, so that if that invariant ever broke the
    merged plan would be refused with a readable `ValidationError` - which `DevPool._merged` handles -
    instead of a `KeyError` nothing expects.

    Impacts are deduplicated on the whole renumbered record: a dependent a child listed twice is one
    impact, while two slices reporting the same dependent with different repairs both stay - they are two
    claims, and a reader should see both. The summary is composed, not concatenated.
    """
    records = [plans[story].blast_radius for story in present]
    impacts: list[Impact] = []
    for story, record in zip(present, records, strict=True):
        mapping = numbering.resolve.get(story, {})
        for impact in record.impacts:
            renumbered = impact.model_copy(
                update={"repaired_by": mapping.get(impact.repaired_by, impact.repaired_by)}
            )
            if renumbered not in impacts:
                impacts.append(renumbered)
    changed = _first_seen(component for record in records for component in record.changed)
    traced = _first_seen(component for record in records for component in record.traced)
    return BlastRadius(
        changed=changed,
        traced=traced,
        impacts=impacts,
        summary=_blast_radius_summary(present, records, len(changed), len(traced), len(impacts)),
    )


def _blast_radius_summary(
    present: Sequence[str],
    records: Sequence[BlastRadius],
    changed: int,
    traced: int,
    impacts: int,
) -> str:
    if not changed and not impacts:
        head = (
            f"Purely additive: none of this run's {len(records)} per-story plans changed an existing "
            f"component."
        )
    else:
        head = (
            f"Across this run's {len(records)} per-story plans: {changed} existing "
            f"{_plural(changed, 'component', 'components')} changed, {traced} traced, {impacts} "
            f"{_plural(impacts, 'impact', 'impacts')} carried, each repaired by a task of the merged plan."
        )
    per_story = " ".join(
        f"`{story}`: {record.summary.strip()}"
        for story, record in zip(present, records, strict=True)
    )
    return f"{head} Composed by the pipeline from each story's own record. {per_story}"


def _merge_implementations(
    plans: Mapping[str, TaskPlan], present: Sequence[str], findings: list[str]
) -> tuple[Implementation | None, list[str]]:
    """One `Implementation` from however many slices attached one, and the per-slice test commands.

    `None` when no slice attached one, which is the plan-only case and needs no special handling
    downstream: `TaskPlan._coherent` then requires every task to be unticked, and a slice with a ticked
    task had an implementation of its own by that same validator, so the two cannot disagree.

    **A path claimed by two slices is deduplicated and reported.** Nothing downstream reports the
    contradiction — see the module docstring — so the union keeps one copy and the finding keeps the
    fact. Order is first-seen across slices in assignment order.

    Every key present on any contributing implementation is carried, including one this function has no
    rule for.
    """
    contributing = [
        (story, plans[story].implementation)
        for story in present
        if plans[story].implementation is not None
    ]
    if not contributing:
        return None, []
    merged: dict[str, Any] = {}
    claimed_by: dict[str, list[str]] = {}
    commands: list[str] = []
    for story, implementation in contributing:
        # `is not None` is guaranteed by the comprehension above; the conditional keeps mypy narrowing
        # without an `assert`.
        for key, value in (implementation.model_dump() if implementation else {}).items():
            if key == "test_command":
                commands.append(str(value))
                continue
            if isinstance(value, list):
                into = merged.setdefault(key, [])
                for item in value:
                    if key in _PATH_FIELDS:
                        # **Per story, not per claim.** One story may list one path under two of the
                        # three `_PATH_FIELDS` — a test file belongs in `tests_added` *and* in
                        # `files_modified`. The finding is about two stories writing one path; one
                        # story describing its own file twice is not that.
                        seen_for = claimed_by.setdefault(str(item), [])
                        if story not in seen_for:
                            seen_for.append(story)
                    if item not in into:
                        into.append(item)
            else:
                merged[key] = value
    for path, stories in claimed_by.items():
        if len(stories) > 1:
            findings.append(
                f"{path!r} is claimed by {len(stories)} stories ({', '.join(stories)}); the merged "
                f"implementation lists it once, and nothing downstream reports a doubly-claimed path"
            )
    merged["test_command"] = merge_test_commands(commands)
    return Implementation.model_validate(merged), _first_seen(commands)


#: The `Implementation` fields whose values are workspace paths, so a path claimed by two slices can be
#: reported. `requirement_ids` is a list too and is deliberately not here: two slices citing one
#: requirement is the ordinary case and says nothing about a contradiction.
_PATH_FIELDS = frozenset({"files_added", "files_modified", "tests_added"})


# --- the delivery account -----------------------------------------------------------------------


#: The reason the merge writes when it has to account for a story no child did. It says so in the text
#: because the entry is rendered in `status.md` beside the Developers' own reasons, and a reader must be
#: able to tell the merge's bookkeeping from a model's self-report.
_SUPPLIED_REASON = (
    "no Developer accounted for {story}: its undone tasks are the ones the merge attributed to it - a "
    "plan-only child carries no unfinished entry, and a task citing no story is credited to the child "
    "that wrote it. This entry is the merge's, not a Developer's."
)


def _merge_unfinished(
    plans: Mapping[str, TaskPlan],
    present: Sequence[str],
    tasks: Sequence[Task],
    implemented: bool,
    findings: list[str],
) -> list[Unfinished]:
    """The children's `unfinished` in assignment order, reconciled with the merged plan's own ticks.

    Concatenation is the whole rule whenever every child is implementing: each child's validator
    (`TaskPlan._unfinished_matches_done`) made it account for exactly the stories its own undone tasks
    name, and the union of those accounts is the union's. It is **not** the whole rule in three cases
    the merged plan's own validator would refuse:

    - a **plan-only child beside an implementing one**. The plan-only child's validator forbade it an
      entry ("a plan-only run builds nothing"), the merged plan is implementing, and its validator
      requires one. So does a child's undone task that cited no story: the child owed no entry for it,
      and `_merge_tasks` then credited it to the child's story. The merge writes the entry, with a
      reason that says the merge wrote it;
    - a story **two children both reported** - S1's undone task also claimed S2, which S1's validator made
      S1 account for, and S2 accounted for itself. One entry per story: the owning child's, on
      `_merge_tasks`' rule that the owning slice is the authority, otherwise the first;
    - an entry for a story the merged plan **leaves with no undone task** - the claim on an unassigned
      story that `_merge_tasks` dropped took the story's only undone task with it.

    Every repair is a finding (repaired in band, recorded, never fatal). When no child attached an
    implementation the merged plan is plan-only, every child's list is already empty by its own
    validator, and nothing is written whatever is undone.
    """
    if not implemented:
        return [entry for story in present for entry in plans[story].unfinished]
    undone = _first_seen(s for task in tasks if not task.done for s in task.story_ids)
    # Insertion order is first-seen, and stays so when the owner's entry overrides an earlier one.
    chosen: dict[str, Unfinished] = {}
    repeated: list[str] = []
    for story in present:
        for entry in plans[story].unfinished:
            if entry.story_id in chosen:
                repeated.append(entry.story_id)
            if entry.story_id not in chosen or entry.story_id == story:
                chosen[entry.story_id] = entry  # the owning child's account outranks another's
    twice = _first_seen(repeated)
    dropped = [s for s in chosen if s not in undone]
    supplied = [s for s in undone if s not in chosen]
    if twice:
        findings.append(
            f"{len(twice)} {_plural(len(twice), 'story', 'stories')} reported unfinished by more than "
            "one child; the owning child's entry is kept: " + ", ".join(twice)
        )
    if dropped:
        findings.append(
            f"{len(dropped)} unfinished {_plural(len(dropped), 'entry', 'entries')} dropped for "
            f"{_plural(len(dropped), 'a story', 'stories')} the merged plan leaves with no undone task: "
            + ", ".join(dropped)
        )
    if supplied:
        findings.append(
            f"{len(supplied)} unfinished {_plural(len(supplied), 'entry', 'entries')} supplied by the "
            f"merge for {_plural(len(supplied), 'a story', 'stories')} with an undone task that no "
            "child accounted for: " + ", ".join(supplied)
        )
    return [chosen[s] for s in chosen if s in undone] + [
        Unfinished(story_id=s, reason=_SUPPLIED_REASON.format(story=s)) for s in supplied
    ]


# --- small shared helpers -----------------------------------------------------------------------


def _first_seen(values: Iterable[str]) -> list[str]:
    """`values` deduplicated, first-seen order, empties dropped. The order rule for every union here."""
    out: list[str] = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def _union(values: Iterable[str]) -> list[str]:
    """`_first_seen`, but never empty when the input was not. For a field with a `min_length`.

    Dropping empties is right almost everywhere here — a blank path or a blank source is noise — but on a
    field pydantic requires to be non-empty it turns valid input into an invalid artifact:
    `queries=[""]` is a valid `GuidanceRecord` (the `min_length` is on the list, not on the strings)
    and would reduce to `[]`, whose `ValidationError` **is** a `ValueError` and so reads as "the merge
    could not run".

    The fallback keeps the empties rather than inventing a value, because what the merged record owes a
    reader is what the children said. It can only return `[]` for an input that was empty throughout, which
    for a `min_length` field its own validator has already forbidden.
    """
    # Materialised first: both callers pass a generator, and consuming one twice would make the
    # fallback empty.
    seen = list(values)
    return _first_seen(seen) or list(dict.fromkeys(seen))


def _count(values: Sequence[str], needle: str) -> int:
    return sum(1 for value in values if value == needle)


def _plural(count: int, one: str, many: str) -> str:
    return one if count == 1 else many


# --- the dispatcher -----------------------------------------------------------------------------


#: The node id, the trace event's `node`, and the key the merged result is filed under — one constant
#: because the three have to agree. `graph.py` passes the id explicitly at `add_node`, so this object's
#: `name` decides nothing about the graph.
DEVELOPER_NODE = "developer"

#: The trace `phase` for everything this dispatcher records. **Not `exit`, and `node` above is not
#: `guidance`**, because `trace.jsonl` is shared and `nodes/terminal.py` selects `phase == "exit"` for
#: the traceability matrix and `node == "guidance"` for the provenance table. It is also neither `tool`
#: nor `model`, so `activity.recount_events` ignores it — every child's own calls are *already* counted
#: by its `RoleActivityRecorder`, and an event that counted here would double them.
PHASE_FANOUT = "fanout"
#: The trace phase of one **failed** attempt of one child: `{"node": "developer",
#: "phase": "attempt", "story", "attempt", "of", "error"}`. A successful attempt writes no event of its own:
#: the row's `done` line in the backlog is its record, and the fan-out record's `attempts` says how many
#: it took.
PHASE_ATTEMPT = "attempt"
#: The `error` of a failed attempt whose child *did* return a plan - one that ticked nothing and
#: changed no file on an implementing run. The empty plan is a failed attempt while an attempt remains,
#: and the last one is accepted.
PLAN_ONLY_WHY = "plan-only: 0 of {n} tasks ticked and no file changed"
#: The log note of a row moved to `not-built`: the child returned a plan - the row is
#: not `error` and dispatch does not stop - and the plan built nothing, which is what the row says
#: instead of `done`. The comment beside it is `_plan_comment`'s count, the Developer's own report.
NOT_BUILT_NOTE = "the child returned a plan and built nothing"
#: The log note of a `done` row whose child ticked a task or listed a file: it built.
BUILT_NOTE = "the child built and reported"
#: The log note of a `done` row whose child built nothing: a plan-only run.
RETURNED_NOTE = "the child returned a plan"
#: The finding recorded when a story starts on a dependency that is `not-built`: the
#: dependant is not held (a hold would leave a `not-built` P0 open with nothing able to close it), the
#: schedule's order still drives dispatch, and the reader of `status.md` learns that the story was
#: built on a dependency that built nothing.
NOT_BUILT_FINDING = "{sid} started on {dep}, which built nothing"

#: Where the fan-out's own record lands in `ledger.json`, so it survives a crash the way the activity
#: counters do and can be read back without parsing `trace.jsonl`. The payload carries the same facts for
#: a consumer inside the graph; this is for one outside it.
LEDGER_FAN_OUT = "developer_fan_out"

#: How many stories may be written **at the same time**: the default of
#: `Settings.max_concurrent_developers`, and the cap a `DevPool` built without `Settings` applies.
#: `config.DEFAULT_MAX_CONCURRENT_DEVELOPERS` carries the same value and the environment
#: (`AA_MAX_CONCURRENT_DEVELOPERS`) may raise or lower it. An upper bound, not a target: a design that
#: declares more independent stories runs them in batches instead of opening that many provider
#: conversations at once, so a design that hits it is slower, never wrong. Recorded as `wave_limit`
#: beside the cap that was applied, `max_concurrent`.
WAVE_LIMIT = 10

#: What the dispatcher puts in the payload beside the merged plan. A **sibling** key, never a field on
#: the plan itself: pydantic's default `extra="ignore"` silently drops an unknown key from a `TaskPlan`,
#: so that route would lose the signal rather than carry it. As a sibling it is invisible to
#: `task_gate`'s plan parse, which scans for the first embedded object holding a `tasks` key and finds
#: the plan — the wrapper has no `tasks`. `task_gate.fan_out_record` is a second, **sibling** parse
#: with its own predicate, which reads this record to refuse a partial fan-out; `parse_task_plan`
#: returns the plan and discards the wrapper.
FAN_OUT_KEY = "fan_out"

#: The key the merged plan sits under inside that wrapper. First in the dict, so the plan's object is the
#: first `{` after the wrapper's own and the scan cannot reach a sibling before it.
PLAN_KEY = "plan"

#: The record's own two **decision** keys, named because there is a reader: `task_gate` refuses a
#: payload whose `FAN_OUT_COMPLETE` is not `True` with `terminal.PARTIAL_FAN_OUT`, and names the
#: `FAN_OUT_MISSING` stories in the halt a human reads. A drift in the spelling of these two between
#: the two modules would silently stop the refusal firing.
#:
#: The rest of the record (`assigned`, `produced`, `findings`, `merge_failed`, `detail`, `wave`,
#: `tail`, `demoted`, …) is read by `task_gate` for the *prose* of the refusal, where a key that
#: drifted would cost a sentence rather than the decision — so those stay literals on both sides.
FAN_OUT_COMPLETE = "complete"
FAN_OUT_MISSING = "missing"
#: The scored partial: the record's budget stop (distinct from `stopped`, the
#: failure stop) and the stories it left unstarted; `task_gate` accepts a fan-out whose missing stories
#: are all among them, or among `ledger["partial"]["landing"]`.
FAN_OUT_BUDGET_STOPPED = "budget_stopped"
FAN_OUT_NOT_RUN_BUDGET = "not_run_budget"
#: The outcome of a story the budget left unstarted, and why the run is partial.
NOT_RUN_BUDGET = "not run: budget"
WHY_BUDGET = "budget"
#: The ledger's partial record, `{"stories": [...], "why": ..., "landing": [{story, error}]}` (an
#: entry also `patch`, `paths` - `partial_landing_paths` - and `attempt` -
#: `latest_landing_entries`), and the
#: run's completeness flag (`False` once anything is partial). Both optional.
COMPLETE_KEY = "complete"
#: The backlog note of a story whose patch did not land (`efs/landed applied: false`).
PARTIAL_LANDING_NOTE = f"{PARTIAL_PREFIX} the child returned a plan and its patch did not apply"
#: The row's log note when a story is first held: `held: <reasons>`.
HELD_NOTE_PREFIX = "held: "


def unlanded_plans(plans: Mapping[str, TaskPlan], landing: Iterable[str]) -> dict[str, TaskPlan]:
    """`plans` with each implementing story whose patch did not land re-read as
    partial — its tasks unticked (the work is not in the tree) and one `unfinished` entry with
    `PARTIAL_LANDING_NOTE`, so the delivery account counts it once, as `partial`. Others unchanged.
    """
    failed = set(landing)
    out = dict(plans)
    for sid, plan in plans.items():
        if sid not in failed or plan.implementation is None:
            continue
        out[sid] = plan.model_copy(
            update={
                "tasks": [t.model_copy(update={"done": False}) for t in plan.tasks],
                "unfinished": [Unfinished(story_id=sid, reason=PARTIAL_LANDING_NOTE)],
            }
        )
    return out


def note_partial(
    ledger: RunLedger | None,
    *,
    stories: Iterable[str] = (),
    why: str | None = None,
    landing: Mapping[str, Any] | None = None,
) -> None:
    """Merge into `ledger["partial"]` (stories deduped in order, `why` kept once set, one `landing`
    entry appended - `{story, error}`, plus `patch` when the caller names the story's patch file, so a
    later landing can tell whether it was recovered, plus `paths` when the caller names the
    paths of the patch that are not in the tree as the patch wrote them: a non-empty list,
    given only when the rest of the patch landed, plus `attempt` when the caller numbers the
    story's attempt: `latest_landing_entries` reads the latest one) and set `ledger["complete"] = False`.
    Never raises; no-op without a ledger."""
    if ledger is None:
        return
    try:
        raw = ledger.get(PARTIAL_KEY)
        record: dict[str, Any] = dict(raw) if isinstance(raw, Mapping) else {}
        known = [str(s) for s in record.get("stories") or ()]
        added = [str(s) for s in stories]
        if added or "stories" in record:
            record["stories"] = list(dict.fromkeys([*known, *added]))
        if why and not record.get("why"):
            record["why"] = why
        if landing is not None:
            entry: dict[str, Any] = {
                "story": str(landing.get("story")),
                "error": str(landing.get("error") or ""),
            }
            if landing.get("patch"):
                entry["patch"] = str(landing["patch"])
            paths = landing.get("paths")
            if isinstance(paths, (list, tuple)) and paths:
                entry["paths"] = [str(p) for p in paths]
            # Which attempt of the story this landing was - the paths are that attempt's.
            if _attempt_of(landing) is not None:
                entry["attempt"] = _attempt_of(landing)
            record["landing"] = [*(record.get("landing") or ()), entry]
        ledger[PARTIAL_KEY] = record
        ledger[COMPLETE_KEY] = False
    except Exception:  # noqa: BLE001 - a record of the partial never costs the run
        return


def note_recovered(ledger: RunLedger | None, story: str, by: str) -> None:
    """A story whose landing failed is present after all: every `partial.landing` entry naming it moves to
    `partial.recovered` as one `{story, by}` (`by` the label of the landing that delivered it), and
    when no landing entry, no unbuilt `stories` and no `why` remain `ledger["complete"]` is restored.
    Never raises; no-op without a ledger or a partial record."""
    if ledger is None:
        return
    try:
        raw = ledger.get(PARTIAL_KEY)
        if not isinstance(raw, Mapping):
            return
        record: dict[str, Any] = dict(raw)
        sid = str(story)
        record["landing"] = [
            e
            for e in record.get("landing") or ()
            if not (isinstance(e, Mapping) and str(e.get("story")) == sid)
        ]
        known = [e for e in record.get("recovered") or () if isinstance(e, Mapping)]
        if not any(str(e.get("story")) == sid for e in known):
            known.append({"story": sid, "by": str(by)})
        record["recovered"] = known
        ledger[PARTIAL_KEY] = record
        if not record["landing"] and not record.get("stories") and not record.get("why"):
            ledger[COMPLETE_KEY] = True
    except Exception:  # noqa: BLE001 - a record of the recovery never costs the run
        return


def _attempt_of(entry: Mapping[str, Any]) -> int | None:
    value = entry.get("attempt")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def latest_landing_entries(ledger: RunLedger | None) -> dict[str, list[Mapping[str, Any]]]:
    """The entries of `ledger["partial"]["landing"]` to read per story,
    first-seen order: those of the story's latest attempt - the highest `attempt` its entries carry
    - so the paths one attempt recorded are never read with another attempt's patch, and an earlier
    attempt of which nothing landed does not make the story's latest landing a whole-story fact. A
    story none of whose entries carries an `attempt` keeps every entry. Never raises."""
    try:
        raw = (ledger or {}).get(PARTIAL_KEY)
        entries = raw.get("landing") if isinstance(raw, Mapping) else None
        every: dict[str, list[Mapping[str, Any]]] = {}
        for entry in entries or ():
            if isinstance(entry, Mapping):
                every.setdefault(str(entry.get("story")), []).append(entry)
        out: dict[str, list[Mapping[str, Any]]] = {}
        for story, listed in every.items():
            attempts = [n for n in map(_attempt_of, listed) if n is not None]
            latest = max(attempts) if attempts else None
            out[story] = [e for e in listed if latest is None or _attempt_of(e) == latest]
        return out
    except Exception:  # noqa: BLE001
        return {}


def partial_landing_paths(ledger: RunLedger | None) -> dict[str, list[str] | None]:
    """The landing fact per path: every story `ledger["partial"]["landing"]`
    names, first-seen order, with the paths of its patch that are not in the tree as the patch wrote
    them - the union of its entries' `paths`, first-seen order - or `None` when an entry of it carries
    none: a patch of which nothing landed or a missing patch, each
    read per story as `partial_landing_stories` reads it. A recovery removes the story's entries
    (`note_recovered`), and with them its paths. The entries read are those of the
    story's latest attempt (`latest_landing_entries`): an earlier attempt's paths, or its lack of
    them, say nothing about what the latest attempt left out of the tree; entries without an
    attempt number are all read. Never raises."""
    try:
        out: dict[str, list[str] | None] = {}
        for story, entries in latest_landing_entries(ledger).items():
            for entry in entries:
                paths = entry.get("paths")
                known = out.get(story, [])
                if not isinstance(paths, list) or not paths or known is None:
                    out[story] = None
                else:
                    out[story] = list(dict.fromkeys([*known, *(str(p) for p in paths)]))
        return out
    except Exception:  # noqa: BLE001
        return {}


def partial_landing_stories(ledger: RunLedger | None) -> list[str]:
    """The stories `ledger["partial"]["landing"]` names, first-seen order. Never raises."""
    try:
        raw = (ledger or {}).get(PARTIAL_KEY)
        entries = raw.get("landing") if isinstance(raw, Mapping) else None
        return list(
            dict.fromkeys(str(e.get("story")) for e in entries or () if isinstance(e, Mapping))
        )
    except Exception:  # noqa: BLE001
        return []


class _PayloadSite(NamedTuple):
    """Where a node's input carries the `design_gate` payload, so a slice can be put back in its place."""

    #: Index into the node's content blocks.
    block: int
    #: Character offsets of the JSON object inside that block's text.
    start: int
    end: int
    #: The decoded payload.
    payload: dict[str, Any]


def _is_design_payload(candidate: Any) -> bool:
    """Whether a decoded object is `design_gate`'s accept payload rather than something quoted in prose.

    Shape-checked two levels deep: the stakeholder's prompt arrives in the *same* input, an ordinary
    sentence can contain a decodable object, and document order must not decide which object is the
    artifact. `{"design": {... "stories" ...}}` is a shape a prompt is not going to produce by accident,
    and requiring `stories` inside it is what distinguishes the payload from a prompt that merely uses
    the word design as a key.
    """
    if not isinstance(candidate, dict):
        return False
    design = candidate.get(DESIGN_KEY)
    return isinstance(design, dict) and "stories" in design


def _blocks_of(task: Any) -> list[Any]:
    """A node's `task` as a list of content blocks, whatever shape it arrived in. Cannot raise.

    A `Graph` hands a node a `list[ContentBlock]` in every case but a directly-invoked entry point, which
    gets the bare string. Both are covered, and anything else is stringified into one block rather than
    refused, because this runs before any model call on a run that has already paid for a design.
    """
    if isinstance(task, list):
        return list(task)
    if isinstance(task, str):
        return [{"text": task}]
    return [{"text": str(task)}]


def _locate_payload(blocks: Sequence[Any]) -> _PayloadSite | None:
    """The first block and offset holding `design_gate`'s payload, or `None`. Cannot raise.

    Offsets rather than just the decoded object, because the child's input has to be the node's input
    with the payload **replaced in place**. Rebuilding the block from scratch would drop whatever else
    the SDK put in it, and dropping the *other* blocks would drop `Original Task:`, which is the
    stakeholder's own prompt and on a multi-repository layout holds the repository list, the git-daemon
    URL and the scratch path. `nodes.base.task_text` discards that block for deterministic parsers; a
    fan-out child is not one.

    **The search starts at the first `From <node>:` block.** `_is_design_payload` is only a shape test,
    and the stakeholder's prose comes first: a prompt containing `{"design": {"stories": []}}` would
    otherwise be taken for the artifact. The anchor is `nodes.base.NODE_SECTION_RE`, shared with
    `task_text` so the two cannot disagree about where a node's own input begins; a whole block has to
    match, which is why a prompt cannot forge one.

    Blocks **before** that header are still handed to the children — only the search is bounded, not the
    input. When there is no header at all (a directly-invoked entry point, which arrives as a bare string)
    every block is searched, because then there is no prose to distinguish from an artifact.

    `raw_decode` at each `{` rather than a regex: a brace that is not JSON cannot mislead a decoder,
    and a greedy pattern would span from a brace in the prompt to the last brace in the design.
    """
    texts = [block.get("text") if isinstance(block, dict) else None for block in blocks]
    first_section = next(
        (
            i
            for i, text in enumerate(texts)
            if isinstance(text, str) and NODE_SECTION_RE.match(text)
        ),
        None,
    )
    start_at = 0 if first_section is None else first_section
    decoder = json.JSONDecoder()
    for index in range(start_at, len(texts)):
        text = texts[index]
        if not isinstance(text, str):
            continue
        for offset, char in enumerate(text):
            if char != "{":
                continue
            try:
                candidate, end = decoder.raw_decode(text, offset)
            except json.JSONDecodeError:
                continue
            if _is_design_payload(candidate):
                return _PayloadSite(block=index, start=offset, end=end, payload=candidate)
    return None


def _design_from_ledger(ledger: RunLedger | None) -> Design | None:
    """`ledger[DESIGN_KEY]` as a validated `Design`, or `None`. Cannot raise.

    The design's first source: `design_gate` stashes the buildable design there on every accept and
    hands this node a note that carries no design at all. Validated because `partition_stories` and
    `check_wave_disjoint` read attributes, and a dict would silently answer every `getattr` with the
    default. `None` for a ledger without the key (a recorded input without the stash, the ledger-less
    dry-run build) or a value that does not validate (a `resume` restored something else), and then the
    caller tries the input's JSON.
    """
    if ledger is None:
        return None
    try:
        stashed = ledger[DESIGN_KEY]
    except KeyError, TypeError:
        return None
    try:
        return Design.model_validate(stashed)
    except Exception:  # noqa: BLE001 - an unreadable stash is `None`, and the input is tried next
        return None


def _known_requirement_ids(ledger: RunLedger | None, site: _PayloadSite | None) -> list[str]:
    """The ids a story's citations resolve against: `ledger["requirement_ids"]` — what `req_gate` wrote
    and every gate joins on — else the ids of the briefs a recorded payload carries, else nothing, in
    which case a citation is named as written. Cannot raise."""
    if ledger is not None:
        try:
            known = ledger["requirement_ids"]
        except KeyError, TypeError:
            known = None
        if isinstance(known, list) and known:
            return [str(rid) for rid in known]
    if site is not None:
        briefs = site.payload.get(REQUIREMENTS_KEY)
        if isinstance(briefs, list):
            ids = [
                str(brief["id"]) for brief in briefs if isinstance(brief, dict) and "id" in brief
            ]
            if ids:
                return ids
    return []


def _requirement_ids_for(story: UserStory, known: Sequence[str]) -> list[str]:
    """The requirement pages a story's citations name, once each in citation order.

    Each citation goes through `contracts.resolve_requirement_id`, so `R7.2` names `requirements/R7.md`
    and a bare `8.5` names `R8` when that is how the set spelt it — a page exists per
    *requirement*, never per criterion. A citation nothing resolves is kept as written: the note points,
    it never verifies, and `design_gate.validate_traceability` has already refused a design citing a
    requirement that does not exist, so this is reachable only with no known ids at all.
    """
    named: list[str] = []
    for cited in story.requirement_ids:
        resolved = resolve_requirement_id(cited, known) if known else None
        rid = resolved or cited.strip()
        if rid and rid not in named:
            named.append(rid)
    return named


def _story_note(
    story: UserStory,
    design: Design,
    requirement_ids: Sequence[str],
    *,
    prefetch: Any = None,
    remaining_s: float | None = None,
    run_spaces: Any = None,
    own_pages: Sequence[str] | None = None,
    guidance_handed: bool = False,
) -> str:
    """One child's task: `shared_pages.story_note` — its own
    story page, the pages of the requirements it cites, `delivery.md`, `design/blast_radius.md`,
    `design/guidance.md` — under sentences of guidance: plan and build only this story, cite
    requirement ids as the pages write them, and read the named files with `shared_read` before planning.

    The child is told how many stories the design has and that its peers build the others; what it is
    not handed is any story's text, its own included, because the page holds it once. A convention that
    lives in the architect's Overview is on `design/overview.md`, which the hand-off note in the same
    input names; the codebase is the authority the design was written against, reachable from the
    child's Lorekeeper tools.

    `own_pages` - `prefetch.story_prefetch_lines` for this story's surfaces - stands in place of the
    whole pre-fetched list: the pages of the spaces the story names, and where the rest are listed.
    `None` lists every pre-fetched page.

    `guidance_handed` (`guidance_handed(design)`) is forwarded to the note: the design's guidance page
    settles how tasks are written here, so the child makes no search for it.
    """
    total = len(design.stories)
    guidance = [
        (
            f"Plan and build only story {story.id} — one of {total} in this design; other Developers "
            "build the others at the same time, and the pipeline merges every plan into the one "
            "`tasks.md` this run delivers."
        ),
        (
            "Cite requirement ids as the requirement pages write them, at criterion granularity where a "
            "page numbers its criteria; a citation that resolves to no requirement is a rejected plan."
        ),
        # The delivery page is the whole run's order, not one story's - named with when to open
        # it, never as a read before planning.
        _delivery_sentence(story),
        # The story's own impact rows are in the note; the whole page is for the rest.
        (
            "The blast-radius rows your story repairs are the rows "
            "above: repair every dependent your story changes as a task ordered with the change, "
            f"and open `{SHARED_PATHS.blast_radius}` for the rest only when an edit of yours reaches "
            "a component those rows do not name."
        ),
        # The shared conventions: the one sentence that tells the child where the cross-story
        # decisions are.
        (
            "Your story page lists the shared conventions you own and the ones you consume, with "
            "their exact values: implement owned ones exactly as written (others build against them "
            f"in parallel) and use consumed ones verbatim — `{SHARED_PATHS.design_conventions}` holds "
            "the whole set."
        ),
        # The test-repair policy: the page the preflight wrote, and the one rule about it - the
        # block appended to this node's input carries the list itself.
        (
            "The tests that were already failing before this run are listed on `baseline_tests.md` "
            "(pre-existing, not yours): repair one only if it directly covers a file your story "
            "changes, record each such repair in `implementation.repaired_tests`, and never repair, "
            "delete or disable an unrelated one."
        ),
        # The pre-fetched blast-radius pages: one line each, when the run has them; the story's
        # own, when the caller resolved them.
        *(prefetch_lines(prefetch) if own_pages is None else own_pages),
        # The run's spaces: one line, when the run resolved them.
        *space_ids_lines(run_spaces),
        # The remaining budget: only when the run has one.
        *(
            [
                f"You have about {max(1, int(remaining_s // 60))} minutes for this story; land what builds."
            ]
            if remaining_s is not None
            else []
        ),
    ]
    return story_note(
        story,
        requirement_ids,
        guidance,
        radius=design.blast_radius,
        guidance_handed=guidance_handed,
    )


def _delivery_sentence(story: UserStory) -> str:
    """When a child opens the whole run's delivery page: only when its own
    order turns on another story's. The page is the whole run's build order and waves; a child
    builds one story, and its dependencies are on its story page."""
    page = SHARED_PATHS.delivery
    needs = [sid for sid in story.depends_on if sid.strip()]
    if not needs:
        return (
            f"Story {story.id} depends on no other story, so its order is its own: `{page}` holds "
            "the whole run's build order and waves and you need not read it."
        )
    return (
        f"Story {story.id} depends on {', '.join(needs)}: open `{page}` with `shared_read` only "
        "when your own order turns on theirs — you build against something they add and need to "
        "know whether their wave is before yours. The rest of that page is the whole run's order, "
        "not yours."
    )


def guidance_handed(design: Design) -> bool:
    """Whether the design's guidance page carries the run's answer to how tasks are written here:
    the design's record fell back, which is what the design gate writes the page's
    section from (`grounding.guidance.guidance_answer`). One key of the child's `first_message`
    event. Never raises: a design with no readable record hands nothing."""
    try:
        answer = guidance_answer(
            getattr(design, "guidance", None), page=SHARED_PATHS.design_guidance
        )
    except Exception:  # noqa: BLE001 - the record never costs a child its start
        return False
    return answer is not None


def impact_counts(story: UserStory, design: Design) -> dict[str, int]:
    """How many of the design's impact rows a child's note names, and how many there are -
    two keys of the child's `first_message` event."""
    impacts = list(getattr(design.blast_radius, "impacts", None) or ())
    return {
        "impacts_named": sum(1 for impact in impacts if impact.repaired_by == story.id),
        "impacts_total": len(impacts),
    }


def story_page_surfaces(
    design: Design, story_id: str, workspace: str | None = None, scope: Any = None
) -> set[str]:
    """The surfaces one story names: where it writes, the services and evidence
    of its integration points, the services of the impact rows it repairs - the design gate's own
    reading (`scope.workspace_design_surfaces`), so a write path on a root of several repositories
    resolves to its repository. What a child's pre-fetched pages are chosen by."""
    surfaces = workspace_design_surfaces(design, workspace, scope)
    return {surface for surface, stories in surfaces.items() if story_id in stories}


def _child_task(blocks: Sequence[Any], site: _PayloadSite | None, note: str) -> list[Any]:
    """The node's own input with the design payload replaced by one story's note — or, when the input
    carries no payload (the hand-off note), with the story note appended as one more block after it.

    Every other block, and every other character of the block that carried the payload, is passed
    through untouched. Nothing is mutated in place: the blocks the graph handed this node are shared with
    every other child and with the recorder, so a child that edited one would change what its peers were
    sent.

    The block's shape is not re-checked: `site` can only have come from `_locate_payload`, which returns
    a site solely for a `dict` block whose `"text"` is a `str`.
    """
    if site is None:
        return [*blocks, {"text": note}]
    original = blocks[site.block]
    text = str(original["text"])
    replaced = text[: site.start] + note + text[site.end :]
    out = list(blocks)
    out[site.block] = {**original, "text": replaced}
    return out


def _under(write: str, test_id: str) -> bool:
    """Whether a failing test id lies under one write-set entry: `_claims` for an id that is a
    file path; for an id that is a class (`pkg.sub.FooTest#case`) the class's package against a
    directory entry - the entry ends where the package starts, whatever source root lies between - and
    the test's own file or the class its name says it covers against a file entry."""
    if _claims(write, test_id):
        return True
    entry = write.replace("\\", "/").strip().strip("/")
    cls = own_file_of(test_id)
    if not entry or not cls or " " in cls or "/" not in cls:
        return False
    last = entry.rsplit("/", 1)[-1]
    if "." in last:  # a file entry
        stem = entry.rsplit(".", 1)[0]
        return any(
            stem == form or stem.endswith(f"/{form}")
            for form in (cls, *classes_under_test(test_id))
        )
    package = cls.split("/")[:-1]
    parts = entry.split("/")
    return any(parts[-size:] == package[:size] for size in range(1, len(package) + 1))


def failing_under(failed: Iterable[str], writes_under: Sequence[str]) -> list[str]:
    """The pre-existing failing tests a story's write set claims, sorted, once each."""
    return [
        test for test in sorted(set(failed)) if any(_under(write, test) for write in writes_under)
    ]


# Where a story's tests go, said to the child that has failing test classes under its write scope.
# A child follows a design that names the test class; where the design names none, the child's tests
# go in the existing test class of a class it changes, so the failing class is opened.
TEST_PLACEMENT_RULE = (
    "Where your tests go: use the test class your story names. Where it names none and a class you "
    "change already has a test class, your tests go in that class, not in a new one beside it - the "
    "ones listed above are such classes when they cover a class you change, and the rule below then "
    "applies to their failing tests. A new class you add gets its own new test class."
)


def child_baseline_block(
    baseline: Baseline, writes_under: Sequence[str]
) -> tuple[dict[str, Any], dict[str, int]]:
    """One child's preflight block, and the counts it hands and withholds.

    A child's block carries the marker with the
    run's count, the entries its story's `writes_under` claims (`failing_under`, each with its first
    error line, capped at `BLOCK_MAX_TESTS`) with where its tests go (`TEST_PLACEMENT_RULE`)
    and the repair rule, and the page's path; a child whose
    paths claim none gets the count and the path only - the rule is in its brief and its story note.
    The integration pass and the whole-run Developer keep `test_preflight.baseline_block`.
    """
    failed = sorted(set(baseline.failed))
    own = failing_under(failed, writes_under)
    counts = {
        "baseline_failed": len(failed),
        "baseline_handed": min(len(own), BLOCK_MAX_TESTS),
        "baseline_withheld": len(failed) - min(len(own), BLOCK_MAX_TESTS),
    }
    # The modules that did not compile, the ones this story writes in: their tests never ran, so no id names them.
    modules = [
        module
        for module in baseline.modules_not_compiling
        if any(_inside(write.strip("/"), module.strip("/")) is not None for write in writes_under)
    ]
    not_compiling = (
        [
            "Did not compile at preflight, before this run changed anything (its tests never ran): "
            + ", ".join(f"`{module}`" for module in modules),
            "",
        ]
        if modules
        else []
    )
    if not own:
        scope = "none under the paths your story writes" if failed else "none"
        lines = [
            BLOCK_HEADING,
            "",
            f"{PREFLIGHT_MARK} {len(failed)} — {scope}",
            "",
            *not_compiling,
            BLOCK_WHERE,
        ]
        return {"text": "\n".join(lines)}, counts
    lines = [
        BLOCK_HEADING,
        "",
        (
            f"{PREFLIGHT_MARK} {len(failed)} — {len(own)} under the paths your story writes, listed "
            f"here; the other {len(failed) - len(own)} are on the page named below"
        ),
        "",
    ]
    for test in own[:BLOCK_MAX_TESTS]:
        error = baseline.errors.get(test, "")
        lines.append(f"- `{test}`" + (f" — {error}" if error else ""))
    if len(own) > BLOCK_MAX_TESTS:
        lines.append(f"- … and {len(own) - BLOCK_MAX_TESTS} more of yours on the page")
    lines += ["", *not_compiling, TEST_PLACEMENT_RULE, "", DEVELOPER_RULE, "", BLOCK_WHERE]
    return {"text": "\n".join(lines)}, counts


def _baseline_from_ledger(ledger: RunLedger | None) -> Baseline | None:
    """The run's preflight baseline as `test_preflight` stashed it, or `None`. Cannot raise."""
    if ledger is None:
        return None
    try:
        stashed = ledger[BASELINE_KEY]
    except KeyError, TypeError:
        return None
    return Baseline.from_dict(stashed) if isinstance(stashed, Mapping) else None


def _is_baseline_block(block: Any) -> bool:
    return isinstance(block, dict) and str(block.get("text") or "").startswith(BLOCK_HEADING)


_BULLET_LEAD = re.compile(r"^(?:-\s+)+")


def _plain(line: str) -> str:
    """A line without its bullet marks and with single spaces - how two notes spell one sentence."""
    return " ".join(_BULLET_LEAD.sub("", line.strip()).split())


def lines_once(blocks: Sequence[Any], lines: Sequence[str]) -> tuple[list[Any], int, int]:
    """`blocks` with each of `lines` kept where it first stands and dropped where it stands again;
    with it, how many lines were dropped and their characters.

    The lines are the pipeline's own long sentences that more than one writer puts into a child's
    input - the run's spaces (`space_ids_lines`: one id per repository of the estate, in the task's
    environment text, in the design gate's hand-off note and in the story note). A line is matched
    whole, bullet marks and spacing aside, so nothing a note says once is touched. A block that loses
    a line is a new dict; the blocks handed in are never edited.
    """
    return _drop_lines(blocks, lines, first_stays=True)


def without_lines(
    blocks: Sequence[Any], lines: Sequence[str], *, skip: int | None = None
) -> tuple[list[Any], int, int]:
    """`blocks` without any of `lines`, wherever one stands; with it, how many lines went and their
    characters. Matched as `lines_once` matches - whole, bullet marks and
    spacing aside - and as there a block that loses a line is a new dict. The block at index
    `skip` is passed through as it is (the one whose text a recorded payload's offsets index)."""
    return _drop_lines(blocks, lines, first_stays=False, skip=skip)


def _drop_lines(
    blocks: Sequence[Any], lines: Sequence[str], *, first_stays: bool, skip: int | None = None
) -> tuple[list[Any], int, int]:
    wanted = {_plain(line) for line in lines if _plain(line)}
    if not wanted:
        return list(blocks), 0, 0
    seen: set[str] = set()
    out: list[Any] = []
    dropped = chars = 0
    for index, block in enumerate(blocks):
        if index == skip or not (isinstance(block, dict) and isinstance(block.get("text"), str)):
            out.append(block)
            continue
        kept: list[str] = []
        lost = 0
        for line in block["text"].split("\n"):
            plain = _plain(line)
            if plain in wanted:
                if plain in seen or not first_stays:
                    lost += 1
                    chars += len(line) + 1
                    continue
                seen.add(plain)
            kept.append(line)
        dropped += lost
        out.append({**block, "text": "\n".join(kept)} if lost else block)
    return out, dropped, chars


def child_first_message(
    blocks: Sequence[Any],
    site: _PayloadSite | None,
    note: str,
    *,
    story: str,
    baseline: Baseline | None,
    writes_under: Sequence[str],
    ledger: RunLedger | None,
    once: Sequence[str] = (),
    facts: Mapping[str, Any] | None = None,
    withheld: Sequence[str] = (),
) -> list[Any]:
    """One child's whole first message: the node's input with the story note (`_child_task`), cut to
    what this child uses, and one trace event saying what was cut.

    What enters a child's context once is written to the cache once and read back on every later
    turn, by every child. So the preflight block the gate appended for the node is replaced by this
    child's own (`child_baseline_block`) when the run has a baseline. The node's blocks are never
    edited in place: they are shared with every other child and with the recorder. And each line of
    `once` - the sentences several writers repeat, the run's spaces first - stays where it
    first stands and is dropped where it stands again (`lines_once`). The event is
    `{"node": "developer", "phase": "first_message", "role", "chars", "baseline_failed",
    "baseline_handed", "baseline_withheld", "repeated_lines_dropped", "repeated_chars_dropped"}` -
    the baseline counts absent on a run without a baseline, the repeated ones without `once`.
    `facts` are the caller's own keys of that event (`impact_counts`).

    Each line of `withheld` - the run's whole list of pre-fetched pages, which
    the node's hand-off note carries for every reader - is dropped from the node's blocks before
    the story note is added, so the note's own page lines (`_story_note(own_pages=)`) are the only
    ones a child reads; the event carries `page_lines_withheld` and `page_chars_withheld`, and the
    caller's `pages_named` / `pages_listed` (`prefetch.story_prefetch_lines`).

    A run whose preflight published a build recipe (`ledger["build_recipe"]`) gains one last
    block, `recipe_block`; the event then carries `build_recipe_repositories`.

    A run that withdrew a tool (`guardrails.tool_breaker`) gains one more block, the sentence
    naming the withdrawn tools; the event then carries `tools_withdrawn`.
    """
    recorded: dict[str, Any] = dict(facts or {})
    if withheld:
        blocks, lost, lost_chars = without_lines(
            blocks, withheld, skip=site.block if site is not None else None
        )
        recorded.update(page_lines_withheld=lost, page_chars_withheld=lost_chars)
    task = _child_task(blocks, site, note)
    if baseline is not None:
        for index, block in enumerate(task):
            if _is_baseline_block(block):
                task[index], counts = child_baseline_block(baseline, writes_under)
                recorded.update(counts)
                break
    if once:
        task, dropped, dropped_chars = lines_once(task, once)
        recorded.update(repeated_lines_dropped=dropped, repeated_chars_dropped=dropped_chars)
    # The command and properties the preflight built each repository with, when it published any.
    published = ledger.get(BUILD_RECIPE_KEY) if ledger is not None else None
    recipe = recipe_block(published)
    if recipe is not None:
        task = [*task, recipe]
        recorded.update(build_recipe_repositories=recipe["text"].count("\n- "))
    # The tools already withdrawn for the run when this child starts.
    withdrawn = withdrawn_tools(ledger)
    sentence = withdrawn_sentence(ledger) if withdrawn else ""
    if sentence:
        task = [*task, {"text": sentence}]
        recorded.update(tools_withdrawn=withdrawn)
    if ledger is not None:
        chars = sum(len(str(b.get("text") or "")) for b in task if isinstance(b, dict))
        with contextlib.suppress(Exception):  # the record never costs a child its start
            log_audit_event(
                ledger,
                {
                    "node": "developer",
                    "phase": "first_message",
                    "role": f"developer[{story}]",
                    "chars": chars,
                    **recorded,
                },
            )
    return task


class _ChildOutcome(NamedTuple):
    """What one child produced: its plan if it made one, what it spent either way, and why not."""

    story: str
    plan: TaskPlan | None
    usage: dict[str, int] | None
    failure: str | None
    #: How many children were built for the story: 1 without a retry, up to
    #: `1 + settings.developer_retries`. `usage` is summed over every attempt — a failed call is paid for.
    attempts: int = 1


def _plan_of(result: Any) -> TaskPlan | None:
    """One child's `TaskPlan`, or `None`. Cannot raise.

    `structured_output` first, because a child is built with `structured_output_model=TaskPlan` and that
    attribute is the validated artifact — the message text beside it is the model's prose, which a
    downstream parser must not be handed.

    The text route is a second chance: it fires only if the SDK returned a result with no structured
    output, and recovers a plan the child wrote in its message.

    **The validation is guarded per candidate, not once around the scan.** A child whose prose quotes
    the *shape* before giving the real plan (`I will follow the shape {"tasks": [{"id": "1"}]}` …)
    still has its plan found further down: document order must not decide which object is the
    artifact.
    """
    structured = getattr(result, "structured_output", None)
    if isinstance(structured, TaskPlan):
        return structured
    try:
        message = getattr(result, "message", None)
        content = message.get("content", []) if isinstance(message, dict) else []
        text = "".join(
            str(block["text"]) for block in content if isinstance(block, dict) and "text" in block
        )
        decoder = json.JSONDecoder()
        for offset, char in enumerate(text):
            if char != "{":
                continue
            try:
                candidate, _ = decoder.raw_decode(text, offset)
            except json.JSONDecodeError:
                continue
            if not isinstance(candidate, dict) or "tasks" not in candidate:
                continue
            try:
                return TaskPlan.model_validate(candidate)
            except Exception:  # noqa: BLE001, S112 - a `tasks`-shaped thing that is not a plan
                continue
    except Exception:  # noqa: BLE001 - a plan that cannot be recovered is `None`, never a lost run
        return None
    return None


def _child_usage(agent: Any) -> dict[str, int] | None:
    """What one child spent, off its own `event_loop_metrics`. Cannot raise.

    Per-instance and cumulative: each `Agent` builds its own `EventLoopMetrics`, so summing these across
    children double-counts nothing. Read off the *agent* rather than the result because a child that
    failed has no result and its tokens were still spent.

    A floor: every model call the child *completed*, missing whatever was in flight.
    """
    try:
        return usage_counts(
            getattr(getattr(agent, "event_loop_metrics", None), "accumulated_usage", None)
        )
    except Exception:  # noqa: BLE001 - a missing token count must not cost the run its plan
        return None


def _add_usage(total: dict[str, int] | None, more: dict[str, int] | None) -> dict[str, int] | None:
    """Two usage dicts summed key by key (over a story's attempts); `None` when neither knows anything."""
    if more is None:
        return total
    if total is None:
        return dict(more)
    merged = dict(total)
    for key, value in more.items():
        merged[key] = merged.get(key, 0) + value
    return merged


def _sum_usage(outcomes: Iterable[_ChildOutcome]) -> dict[str, int] | None:
    """Every child's spend, added key by key. `None` when no child reported any.

    A plain dict rather than a `Usage`, because `Usage` *requires* three keys and a sum that has not
    started has none — the shape `nodes.base._as_usage` normalises.

    **This is the only thing that puts a fan-out's tokens in front of the Graph.** The Graph sums
    `accumulated_usage` off each node's result, and a node that ran N agents and reported nothing here
    would make every one of those calls invisible in the priced view.
    """
    total: dict[str, int] = {}
    for outcome in outcomes:
        for key, value in (outcome.usage or {}).items():
            total[key] = total.get(key, 0) + value
    return total or None


class _Scheduled(NamedTuple):
    """What the readiness loop did: every outcome, who started when, and why anything waited."""

    #: One per scheduled story, in assignment order (`wave` then `tail`). **Every** story has one — a
    #: story that never started has a `not run` outcome, so the merge names it under `missing`.
    outcomes: list[_ChildOutcome]
    #: Started in the first round, before any child had returned.
    wave: list[str]
    #: Started later, in the order they started; then the stories that never started, in backlog order.
    tail: list[str]
    #: Why a ready story waited, why a story nobody could order was started anyway, and where the backlog
    #: came from. Recorded, never fatal.
    findings: list[str]
    #: The width that was applied, as the record carries it (`config.width_label`): the cap number —
    #: `settings.developer_concurrency`, or `WAVE_LIMIT` with no settings — or the word `UNBOUNDED`
    #: under `agentcore`, where no slot check runs.
    max_concurrent: int | str
    #: The stories whose last attempt failed, in the order they failed; how many
    #: children were built per started story; and whether dispatch stopped — after the first terminal
    #: failure no new child starts, the ones running finish, the rest are `not run`.
    failed: list[str]
    attempts: dict[str, int]
    stopped: bool
    #: Whether the run's budget stopped dispatch (distinct from `stopped`), and the
    #: stories it left `not run: budget`, in backlog order.
    budget_stopped: bool
    not_run_budget: list[str]
    #: `story -> [reasons]` it waited for, deduped in first-seen order across passes:
    #: `ready_with_reasons`' `dependency` / `p0_repository` / `p0_path` / `p0_gate_global`, and
    #: `write_set` when `_held_by` held it while offered. A story that never waited is absent.
    held_by: dict[str, list[str]]


def _held_by(
    story: str, prefixes: Mapping[str, Sequence[PurePosixPath]], running: Sequence[str]
) -> str | None:
    """Why a ready story may not start beside the stories running now — or `None` if it may.

    `check_wave_disjoint`'s comparison (`_nested`, segment-wise, never `startswith`) applied at run time
    to the *running* set, which is the scope the hazard has: two stories claiming one path are a problem
    only when both are being written at once.

    **A story with no declared write set runs alone**, in both directions: it starts only when nothing is
    running, and nothing starts while it runs. That is the conservative reading of `DISJOINT_UNDECLARED`
    — nothing is known about where it writes, so it overlaps everything. On a design that declares
    nothing this serialises the fan-out; a design that declares gets the concurrency it declared for.
    """
    if not running:
        return None
    mine = prefixes.get(story) or ()
    if not mine:
        return (
            f"it declared no write set, so it runs alone, and {', '.join(running)} "
            f"{'was' if len(running) == 1 else 'were'} running"
        )
    for other in running:
        theirs = prefixes.get(other) or ()
        if not theirs:
            return f"{other} declared no write set and runs alone"
        for one in mine:
            for two in theirs:
                if _nested(one, two):
                    return (
                        f"it claims {one.as_posix()!r} and the running story {other} claims "
                        f"{two.as_posix()!r}"
                    )
    return None


def claimed_path_pairs(
    order: Sequence[str], prefixes: Mapping[str, Sequence[PurePosixPath]]
) -> list[dict[str, str]]:
    """The stories whose declared write sets claim one path, as ordered pairs:
    `{"path", "first", "then"}` for every two stories of `order` (backlog order) with a nested prefix
    (`_nested`) - `path` the earlier story's. A story without a write set claims nothing here (it runs
    alone, `_held_by`). Computed before any child starts; the dispatcher never starts `then` ahead of
    or beside `first` while both are ready. Pure."""
    pairs: list[dict[str, str]] = []
    for index, first in enumerate(order):
        for then in order[index + 1 :]:
            path = next(
                (
                    one.as_posix()
                    for one in prefixes.get(first) or ()
                    for two in prefixes.get(then) or ()
                    if _nested(one, two)
                ),
                None,
            )
            if path is not None:
                pairs.append({"path": path, "first": first, "then": then})
    return pairs


#: What `_merged_implementation`'s finding says of a path in two stories' lists.
CLAIMED_TWICE_MARK = " is claimed by "
#: The whole finding, read back: the path as `repr` wrote it, then the stories in assignment order.
_CLAIMED_TWICE = re.compile(
    r"^(?P<path>'.*'|\".*\")" + CLAIMED_TWICE_MARK + r"\d+ stories \((?P<stories>[^)]*)\)"
)
#: How the stories listing one path were ordered: one depends on the other, directly
#: or through another story, in the design - or the dispatcher never ran them at the same time.
ORDERED_BY_DEPENDS_ON = "depends_on"
ORDERED_BY_FANOUT = "fanout"
#: The fan-out record's count of paths ordered stories list - expected, never a finding.
PATH_EDITED_IN_ORDER = "path_edited_in_order"


def _reaches(story: str, target: str, depends_on: Mapping[str, Sequence[str]]) -> bool:
    """Whether `story` depends on `target`, directly or transitively. A cycle ends the walk."""
    seen: set[str] = set()
    stack = list(depends_on.get(story) or ())
    while stack:
        dep = stack.pop()
        if dep == target:
            return True
        if dep not in seen:
            seen.add(dep)
            stack.extend(depends_on.get(dep) or ())
    return False


#: Why a claim reads `ordered: false`: a pair was in flight at the same time; no
#: schedule was recorded and the design does not order a pair; every pair was ordered and the earlier
#: story of one has no patch in the tree (`ledger["partial"]["landing"]`) - for the
#: claimed path, when the landing says which paths; or two of the stories depend on each
#: other, directly or through other stories, and neither is the earlier one.
UNORDERED_TOGETHER = "in flight together"
UNORDERED_NO_SCHEDULE = "no schedule recorded"
UNORDERED_NOT_LANDED = "earlier patch did not land"
UNORDERED_CYCLE = "dependency cycle"


#: How a claimed path was matched to a landing path: both were placed in the
#: workspace and are one path, or one of them could not be placed and their trailing components agree.
PATH_MATCH_EXACT = "exact"
PATH_MATCH_TRAILING = "trailing"
PATH_MATCH_REPOSITORY = "repository"
#: Every match a claim's entry may name, strongest first.
PATH_MATCHES = (PATH_MATCH_EXACT, PATH_MATCH_REPOSITORY, PATH_MATCH_TRAILING)


def story_repositories(scopes: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """The one repository each story's write set lies in: `story ->
    tree_of(entry)` when every entry of its declared write set names the same tree. A story that
    declares none, or whose write set spans several, is absent - nothing says which repository a
    path it spells from inside one belongs to. Pure."""
    out: dict[str, str] = {}
    for story, paths in scopes.items():
        trees = {tree_of(str(path)) for path in paths or ()}
        if len(trees) == 1 and "" not in trees:
            out[str(story)] = trees.pop()
    return out


def _through_repository(claimed: str, repository: str | None) -> str | None:
    """A relative claim joined to its story's repository; `None` without one, for an absolute
    claim and for one that already starts there."""
    text = claimed.strip()
    base = (repository or "").strip("/")
    if not base or not text or text.startswith("/"):
        return None
    text = posixpath.normpath(text)
    if text in (base, ".") or text.startswith((f"{base}/", "..")):
        return None
    return f"{base}/{text}"


#: The container anchor: `/workspace/<tail>` names `<workspace>/<tail>` (`hooks.RELOCATION_ANCHOR`).
CONTAINER_ANCHOR = "/workspace"


def _inside(path: str, base: str) -> str | None:
    """`path` relative to `base` when it lies under it, read lexically; else `None`."""
    if path == base:
        return "."
    return path[len(base) + 1 :] if path.startswith(f"{base.rstrip('/')}/") else None


def placed_path(path: str, workspace: str | os.PathLike[str] | None = None) -> str | None:
    """A path as free text, placed in the workspace: workspace-relative, POSIX,
    or `None` when it cannot be placed. Surrounding blanks and `./` are dropped and `..` collapsed;
    an absolute path is placed when it lies under the workspace or under the container anchor
    (`CONTAINER_ANCHOR`). With the workspace on disk a relative path is placed when the workspace
    holds its first component - a child may spell a path from its repository, and that names nothing
    at the root - and a link on the way is resolved, the result still inside the workspace. Without
    one only an anchored path is placed: nothing says where a relative spelling starts. Never raises.
    """
    try:
        text = path.strip()
        if not text:
            return None
        root = Path(workspace) if workspace is not None else None
        if root is not None and not root.is_dir():
            root = None
        if text.startswith("/"):
            text = posixpath.normpath(text)
            inner = _inside(text, str(root)) if root is not None else None
            if inner is None and root is not None:
                inner = _inside(os.path.realpath(text), os.path.realpath(root))
            if inner is None:
                inner = _inside(text, CONTAINER_ANCHOR)
            if inner is None:
                return None
            text = inner
        elif root is None:
            return None
        text = posixpath.normpath(text)
        if text == "." or text == ".." or text.startswith("../"):
            return None
        if root is None:
            return text
        if not os.path.lexists(root / text.split("/", 1)[0]):
            return None
        resolved = _inside(os.path.realpath(root / text), os.path.realpath(root))
        return None if resolved in (None, ".") else resolved
    except Exception:  # noqa: BLE001 - a path nobody can read is a path that cannot be placed
        return None


def _trailing_match(claimed: str, landed: str) -> bool:
    """Whether the components of two paths are equal or those of one end the other's."""
    one = [part for part in PurePosixPath(claimed.strip()).parts if part not in ("/", ".")]
    two = [part for part in PurePosixPath(landed.strip()).parts if part not in ("/", ".")]
    short, long = sorted((one, two), key=len)
    return bool(short) and long[len(long) - len(short) :] == short


def path_match(
    claimed: str,
    landed: str,
    workspace: str | os.PathLike[str] | None = None,
    repository: str | None = None,
) -> str | None:
    """How a claimed path and a path of a landing name one file, or `None` when they do not.
    A landing spells a path relative to the workspace root; a child spells its
    claim as it saw the file - from the root, from its repository, with a leading `./`, through a
    link, or absolute. Both are placed in the workspace first (`placed_path`): two placed paths are
    one file only when they are the same path (`PATH_MATCH_EXACT`), so a claim through a link names
    the file the link leads to and a file of the same name in another directory is another path.
    When either cannot be placed the trailing components decide
    (`PATH_MATCH_TRAILING`): two paths are the same when their components are equal or those of one
    end the other's.

    A claim spelled from inside its repository is placed through `repository` - the
    one repository its story's write set lies in (`story_repositories`) - before the trailing
    components are asked: when the spelling itself is not the landing's path, `<repository>/<claim>`
    is placed and compared exactly (`PATH_MATCH_REPOSITORY`), so the same relative path in another
    repository is no match. Without the workspace on disk the joined path is compared as text and
    a mismatch falls back to the trailing components (nothing says where the spelling starts);
    without `repository` - a story spanning repositories, or one that declares no write set - the
    claim is not placed through a repository.

    A claim whose spelling is a file the workspace root holds (`_is_root_file`) is
    that file and is not placed through the repository: a root-level file is not matched to
    a file of the same relative path inside the story's repository. Needs the workspace on disk;
    without it the lexical reading above stands."""
    one, two = placed_path(claimed, workspace), placed_path(landed, workspace)
    if one is not None and one == two:
        return PATH_MATCH_EXACT
    inner = _through_repository(claimed, repository)
    if inner is not None:
        on_disk = workspace is not None and Path(workspace).is_dir()
        if on_disk and one is not None and _is_root_file(one, workspace):
            # The spelling is a file of the workspace root - the claim names that file.
            return None if two is not None else _trailing_or_none(claimed, landed)
        if on_disk:
            through = placed_path(inner, workspace)
            if through is not None and two is not None:
                return PATH_MATCH_REPOSITORY if through == two else None
        elif inner == (two if two is not None else posixpath.normpath(landed.strip())):
            return PATH_MATCH_REPOSITORY
    if one is not None and two is not None:
        return None
    return _trailing_or_none(claimed, landed)


def _trailing_or_none(claimed: str, landed: str) -> str | None:
    """`PATH_MATCH_TRAILING` when the trailing components of the two paths agree, else `None`."""
    return PATH_MATCH_TRAILING if _trailing_match(claimed, landed) else None


def _is_root_file(placed: str, workspace: str | os.PathLike[str] | None) -> bool:
    """Whether a placed path is a file the workspace root holds under that very spelling
    - a link counts, a directory does not. Never raises."""
    try:
        target = Path(str(workspace)) / placed
        return os.path.lexists(target) and not target.is_dir()
    except Exception:  # noqa: BLE001 - a path nobody can read is not a root file
        return False


def _same_path(
    claimed: str,
    landed: str,
    workspace: str | os.PathLike[str] | None = None,
    repository: str | None = None,
) -> bool:
    """Whether a claimed path and a path of a landing name one file (`path_match`)."""
    return path_match(claimed, landed, workspace, repository) is not None


def _unlanded_at(
    story: str,
    path: str | None,
    unlanded: Collection[str] | Mapping[str, Collection[str] | None],
    workspace: str | os.PathLike[str] | None = None,
    repositories: Mapping[str, str] | None = None,
) -> bool:
    """Whether `story` has no patch in the tree for `path`: the story is among `unlanded`
    and - when `unlanded` maps it to paths and the claim names its path - one of them is that path
    (the claim placed through the story's own repository, `repositories`).
    """
    if story not in unlanded:
        return False
    if not isinstance(unlanded, Mapping):
        return True
    paths = unlanded[story]
    if paths is None or path is None:
        return True
    repository = (repositories or {}).get(story)
    return any(_same_path(path, str(one), workspace, repository) for one in paths)


def claim_path_match(
    stories: Sequence[str],
    path: str,
    unlanded: Collection[str] | Mapping[str, Collection[str] | None],
    workspace: str | os.PathLike[str] | None = None,
    repositories: Mapping[str, str] | None = None,
) -> str | None:
    """How the claim's path was matched to a recorded landing path of one of its stories:
    `PATH_MATCH_EXACT` when any match is exact, else `PATH_MATCH_REPOSITORY` (placed
    through the story's own repository, `repositories`), else `PATH_MATCH_TRAILING`, `None` when no
    recorded path is this one (or the landing fact is per story)."""
    if not isinstance(unlanded, Mapping):
        return None
    found = {
        path_match(path, str(one), workspace, (repositories or {}).get(story))
        for story in stories
        for one in unlanded.get(story) or ()
    }
    for kind in PATH_MATCHES:
        if kind in found:
            return kind
    return None


def claim_reading(
    stories: Sequence[str],
    depends_on: Mapping[str, Sequence[str]],
    together: Collection[frozenset[str]] | None,
    *,
    unlanded: Collection[str] | Mapping[str, Collection[str] | None] = (),
    started: Sequence[str] = (),
    path: str | None = None,
    workspace: str | os.PathLike[str] | None = None,
    repositories: Mapping[str, str] | None = None,
) -> tuple[bool, str | None, str | None, list[str]]:
    """Whether the stories listing one path were ordered, by what, and if not why:
    `(ordered, by, reason, not_landed)`.

    Every two of them must be ordered: by the design (`ORDERED_BY_DEPENDS_ON` - one reaches the other
    through `depends_on`) or by the schedule (`ORDERED_BY_FANOUT` - the pair is not in `together`, the
    pairs the dispatcher had in flight at the same time: a write-set hold, a story that runs alone, the
    cap). `together` `None` says no schedule was recorded, and then only the design can order a pair.
    `by` names `depends_on` when the design alone orders all of them, `fanout` when the schedule was
    needed for a pair.

    **An order is a fact about the tree only when the earlier patch landed.**
    `unlanded` is the stories whose patch is not in the tree (`partial_landing_stories`: it did not
    apply, or it applied and kept the tree's differing version of a file it adds, and no later landing
    recovered it). **Per path**: `unlanded` may be `partial_landing_paths`' mapping,
    story -> the paths of its patch that are not in the tree, or `None` for the whole story; with
    `path`, the path this claim is about, a story is unlanded here only when one of its paths is that
    path (`path_match`: both placed in `workspace` and compared exactly, the trailing
    components only for a path that cannot be placed; a claim spelled from inside its
    repository is placed through the story's own, `repositories` - `story_repositories`), so one
    failed section of a patch, or an unrelated file kept as it was, leaves the story's other claims
    ordered. Without `path`, or with the story names alone, the fact is per
    story. The earlier story of a pair is the one the other depends on, else the one earlier
    in `started` (the dispatcher's start order), else the one the claim names first. The rule is the
    same for both kinds of order, because the later story is built on the patches that landed whatever
    ordered the two; the later story's own landing is its own partial and changes nothing here. On a
    layout without a landing step - the children edit one shared tree - `unlanded` is empty.

    **A dependency cycle orders nothing**: when each of two stories reaches the other
    through `depends_on` neither is the earlier one, so the pair is unordered - `UNORDERED_CYCLE`.

    Unordered answers `(False, None, reason, not_landed)`: `UNORDERED_TOGETHER` or
    `UNORDERED_NO_SCHEDULE` first (`not_landed` empty), then `UNORDERED_CYCLE` (`not_landed` empty),
    else `UNORDERED_NOT_LANDED` with the earlier stories whose patch is missing, in the claim's
    order. Pure; never raises.
    """
    by = ORDERED_BY_DEPENDS_ON
    missing = {s for s in unlanded if _unlanded_at(s, path, unlanded, workspace, repositories)}
    cycle = False
    position = {sid: index for index, sid in enumerate(started)}
    not_landed: list[str] = []
    for index, one in enumerate(stories):
        for two in stories[index + 1 :]:
            one_after, two_after = _reaches(one, two, depends_on), _reaches(two, one, depends_on)
            if one_after and two_after:
                cycle = True
                continue
            if one_after or two_after:
                earlier = [two if one_after else one]
            elif together is None:
                return False, None, UNORDERED_NO_SCHEDULE, []
            elif frozenset((one, two)) in together:
                return False, None, UNORDERED_TOGETHER, []
            else:
                by = ORDERED_BY_FANOUT
                later_first = one in position and two in position and position[two] < position[one]
                earlier = [two if later_first else one]
            not_landed.extend(s for s in earlier if s in missing and s not in not_landed)
    if cycle:
        return False, None, UNORDERED_CYCLE, []
    if not_landed:
        return False, None, UNORDERED_NOT_LANDED, [s for s in stories if s in not_landed]
    return True, by, None, []


def claim_order(
    stories: Sequence[str],
    depends_on: Mapping[str, Sequence[str]],
    together: Collection[frozenset[str]] | None,
    *,
    unlanded: Collection[str] | Mapping[str, Collection[str] | None] = (),
    started: Sequence[str] = (),
    path: str | None = None,
    workspace: str | os.PathLike[str] | None = None,
    repositories: Mapping[str, str] | None = None,
) -> tuple[bool, str | None]:
    """Whether the stories listing one path were ordered, and by what:
    `claim_reading`'s first two answers - `(True, "depends_on" | "fanout")` or `(False, None)`."""
    ordered, by, _, _ = claim_reading(
        stories,
        depends_on,
        together,
        unlanded=unlanded,
        started=started,
        path=path,
        workspace=workspace,
        repositories=repositories,
    )
    return ordered, by


def claimed_files(
    findings: Sequence[str],
    depends_on: Mapping[str, Sequence[str]],
    together: Collection[frozenset[str]] | None,
    *,
    unlanded: Collection[str] | Mapping[str, Collection[str] | None] = (),
    started: Sequence[str] = (),
    workspace: str | os.PathLike[str] | None = None,
    repositories: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Every "path claimed by n stories" finding as an entry, and the findings that stay.

    An entry is `{"path", "stories", "ordered", "by"}` (`claim_reading`); `by` is `None` on an
    unordered one, which also carries `reason` (`UNORDERED_TOGETHER`, `UNORDERED_NO_SCHEDULE`,
    `UNORDERED_NOT_LANDED` or `UNORDERED_CYCLE`) and, for `UNORDERED_NOT_LANDED`,
    `not_landed` - the earlier stories whose patch is not in the tree, read for the entry's own path
    when `unlanded` is `partial_landing_paths`' mapping; an entry whose path is a
    recorded landing path of one of its stories says how it was matched - `path_match`: `exact`
    (both placed in `workspace`), `repository` (the claim placed through its story's own
    repository - `repositories`, `story_repositories`) or `trailing` (`path_match`). A claim of
    ordered stories - a later story editing a file an earlier one created - is
    expected, so its sentence leaves the findings and the entry keeps the fact; an unordered claim
    stays a finding, as does every other sentence, in the order given. A sentence this
    cannot read back stays a finding. Pure.
    """
    entries: list[dict[str, Any]] = []
    kept: list[str] = []
    for finding in findings:
        match = _CLAIMED_TWICE.match(finding) if isinstance(finding, str) else None
        if match is None:
            kept.append(finding)
            continue
        try:
            path = str(ast.literal_eval(match["path"]))
        except ValueError, SyntaxError:
            kept.append(finding)
            continue
        stories = [s for s in (part.strip() for part in match["stories"].split(",")) if s]
        ordered, by, reason, not_landed = claim_reading(
            stories,
            depends_on,
            together,
            unlanded=unlanded,
            started=started,
            path=path,
            workspace=workspace,
            repositories=repositories,
        )
        entry: dict[str, Any] = {"path": path, "stories": stories, "ordered": ordered, "by": by}
        # How the claim's spelling was matched to a recorded landing path, when one was.
        matched = claim_path_match(stories, path, unlanded, workspace, repositories)
        if matched:
            entry["path_match"] = matched
        if not ordered:
            entry["reason"] = reason
            if not_landed:
                entry["not_landed"] = not_landed
            kept.append(finding)
        entries.append(entry)
    return entries, kept


#: The fan-out record's exact counts: the trace line caps every list, these say
#: what the lists held.
FINDING_COUNTS = "finding_counts"

#: The fan-out record's shape version, written beside the counts: a count the
#: record omits at zero to save bytes of its trace line (`path_match`) reads zero on a versioned
#: record and "not recorded" on one without a version. 1 = the counts with `path_match`
#: omitted at zero. Raised when a count is added or a count's meaning changes.
RECORD_SHAPE = "shape"
RECORD_SHAPE_VERSION = 1


def finding_counts(record: Mapping[str, Any]) -> dict[str, Any]:
    """The exact counts of the fan-out record's findings, written beside its
    lists so a reader of the capped trace line (`_capped_for_trace`) never recounts a cut list:
    the lengths of `findings`, `claimed_files` and `claimed_paths`, `path_claimed_twice` (the
    unordered claims) and `path_edited_in_order` (the ordered ones), `ordered_by` (`by` -> claims)
    and `unordered_by` (`reason` -> claims), and `path_match`: how many claims met a
    recorded landing path by each match (`exact`, `repository`, `trailing` - the last is how often
    the fallback decided), present only when a claim met one: the trace line carries these counts
    and is held to its byte budget, so a fan-out without such a claim writes no zeros. Zeros and
    empty mappings on a record without the lists. Pure; never raises."""

    def listed(key: str) -> list[Any]:
        value = record.get(key)
        return value if isinstance(value, list) else []

    files = [f for f in listed("claimed_files") if isinstance(f, Mapping)]
    ordered = [f for f in files if f.get("ordered") is True]
    unordered = [f for f in files if f.get("ordered") is not True]
    ordered_by: dict[str, int] = {}
    for entry in ordered:
        ordered_by[str(entry.get("by"))] = ordered_by.get(str(entry.get("by")), 0) + 1
    unordered_by: dict[str, int] = {}
    for entry in unordered:
        reason = str(entry.get("reason"))
        unordered_by[reason] = unordered_by.get(reason, 0) + 1
    counts: dict[str, Any] = {
        "findings": len(listed("findings")),
        "claimed_files": len(files),
        "claimed_paths": len(listed("claimed_paths")),
        PATH_CLAIMED_TWICE: len(unordered),
        PATH_EDITED_IN_ORDER: len(ordered),
        "ordered_by": ordered_by,
        "unordered_by": unordered_by,
    }
    matched = {kind: sum(1 for f in files if f.get("path_match") == kind) for kind in PATH_MATCHES}
    if any(matched.values()):
        counts["path_match"] = matched
    return counts


def note_claimed_paths(ledger: Any, findings: Any) -> None:
    """Note every "path claimed by n stories" finding of the fan-out record as left standing:
    it landed, nothing re-asks it, `status.md` lists it. The record's findings hold only
    the unordered claims (`claimed_files`): stories that ran together, or an earlier story
    whose patch did not land. Never raises."""
    for finding in findings if isinstance(findings, list) else []:
        if isinstance(finding, str) and CLAIMED_TWICE_MARK in finding:
            note_standing(ledger, DEVELOPER_NODE, PATH_CLAIMED_TWICE, finding.split(";", 1)[0])


def _note_held(held_by: dict[str, list[str]], story: str, *reasons: str) -> None:
    """Add `reasons` to `held_by[story]`, deduped, first-seen order."""
    seen = held_by.setdefault(story, [])
    seen.extend(r for r in reasons if r not in seen)


def _blocked_by_failure(
    backlog: DesignBacklog, writes: Mapping[str, Sequence[str]] | None = None
) -> dict[str, str]:
    """`story -> why`, for every not-started row a failure keeps from ever becoming ready.

    A row whose dependency is `error` — or whose dependency is itself blocked, transitively — can never
    satisfy `ready`; and while a `P0` row is `error` the P0 gate never opens, so every non-P0 row is
    blocked too. These are the stories the loop must **not** force (there is nothing to build on) and
    must still give an outcome (the node completes; the merge reports them `missing`).
    With `writes` a failed P0 blocks only the non-P0 rows `ready` would hold behind
    it — its repository, a nested path, or every row when either side declares no write set; a story in
    another repository is not blocked.
    """
    status = {row.id: row.status for row in backlog.rows}
    failed_p0 = [row.id for row in backlog.rows if row.priority == "P0" and row.status == ERROR]
    behind_p0 = (
        None if writes is None or not failed_p0 else p0_hold_reasons(backlog, writes, p0=failed_p0)
    )
    blocked: dict[str, str] = {}
    changed = True
    while changed:
        changed = False
        for row in backlog.rows:
            if row.status != NOT_STARTED or row.id in blocked:
                continue
            if failed_p0 and row.priority != "P0" and (behind_p0 is None or row.id in behind_p0):
                blocked[row.id] = (
                    f"the P0 {_plural(len(failed_p0), 'story', 'stories')} {', '.join(failed_p0)} "
                    f"produced no plan, so nothing else could start"
                )
                changed = True
                continue
            culprits = [
                f"{dep} {'produced no plan' if status.get(dep) == ERROR else 'was not run'}"
                for dep in row.depends_on
                if status.get(dep) == ERROR or dep in blocked
            ]
            if culprits:
                blocked[row.id] = (
                    f"its {_plural(len(culprits), 'dependency', 'dependencies')} {'; '.join(culprits)}"
                )
                changed = True
    return blocked


def _offer_when_stuck(
    backlog: DesignBacklog,
    tasks: Mapping[str, Any],
    writes: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[str], str | None]:
    """What to start when nothing is ready, nothing is running, and not-started stories remain.

    `ready` is a predicate over a design's own ordering claims, and `UserStory.depends_on` is validated
    nowhere — so a design that reaches here may declare a dependency on a story it does not contain, a
    cycle, or a `P0` story that waits on a `P1` one. Those stories are built rather than refused: the
    schedule places what it cannot order **last, with a finding**, and this is that last wave being run.

    Two readings, in order, and both exclude the stories a *failure* blocks (`_blocked_by_failure`):

    - **`p0-relaxed`** — a `P0` story is open and waits, directly or through other stories, on a story
      whose own dependencies are all done. Getting the P0 story done *is* building what it waits on, so
      that story is offered although it is not P0. Nothing outside the P0 stories' dependency closure is.
    - **`forced`** — the remaining not-started stories (under the P0 gate, only P0 ones and their
      closure) in backlog order: a cycle, or a dependency the design does not declare. The first of them
      starts with its dependencies not done, and says so in a finding.

    Returns `([], None)` when nothing can be offered, which ends the loop.

    With `writes` "under the P0 gate" means the rows an open P0 holds by write set
    (`p0_hold_reasons`); a row no P0 holds stays a candidate outside the closure, and failures block as
    `_blocked_by_failure(backlog, writes)` says.
    """
    blocked = _blocked_by_failure(backlog, writes)
    candidates = [
        row
        for row in backlog.rows
        if row.status == NOT_STARTED and row.id in tasks and row.id not in blocked
    ]
    if not candidates:
        return [], None
    done = {row.id for row in backlog.rows if settled(row.status)}
    p0_open = [row.id for row in backlog.rows if row.priority == "P0" and not settled(row.status)]
    if p0_open:
        needed = set(p0_open)
        frontier = list(p0_open)
        while frontier:
            sid = frontier.pop()
            if not backlog.has(sid):
                continue
            for dep in backlog.row(sid).depends_on:
                if dep not in needed:
                    needed.add(dep)
                    frontier.append(dep)
        free = (
            set()
            if writes is None
            else {row.id for row in candidates} - set(p0_hold_reasons(backlog, writes))
        )
        candidates = [row for row in candidates if row.id in needed or row.id in free]
        satisfied = [row.id for row in candidates if all(dep in done for dep in row.depends_on)]
        if satisfied:
            return satisfied, "p0-relaxed"
    return [row.id for row in candidates], "forced" if candidates else None


def _outcome_of(story: str, task: asyncio.Future[Any]) -> _ChildOutcome:
    """A finished child task as an outcome. `Exception` becomes a finding; anything else propagates.

    `_child` catches `Exception` itself — so a failed child's tokens are still harvested — and the arm
    below covers what it did not. A `CancelledError`, a `KeyboardInterrupt` or a
    `SystemExit` is **not** absorbed: `task.result()` re-raises it and the loop re-raises it in turn,
    because the CLI's cancellation handling and `autonomous_agent/harness/abx_harness.py`'s `asyncio.wait_for` both
    depend on it still being in flight when this frame unwinds. Reporting a fan-out about a run that was
    *killed* would make a killed trial journal as a scored completion.
    """
    try:
        result = task.result()
    except Exception as exc:  # noqa: BLE001 - see the docstring; never BaseException
        return _ChildOutcome(story, None, None, _why(exc))
    if isinstance(result, _ChildOutcome):
        return result
    return _ChildOutcome(story, None, None, f"unexpected result {type(result).__name__}")


def _why(exc: BaseException) -> str:
    """`Type: message`, on one line, bounded — and it cannot raise.

    Flattened because these strings are findings in `trace.jsonl` and in the fan-out record, both read a
    line at a time, and a provider message can be a whole stack trace or a quoted conversation.

    Bounded through `activity.truncate` so a reader grepping the log meets one spelling of "truncated
    here". Guarded because `str(exc)` is arbitrary provider code, and this runs on the path that stops
    one child's failure ending the run.
    """
    try:
        return truncate(" ".join(f"{type(exc).__name__}: {exc}".split()))
    except Exception:  # noqa: BLE001 - a lost description must not become a lost run
        try:
            return type(exc).__name__
        except Exception:  # noqa: BLE001
            return "unknown exception"


#: How many entries of any one list in the fan-out record reach `trace.jsonl`. 20 to match
#: `activity.MAX_LIST_ITEMS`' own convention for a nested list, so a reader meets one cap rather than two.
#: The ledger copy is uncapped.
_TRACE_LIST_CAP = 20


def _capped_for_trace(
    record: Mapping[str, Any], envelope: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The record with every list capped, and a line per cap saying what was dropped. Cannot raise.

    A truncated list gets a final entry naming the count rather than simply ending. Nothing else about
    the record is changed: `log_audit_event` already truncates the strings.

    The line is capped as a whole too. When the line - `envelope` (the event's own keys) and the
    capped record - is over `activity.MAX_EVENT_BYTES`, the heaviest list or mapping keeps half its
    entries, again and again until the line fits or no list holds an entry; each still ends with the
    count it dropped, and `truncated_here` names the budget and what each shortened list kept. A line
    that fits under the per-list cap is not shortened further.
    """
    keep: dict[str, int] = {}
    out = _capped_lists(record, keep)
    try:
        for _ in range(8 * max(len(record), 1)):
            if len(json.dumps({**(envelope or {}), **out}).encode()) <= MAX_EVENT_BYTES:
                break
            sized = {
                key: len(json.dumps(out[key]))
                for key, value in record.items()
                if isinstance(value, list | Mapping) and _kept(value, keep.get(key)) > 0
            }
            if not sized:
                break
            heaviest = max(sized, key=lambda key: sized[key])
            keep[heaviest] = _kept(record[heaviest], keep.get(heaviest)) // 2
            out = _capped_lists(record, keep)
    except Exception:  # noqa: BLE001 - an unmeasurable line keeps the per-list cap
        return _capped_lists(record, {})
    return out


def _kept(value: Any, keep: int | None) -> int:
    """How many entries of one list or mapping the trace line keeps."""
    return min(len(value), _TRACE_LIST_CAP if keep is None else keep)


def _capped_lists(record: Mapping[str, Any], keep: Mapping[str, int]) -> dict[str, Any]:
    """`record` with every list and mapping cut to the per-list cap, or to `keep[key]` where the
    line's byte budget asked for fewer, and `truncated_here` saying what was dropped."""
    out: dict[str, Any] = {}
    dropped: list[str] = []
    for key, value in record.items():
        cap = _kept(value, keep.get(key)) if isinstance(value, list | Mapping) else 0
        if isinstance(value, list) and len(value) > cap:
            out[key] = [*value[:cap], f"«{len(value) - cap} more»"]
            dropped.append(f"{key} ({len(value)})")
        elif isinstance(value, Mapping) and len(value) > cap:
            # The per-story `verification` is a mapping keyed by story: capped the same way.
            kept = list(value.items())[:cap]
            out[key] = {**dict(kept), "«more»": f"«{len(value) - cap} more»"}
            dropped.append(f"{key} ({len(value)})")
        else:
            out[key] = value
    if dropped:
        out["truncated_here"] = (
            f"this trace line caps each list at {_TRACE_LIST_CAP}; "
            f"{', '.join(dropped)} {'is' if len(dropped) == 1 else 'are'} longer, and "
            f"ledger.json's `{LEDGER_FAN_OUT}` holds all of them"
        )
        if keep:
            out[
                "truncated_here"
            ] += f"; the line is held to {MAX_EVENT_BYTES} bytes, so " + ", ".join(
                f"{key} keeps {n}" for key, n in keep.items()
            )
    return out


def _design_of(site: _PayloadSite) -> Design | None:
    """The located payload's design as a validated `Design`, or `None`. Cannot raise.

    Validated rather than read as a dict, because `partition_stories` and `check_wave_disjoint` read
    `.id`, `.depends_on` and `.writes_under` as *attributes* — so any story-shaped object works — and a
    dict silently answers every `getattr` with the default, which would drop every story and fan out to
    nothing. That is the failure this call converts into a `None` the caller can see.

    The payload comes from `design_gate`, which built it from a `Design` it had already validated, so
    `None` is not expected.
    """
    try:
        return Design.model_validate(site.payload[DESIGN_KEY])
    except Exception:  # noqa: BLE001 - an unrecoverable design is `None`, never a lost run
        return None


def plan_is_empty(plan: Any) -> bool:
    """A plan with tasks, none ticked, and no path in its implementation.

    The same arithmetic `_plan_comment` writes into the row, read as a predicate. On a validated `TaskPlan`
    "no tick" already implies "no implementation" (the contract refuses an implementation whose plan ticks
    nothing), so the paths are read for the definition's sake, not for a case the contract lets through.
    A plan with no tasks at all is not empty by this definition - there is nothing to retry over - and the
    contract forbids that shape too. Never raises: a stand-in without the attributes reads as not empty.
    """
    tasks = getattr(plan, "tasks", None) or []
    if not tasks or any(getattr(task, "done", False) for task in tasks):
        return False
    impl = getattr(plan, "implementation", None)
    for field in ("files_added", "files_modified", "tests_added"):
        if getattr(impl, field, None):
            return False
    return True


def child_built(plan: Any) -> bool:
    """Whether a child's plan says it built: a ticked task, or a path in its implementation.
    Never raises: a stand-in without the attributes reads as not built."""
    if any(getattr(task, "done", False) for task in getattr(plan, "tasks", None) or []):
        return True
    impl = getattr(plan, "implementation", None)
    return any(getattr(impl, field, None) for field in sorted(_PATH_FIELDS))


def _plan_comment(plan: TaskPlan) -> str:
    """The Comment cell of a `done` row: what the child reported, counted — never verified. Also the
    child's own build verdict (`built ✓ / ✗ / —`) and how many pre-existing failures it declared
    repaired."""
    ticked = sum(1 for t in plan.tasks if t.done)
    impl = plan.implementation
    files: set[str] = set()
    for field in ("files_added", "files_modified", "tests_added"):
        files.update(getattr(impl, field, None) or ())
    comment = f"{ticked}/{len(plan.tasks)} tasks ticked · {len(files)} {_plural(len(files), 'file', 'files')}"
    comment += f" · built {built_mark(plan.verification.built)}"
    if plan.verification.repaired:
        comment += f" · {len(plan.verification.repaired)} repaired"
    return comment


def built_mark(built: bool | None) -> str:
    """`✓`, `✗` or `—` for a verification's `built`: the one spelling the backlog row, `tasks.md`'s
    table and `status.md` share."""
    return "—" if built is None else ("✓" if built else "✗")


class _Board:
    """The design backlog as the dispatcher moves it, and the two documents that follow every move.

    `move` is `design_backlog.set_status` plus publication: the structured backlog
    under `ledger[DESIGN_BACKLOG_KEY]`, `DESIGN_BACKLOG.md` re-rendered whole, and the moved story's
    `design_tasks/<id>.md` re-rendered with its new log line — so the document on disk is the progress
    report at any moment. A publication failure is a finding on the run and never a raise: this frame
    sits on the path of paid children, and a run directory that cannot be written costs the report, not
    the plans. With no ledger nothing is published and the backlog moves in memory only.
    """

    def __init__(
        self,
        backlog: DesignBacklog,
        *,
        ledger: RunLedger | None,
        stories: Mapping[str, UserStory],
        impacts: Sequence[Impact],
        findings: list[str],
    ) -> None:
        self.backlog = backlog
        self.ledger = ledger
        self.stories = stories
        self.impacts = list(impacts)
        self.findings = findings

    def move(self, story_id: str, status: str, *, note: str, comment: str | None = None) -> None:
        self.backlog = set_status(self.backlog, story_id, status, note=note, comment=comment)
        self._publish(story_id, status)

    def hold(self, story_id: str, reasons: Sequence[str]) -> None:
        """One log line on the row when a story is first held, with the reasons;
        the status stays. Never raises (a row this backlog lacks is no line)."""
        if not self.backlog.has(story_id):
            return
        status = self.backlog.row(story_id).status
        self.move(story_id, status, note=f"{HELD_NOTE_PREFIX}{', '.join(reasons)}")

    def _publish(self, story_id: str, status: str) -> None:
        if self.ledger is None:
            return
        try:
            self.ledger[DESIGN_BACKLOG_KEY] = self.backlog.as_dict()
            run_id = str(self.ledger.get("run_id") or "—")
            write_artifact(
                self.ledger,
                DESIGN_BACKLOG_DOCUMENT,
                render_design_backlog(self.backlog, run_id=run_id),
            )
            story = self.stories.get(story_id)
            if story is not None:
                write_artifact(
                    self.ledger,
                    task_document(story_id),
                    render_design_task(
                        self.backlog, story, self.impacts, stories=list(self.stories.values())
                    ),
                )
        except Exception as exc:  # noqa: BLE001 - the report must never cost the plans
            self.findings.append(
                f"the design backlog could not be re-rendered after {story_id} moved to {status}: "
                f"{_why(exc)}"
            )


class DevPool(MultiAgentBase):
    """The `developer` node as one Agent per user story, merged back into one plan.

    A `MultiAgentBase` and not an `Agent`: this node has to *own* several Agents, and an `Agent`
    subclass owning peers would have to decide what its own conversation was.

    **Always `Status.COMPLETED`.** `Graph._build_node_input` includes a dependency's payload only when
    `edge.from_node in self.state.completed_nodes`, so a `FAILED` result would hand `task_gate` the
    stakeholder prompt instead of a plan — the merged work would exist and be unreachable. **A partial
    fan-out is therefore signalled in the payload and in the record, never in the status.**

    **Exactly one `results` entry, carrying exactly one merged plan.**
    `NodeResult.get_agent_results()` flattens N entries into N `- Agent: <text>` lines *and discards the
    dict keys*, and `task_gate.parse_task_plan` takes the **first** embedded object with a `tasks` key —
    so N plans would be silently truncated to the first story's, which would then fail whole-run
    requirement coverage.

    **A partially-failed fan-out halts the run.** This node catches each child's `Exception`, keeps the
    story named, merges what came back and reports `COMPLETED`. `task_gate` reads `FAN_OUT_COMPLETE` out
    of the record below and refuses with `terminal.PARTIAL_FAN_OUT` when it is not `True`, so a run that
    lost a story reaches a human under a reason that names what happened. Without that refusal a run
    whose surviving stories happened to cover every requirement would complete with a story absent from
    the plan, because `task_gate` checks story coverage in one direction only.

    **What it does not do.**

    - **A `GuardrailViolation` in a child is not fatal *to its peers*, and is fatal to the run.** One
      child's refusal must not cost its peers the plans they have already produced, but the story it was
      writing is then missing, so the gate refuses: the child survives, the run does not. The *other*
      children's work is delivered as far as `tasks.rejected.json` rather than being thrown away.
    - It does not verify that a child built what it said it built. A refusal here says a story has no
      plan, never that a plan's work happened.
    - `nodes/diff.py` attributes the whole workspace to "one Developer": N children's changes merge
      into one diff unattributably. The diff stays correct; the attribution is lost.
    """

    def __init__(
        self,
        build_child: Callable[..., Any],
        ledger: RunLedger | None,
        fallback: Any = None,
        settings: Settings | None = None,
    ) -> None:
        super().__init__()
        #: `story id -> Agent`, from `roles.factory.developer_factory`. Called once per story at run
        #: time, because the story count does not exist when the graph is built.
        self.build_child = build_child
        #: `story -> writes_under` of the design being fanned out: each child's build scope,
        #: set by `_fan_out` before the first child is built and read by `_child`.
        self._scopes: dict[str, list[str]] = {}
        #: `claimed_path_pairs` of the run, set by `_run` before any child starts.
        self._claimed_paths: list[dict[str, str]] = []
        #: What orders two stories: the design's `depends_on` per story, and the
        #: pairs `_run` had in flight at the same time (`None` until a schedule ran).
        self._depends_on: dict[str, list[str]] = {}
        self._ran_together: set[frozenset[str]] | None = None
        #: The order `_run` started the stories in: which of two is the earlier.
        self._started: list[str] = []
        #: Where the fan-out record and every trace event land. `None` on the ledger-less dry-run build
        #: path, which `activity.log_audit_event` already no-ops for.
        self.ledger = ledger
        #: The single Developer `Agent`, run **instead** of a fan-out when this node cannot find a design
        #: in its own input. See `invoke_async`. `None` leaves that case with no plan at all.
        self.fallback = fallback
        #: Read for two decisions: whether a child authors its story's plan in segments (`_child`), and
        #: how many children run at once (`_run`, `developer_concurrency` — `None` under
        #: `agentcore` is unbounded). Optional, and `None` means one call per child,
        #: under `WAVE_LIMIT` — the dry-run build path and every stand-in
        #: dispatcher in the tests pass none.
        self.settings = settings
        self.name = DEVELOPER_NODE

    async def invoke_async(
        self, task: Any, invocation_state: dict[str, Any] | None = None, **kwargs: Any
    ) -> MultiAgentResult:
        """Fan out over the design's stories, merge what comes back, and never raise for a decision.

        The sequence:

        1. **Find the design: on the ledger first, then in this node's own input.** `ledger["design"]`
           is what `design_gate` stashes on accept (its payload is a note that carries
           none); the JSON scan of the input is the fallback for a recorded input without the stash. Not
           `nodes.base.task_text`, which discards the `Original Task:` block — that block is the
           stakeholder's prompt and a child must be sent it.
           If neither holds a design, the fan-out runs the single Developer instead (see 2) rather than
           refusing: a fan-out which refuses is strictly worse than not fanning out.
        2. **Record the node's input once**, through `handoffs.record_node_input`, because there is no
           single receiving Agent to hang a `NodeInputRecorder` on and N children under one filename
           would leave `sa_to_dev.md` holding whichever slice was written first. Skipped on the fallback
           path, where the single Developer's own recorder does it.
        3. **Split** with `partition_stories` and **check** with `check_wave_disjoint` — for the
           **record**: the partition verdict, the proposed first wave, the overlaps and every finding are
           what a reader of the record sees. They do not decide who runs beside whom; the loop in 6
           does, at run time.
        4. **Take the backlog** (`_backlog_for`): `ledger["design_backlog"]` when `design_gate` recorded
           one, else `design_backlog(design, ledger["delivery"] or delivery_schedule(design))`. Its row
           order is the delivery schedule's, and is the assignment order.
        5. **Write each child's story note, and record the notes** through `handoffs.record_slice_inputs`.
           Every child's task is built here rather than inside `_child`, so the notes exist as data before
           any child runs and the record cannot disagree with what was sent. `sa_to_dev.md` alone would be
           an input **no child received**; see `handoffs.SA_TO_DEV_SLICES`. The task is `_story_note`,
           and the design's text stays on the pages.
        6. **Run** the readiness loop (`_run`): start what `ready()` offers and `_held_by` allows, up to
           the cap (none under `agentcore`); `asyncio.wait(FIRST_COMPLETED)` frees a slot; repeat
           until every story has an outcome.
        7. **Merge** with `merge_task_plans` and return one payload.

        **A failure is a finding, and no sibling is ever cancelled for it.** Fail-fast would cancel peers
        mid-flight, and a cancelled child has already part-written the shared workspace — a tree nothing
        can describe. So every child runs to its own end and a failure becomes a finding. The one thing
        that is *not* absorbed is a `BaseException` which is not an `Exception`: an `asyncio.CancelledError`
        or a `KeyboardInterrupt` is re-raised, because the CLI's cancellation handling and
        `autonomous_agent/harness/abx_harness.py`'s `asyncio.wait_for` both depend on it still being in flight when this frame
        unwinds. Swallowing one would report a fan-out about a run that was *killed*. On that
        one path the children still running **are** cancelled before the re-raise; a killed run has no
        result to protect.

        **Each child gets its own `invocation_state` copy.** The
        Graph creates one `invocation_state` dict and the SDK does not copy it; the event loop writes
        `invocation_state["agent"] = self`, and `tools/decorator.py` reads that back to fill a tool's
        `agent` argument. Two concurrent children on one dict leave that slot holding whichever wrote
        last, so a tool call could be handed a peer. Copies also keep the
        keys the SDK adds out of whatever the caller passed, which in this pipeline is the ledger.

        **The copy is shallow.** It
        separates the *top-level* keys, which is where that collision happens and where every
        key this pipeline puts in the dict lives. It does not separate a nested value the SDK created
        earlier and left in place — `request_state` is such a dict, created once by the first node that ran
        — so all N children see the same object under that key. No writer in this pipeline reaches it; a
        deep copy would also copy the
        ledger's own nested state and hide from the caller everything a child recorded in it.
        """
        blocks = _blocks_of(task)
        site = _locate_payload(blocks)
        design = _design_from_ledger(self.ledger)
        if design is None and site is not None:
            design = _design_of(site)
        if design is None:
            return await self._without_a_design(task, invocation_state, kwargs)

        # Guarded on the ledger: the dry-run build path has no run to write into, and a recorder with
        # nowhere to put a file records nothing rather than inventing a directory
        # (`handoffs._artifacts_root`).
        if self.ledger is not None:
            record_node_input(
                self.ledger, task, filename=SA_TO_DEV, prompt_file=DEVELOPER_PROMPT_FILE
            )
        # **One mapping from story id to story, built first, and everything below reads it.** First-wins,
        # to agree with `partition_stories`: it keeps the *first* occurrence of a duplicated story id and
        # reports the later one as unassignable, so the object assigned has to be the first one too.
        #
        # It is built **before** the disjointness check, so the check reads the write set of the story
        # that is actually built: a last-wins mapping of a duplicated id would compare the wrong
        # story's paths. `UserStory.id` is validated nowhere and has no uniqueness guarantee.
        by_id: dict[str, UserStory] = {}
        for story in design.stories:
            by_id.setdefault(story.id, story)

        partition = partition_stories(design.stories)
        declared = {sid: story.writes_under for sid, story in by_id.items()}
        self._scopes = {sid: list(paths) for sid, paths in declared.items()}
        disjoint = check_wave_disjoint(partition.wave, declared)
        backlog, sourcing = self._backlog_for(design, by_id)
        # The backlog's row order is the delivery schedule's, and it is the assignment order — every
        # distinct story id has a row (`_backlog_for` guarantees it), so `scheduled` is `by_id`'s keys in
        # that order and nothing is dropped between the two.
        scheduled = [row.id for row in backlog.rows if row.id in by_id]

        # Built once, before anything runs, so the recording below is the bytes that were sent rather than a
        # second derivation of them. Each child's note names the pages of the requirements its story cites,
        # resolved against the ids `req_gate` wrote (or, on a recorded input, the briefs the payload carried).
        remaining = self._extend_for_fan_out(design)
        known = _known_requirement_ids(self.ledger, site)
        baseline = _baseline_from_ledger(self.ledger)
        prefetched = self.ledger.get(PREFETCH_KEY) if self.ledger is not None else None
        # The whole list of pre-fetched pages, which the hand-off note carries for every
        # reader; a child is handed the pages of its own story's surfaces (`own_pages`).
        listed = prefetch_lines(prefetched)
        repeated = [
            *space_ids_lines(self.ledger.get(RUN_SPACES_KEY) if self.ledger is not None else None),
            # The pre-fetched page list, which the hand-off note and the story note both carry.
            *listed,
        ]
        own_pages = {
            story_id: story_prefetch_lines(
                prefetched,
                story_page_surfaces(
                    design,
                    story_id,
                    str((self.ledger or {}).get("workspace") or "") or None,
                    (self.ledger or {}).get(SCOPE_KEY),
                ),
            )
            for story_id in scheduled
        }
        # Whether the design's guidance page settles how tasks are written here.
        handed = guidance_handed(design)
        tasks = {
            story_id: child_first_message(
                blocks,
                site,
                _story_note(
                    by_id[story_id],
                    design,
                    _requirement_ids_for(by_id[story_id], known),
                    prefetch=prefetched,
                    remaining_s=remaining,
                    run_spaces=(
                        self.ledger.get(RUN_SPACES_KEY) if self.ledger is not None else None
                    ),
                    own_pages=own_pages[story_id][0],
                    guidance_handed=handed,
                ),
                story=story_id,
                # The preflight entries under this story's own write set, and the page.
                baseline=baseline,
                writes_under=declared.get(story_id) or (),
                ledger=self.ledger,
                # The run's spaces - the estate's repository list - once per message.
                once=repeated,
                # How many impact rows the note names, of how many; how many pre-fetched pages it
                # names, of how many; whether the guidance answer was handed.
                facts={
                    **impact_counts(by_id[story_id], design),
                    **own_pages[story_id][1],
                    "guidance_handed": handed,
                },
                withheld=listed,
            )
            for story_id in scheduled
        }
        if self.ledger is not None:
            record_slice_inputs(
                self.ledger,
                [(story_id, tasks[story_id]) for story_id in scheduled],
                prompt_file=DEVELOPER_PROMPT_FILE,
            )

        run = await self._run(
            backlog,
            tasks,
            declared,
            invocation_state,
            stories=by_id,
            impacts=list(getattr(design.blast_radius, "impacts", None) or ()),
        )
        # `len(design.stories)` and not `len(by_id)`: the difference between them **is** the number of
        # stories nobody could assign, which is a completeness fact. See `_merged`.
        return self._merged(
            run.outcomes,
            run.wave,
            run.tail,
            partition,
            disjoint,
            len(design.stories),
            max_concurrent=run.max_concurrent,
            scheduling=[*sourcing, *run.findings],
            failed=run.failed,
            attempts=run.attempts,
            stopped=run.stopped,
            held_by=run.held_by,
            budget_stopped=run.budget_stopped,
            not_run_budget=run.not_run_budget,
        )

    def _extend_for_fan_out(self, design: Design) -> float | None:
        """Extend the run's budget to `elapsed + depth × story floor +
        integration floor` within the ceiling, `budget/phase` recorded; the remaining seconds after it,
        or `None` without a ledger or settings (no budget to speak of). Depth is `design_gate`'s
        `ledger["shape"]["depth"]`, else measured here. Never raises."""
        if self.ledger is None or self.settings is None:
            return None
        try:
            run = budget_for(self.ledger, self.settings)
            stashed = self.ledger.get(SHAPE)
            depth = stashed.get("depth") if isinstance(stashed, dict) else None
            if not isinstance(depth, int):
                depth = shape_report(design.stories, self.settings.shape_thresholds).depth
            need = fanout_budget_s(
                depth, self.settings.story_floor_s, self.settings.integration_floor_s
            )
            run.extend_to(run.elapsed_s() + need, f"fanout: depth {depth}")
            return run.remaining_s()
        except Exception:  # noqa: BLE001 - an unreadable budget leaves the fan-out as it was
            return None

    def _backlog_for(
        self, design: Design, story_ids: Iterable[str]
    ) -> tuple[DesignBacklog, list[str]]:
        """The backlog this node schedules: `design_gate`'s when it recorded one, else built here.

        `ledger["design_backlog"]` is what `design_gate` writes on accept and what
        `DESIGN_BACKLOG.md` renders, so scheduling *that* object is what makes the document on disk and
        the order the children ran agree. It is taken only when it carries a row for every story this node
        is about to assign — a copy that does not (a ledger `resume` restored from another design, a hand
        edit, a malformed value) would leave a story with no row and so no `ready` verdict ever, which is
        a story silently never built. Then, and on a ledger without the key (the ledger-less dry-run
        build), the backlog is built from the design and the delivery
        schedule — `ledger["delivery"]` when `design_gate` recorded it, else computed — exactly as the gate
        would have. Either way the reason is a finding, and this never raises.

        **This method writes neither key.** The backlog it returns is the caller's own copy; `_Board`
        persists the statuses into `ledger["design_backlog"]` and re-renders the document as rows move.
        """
        findings: list[str] = []
        ledger = self.ledger
        if ledger is not None and DESIGN_BACKLOG_KEY in ledger:
            try:
                recorded = DesignBacklog.from_dict(ledger[DESIGN_BACKLOG_KEY])
            except Exception as exc:  # noqa: BLE001 - a ledger value is arbitrary after `resume`
                findings.append(
                    f"the design backlog on the ledger could not be read ({_why(exc)}), so the "
                    f"dispatcher rebuilt it from the design and the delivery schedule"
                )
            else:
                absent = [sid for sid in story_ids if not recorded.has(sid)]
                if not absent:
                    return recorded, findings
                findings.append(
                    f"the design backlog on the ledger carries no row for {', '.join(absent)}, so the "
                    f"dispatcher rebuilt it from the design and the delivery schedule"
                )
        schedule = (
            DeliverySchedule.from_dict(ledger[DELIVERY_KEY])
            if ledger is not None and DELIVERY_KEY in ledger
            else delivery_schedule(design)
        )
        return design_backlog(design, schedule), findings

    async def _run(
        self,
        backlog: DesignBacklog,
        tasks: Mapping[str, Any],
        declared: Mapping[str, Sequence[str]],
        invocation_state: dict[str, Any] | None,
        *,
        stories: Mapping[str, UserStory] | None = None,
        impacts: Sequence[Impact] = (),
    ) -> _Scheduled:
        """The `ready` loop, under a cap, reporting every move. Every story gets one outcome.

        Each pass: take what `ready(backlog, writes=declared)` offers — not started, every dependency
        `done`, the P0 gate by write set (`ready_with_reasons`, whose reasons and the
        `write_set` holds below accumulate into `held_by`) —
        in backlog order; start each story `_held_by` allows beside the running ones, until the cap is
        reached, moving its row to `started`; then `asyncio.wait(..., FIRST_COMPLETED)` and, for every child
        that returned, record its outcome and move its row to `done` (a plan) or `error` (no plan after every
        attempt) — through the `_Board`, which re-renders `DESIGN_BACKLOG.md` and the task file on every
        move. The loop ends when nothing is running and nothing can be offered.

        **A terminal failure stops dispatch**: once a story's last attempt has failed, nothing new
        is offered; the children already running finish and are recorded (cancelling one mid-write would
        leave a half-written workspace nothing accounts for); every story not yet started gets a `not run`
        outcome naming the stop, so the merge reports it `missing` and `task_gate` refuses under
        `PARTIAL_FAN_OUT`.

        **Nothing is offered, nothing is running, stories remain** is the other case that needs a decision,
        and `_offer_when_stuck` carries it: a story a *failure* blocks is not started and gets a `not run`
        outcome; a story the design's own ordering could not place (a cycle, an undeclared dependency, a P0
        waiting on a P1) is started anyway, last, with a finding — the delivery schedule's own reading.

        **The cap is `settings.developer_concurrency`, `WAVE_LIMIT` with no settings** — at least 1
        whatever the settings say, or **`None` under `agent_backend = "agentcore"`**: then "a slot is
        free" is always true, every ready, disjoint, P0-gated
        story starts in the first pass, a later-ready story starts the moment it is ready, and the record's
        `max_concurrent` reads `UNBOUNDED` rather than a number. The write-set hold and the P0 gate are
        untouched by the width: they still order the start. **Every child runs to its own end.** The one
        thing that unwinds this frame is a `BaseException` that is not an `Exception` (see `_outcome_of`);
        on that path the children still running are cancelled before the re-raise.

        `wave` is what started in the first pass; `tail` is what started later, then what never started, in
        backlog order — so `wave + tail` is a permutation of `tasks`.
        """
        cap: int | None = (
            self.settings.developer_concurrency if self.settings is not None else WAVE_LIMIT
        )
        retries = max(0, self.settings.developer_retries) if self.settings is not None else 0
        total = 1 + retries
        scratch: list[str] = []
        prefixes = {sid: _prefixes(sid, declared.get(sid) or (), scratch) for sid in tasks}
        running: dict[asyncio.Future[Any], str] = {}
        outcomes: dict[str, _ChildOutcome] = {}
        started: list[str] = []
        first_round: list[str] | None = None
        findings: list[str] = []
        # The paths two stories claim, ordered before any child starts.
        pairs = claimed_path_pairs([row.id for row in backlog.rows if row.id in tasks], prefixes)
        self._claimed_paths = pairs
        # What orders two stories that list one file - the design, or this loop.
        self._depends_on = {row.id: list(row.depends_on) for row in backlog.rows}
        together: set[frozenset[str]] = set()
        self._ran_together = together
        self._started = []
        ordered_after: dict[str, list[str]] = {}
        for pair in pairs:
            ordered_after.setdefault(pair["then"], []).append(pair["first"])
        for then, firsts in ordered_after.items():
            path = next(p["path"] for p in pairs if p["then"] == then)
            findings.append(
                f"{then} and {', '.join(firsts)} claim one path ({path!r}): ordered before fan-out - "
                f"{then} never starts ahead of or beside {'it' if len(firsts) == 1 else 'them'}"
            )
        held: set[str] = set()
        failed: list[str] = []
        stopped = False
        budget_stopped = False
        held_by: dict[str, list[str]] = {}
        board = _Board(
            backlog, ledger=self.ledger, stories=stories or {}, impacts=impacts, findings=findings
        )
        try:
            while True:
                offered: list[str] = []
                reading: str | None = None
                if not stopped and not budget_stopped and self._budget_spent():
                    #: The floor stays reserved; nothing new starts.
                    budget_stopped = True
                if not stopped and not budget_stopped:
                    ready_now, waiting = ready_with_reasons(board.backlog, declared)
                    for sid, reasons in waiting.items():
                        if sid in tasks:
                            first = sid not in held_by
                            _note_held(held_by, sid, *reasons)
                            if first:
                                board.hold(sid, reasons)
                    offered = [sid for sid in ready_now if sid in tasks]
                    if not offered and not running:
                        offered, reading = _offer_when_stuck(board.backlog, tasks, declared)
                        if first_round is None and offered:
                            findings.append(
                                f"no story was ready at the start ({reading}); the scheduler offered "
                                f"{', '.join(offered)} anyway"
                            )
                for sid in offered:
                    if self._budget_spent():
                        budget_stopped = True
                        break
                    # `cap is None` is the unbounded width: a slot is always free.
                    if cap is not None and len(running) >= cap:
                        # Every ready story behind the cap says so - this one and the
                        # ones offered after it, which the round does not reach.
                        for waiting_sid in offered[offered.index(sid) :]:
                            if waiting_sid not in held_by:
                                board.hold(waiting_sid, [HELD_CAP])
                            _note_held(held_by, waiting_sid, HELD_CAP)
                        if sid not in held:
                            held.add(sid)
                            findings.append(
                                f"{sid} was ready but the cap of {cap} was reached; it started when a "
                                f"slot freed"
                            )
                        break
                    why = _held_by(sid, prefixes, list(running.values()))
                    if why is None and running:
                        # An earlier story of an ordered pair that is ready and waiting (held
                        # in this pass) keeps its turn - `running` is not empty, so the loop moves on.
                        ahead = [
                            e
                            for e in ordered_after.get(sid, ())
                            if e in offered and e not in started
                        ]
                        if ahead:
                            why = (
                                f"it claims a path {', '.join(ahead)} claims, and "
                                f"{'that story is' if len(ahead) == 1 else 'those stories are'} "
                                "ordered first"
                            )
                    if why is not None:
                        if sid not in held_by:
                            board.hold(sid, [HELD_WRITE_SET])
                        _note_held(held_by, sid, HELD_WRITE_SET)
                        if sid not in held:
                            held.add(sid)
                            findings.append(
                                f"{sid} was held back when it was ready: {why}; it started when the "
                                f"scheduler next offered it"
                            )
                        continue
                    if reading == "forced":
                        row = board.backlog.row(sid)
                        open_deps = [
                            dep
                            for dep in row.depends_on
                            if not (
                                board.backlog.has(dep) and settled(board.backlog.row(dep).status)
                            )
                        ]
                        findings.append(
                            f"{sid} was started although its "
                            f"{_plural(len(open_deps), 'dependency', 'dependencies')} "
                            f"{', '.join(open_deps)} {'was' if len(open_deps) == 1 else 'were'} not "
                            f"done: the delivery schedule could not place it (see its findings), and a "
                            f"story nobody can order is built last rather than dropped"
                        )
                    elif reading == "p0-relaxed":
                        findings.append(
                            f"{sid} was started while a P0 story is open, because a P0 story depends "
                            f"on it, directly or through another story"
                        )

                    def on_attempt(
                        attempt: int, of: int, why_failed: str, *, _sid: str = sid
                    ) -> None:
                        board.move(
                            _sid, STARTED, note=f"attempt {attempt} of {of} failed: {why_failed}"
                        )

                    child = asyncio.ensure_future(
                        self._child(
                            sid, tasks, invocation_state, total=total, on_attempt=on_attempt
                        )
                    )
                    together.update(frozenset((sid, other)) for other in running.values())
                    running[child] = sid
                    started.append(sid)
                    self._started.append(sid)
                    for dep in board.backlog.row(sid).depends_on:
                        if board.backlog.has(dep) and board.backlog.row(dep).status == NOT_BUILT:
                            findings.append(NOT_BUILT_FINDING.format(sid=sid, dep=dep))
                    board.move(sid, STARTED, note=f"attempt 1 of {total}")
                if first_round is None:
                    first_round = list(started)
                if not running:
                    break
                done, _ = await asyncio.wait(list(running), return_when=asyncio.FIRST_COMPLETED)
                for finished in [c for c in running if c in done]:
                    sid = running.pop(finished)
                    outcome = _outcome_of(sid, finished)
                    outcomes[sid] = outcome
                    if outcome.plan is not None:
                        # An empty final plan on an implementing run is `not-built`:
                        # the child returned, and built nothing - what the delivery account will say.
                        unbuilt = self._implementing() and plan_is_empty(outcome.plan)
                        #: A patch that did not land is partial, never `done`.
                        unlanded = sid in partial_landing_stories(self.ledger)
                        board.move(
                            sid,
                            NOT_BUILT if unbuilt or unlanded else DONE,
                            note=(
                                PARTIAL_LANDING_NOTE
                                if unlanded
                                else (
                                    NOT_BUILT_NOTE
                                    if unbuilt
                                    else BUILT_NOTE if child_built(outcome.plan) else RETURNED_NOTE
                                )
                            ),
                            comment=(
                                f"{PARTIAL_LANDING_NOTE} · {_plan_comment(outcome.plan)}"
                                if unlanded
                                else _plan_comment(outcome.plan)
                            ),
                        )
                        continue
                    why_failed = outcome.failure or "the child returned no plan"
                    board.move(
                        sid,
                        ERROR,
                        note=why_failed,
                        comment=(
                            f"failed after {outcome.attempts} "
                            f"{_plural(outcome.attempts, 'attempt', 'attempts')}: {why_failed}"
                        ),
                    )
                    failed.append(sid)
                    if not stopped:
                        stopped = True
                        findings.append(
                            f"dispatch stopped after {sid} failed for the last time "
                            f"({outcome.attempts} of {total} attempts); the children already running "
                            f"finished, nothing else was started"
                        )
        except BaseException:
            for live in running:
                live.cancel()
            raise
        wave = list(first_round or [])
        gated = [sid for sid, reasons in held_by.items() if HELD_P0_GATE_GLOBAL in reasons]
        if gated:
            findings.append(f"{HELD_P0_GATE_GLOBAL}: {', '.join(gated)}")
        blocked = _blocked_by_failure(board.backlog, declared)
        never = [row.id for row in board.backlog.rows if row.id in tasks and row.id not in outcomes]
        not_run_budget: list[str] = []
        for sid in never:
            if budget_stopped and sid not in blocked:
                not_run_budget.append(sid)
                outcomes[sid] = _ChildOutcome(sid, None, None, NOT_RUN_BUDGET, 0)
                continue
            reason = (
                f"dispatch stopped after {failed[0]} failed"
                if stopped and failed
                else blocked.get(sid, "it never became ready")
            )
            outcomes[sid] = _ChildOutcome(sid, None, None, f"not run: {reason}", 0)
        if not_run_budget:
            findings.append(f"the run's budget was spent: {', '.join(not_run_budget)} not started")
            note_partial(self.ledger, stories=not_run_budget, why=WHY_BUDGET)
        self._reserve_integration_floor()
        tail = [sid for sid in started if sid not in wave] + never
        return _Scheduled(
            outcomes=[outcomes[sid] for sid in [*wave, *tail]],
            wave=wave,
            tail=tail,
            findings=findings,
            max_concurrent=width_label(cap),
            failed=failed,
            attempts={sid: outcomes[sid].attempts for sid in started},
            stopped=stopped,
            held_by=held_by,
            budget_stopped=budget_stopped,
            not_run_budget=not_run_budget,
        )

    def _budget_spent(self) -> bool:
        """Whether the run's remaining budget is spent or below the
        integration floor, so no new story starts. `False` without a ledger or settings. Never raises.
        """
        if self.ledger is None or self.settings is None:
            return False
        try:
            remaining = budget_for(self.ledger, self.settings).remaining_s()
            return remaining <= 0 or remaining < self.settings.integration_floor_s
        except Exception:  # noqa: BLE001 - an unreadable budget never stops a fan-out
            return False

    def _reserve_integration_floor(self) -> None:
        """After the loop, the integration pass is left its floor (the budget
        is extended once, within the ceiling, `budget/phase` recorded). Never raises."""
        if self.ledger is None or self.settings is None:
            return
        with contextlib.suppress(Exception):
            budget_for(self.ledger, self.settings).ensure_remaining(
                self.settings.integration_floor_s, "integration floor"
            )

    async def _child(
        self,
        story_id: str,
        tasks: Mapping[str, Any],
        invocation_state: dict[str, Any] | None,
        *,
        total: int = 1,
        on_attempt: Callable[[int, int, str], None] | None = None,
    ) -> _ChildOutcome:
        """One story, up to `total` fresh Agents, one plan or one finding. Catches `Exception`, never `BaseException`.

        An attempt is a **fresh** child (`build_child` again: the same
        task, a new agent, the failure logged); a failed attempt is traced (`PHASE_ATTEMPT`) and reported to
        the board through `on_attempt`; the usage of every attempt is summed, because a failed call is paid
        for. A child that
        returns without a `TaskPlan` counts as a failed attempt too. After the last attempt the outcome
        names the failure and how many attempts it took.

        The task — the story note — arrives already built, from `invoke_async`, so this
        function builds none. A child may author its story in **segments** — see `_authored`; a
        segment that raises is this attempt's failure, named against this story.
        """
        usage: dict[str, int] | None = None
        why_failed = "the child returned no task plan, so this story contributes nothing"
        for attempt in range(1, max(1, total) + 1):
            agent: Any = None
            try:
                # The story's declared write set is the child's build scope: a `mvn` outside
                # it is refused softly; `[]` for a story that declared none.
                agent = self.build_child(story_id, writes_under=self._scopes.get(story_id, []))
                plan = await self._authored(agent, tasks[story_id], invocation_state)
                usage = _add_usage(usage, _child_usage(agent))
                if plan is not None:
                    # An empty plan on an implementing run is a failed attempt while
                    # an attempt remains - a fresh child, the usage summed, the attempt traced - and is
                    # accepted when none remains; the board then reads it `not-built`.
                    if self._implementing() and plan_is_empty(plan) and attempt < max(1, total):
                        why_failed = PLAN_ONLY_WHY.format(n=len(plan.tasks))
                    else:
                        return _ChildOutcome(
                            story=story_id, plan=plan, usage=usage, failure=None, attempts=attempt
                        )
                else:
                    why_failed = (
                        "the child returned no task plan, so this story contributes nothing"
                    )
            except Exception as exc:  # noqa: BLE001 - see the docstring; never BaseException
                usage = _add_usage(usage, _child_usage(agent))
                why_failed = _why(exc)
            log_audit_event(
                self.ledger,
                {
                    "node": DEVELOPER_NODE,
                    "phase": PHASE_ATTEMPT,
                    "story": story_id,
                    "attempt": attempt,
                    "of": total,
                    "error": why_failed,
                },
            )
            if on_attempt is not None and attempt < total:
                # The report must never cost the retry: `_Board.move` already turns a write failure into
                # a finding, so what is suppressed here is a callback that itself raised.
                with contextlib.suppress(Exception):
                    on_attempt(attempt, total, why_failed)
        return _ChildOutcome(
            story=story_id, plan=None, usage=usage, failure=why_failed, attempts=max(1, total)
        )

    def _implementing(self) -> bool:
        """Whether this run's children hold a write tool (`settings.implement_code`); without one every
        plan is empty by construction and the plan-only retry does not apply."""
        return bool(self.settings is not None and self.settings.implement_code)

    async def _authored(
        self, agent: Any, task: Any, invocation_state: dict[str, Any] | None
    ) -> TaskPlan | None:
        """One child's plan: in segments when this node was built with settings that ask for it.

        **The engine is called, not wrapped.** `nodes/segments.SegmentedAuthor` is the *node* form and is
        wrong here: it returns a `MultiAgentResult`, so `_plan_of` would find neither a
        `structured_output` nor a `message` and `_child_usage` neither `event_loop_metrics` — this child's
        plan and this child's spend would both be dropped by the merge. `author_in_segments`
        returns the validated artifact itself, which is what this frame expects.

        **This function does no slicing and no batching.** The story's task arrives built; the batching
        is `PLAN_SEGMENTS.group`, which groups a plan's tasks by story — so a child holding one story has
        one group and segments only when that story has more tasks than `settings.segment_batch` holds.
        The per-story arithmetic is therefore the same function the single Developer uses, not a second
        one here.

        The briefs are the ledger's stash: the
        requirement text is `req_gate`'s (`stashed_requirements`), and the child's task
        carries none of it — its note names the requirement pages — so the ledger is the only source.
        `stashed_requirements` never raises, and with no ledger there is nothing to read, so the batches
        work from the sketch alone.

        `invocation_state` is passed through rather than copied here: `segments._call` shallow-copies it
        per call, because the SDK writes `invocation_state["agent"] = self` into what it is handed.
        """
        if getattr(agent, "contained", False):
            # A contained child is one container
            # launch (`dispatcher.ContainedAgent`), and it segments *inside* that container
            # (`agent_main.author` makes the same `author_in_segments` call with the same briefs), so
            # the host makes the one call and reads the plan off the result.
            # Segmenting here as well would run the sketch on the host against a stand-in that has no
            # model.
            result = await agent.invoke_async(task, invocation_state=dict(invocation_state or {}))
            return _plan_of(result)
        if self.settings is not None and self.settings.segment_authoring:
            authored = await author_in_segments(
                agent,
                PLAN_SEGMENTS,
                task,
                briefs=stashed_requirements(self.ledger) if self.ledger is not None else (),
                ledger=self.ledger,
                settings=self.settings,
                invocation_state=invocation_state,
            )
            # `PLAN_SEGMENTS.assemble` is `assemble_plan`, so this is a `TaskPlan`; the narrowing is for
            # the type checker, and anything else would be a finding rather than a plan to merge.
            return authored if isinstance(authored, TaskPlan) else None
        result = await agent.invoke_async(task, invocation_state=dict(invocation_state or {}))
        return _plan_of(result)

    def _merged(
        self,
        outcomes: Sequence[_ChildOutcome],
        wave: Sequence[str],
        tail: Sequence[str],
        partition: StoryPartition,
        disjoint: Disjointness,
        declared: int,
        *,
        max_concurrent: int | str = WAVE_LIMIT,
        scheduling: Sequence[str] = (),
        failed: Sequence[str] = (),
        attempts: Mapping[str, int] | None = None,
        stopped: bool = False,
        held_by: Mapping[str, Sequence[str]] | None = None,
        budget_stopped: bool = False,
        not_run_budget: Sequence[str] = (),
    ) -> MultiAgentResult:
        """One payload from N outcomes, and the record of how it was made.

        `max_concurrent` is the width that was applied, as `config.width_label` renders it — the
        number, or the word `UNBOUNDED` under `agentcore` — recorded beside `wave_limit`. `scheduling`
        is the scheduler's findings (why a ready story waited, why an unorderable one was started, where
        the backlog came from), appended after the disjointness findings. `demoted` is the proposed
        wave's stories that did not start in the first round — for an overlap, the cap, the P0 gate or a
        story that runs alone; under an unbounded width its finding names "width unbounded (agentcore)"
        rather than a cap, because no width slot holds anything on that path.

        **`declared` is the design's story count.** `FAN_OUT_COMPLETE` answers "did this fan-out deliver
        the design", which is more than "did every *assigned* story produce a plan": the two differ by
        the stories nobody could assign — a **duplicate `UserStory.id`**, or an empty one, both of which
        `partition_stories` repairs in band because nothing validates that field. A design with three
        stories and two distinct ids builds two children and merges two plans with `missing: []`, and is
        still incomplete.

        A **count** rather than a list of names: two stories sharing an id leave no id that identifies
        the one that was dropped. The finding names the cause; `partition.findings` names the duplicate.
        """
        assignment = [*wave, *tail]
        plans = {out.story: out.plan for out in outcomes if out.plan is not None}
        usage = _sum_usage(outcomes)
        failures = [f"{out.story}: {out.failure}" for out in outcomes if out.failure]
        produced = [out.story for out in outcomes if out.plan is not None]
        # The proposed wave's stories that did not start in the first round. `check_wave_disjoint`
        # composes each overlap finding as "stories X and Y would be written at the same time"; the
        # finding appended below says the scheduler held them back, so the record does not assert a
        # concurrency that was prevented.
        demoted = [story for story in partition.wave if story not in wave]
        disjoint_findings = list(disjoint.findings)
        if demoted:
            # The width that applied, in words: a cap can hold a ready story back, an unbounded width
            # cannot — so the unbounded sentence names the width and withdraws the cap from the list.
            held_sentence = (
                "a running story's write set, a story that runs alone or the P0 gate, never a width "
                "slot (width unbounded (agentcore))"
                if max_concurrent == UNBOUNDED
                else "a running story's write set, a story that runs alone, the P0 gate or the cap of "
                f"{max_concurrent}"
            )
            disjoint_findings.append(
                f"{len(demoted)} of the {len(partition.wave)} dependency-free stories "
                f"({', '.join(demoted)}) did not start in the first round: "
                f"{'it was' if len(demoted) == 1 else 'they were'} held back by the scheduler — "
                f"{held_sentence}; the scheduling findings below name which — and started when a slot "
                f"and {'its' if len(demoted) == 1 else 'their'} dependencies allowed; the overlap "
                f"findings above describe what would have happened without that, not what did"
            )
        unassignable = max(0, declared - len(assignment))
        if unassignable:
            disjoint_findings.append(
                f"the design declares {declared} "
                f"{_plural(declared, 'story', 'stories')} and {unassignable} of them "
                f"could not be assigned to a developer at all, so {'it is' if unassignable == 1 else 'they are'} "
                f"in no slice and in no plan; the findings above name why, and the story cannot be named "
                f"here because a story nobody could assign has no id of its own"
            )
        record: dict[str, Any] = {
            "assigned": assignment,
            #: How many stories the design has, beside how many could be assigned. Read by `task_gate`
            #: through `FAN_OUT_COMPLETE`; see this method's docstring.
            "declared": declared,
            #: Started in the first round, and started later (then never started, in backlog order).
            "wave": list(wave),
            "tail": list(tail),
            #: The constant: the default of the cap.
            "wave_limit": WAVE_LIMIT,
            #: The width that was applied (`config.width_label`): `settings.developer_concurrency`,
            #: `WAVE_LIMIT` with none — or the word `"unbounded"` under `agentcore`,
            #: never a number there, so a reader reads the width that applied, not the one configured.
            "max_concurrent": max_concurrent,
            #: The stories whose last attempt failed, how many children were built
            #: per started story, and whether dispatch stopped after the first terminal failure.
            "failed": list(failed),
            "attempts": dict(attempts or {}),
            "stopped": stopped,
            #: The budget stop and the stories it left unstarted; optional.
            FAN_OUT_BUDGET_STOPPED: budget_stopped,
            FAN_OUT_NOT_RUN_BUDGET: list(not_run_budget),
            #: What each story waited for (`_Scheduled.held_by`); optional for a reader.
            "held_by": {sid: list(reasons) for sid, reasons in (held_by or {}).items()},
            "produced": produced,
            "partition": partition.verdict,
            "disjointness": disjoint.verdict,
            "overlaps": [list(overlap) for overlap in disjoint.overlaps],
            #: The wave `partition_stories` proposed, beside the one that ran, so a reader can see what
            #: the disjointness check was looking at when it composed its findings.
            "proposed_wave": list(partition.wave),
            "demoted": demoted,
            "findings": [*partition.findings, *disjoint_findings, *scheduling, *failures],
            # Each child's own verification record: what it built and tested itself, for the
            # backlog rows, `tasks.md`'s per-story table and `status.md`'s line; the merged plan carries
            # the aggregate. Written before the merge, so a merge that fails still records them.
            # Each with `shared_tree_with` and `sibling` - the failures a child
            # saw in files another story of its tree writes (`mark_sibling_failures`).
            "verification": mark_sibling_failures(
                {story: plan.verification.model_dump(mode="json") for story, plan in plans.items()},
                self._scopes,
            ),
        }
        try:
            merged = merge_task_plans(
                unlanded_plans(plans, partial_landing_stories(self.ledger)), assignment
            )
        except ValueError as exc:
            # Either no plan came back from any child, or the merge itself could not produce one. Either
            # way there is nothing to hand `task_gate` and nothing honest to invent: `TaskPlan.tasks` is
            # `min_length=1`, so an empty plan is not a plan. `FAN_OUT_COMPLETE` is `False` here, and
            # `task_gate` reads the record before it looks for a plan, so this refuses as
            # `PARTIAL_FAN_OUT` — which names a fan-out that failed rather than a plan that could not be
            # parsed. The payload below carries no `tasks` key at any depth, so if the record were
            # unreadable `parse_task_plan` finds nothing and `task_gate` refuses with `tasks_rejected`.
            #
            # **`missing` is the stories that produced nothing, not the whole assignment**: on a merge
            # that fails *after* children returned plans, a story is never under both `produced` and
            # `missing`. `merge_failed` is what says the rest went nowhere, and it is a different fact
            # from a child not answering.
            record[FAN_OUT_MISSING] = [story for story in assignment if story not in plans]
            record[FAN_OUT_COMPLETE] = False
            record["merge_failed"] = True
            record["detail"] = _why(exc)
            self._record(record)
            return node_result(
                DEVELOPER_NODE, {FAN_OUT_KEY: record, "detail": record["detail"]}, usage=usage
            )
        record[FAN_OUT_MISSING] = merged.missing
        # **The dispatcher's own completeness assertion.** An internal fan-out produces no node, no edge
        # and no `execution_order` entry, so `cli.py`'s route check cannot see inside this node;
        # `task_gate` refuses a payload whose answer is not `True`.
        #
        # Both terms: every assigned story produced a plan, **and** every story the design declares was
        # assigned. See the docstring.
        record[FAN_OUT_COMPLETE] = not merged.missing and not unassignable
        # A path ordered stories list is expected - recorded, counted apart, and
        # no finding; a path stories that ran together list stays one (`note_claimed_paths`).
        # So does one whose earlier story has no patch in the tree - the ledger's partial
        # landings, read here, after every landing and every recovery of the fan-out, and read
        # for the claimed path when the landing says which paths of the patch are missing.
        files, merge_findings = claimed_files(
            merged.findings,
            self._depends_on,
            self._ran_together,
            unlanded=partial_landing_paths(self.ledger),
            started=self._started,
            workspace=(self.ledger or {}).get("workspace"),
            # A claim spelled from inside its repository is placed through the story's own.
            repositories=story_repositories(self._scopes),
        )
        record["findings"] = [*record["findings"], *merge_findings]
        record["claimed_files"] = files
        record[PATH_CLAIMED_TWICE] = sum(1 for entry in files if not entry["ordered"])
        record[PATH_EDITED_IN_ORDER] = sum(1 for entry in files if entry["ordered"])
        record["test_commands"] = merged.test_commands
        #: The ordered pairs `_run` named before any child started.
        record["claimed_paths"] = list(self._claimed_paths)
        # The exact counts, beside lists the trace line caps.
        record[FINDING_COUNTS] = finding_counts(record)
        # The shape the counts are written in, so an omitted zero reads zero.
        record[RECORD_SHAPE] = RECORD_SHAPE_VERSION
        self._record(record)
        # `PLAN_KEY` first, so the plan's `{` is the first one after the wrapper's own and the scan in
        # `task_gate.parse_task_plan` cannot reach a sibling before it.
        return node_result(
            DEVELOPER_NODE,
            {PLAN_KEY: merged.plan.model_dump(mode="json"), FAN_OUT_KEY: record},
            usage=usage,
        )

    async def _without_a_design(
        self, task: Any, invocation_state: dict[str, Any] | None, kwargs: Mapping[str, Any]
    ) -> MultiAgentResult:
        """Run the single Developer, because there is no design here to fan out over.

        The only edge into this node is `design_gate -> developer` on `design_ready`, and that payload
        always carries the design — so getting here means a shape `_locate_payload` could not read.
        What it must not mean is a lost run: a fan-out which refuses is strictly worse than not fanning
        out, and "not fanning out" is exactly what the single Developer `Agent` is.

        The recorder is **not** driven here, because the fallback Agent carries its own
        `NodeInputRecorder` and would otherwise find `sa_to_dev.md` already claimed and divert its
        recording to the overflow directory.

        With no fallback — a `DevPool` built without one — there is no plan to be had, so this returns the
        same no-`tasks` payload the all-children-failed path does and `task_gate` refuses it.
        """
        why = (
            "neither the ledger nor this node's input carried a design (no `design` stash, no "
            "design_gate payload), so there were no stories to fan out over"
        )
        if self.fallback is None:
            record = {"assigned": [], FAN_OUT_COMPLETE: False, "detail": why, "findings": [why]}
            self._record(record)
            return node_result(DEVELOPER_NODE, {FAN_OUT_KEY: record, "detail": why}, usage=None)
        self._record(
            {"assigned": [], FAN_OUT_COMPLETE: False, "fell_back": True, "findings": [why]}
        )
        # Forwarded by keyword, the one spelling both node kinds accept — `Agent.invoke_async` declares
        # `invocation_state` keyword-only, a `MultiAgentBase.invoke_async` takes it either way — and it
        # keeps a `FunctionNode` stand-in usable as the fallback in a test.
        result = await self.fallback.invoke_async(task, invocation_state=invocation_state, **kwargs)
        # **The one exception to "always `Status.COMPLETED`".** A `MultiAgentResult` is returned
        # **untouched**, status included: a `FunctionNode` already produces one and re-wrapping would
        # nest it a level deeper and change what `Graph._build_node_input` stringifies. So if a
        # `MultiAgentBase` fallback reports `FAILED`, this node reports it too and the graph does not
        # carry the payload. The production fallback is the single Developer `Agent`, whose result goes
        # through `_plan_of` and `node_result` below, and a `FunctionNode` always reports `COMPLETED`.
        if isinstance(result, MultiAgentResult):
            return result
        plan = _plan_of(result)
        return node_result(
            DEVELOPER_NODE,
            plan if plan is not None else {FAN_OUT_KEY: {FAN_OUT_COMPLETE: False}, "detail": why},
            usage=_child_usage(self.fallback),
        )

    def _record(self, record: Mapping[str, Any]) -> None:
        """The fan-out's record, to `trace.jsonl` and to `ledger.json`. Cannot raise.

        Both, because they answer different questions. `log_audit_event` is the audit line a reader greps
        and carries this module's only trace `kind`; the ledger key is what survives a crash and what a
        consumer outside the graph reads without parsing the log.

        **The trace copy is bounded and the ledger copy is not.** `log_audit_event` truncates strings
        and caps *nested* lists, but its whole-event byte budget is enforced by dropping an `args` key
        that this event does not have. So the lists are capped here, each with a line saying how many
        were dropped, and the ledger keeps everything for a reader who needs the whole list.

        The ledger write is guarded because it is the one line here that touches a dict a caller owns.
        """
        # The line is capped as a whole - measured with the event's own keys.
        envelope = {"node": DEVELOPER_NODE, "phase": PHASE_FANOUT, "role": DEVELOPER_NODE}
        log_audit_event(self.ledger, {**envelope, **_capped_for_trace(record, envelope)})
        try:
            if self.ledger is not None:
                self.ledger[LEDGER_FAN_OUT] = dict(record)
        except Exception:  # noqa: BLE001, S110 - a lost record must not become a lost run
            pass
        # A path two stories' implementations list is left standing, and listed.
        note_claimed_paths(self.ledger, record.get("findings"))


def build_dev_pool(
    build_child: Callable[[str], Any],
    ledger: RunLedger | None,
    fallback: Any = None,
    settings: Settings | None = None,
) -> DevPool:
    """Build the fan-out node for the graph. Spelled like its neighbours `build_integration(role, ledger)`.

    Called from exactly one place, `graph.py`'s `add_node` for the `developer` node, and only when
    `settings.fan_out_developers` is on — so with the setting off this class is never constructed and the
    whole dispatcher is invisible to an ordinary run.

    `settings` is passed because the two settings compose: with the fan-out on **and**
    `segment_authoring` on, each child authors its one story in segments (`DevPool._authored`). A
    caller with no settings gets one call per child, which is what the dry-run build and the stand-in
    dispatchers in the tests want.

    A fresh instance per `build_graph` call, which also satisfies the SDK's duplicate-instance check
    (`_validate_node_executor` compares `id(executor)`).
    """
    return DevPool(build_child, ledger, fallback, settings)

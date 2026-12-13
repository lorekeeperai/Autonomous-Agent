"""The design backlog: a Design and its delivery schedule as a backlog table, and nothing else.

The shape is a nine-column table
(`| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |`), one task file per
row with fixed headings, statuses `not-started → started → done | not-built | error`, dated log lines, and a
`ready` rule — every dependency settled, and while a `P0` row is open only `P0` rows.

**Pure, and a leaf.** Nothing here reads or writes a file, opens a model, or imports from `roles/`, `graph.py`
or the dispatcher (`dev_pool` imports the path comparison, `_prefixes` and `_nested`, from here);
`design_gate` writes what `render_design_backlog` returns and the dispatcher (or `task_gate`
on a single-Developer run) changes statuses through `set_status` and re-renders. The structured backlog is what
lives on the ledger (`DESIGN_BACKLOG_KEY`, `as_dict`/`from_dict`); the markdown is always a rendering of it,
exactly as `requirements.md`, `design.md` and `tasks.md` are renderings of their artifacts (`nodes/render.py`).

**Why the row is a story.** A story already carries the fields a task row needs — `depends_on`,
`writes_under`, `test_plan`, `measurable_done`, `requirement_ids`, the integration points — and a
`priority` and an `effort`; the delivery schedule (`nodes/delivery.py`) already orders them. A second
decomposition would be a second source of truth for "what the Developer stage is asked to build".

**What never raises.** `design_backlog` and the two renderers are total over any validated `Design` (a story
the schedule could not place is appended in design order with the schedule's finding carried); `ready` is total
over any backlog. `set_status` refuses an unknown id or status with `ValueError`, because its callers pass ids
the backlog itself handed them and a silent no-op there would hide the caller's error.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import BaseModel, Field

from autonomous_agent.contracts import DEFAULT_PRIORITY, PRIORITIES, Impact, Priority, UserStory
from autonomous_agent.guardrails.hooks import scope_repositories
from autonomous_agent.nodes.delivery import DeliverySchedule

# `_row`'s pipe escaping is the one thing a table cell must get right, and it is defined once; imported
# rather than copied.
from autonomous_agent.nodes.render import CONVENTION_OWNER, _inline, _row, story_conventions

__all__ = [
    "DESIGN_BACKLOG_DOCUMENT",
    "DESIGN_BACKLOG_KEY",
    "DESIGN_TASKS_DIR",
    "DONE",
    "ERROR",
    "HELD_CAP",
    "HELD_DEPENDENCY",
    "HELD_P0_GATE_GLOBAL",
    "HELD_P0_PATH",
    "HELD_P0_REPOSITORY",
    "HELD_WRITE_SET",
    "NOT_STARTED",
    "PRIORITIES",
    "STARTED",
    "STATUSES",
    "BacklogRow",
    "DesignBacklog",
    "design_backlog",
    "p0_hold_reasons",
    "ready",
    "ready_with_reasons",
    "render_design_backlog",
    "render_design_task",
    "set_status",
    "task_document",
]

#: The document `design_gate` writes into the run directory and the dispatcher re-renders.
DESIGN_BACKLOG_DOCUMENT = "DESIGN_BACKLOG.md"
#: The directory of one task file per row, beside the document.
DESIGN_TASKS_DIR = "design_tasks"
#: The page of the shared tree that holds every shared convention with its value
#: (`shared_pages.SHARED_PATHS.design_conventions`; named here because this module is a leaf).
CONVENTIONS_PAGE = "design/conventions.md"
#: The ledger key the structured backlog lives under (`as_dict`); `resume` restores it with the ledger.
DESIGN_BACKLOG_KEY = "design_backlog"

#: The statuses, in the order a row moves through them. `not-built` is the terminal of a story whose
#: child returned a plan that ticked nothing and changed no file on an implementing run, so the status
#: column agrees with the delivery account. It sits between `done` and `error`, the two states it lies
#: between in meaning; `error` stays the other terminal of a child that failed every attempt.
NOT_STARTED = "not-started"
STARTED = "started"
DONE = "done"
NOT_BUILT = "not-built"
ERROR = "error"
STATUSES: tuple[str, ...] = (NOT_STARTED, STARTED, DONE, NOT_BUILT, ERROR)
Status = Literal["not-started", "started", "done", "not-built", "error"]
#: The statuses a dependant may start on. A `not-built` story is settled for readiness, the P0 gate and the
#: dependency strikethrough exactly as a `done` one is - holding its dependants would leave a `not-built`
#: P0 open with nothing able to close it - and the dispatcher records the fact as a finding instead
#: (`<sid> started on <dep>, which built nothing`), never as a hold.
SETTLED: frozenset[str] = frozenset({DONE, NOT_BUILT})


def settled(status: str) -> bool:
    """`done` or `not-built`: the row no longer holds anything that waits on it."""
    return status in SETTLED


#: The shape of a row's Date and of its log stamps, local time: `date "+%d/%m/%Y %H:%M"`.
DATE_FORMAT = "%d/%m/%Y %H:%M"

_HEADER = "| ID | Task | Description | Priority | Dependencies | Effort | Status | Date | Comment |"
_SEPARATOR = (
    "|---:|------|-------------|:--------:|--------------|:------:|--------|------|---------|"
)
_NONE = "—"


def task_document(story_id: str) -> str:
    """The task file's path relative to the run directory: `design_tasks/<id>.md`."""
    return f"{DESIGN_TASKS_DIR}/{story_id}.md"


# --- the backlog --------------------------------------------------------------------------------


class BacklogRow(BaseModel):
    """One row: a story as the dispatcher sees it. `log` is the task file's `## Log`, one line per change."""

    id: str
    title: str
    priority: Priority = DEFAULT_PRIORITY
    depends_on: list[str] = Field(default_factory=list)
    effort: str | None = None
    status: Status = "not-started"
    #: `dd/mm/yyyy HH:MM` of the row's creation, then of its last status change.
    date: str = ""
    comment: str = ""
    log: list[str] = Field(default_factory=list)


class DesignBacklog(BaseModel):
    """The rows in schedule order, the schedule's waves, and the findings the schedule carried."""

    rows: list[BacklogRow] = Field(default_factory=list)
    order: list[str] = Field(default_factory=list)
    waves: list[list[str]] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    #: The one-line account of the declared edges (`nodes/delivery.dependencies_line`),
    #: set by `design_gate` so the rendered header and the ledger's backlog stay one shape; `None` on a
    #: backlog that carries none.
    dependencies: str | None = None

    def row(self, story_id: str) -> BacklogRow:
        for row in self.rows:
            if row.id == story_id:
                return row
        raise ValueError(f"the design backlog has no row {story_id!r}")

    def has(self, story_id: str) -> bool:
        return any(row.id == story_id for row in self.rows)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: Any) -> DesignBacklog:
        """The ledger's dict back into a backlog; anything that is not a mapping is the empty backlog."""
        if not isinstance(data, Mapping):
            return cls()
        return cls.model_validate(dict(data))


def design_backlog(
    design: Any,
    schedule: DeliverySchedule | Mapping[str, Any] | None,
    *,
    now: Callable[[], str] | None = None,
) -> DesignBacklog:
    """One row per story, in the delivery schedule's order; stories the schedule did not place come last.

    `schedule` is the `DeliverySchedule` `design_gate` computed (or its `as_dict`, off the ledger); with none,
    the design's own story order is the schedule and there are no waves. A story the schedule names but the
    design does not carry is skipped with a finding — the backlog is a view of the design, never a widening.
    Every new row carries its creation time in Date (`now` injected for tests).
    """
    stamp = now() if now is not None else time.strftime(DATE_FORMAT, time.localtime())
    stories: Sequence[UserStory] = list(getattr(design, "stories", []) or [])
    by_id = {story.id: story for story in stories}
    sched = (
        schedule
        if isinstance(schedule, DeliverySchedule)
        else DeliverySchedule.from_dict(schedule) if schedule is not None else DeliverySchedule()
    )
    findings = list(sched.findings)
    order: list[str] = []
    for story_id in sched.order:
        if story_id in by_id and story_id not in order:
            order.append(story_id)
        elif story_id not in by_id:
            findings.append(
                f"the delivery schedule names {story_id!r}, which the design does not carry"
            )
    for story in stories:
        if story.id not in order:
            if sched.order:
                findings.append(
                    f"story {story.id!r} was not placed by the delivery schedule; appended in design order"
                )
            order.append(story.id)
    rows = [
        BacklogRow(
            id=story_id,
            title=by_id[story_id].title,
            priority=getattr(by_id[story_id], "priority", DEFAULT_PRIORITY),
            depends_on=list(by_id[story_id].depends_on),
            effort=getattr(by_id[story_id], "effort", None),
            date=stamp,
        )
        for story_id in order
    ]
    waves = [[s for s in wave if s in by_id] for wave in sched.waves]
    return DesignBacklog(rows=rows, order=order, waves=[w for w in waves if w], findings=findings)


# --- the two rules the dispatcher applies -------------------------------------------------------


def _prefixes(story: str, raw: Iterable[str], findings: list[str]) -> list[PurePosixPath]:
    """One story's declared paths as comparable pure paths, junk dropped and recorded. Never raises.

    A claimed path is expected to be a clean relative POSIX path: not absolute, not `./`-prefixed, no
    `..`, no backslash, no trailing slash. The shapes refused below are each dropped with a finding
    rather than silently normalised: a declaration this cannot compare is a declaration nobody should
    believe was checked.

    `..` is refused outright rather than collapsed, as `ledger.write_execution_artifact` does: a
    path that climbs has no stable prefix, so a prefix comparison on it means nothing.
    """
    out: list[PurePosixPath] = []
    for value in raw:
        text = str(value).strip()
        if not text:
            findings.append(f"story {story} declared an empty path, which is dropped")
            continue
        if "\\" in text:
            findings.append(
                f"story {story} declared {text!r}, which is not a POSIX path — a backslash is one "
                f"path segment here, not a separator — so it is dropped"
            )
            continue
        candidate = PurePosixPath(text)
        if candidate.is_absolute():
            findings.append(
                f"story {story} declared the absolute path {text!r}; declarations are "
                f"workspace-relative, so it is dropped"
            )
            continue
        if ".." in candidate.parts:
            findings.append(
                f"story {story} declared {text!r}, which climbs out of the workspace and has no stable "
                f"prefix, so it is dropped"
            )
            continue
        if candidate not in out:
            out.append(candidate)
    return out


def _nested(one: PurePosixPath, other: PurePosixPath) -> bool:
    """Whether either path contains the other, segment-wise. `a/b` and `a/b/c` overlap; `a/b` and
    `a/bc` do not."""
    return one == other or one.is_relative_to(other) or other.is_relative_to(one)


#: Why `ready_with_reasons` did not offer a not-started row: an open dependency; an
#: open P0 story in the same repository (`guardrails.hooks.scope_repositories`, first segment) or on a
#: nested path (`_nested`, segment-wise); either side without a write set, so the global P0 gate applies.
#: `HELD_WRITE_SET` is the dispatcher's: a running story's write set held an offered one (`_held_by`).
HELD_DEPENDENCY = "dependency"
HELD_P0_REPOSITORY = "p0_repository"
HELD_P0_PATH = "p0_path"
HELD_P0_GATE_GLOBAL = "p0_gate_global"
HELD_WRITE_SET = "write_set"
#: The dispatcher's too: the story was ready and no slot of the concurrency cap was free.
HELD_CAP = "cap"


def _p0_hold(mine: Sequence[PurePosixPath], theirs: Sequence[PurePosixPath]) -> str | None:
    """Why a non-P0 story with write set `mine` waits on an open P0 story with `theirs`, or `None`.

    `p0_path` before `p0_repository`: a nested path is the narrower, stronger fact.
    """
    if not mine or not theirs:
        return HELD_P0_GATE_GLOBAL
    if any(_nested(one, two) for one in mine for two in theirs):
        return HELD_P0_PATH
    repos = set(scope_repositories([p.as_posix() for p in mine]))
    if repos & set(scope_repositories([p.as_posix() for p in theirs])):
        return HELD_P0_REPOSITORY
    return None


def p0_hold_reasons(
    backlog: DesignBacklog,
    writes: Mapping[str, Sequence[str]],
    *,
    p0: Iterable[str] | None = None,
) -> dict[str, list[str]]:
    """`story -> [reasons]` for every not-started non-P0 row an open P0 row holds by write set.

    `p0` narrows the holders (the dispatcher passes the failed ones, `_blocked_by_failure`); by default
    every P0 row not settled. Reasons are deduped in first-seen order; a row nothing holds is absent. A
    story missing from `writes`, or declaring only junk paths, has no write set.
    """
    scratch: list[str] = []
    prefixes = {
        row.id: _prefixes(row.id, writes.get(row.id) or (), scratch) for row in backlog.rows
    }
    holders = (
        [row.id for row in backlog.rows if row.priority == "P0" and not settled(row.status)]
        if p0 is None
        else [sid for sid in p0 if backlog.has(sid)]
    )
    held: dict[str, list[str]] = {}
    for row in backlog.rows:
        if row.status != NOT_STARTED or row.priority == "P0":
            continue
        for holder in holders:
            why = _p0_hold(prefixes[row.id], prefixes[holder])
            if why is not None and why not in held.setdefault(row.id, []):
                held[row.id].append(why)
        if not held.get(row.id):
            held.pop(row.id, None)
    return held


def ready_with_reasons(
    backlog: DesignBacklog, writes: Mapping[str, Sequence[str]] | None = None
) -> tuple[list[str], dict[str, list[str]]]:
    """`ready`'s offer, and `story -> [reasons]` for every not-started row it did not offer.

    `dependency` when a dependency is not settled, then the P0 holds: by write set with `writes`
    (`p0_hold_reasons`), else `p0_gate_global` for every non-P0 row while a P0 is open.
    """
    done = {row.id for row in backlog.rows if settled(row.status)}
    if writes is None:
        p0_open = any(row.priority == "P0" and not settled(row.status) for row in backlog.rows)
        p0_held = {
            row.id: [HELD_P0_GATE_GLOBAL]
            for row in backlog.rows
            if p0_open and row.status == NOT_STARTED and row.priority != "P0"
        }
    else:
        p0_held = p0_hold_reasons(backlog, writes)
    offered: list[str] = []
    held: dict[str, list[str]] = {}
    for row in backlog.rows:
        if row.status != NOT_STARTED:
            continue
        reasons = [HELD_DEPENDENCY] if any(dep not in done for dep in row.depends_on) else []
        reasons += p0_held.get(row.id, [])
        if reasons:
            held[row.id] = reasons
        else:
            offered.append(row.id)
    return offered, held


def ready(backlog: DesignBacklog, writes: Mapping[str, Sequence[str]] | None = None) -> list[str]:
    """The `ready` predicate: not started, every dependency settled, and the P0 gate — in backlog order.

    A dependency the backlog does not carry is never satisfied (the schedule already reported it; a story
    behind it stays `not-started`, which is what the account will say). While any `P0` row is not settled, only
    `P0` rows are offered. A `not-built` row is settled like a `done` one: its dependants start, with a
    finding. With `writes` (`story -> writes_under`) the P0 gate is per write set — a non-P0
    row waits only on an open P0 row in its repository or on a nested path, or on any open P0 when either
    declares nothing; `writes=None` is the global gate. See `ready_with_reasons`.
    """
    return ready_with_reasons(backlog, writes)[0]


def set_status(
    backlog: DesignBacklog,
    story_id: str,
    status: str,
    *,
    note: str,
    comment: str | None = None,
    now: Callable[[], str] | None = None,
) -> DesignBacklog:
    """A copy of the backlog with one row moved: status, date, an optional comment, and one dated log line.

    The log line is `- dd/mm/yyyy HH:MM — <status> — <note>`. `now` is
    injected so a test can assert the stamp; without it the wall clock is read, in local time.
    An omitted `comment` keeps the row's previous one.
    """
    if status not in STATUSES:
        raise ValueError(f"unknown design-backlog status {status!r}; one of {', '.join(STATUSES)}")
    if not backlog.has(story_id):
        raise ValueError(f"the design backlog has no row {story_id!r}")
    stamp = now() if now is not None else time.strftime(DATE_FORMAT, time.localtime())
    rows = []
    for row in backlog.rows:
        if row.id != story_id:
            rows.append(row.model_copy(deep=True))
            continue
        rows.append(
            row.model_copy(
                update={
                    "status": status,
                    "date": stamp,
                    "comment": row.comment if comment is None else comment,
                    "log": [*row.log, f"- {stamp} — {status} — {_inline(note)}"],
                }
            )
        )
    return backlog.model_copy(update={"rows": rows})


# --- the two renderings -------------------------------------------------------------------------


def render_design_backlog(
    backlog: DesignBacklog, *, run_id: str, dependencies: str | None = None
) -> str:
    """`DESIGN_BACKLOG.md`: a header naming the run and the schedule, then the nine-column table.

    A settled dependency — done or not-built — is struck through (`~~S-1~~`);
    `—` stands for an empty Dependencies, Effort or Comment cell; Date is the row's
    creation time until its first status change. `dependencies` is the one-line
    account of the declared edges (`nodes/delivery.dependencies_line`), rendered as its own bullet right
    after the Waves line when the gate passes it or the backlog carries it (`DesignBacklog.dependencies`);
    absent from both, the header has no such bullet.
    """
    if dependencies is None:
        dependencies = backlog.dependencies
    done = {row.id for row in backlog.rows if settled(row.status)}
    widest = max((len(w) for w in backlog.waves), default=0)
    counts = {status: sum(1 for row in backlog.rows if row.status == status) for status in STATUSES}
    lines = [
        f"# Design backlog — run `{run_id}`",
        "",
        (
            f"- Design: `design.md` · Scope: every story · Stories: {len(backlog.rows)} · "
            f"Waves: {len(backlog.waves)} (widest {widest})"
        ),
        *([f"- Dependencies: {dependencies}"] if dependencies is not None else []),
        "- Status: " + " · ".join(f"{status} {counts[status]}" for status in STATUSES),
        (
            "- Statuses move `not-started → started → done | not-built | error`; a dependency is struck "
            "through once done or not-built; each row's task file carries its dated log."
        ),
        (
            "- Written by `design_gate` from the design and the delivery schedule; statuses are written by "
            "the Developer dispatcher, or by `task_gate` from the delivery account on a single-Developer "
            "run. Nothing here is verified — a `done` row is the Developer's own report."
        ),
        "",
        _HEADER,
        _SEPARATOR,
    ]
    for row in backlog.rows:
        deps = ", ".join(f"~~{dep}~~" if dep in done else dep for dep in row.depends_on) or _NONE
        lines.append(
            _row(
                row.id,
                f"[{row.id}]({task_document(row.id)})",
                row.title,
                row.priority,
                deps,
                row.effort or _NONE,
                row.status,
                row.date,
                row.comment or _NONE,
            )
        )
    if backlog.findings:
        lines += ["", "## Findings", ""] + [f"- {_inline(f)}" for f in backlog.findings]
    return "\n".join(lines) + "\n"


def _conventions_pointer(story: UserStory, stories: Sequence[UserStory]) -> list[str]:
    """The Context line for the story's shared conventions, or nothing when it has none.

    `- Shared conventions: design/conventions.md - owns <names>; consumes <names>`: the page that holds
    the values, then the names by role, each once in declaration order; a role with no name is left out.
    """
    owned: list[str] = []
    consumed: list[str] = []
    for role, convention in story_conventions(story, stories):
        names = owned if role == CONVENTION_OWNER else consumed
        name = _inline(convention.name)
        if name not in names:
            names.append(name)
    roles = [
        f"{verb} {', '.join(names)}"
        for verb, names in (("owns", owned), ("consumes", consumed))
        if names
    ]
    return [f"- Shared conventions: {CONVENTIONS_PAGE} - {'; '.join(roles)}"] if roles else []


def render_design_task(
    backlog: DesignBacklog,
    story: UserStory,
    impacts: Iterable[Impact],
    stories: Sequence[UserStory] = (),
) -> str:
    """`design_tasks/<id>.md`: the task template filled from the story and its row.

    Goal is the story's `measurable_done` then its `description`; Context is the requirement ids, the
    integration points, the blast-radius impacts this story repairs and the pointer to its shared
    conventions (`_conventions_pointer`); Steps is the `test_plan`; Files is `writes_under` or
    `(not declared)`; Log is the row's dated lines, last. Each fact is written once: the test plan has
    no second section and the done condition no checkbox. Status is deliberately not written here — it
    lives in the backlog.
    """
    row = (
        backlog.row(story.id)
        if backlog.has(story.id)
        else BacklogRow(id=story.id, title=story.title)
    )
    repaired = [impact for impact in impacts if getattr(impact, "repaired_by", None) == story.id]
    deps = [f"- {dep}" for dep in row.depends_on] or ["None."]
    context = [f"- Requirements: {', '.join(story.requirement_ids) or _NONE}"]
    points = [
        f"- Integration point: {p.service} · {p.api} · {p.direction}"
        for p in story.integration_points
    ]
    context += points or ["- Integration points: none"]
    context += [
        f"- Blast radius repaired here: `{i.component}` ({i.service}) — {_inline(i.effect)}"
        + (f" [{', '.join(i.files)}]" if i.files else "")
        for i in repaired
    ] or ["- Blast radius repaired here: none"]
    context += _conventions_pointer(story, stories)
    steps = [f"{n}. {_inline(item)}" for n, item in enumerate(story.test_plan, start=1)] or [
        "1. (no test plan)"
    ]
    files = [f"- `{path}`" for path in story.writes_under] or ["- (not declared)"]
    log = list(row.log) or ["- (no status change yet)"]
    parts = [
        f"# {story.id}: {_inline(story.title)}",
        "",
        f"- Priority: {row.priority} · Effort: {row.effort or _NONE}",
        f"- Status: tracked in {DESIGN_BACKLOG_DOCUMENT} — do not record it here",
        "",
        "## Goal",
        _inline(story.measurable_done),
        "",
        story.description.rstrip(),
        "",
        "## Depends-On",
        *deps,
        "",
        "## Context",
        *context,
        "",
        "## Steps",
        *steps,
        "",
        "## Files",
        *files,
        "",
        "## Log",
        *log,
    ]
    return "\n".join(parts) + "\n"

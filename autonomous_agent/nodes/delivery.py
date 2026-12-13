"""The delivery contract between the Solutions-Architect and the Developer: the schedule and the account.

Pure functions, no ledger, no model call, and **none raises on any input**.

- `delivery_schedule(design)` turns the stories' declared `depends_on` into **waves** — level 1 the stories
  with no dependency, level *n* the stories whose dependencies all lie in lower levels, ties in the
  design's own story order — and a flat **order**, the waves concatenated. `design_gate` computes it once
  on its accept path, records it under `ledger[DELIVERY_KEY]`, and hands it to the Developer as the third
  key of its input beside the design and the requirements; the scope, the literal `"every story"`, rides
  in the payload so the contract is stated where the Developer reads it and not only in a prompt.
- `delivery_account(plan, schedule)` reads the plan's `done` flags story by story against that order and
  says, for each story, whether it was **built**, **partial** or **not built**, with the counts, whether
  the built stories form a **prefix** of the order, where the pass **stopped**, which tasks name no
  story, and how many deviations the Developer recorded. `task_gate` computes it once on its accept path
  and records it under `ledger[DELIVERY_ACCOUNT_KEY]`; `run_report` renders it and the benchmark harness
  reads it.

**Why this exists.** A handover that does not say what one pass must deliver leaves the Developer to
decide, and a run that delivered an increment would end `ok` with no artifact carrying that fact.
The schedule states the scope; the account records what was delivered against
it. **Both are reported, never verified**: every figure here is the Developer's own tick counted, and
nothing in this pipeline checks that a ticked task does what it says.

**Why a second Kahn layering beside `dev_pool.partition_stories`.** That function returns one concurrent
wave and a dependency-ordered tail for a dispatcher, and it *drops* a dependency naming a story the design
does not declare so that the declaring story keeps its place. This module takes the
opposite reading of that case: a story whose dependency the design never declares **cannot be placed**,
so it goes to the last level with a finding, because a build order that silently ignored a declared
dependency would be an order the design did not say. The two agree on every design without findings —
`waves[0] == partition_stories(...).wave` — and `waves` is the multi-wave schedule a dispatcher runs.

- `dependency_backing(design, schedule)` classifies every declared `depends_on` edge
  A→B as **backed** — A and B write under a shared path, A's text names a path B writes, or A's text names
  an identifier B introduces (the stem of a file B writes, a declaration in B's description) — or
  **unbacked**, with the waves the schedule would lose without that one edge. `design_gate` records it beside
  the schedule (`ledger["dependencies"]`, a `dependencies` event, the backlog header's bullet, `status.md`'s
  Delivery line). The schedule is unchanged: an unbacked edge is still honoured. *Why:* `depends_on` **does**
  schedule — `delivery_schedule` layers it into waves and `dev_pool` runs them one wave at a time — so an
  edge nothing backs is paid wall-clock.

**Why never a halt.** A `depends_on` naming an unknown story, or a cycle, is an ordering claim nothing
ever validated beyond this module (`UserStory.depends_on` has no validator), on a design that has already
been paid for.
Refusing it would trade the deliverable for an ordering nit; appending the unplaceable stories last, in
design order, and naming them in `findings` keeps every story in the order and tells the reader what the
layering could not decide. The account's posture is the same, for the same reason: it runs after the
Developer's spend, so a fault in it may cost the record and nothing else.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from types import SimpleNamespace
from typing import Any

#: The ledger key and payload key under which `design_gate` records the schedule.
DELIVERY_KEY = "delivery"
#: The ledger key under which `task_gate` records the account.
DELIVERY_ACCOUNT_KEY = "delivery_account"
#: The ledger key under which `design_gate` records the dependency backing.
DEPENDENCIES_KEY = "dependencies"
#: The three ways a declared edge A→B is backed by the design's own record.
BACKED_BY_FILES = "files"
BACKED_BY_PATH = "path"
BACKED_BY_SYMBOL = "symbol"
#: The scope, stated in the payload itself: one pass builds every story of the design.
SCOPE_EVERY_STORY = "every story"

#: The three verdicts of a story, computed from its tasks' `done` flags and from nothing else.
BUILT = "built"
PARTIAL = "partial"
NOT_BUILT = "not_built"
#: The reserved reason/Comment prefix of a partial story: an `unfinished` reason
#: starting with it reads `partial` even with no task ticked (a patch that did not land).
PARTIAL_PREFIX = "partial:"


@dataclass(frozen=True)
class DeliverySchedule:
    """Every story of the design, layered by dependency and flattened into a build order."""

    scope: str = SCOPE_EVERY_STORY
    #: The waves flattened: the order the Developer is told to build in.
    order: list[str] = field(default_factory=list)
    #: Dependency levels; the last one holds any story the layering could not place.
    waves: list[list[str]] = field(default_factory=list)
    #: What the layering could not decide, in words a reader of `status.md` can act on.
    findings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> DeliverySchedule:
        """Rebuild from the ledger. Tolerant: a missing or malformed field reads as empty, never raises.

        The ledger is JSON after `resume`, and a resumed run may hold anything under the key; a schedule
        this cannot read is an empty one, which `task_gate` accounts against honestly (every story then
        renders from the plan's own story ids, not from an order nobody recorded).
        """
        if not isinstance(data, Mapping):
            return cls()
        scope = data.get("scope")
        return cls(
            scope=scope if isinstance(scope, str) and scope else SCOPE_EVERY_STORY,
            order=_strings(data.get("order")),
            waves=[_strings(wave) for wave in _list(data.get("waves")) if isinstance(wave, list)],
            findings=_strings(data.get("findings")),
        )


@dataclass(frozen=True)
class StoryVerdict:
    """One story's delivery, from the ticks of the tasks that name it."""

    story_id: str
    verdict: str
    tasks_done: int
    tasks_total: int
    #: The Developer's reason from its `unfinished` entry; `""` when the story is built.
    reason: str


@dataclass(frozen=True)
class DeliveryAccount:
    """What one pass delivered against the schedule, computed from the plan's `done` flags."""

    stories: list[StoryVerdict]
    built: int
    partial: int
    not_built: int
    tasks_done: int
    tasks_total: int
    #: No built story follows a partial or not-built story in the order.
    prefix: bool
    #: The first story in the order that is not built, or `""`.
    stopped_at: str
    #: Task ids with no `story_ids`: counted in the totals, attributable to no story.
    unattributed_tasks: list[str]
    #: How many deviations the Developer recorded. Report-only.
    deviations: int

    @property
    def complete(self) -> bool:
        """Every story built. A property, not a field: it is derived and `as_dict` writes the parts."""
        return self.partial == 0 and self.not_built == 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- the schedule --------------------------------------------------------------------------------


def delivery_schedule(design: Any) -> DeliverySchedule:
    """Kahn-layer the design's stories by `depends_on` into waves and a flat order. **Never raises.**

    Reads `.stories`, and each story's `.id` and `.depends_on`, through `getattr`, so a `Design` and any
    story-shaped object both work and a malformed one becomes a finding rather than an exception.
    Pathologies, each in band and each a finding:

    - a dependency on a story the design does not declare leaves the story **unplaceable**, and so is
      every story that transitively waits on it; the unplaceable stories are appended as one last level
      in design order;
    - a cycle leaves its members unplaceable, appended the same way, named together;
    - a self-dependency is **dropped** and the story keeps its place (it is a one-cycle that means
      nothing, and keeping it would strand an orderable story — the `partition_stories` precedent);
    - a duplicate story id yields one entry; a story with no id is left out; a dependency that is not a
      string is dropped.
    """
    findings: list[str] = []
    order, depends = _story_graph(design, findings)
    # Stories with a dependency nothing declares can never become ready; name each once, up front.
    unknown: dict[str, list[str]] = {}
    known = set(order)
    for sid in order:
        missing = [dep for dep in depends[sid] if dep not in known]
        if missing:
            unknown[sid] = missing
            for dep in missing:
                findings.append(f"{sid} depends on {dep}, which the design does not declare")
    levels: list[list[str]] = []
    placed: set[str] = set()
    remaining = {sid: set(deps) for sid, deps in depends.items()}
    while remaining:
        ready = [sid for sid in order if sid in remaining and remaining[sid] <= placed]
        if not ready:
            break
        for sid in ready:
            del remaining[sid]
        placed |= set(ready)
        levels.append(ready)
    unplaced = [sid for sid in order if sid in remaining]
    if unplaced:
        # Cycle members are the unplaced stories that reach themselves through the unplaced graph — a
        # story waiting only on an unknown id, or downstream of a cycle it is not part of, is stranded by
        # the pathology rather than being it. Named as one finding, in design order.
        cycle = _closed_cycles([sid for sid in unplaced if sid not in unknown], remaining)
        if cycle:
            findings.append(f"{', '.join(cycle)} form a cycle")
        levels.append(unplaced)
    return DeliverySchedule(
        scope=SCOPE_EVERY_STORY,
        order=[sid for level in levels for sid in level],
        waves=levels,
        findings=findings,
    )


def _closed_cycles(candidates: list[str], remaining: Mapping[str, set[str]]) -> list[str]:
    """The candidates that are actually on a cycle: reachable from themselves through `remaining`.

    A story whose dependencies are all unplaced but which lies *downstream* of a cycle (S-6 depends on
    S-3, S-3 and S-5 form the cycle) is stranded by it, not part of it, and naming it as a cycle member
    would send a human looking for an edge that is not there.
    """
    on_cycle: list[str] = []
    for start in candidates:
        seen: set[str] = set()
        stack = list(remaining.get(start, ()))
        while stack:
            node = stack.pop()
            if node == start:
                on_cycle.append(start)
                break
            if node in seen or node not in remaining:
                continue
            seen.add(node)
            stack.extend(remaining[node])
    return on_cycle


def _story_graph(design: Any, findings: list[str]) -> tuple[list[str], dict[str, set[str]]]:
    """`([story id, in design order], {story id: the declared dependencies, as strings})`.

    Two passes: the id set first, then the dependencies, because a dependency may legitimately name a
    story declared later. Nothing here raises: a story that is not story-shaped, an empty id, a
    non-string dependency and a self-dependency are each a finding.
    """
    stories = _list(getattr(design, "stories", None))
    order: list[str] = []
    for story in stories:
        sid = _story_id(story)
        if not sid:
            findings.append("a story declares no id and cannot be scheduled; it is left out")
            continue
        if sid in order:
            findings.append(
                f"story id {sid!r} is declared more than once; the later story is left out of the "
                "schedule"
            )
            continue
        order.append(sid)
    depends: dict[str, set[str]] = {sid: set() for sid in order}
    seen: set[str] = set()
    for story in stories:
        sid = _story_id(story)
        if sid not in depends or sid in seen:
            continue
        seen.add(sid)
        for raw in _list(getattr(story, "depends_on", None)):
            if not isinstance(raw, str) or not raw.strip():
                findings.append(
                    f"{sid} declares a dependency that is not a story id ({raw!r}); dropped"
                )
            elif raw == sid:
                findings.append(f"{sid} depends on itself; the dependency is dropped")
            else:
                depends[sid].add(raw)
    return order, depends


def _story_id(story: Any) -> str:
    sid = getattr(story, "id", None)
    return sid.strip() if isinstance(sid, str) else ""


# --- the account ---------------------------------------------------------------------------------


def delivery_account(plan: Any, schedule: DeliverySchedule) -> DeliveryAccount:
    """One verdict per story in `schedule.order`, from the plan's `done` flags. **Never raises.**

    A story is *built* when every task naming it in `story_ids` is done, *not built* when none is — or
    when no task names it at all, which `task_gate`'s coverage check makes rare and this reports rather
    than hides — and *partial* otherwise. The reason is the Developer's own, from its `unfinished` entry
    for that story (the first, if it named the story twice; the validator forbids that on a plan this
    gate accepts, so the choice is a guard rather than a rule), and `""` for a built story. `prefix` and
    `stopped_at` are read off the order the schedule recorded, not the design's story list: the order is
    what the Developer was told to build in.

    Reads `plan.tasks`, `plan.unfinished` and `plan.deviations` through `getattr`, and each task's
    `id`, `story_ids` and `done` the same way, so a malformed plan accounts as nothing built rather than
    as an exception out of a gate.
    """
    tasks = [t for t in _list(getattr(plan, "tasks", None)) if t is not None]
    reasons: dict[str, str] = {}
    for entry in _list(getattr(plan, "unfinished", None)):
        sid = getattr(entry, "story_id", None)
        reason = getattr(entry, "reason", None)
        if isinstance(sid, str) and sid not in reasons:
            reasons[sid] = reason if isinstance(reason, str) else ""
    per_story: dict[str, list[bool]] = {sid: [] for sid in schedule.order}
    unattributed: list[str] = []
    tasks_done = 0
    for task in tasks:
        done = getattr(task, "done", False) is True
        tasks_done += int(done)
        story_ids = [s for s in _list(getattr(task, "story_ids", None)) if isinstance(s, str)]
        if not story_ids:
            unattributed.append(str(getattr(task, "id", "") or ""))
            continue
        for sid in story_ids:
            per_story.setdefault(sid, []).append(done)
    verdicts: list[StoryVerdict] = []
    for sid in schedule.order:
        flags = per_story.get(sid, [])
        done_count = sum(flags)
        if flags and done_count == len(flags):
            verdict = BUILT
        elif done_count == 0 and not reasons.get(sid, "").startswith(PARTIAL_PREFIX):
            #: A `partial:` reason (a patch that did not land) is partial, not unbuilt.
            verdict = NOT_BUILT
        else:
            verdict = PARTIAL
        verdicts.append(
            StoryVerdict(
                story_id=sid,
                verdict=verdict,
                tasks_done=done_count,
                tasks_total=len(flags),
                reason="" if verdict == BUILT else reasons.get(sid, ""),
            )
        )
    built = sum(1 for v in verdicts if v.verdict == BUILT)
    partial = sum(1 for v in verdicts if v.verdict == PARTIAL)
    not_built = sum(1 for v in verdicts if v.verdict == NOT_BUILT)
    first_unbuilt = next((i for i, v in enumerate(verdicts) if v.verdict != BUILT), None)
    prefix = first_unbuilt is None or all(v.verdict != BUILT for v in verdicts[first_unbuilt:])
    return DeliveryAccount(
        stories=verdicts,
        built=built,
        partial=partial,
        not_built=not_built,
        tasks_done=tasks_done,
        tasks_total=len(tasks),
        prefix=prefix,
        stopped_at="" if first_unbuilt is None else verdicts[first_unbuilt].story_id,
        unattributed_tasks=unattributed,
        deviations=len(_list(getattr(plan, "deviations", None))),
    )


# --- the backing ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Edge:
    """A declared edge the record backs: `from_id` depends on `to_id` because of `backing`."""

    from_id: str
    to_id: str
    backing: str


@dataclass(frozen=True)
class UnbackedEdge:
    """A declared edge nothing in the record backs, and the waves the schedule would lose without it."""

    from_id: str
    to_id: str
    waves_cost: int


@dataclass(frozen=True)
class DependencyBacking:
    """Every classifiable `depends_on` edge of a design, backed or not. Report-only, never a refusal."""

    #: Classifiable edges: a string target the design declares, not the story itself.
    declared: int = 0
    backed: list[Edge] = field(default_factory=list)
    unbacked: list[UnbackedEdge] = field(default_factory=list)
    #: The widest wave of the schedule computed without every unbacked edge.
    widest_without_unbacked: int = 0
    #: Edges this could not classify (`A→B` text): an undeclared target, a self-dependency, a non-string.
    skipped: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "edges": self.declared,
            "backed": [
                {"from": e.from_id, "to": e.to_id, "backing": e.backing} for e in self.backed
            ],
            "unbacked": [
                {"from": e.from_id, "to": e.to_id, "waves_cost": e.waves_cost}
                for e in self.unbacked
            ],
            "widest_without_unbacked": self.widest_without_unbacked,
            "skipped": list(self.skipped),
        }

    @classmethod
    def from_dict(cls, data: Any) -> DependencyBacking:
        """Rebuild from the ledger. Tolerant: anything unreadable reads as the empty record, never raises."""
        if not isinstance(data, Mapping):
            return cls()
        backed = [
            Edge(str(e.get("from", "")), str(e.get("to", "")), str(e.get("backing", "")))
            for e in _list(data.get("backed"))
            if isinstance(e, Mapping)
        ]
        unbacked = [
            UnbackedEdge(str(e.get("from", "")), str(e.get("to", "")), _int(e.get("waves_cost")))
            for e in _list(data.get("unbacked"))
            if isinstance(e, Mapping)
        ]
        return cls(
            declared=_int(data.get("edges")),
            backed=backed,
            unbacked=unbacked,
            widest_without_unbacked=_int(data.get("widest_without_unbacked")),
            skipped=_strings(data.get("skipped")),
        )


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: A declaration keyword followed by the name it declares, across the languages the estates use.
_DECLARATION = re.compile(
    r"\b(?:def|function|class|interface|enum|const|let|var|val|fn|func|struct|type|record)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
#: An UPPER_SNAKE name assigned a value (`MAX_CONTACTS_PER_ACCOUNT = 5`), whatever precedes it.
_CONSTANT = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\s*=(?!=)")
#: `export [default] [async] [function|class|const|let|var] name`.
_EXPORT = re.compile(
    r"\bexport\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let|var)?\s*"
    r"([A-Za-z_][A-Za-z0-9_]*)"
)
#: A verb of creation followed, within the same clause, by a backticked identifier: "add `testAddX`".
_INTRODUCED = re.compile(
    r"\b(?:add|adds|added|create|creates|new|introduce|introduces|define|defines|declare|declares)\b"
    r"[^`\n]{0,80}`([A-Za-z_][A-Za-z0-9_]*)(?:\(|`)"
)
#: Stems and declared names too generic to back anything.
_GENERIC = frozenset(
    {
        "pom",
        "xml",
        "json",
        "main",
        "index",
        "test",
        "tests",
        "app",
        "src",
        "readme",
        "yaml",
        "yml",
        "html",
        "java",
        "py",
        "js",
        "ts",
        "service",
        "controller",
        "repository",
        "model",
        "config",
        "init",
        "util",
        "utils",
        "impl",
        "self",
        "this",
        "true",
        "false",
        "null",
        "none",
    }
)
_MIN_IDENTIFIER = 4


def _text_of(story: Any) -> str:
    """The story's prose the classifier reads: title, description, test plan, measurable done."""
    parts: list[str] = []
    for key in ("title", "description", "measurable_done"):
        value = getattr(story, key, None)
        if isinstance(value, str):
            parts.append(value)
    parts.extend(_strings(getattr(story, "test_plan", None)))
    return "\n".join(parts)


def _paths_of(story: Any) -> list[str]:
    out: list[str] = []
    for raw in _strings(getattr(story, "writes_under", None)):
        path = raw.strip().removeprefix("./").rstrip("/")
        if path:
            out.append(path)
    return out


def _stem(path: str) -> str:
    base = path.rsplit("/", 1)[-1]
    return base.split(".", 1)[0] if "." in base else base


def _identifier(name: str) -> bool:
    return (
        len(name) >= _MIN_IDENTIFIER
        and _IDENTIFIER.fullmatch(name) is not None
        and name.lower() not in _GENERIC
    )


def introduced_identifiers(story: Any) -> set[str]:
    """The identifiers a story introduces: the stems of the files it writes under, and the names its
    description declares (`def`/`function`/`class`/…, an UPPER_SNAKE constant assigned, an `export`, the
    backticked name after a verb of creation). Token shape, not language. Never raises."""
    out: set[str] = set()
    try:
        for path in _paths_of(story):
            stem = _stem(path)
            if _identifier(stem):
                out.add(stem)
        description = getattr(story, "description", None)
        if isinstance(description, str):
            for pattern in (_DECLARATION, _CONSTANT, _EXPORT, _INTRODUCED):
                for name in pattern.findall(description):
                    if _identifier(name):
                        out.add(name)
    except Exception:  # noqa: BLE001 - a classifier never raises; see the module docstring
        return out
    return out


def _overlap(p: str, q: str) -> bool:
    """Same path, or one a directory prefix of the other, segment-wise (`src/a` is not under `src/ab`)."""
    return p == q or q.startswith(p + "/") or p.startswith(q + "/")


def _names_path(text: str, path: str) -> bool:
    """`text` names `path` — the whole path, or its file name — as a path token, not inside another word."""
    for needle in {path, path.rsplit("/", 1)[-1]}:
        if not needle:
            continue
        if re.search(r"(?<![\w./-])" + re.escape(needle) + r"(?![\w-])", text):
            return True
    return False


def _classify(a: Any, b: Any) -> str | None:
    paths_a, paths_b = _paths_of(a), _paths_of(b)
    if any(_overlap(p, q) for p in paths_a for q in paths_b):
        return BACKED_BY_FILES
    text_a = _text_of(a)
    if any(_names_path(text_a, q) for q in paths_b):
        return BACKED_BY_PATH
    tokens = set(_IDENTIFIER.findall(text_a))
    if tokens & introduced_identifiers(b):
        return BACKED_BY_SYMBOL
    return None


def _without(stories: Sequence[Any], dropped: Iterable[tuple[str, str]]) -> SimpleNamespace:
    """A story-shaped design with the given edges removed, for a what-if `delivery_schedule`."""
    gone = set(dropped)
    shaped = []
    for story in stories:
        sid = _story_id(story)
        deps = [d for d in _strings(getattr(story, "depends_on", None)) if (sid, d) not in gone]
        shaped.append(SimpleNamespace(id=sid, depends_on=deps))
    return SimpleNamespace(stories=shaped)


def dependency_backing(design: Any, schedule: DeliverySchedule | None = None) -> DependencyBacking:
    """Classify every declared `depends_on` edge of `design`. **Never raises.**

    `schedule` is the design's `delivery_schedule` when the caller already has it; it is recomputed
    otherwise. The waves cost of an unbacked edge is the schedule's wave count minus the wave count of
    the same design without that edge, floored at 0 (an edge on a cycle may *add* waves when dropped;
    that is not a cost). `widest_without_unbacked` is the widest wave of the schedule without every
    unbacked edge. An edge to a story the design does not declare, a self-dependency and a non-string
    are `skipped`, never classified — the schedule already names them in its findings.
    """
    try:
        stories = [s for s in _list(getattr(design, "stories", None)) if s is not None]
        known = {sid for sid in (_story_id(s) for s in stories) if sid}
        if schedule is None:
            schedule = delivery_schedule(design)
        waves_with = len(schedule.waves)
        by_id: dict[str, Any] = {}
        for story in stories:
            sid = _story_id(story)
            if sid and sid not in by_id:
                by_id[sid] = story
        edges: list[tuple[str, str]] = []
        skipped: list[str] = []
        for sid, story in by_id.items():
            for raw in _list(getattr(story, "depends_on", None)):
                if not isinstance(raw, str) or not raw.strip() or raw == sid or raw not in known:
                    skipped.append(f"{sid}→{raw!r}" if not isinstance(raw, str) else f"{sid}→{raw}")
                    continue
                if (sid, raw) not in edges:
                    edges.append((sid, raw))
        backed: list[Edge] = []
        unbacked: list[UnbackedEdge] = []
        for a_id, b_id in edges:
            backing = _classify(by_id[a_id], by_id[b_id])
            if backing is not None:
                backed.append(Edge(a_id, b_id, backing))
                continue
            waves_without = len(delivery_schedule(_without(stories, [(a_id, b_id)])).waves)
            unbacked.append(UnbackedEdge(a_id, b_id, max(0, waves_with - waves_without)))
        widest = max(
            (
                len(wave)
                for wave in delivery_schedule(
                    _without(stories, [(e.from_id, e.to_id) for e in unbacked])
                ).waves
            ),
            default=0,
        )
        return DependencyBacking(
            declared=len(edges),
            backed=backed,
            unbacked=unbacked,
            widest_without_unbacked=widest,
            skipped=skipped,
        )
    except Exception as exc:  # noqa: BLE001 - a classifier never raises; see the module docstring
        return DependencyBacking(skipped=[f"classifier failed: {type(exc).__name__}"])


def dependencies_line(backing: DependencyBacking) -> str:
    """`0 declared` · `2 declared · 0 unbacked` · `2 declared · 1 unbacked (S-2→S-1)` — the backlog
    header's bullet and `status.md`'s line, from one place."""
    if backing.declared == 0:
        return "0 declared"
    line = f"{backing.declared} declared · {len(backing.unbacked)} unbacked"
    if backing.unbacked:
        line += " (" + ", ".join(f"{e.from_id}→{e.to_id}" for e in backing.unbacked) + ")"
    return line


# --- small shared helpers ------------------------------------------------------------------------


def _list(value: Any) -> list[Any]:
    """A list from a list, tuple or `None`; anything else is not iterated (a string is not a list)."""
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _strings(value: Any) -> list[str]:
    return [item for item in _list(value) if isinstance(item, str)]


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0

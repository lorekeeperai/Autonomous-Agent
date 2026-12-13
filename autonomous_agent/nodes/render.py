"""The three documents, rendered from the structured artifacts: `requirements.md`, `design.md`, `tasks.md`.

Three pure functions, no I/O, no ledger, and **none raises on a validated artifact**. Each
takes the artifact its role emitted — `RequirementSet`, `Design`, `TaskPlan` — and renders the document
a human reads: the role's `markdown` as the Overview (the prose the fields do not carry: purpose,
approach, rationale, assumptions), then every structured field as its own section, under the heading
names of the shipped exemplars in `guidance/specs/` wherever a field exists for one.

**The gates render; the roles do not author the document.** The document would be the biggest
single field of every artifact and restate what the structured fields already say, so the model
would pay to emit the same content twice and every downstream role to read it twice. Rendering
from the fields makes the document *derived*: the requirement headings cannot miss an id
(the loop is over `rs.requirements`), the checklist cannot disagree with `done` (the box is read off the
task), and every component id a reader will look up in Lorekeeper is copied, never paraphrased.

**What the consumers depend on.** `render_requirements` emits `### Requirement <id>: <title>` for every
requirement, the shape `nodes/terminal._REQUIREMENT_HEADING` matches, so `annotate_requirements` anchors
on every id without change; acceptance criteria are labelled `<id>.<n>`, the granularity the Developer
cites and `contracts.resolve_requirement_id` resolves. `render_tasks` ticks `- [x]` exactly for
`Task.done`. Nothing here imports `nodes/terminal.py` — it imports the gates — so the blast-radius block
below is this module's own small table rather than the one `status.md` carries.

**Why no deduplication.** A `markdown` that already carries rendered sections (an Overview a role padded
with its own `## Requirements`) is rendered as it came: this runs on live artifacts only, the prompts
ask for the Overview alone, and a gate reports an oversize Overview as a finding
(`OVERVIEW_SOFT_LIMIT_CHARS`) rather than editing what the role wrote.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Requirement,
    RequirementSet,
    ScopeTerm,
    SharedConvention,
    Task,
    TaskPlan,
    UserStory,
)

#: The Architect's payload carries this in place of the Business Agent's `markdown`.
REQUIREMENTS_MARKDOWN_STAND_IN = (
    "requirements.md is on disk, rendered by req_gate from these fields; what you hold is the "
    "structured artifact."
)
#: The Developer's payload carries this in place of the Architect's `markdown`.
DESIGN_MARKDOWN_STAND_IN = (
    "design.md is on disk, rendered by design_gate from these fields; what you hold is the "
    "structured artifact."
)
#: An Overview longer than this is a **finding** a gate traces (`overview_oversize`), never a refusal:
#: the bound is the prompt's (target under ~400 words).
OVERVIEW_SOFT_LIMIT_CHARS = 6_000

#: The requirement heading's title is the statement's first sentence, cut here so the heading stays a
#: heading; the full statement follows on its own line.
TITLE_MAX_CHARS = 80

#: What a section says when the field it renders is empty.
_NONE = "none"

_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")


# --- requirements.md -----------------------------------------------------------------------------


def render_requirements(rs: RequirementSet) -> str:
    """`requirements.md` from a `RequirementSet`. **Never raises** on a validated set.

    `# Requirements Document`, the status when the set is blocked, `## Introduction` (the Overview, the
    role's `markdown` verbatim), then `## Requirements` with one `### Requirement <id>: <title>` section
    per requirement — statement, input, logic, measurable output, the acceptance criteria labelled
    `<id>.<n>`, the existing surfaces, and the assumption when one was recorded — and `## Guidance`.
    A blocked set, which may carry no requirement and no Overview, renders its reason and empty sections.
    """
    parts = ["# Requirements Document"]
    if rs.status != "validated":
        parts.append(f"**Status:** {rs.status} — {rs.blocked_reason or _NONE}")
    parts.append(_overview("## Introduction", rs.markdown))
    parts.append("## Requirements")
    if rs.requirements:
        parts.extend(_requirement_section(req) for req in rs.requirements)
    else:
        parts.append("*No requirement was recorded.*")
    if rs.guidance is not None:
        parts.append(_guidance_section(rs.guidance))
    return _join(parts)


def _requirement_section(req: Requirement) -> str:
    lines = [
        f"### Requirement {req.id}: {_title_of(req.statement)}",
        "",
        f"**Statement:** {_inline(req.statement)}",
        "",
        f"**Input:** {_inline(req.input)}",
        "",
        f"**Logic:** {_inline(req.logic)}",
        "",
        f"**Measurable output:** {_inline(req.measurable_output)}",
        "",
        "**Acceptance criteria:**",
        "",
    ]
    lines.extend(
        f"- **{req.id}.{n}** {_inline(criterion)}"
        for n, criterion in enumerate(req.acceptance_criteria, start=1)
    )
    lines.extend(["", "**Existing surfaces:**" + _inline_or_list(req.existing_surfaces)])
    if req.assumption:
        lines.extend(["", f"**Assumption:** {_inline(req.assumption)}"])
    # Who must produce each outcome: one line, only when the requirement names any.
    if req.producers:
        lines.extend(["", f"**Producers:** {producers_line(req.producers)}"])
    # The ask's looked-up terms: the table once, only when the requirement has any.
    if req.scope_terms:
        lines.extend(["", "**Scope terms:**", "", *scope_terms_table(req.scope_terms)])
    return "\n".join(lines)


def producers_line(producers: Iterable[Any]) -> str:
    """`<outcome> - <system> (today | not today)` per producer, joined by `; `. Reads a model or
    its dump, so `requirements.md` and the Architect's hand-off note share the wording."""

    def read(producer: Any, name: str) -> Any:
        return producer.get(name) if isinstance(producer, Mapping) else getattr(producer, name, "")

    return "; ".join(
        f"{_inline(str(read(p, 'outcome') or ''))} - {_inline(str(read(p, 'system') or ''))} "
        f"({'today' if read(p, 'today') is True else 'not today'})"
        for p in producers
    )


def scope_terms_table(terms: Sequence[ScopeTerm]) -> list[str]:
    """`| Term | Kind | Resolution | Evidence | Reason |` — one row per term, evidence joined by `, `.
    Shared by `requirements.md` and the requirement page so the two cannot disagree on the shape."""
    rows = ["| Term | Kind | Resolution | Evidence | Reason |", "| --- | --- | --- | --- | --- |"]
    rows.extend(
        _row(
            term.term,
            term.kind,
            term.resolution,
            ", ".join(term.evidence) or _NONE,
            term.reason or _NONE,
        )
        for term in terms
    )
    return rows


def _title_of(statement: str) -> str:
    """The first sentence of the statement, on one line, cut at `TITLE_MAX_CHARS`."""
    text = _inline(statement)
    match = _SENTENCE_END.search(text)
    first = text[: match.start()] if match else text
    first = first.strip()
    if len(first) > TITLE_MAX_CHARS:
        first = first[: TITLE_MAX_CHARS - 1].rstrip() + "…"
    return first


# --- design.md -----------------------------------------------------------------------------------


def render_design(design: Design) -> str:
    """`design.md` from a `Design`. **Never raises** on a validated design.

    `# Design Document`, `## Overview` (the Architect's `markdown`), `## Requirements coverage summary`
    (each cited requirement id → the stories citing it, first-seen order, citations as written),
    `## Stories` (per story: requirement ids, `depends_on`, one `**Priority:** … · **Effort:** …` line
    — `none` for an unestimated story — description, the integration points as a table
    `Service / API / Direction / Evidence`, `writes_under`, the test plan, measurable done),
    `## Blast radius` (changed, traced, the impacts with `repaired_by`, summary) and `## Guidance`.

    The table gains a `Caller` column in every story when any point of the design names a caller,
    and a story that lists assumed identifiers carries `**Assumed (not read):**` under its
    description.
    """
    callers = any(p.caller.strip() for s in design.stories for p in s.integration_points)
    parts = [
        "# Design Document",
        _overview("## Overview", design.markdown),
        "## Requirements coverage summary",
        _coverage_table(design.stories),
        "## Stories",
        *(_story_section(story, callers=callers) for story in design.stories),
        _conventions_section(design.stories),
        _blast_radius_section(design.blast_radius, "story"),
        _guidance_section(design.guidance),
    ]
    return _join(parts)


#: What the `Shared with` cell says for an empty `shared_with`.
EVERY_STORY = "every story"


def conventions_rows(stories: Sequence[UserStory]) -> list[str]:
    """The `## Shared conventions` table rows - name · kind · value · owner · shared with - over every
    story's `shared_conventions`, story order then declaration order; `[]` when none declares one.
    """
    rows: list[str] = []
    for story in stories:
        for convention in story.shared_conventions:
            rows.append(
                _row(
                    convention.name,
                    convention.kind,
                    convention.value,
                    convention.owner,
                    ", ".join(convention.shared_with) or EVERY_STORY,
                )
            )
    return rows


#: The two roles a story has towards a convention.
CONVENTION_OWNER = "owner"
CONVENTION_CONSUMER = "consumer"


def story_conventions(
    story: UserStory, stories: Sequence[UserStory] = ()
) -> list[tuple[str, SharedConvention]]:
    """`(role, convention)` for every convention this story owns or consumes, owner rows first.

    Owned: `owner == story.id`, whether declared on this story or - against the prompt's rule - on
    another; the story's own entries first, then the design's, each `(name, value)` once. Consumed:
    a convention another story owns whose `shared_with` names this story or is empty (every story).
    Without `stories` only the story's own entries are known, and they are its owner rows.
    """
    seen: set[tuple[str, str]] = set()
    owned: list[tuple[str, SharedConvention]] = []
    consumed: list[tuple[str, SharedConvention]] = []
    pool = [*story.shared_conventions, *(c for s in stories for c in s.shared_conventions)]
    for convention in pool:
        key = (convention.name, convention.value)
        if key in seen:
            continue
        if convention.owner == story.id:
            seen.add(key)
            owned.append((CONVENTION_OWNER, convention))
        elif not convention.shared_with or story.id in convention.shared_with:
            seen.add(key)
            consumed.append((CONVENTION_CONSUMER, convention))
    return owned + consumed


def _conventions_section(stories: Sequence[UserStory]) -> str:
    """`## Shared conventions`, once, after the stories: the table, or `none` when no story declares
    a convention.
    """
    rows = conventions_rows(stories)
    body = (
        "\n".join(
            [
                "| Name | Kind | Value | Owner | Shared with |",
                "| --- | --- | --- | --- | --- |",
                *rows,
            ]
        )
        if rows
        else _NONE
    )
    return f"## Shared conventions\n\n{body}"


def _coverage_table(stories: Sequence[UserStory]) -> str:
    coverage: dict[str, list[str]] = {}
    for story in stories:
        for rid in story.requirement_ids:
            coverage.setdefault(rid, [])
            if story.id not in coverage[rid]:
                coverage[rid].append(story.id)
    if not coverage:
        return "*No story cites a requirement.*"
    rows = [_row(rid, ", ".join(sids)) for rid, sids in coverage.items()]
    return "\n".join(["| Requirement | Stories |", "| --- | --- |", *rows])


def _story_section(story: UserStory, *, callers: bool = False) -> str:
    """One story of `design.md`. `callers` adds the `Caller` column to the integration-points
    table; the identifiers the story assumed follow the description when it lists any."""
    lines = [
        f"### {story.id}: {_inline(story.title)}",
        "",
        f"**Requirements:** {_ids(story.requirement_ids)}",
        "",
        f"**Depends on:** {_ids(story.depends_on)}",
        "",
        f"**Priority:** {story.priority} · **Effort:** {_inline(story.effort or '') or _NONE}",
        "",
        story.description.strip() or f"*{_NONE}*",
        "",
    ]
    assumed = [identifier for identifier in story.assumed if identifier.strip()]
    if assumed:
        lines.extend([f"**Assumed (not read):** {_codes(assumed)}", ""])
    lines.extend(["**Integration points:**", ""])
    if story.integration_points and callers:
        lines.append("| Service | API | Direction | Evidence | Caller |")
        lines.append("| --- | --- | --- | --- | --- |")
        lines.extend(
            _row(point.service, point.api, point.direction, point.evidence, point.caller)
            for point in story.integration_points
        )
    elif story.integration_points:
        lines.append("| Service | API | Direction | Evidence |")
        lines.append("| --- | --- | --- | --- |")
        lines.extend(
            _row(point.service, point.api, point.direction, point.evidence)
            for point in story.integration_points
        )
    else:
        lines.append(_NONE)
    lines.extend(["", "**Writes under:**" + _inline_or_list(story.writes_under), ""])
    lines.append("**Test plan:**")
    lines.append("")
    lines.extend(f"{n}. {_inline(item)}" for n, item in enumerate(story.test_plan, start=1))
    lines.extend(["", f"**Measurable done:** {_inline(story.measurable_done)}"])
    return "\n".join(lines)


# --- tasks.md ------------------------------------------------------------------------------------


def render_tasks(
    plan: TaskPlan, *, story_verification: Mapping[str, Mapping[str, Any]] | None = None
) -> str:
    """`tasks.md` from a `TaskPlan`. **Never raises** on a validated plan.

    `## Verification` follows `## Deviations` when the plan's `verification` says anything or
    `story_verification` - the fan-out record's per-story records, `{story: dumped Verification}` -
    is given: the plan's own figures (built, tests run and failed, failing tests, repairs with
    reasons, modules), then one row per story. Absent otherwise. With the per-story records the
    test figure reads `N across R repositories`, R counted off the plan's `module_scope`.

    `## Implementation` lists each file once: a test file carries ` (test)` where it stands under
    `Files added` or `Files modified`, and one named by `tests_added` alone is listed as added.

    `# Implementation Plan`, `## Overview` (the Developer's `markdown`), `## Blast radius`, `## Tasks`
    as the checklist — `- [x] <id>. <title> — stories <ids> — requirements <ids>`, `(optional)` when
    set, **the box read off `Task.done`**, the steps indented and numbered, a `depends on` line when
    any — then `## Unfinished` (story / reason) and `## Deviations` (design said / built / why) when
    the Developer recorded any, `## Implementation` when one is attached, and `## Guidance`.
    """
    parts = [
        "# Implementation Plan",
        _overview("## Overview", plan.markdown),
        _blast_radius_section(plan.blast_radius, "task"),
        "## Tasks",
        "\n\n".join(_task_item(task) for task in plan.tasks),
    ]
    if plan.unfinished:
        parts.append("## Unfinished")
        parts.append(
            "\n".join(
                [
                    "| Story | Reason |",
                    "| --- | --- |",
                    *(_row(entry.story_id, entry.reason) for entry in plan.unfinished),
                ]
            )
        )
    if plan.deviations:
        parts.append("## Deviations")
        parts.append(
            "\n".join(
                [
                    "| Design said | Built | Why |",
                    "| --- | --- | --- |",
                    *(_row(d.design_said, d.built, d.why) for d in plan.deviations),
                ]
            )
        )
    verification = _verification_section(plan.verification, story_verification)
    if verification:
        parts.append("## Verification")
        parts.append(verification)
    if plan.implementation is not None:
        impl = plan.implementation
        added, modified = files_once(impl.files_added, impl.files_modified, impl.tests_added)
        parts.append("## Implementation")
        parts.append(
            "\n".join(
                [
                    f"**Requirements:** {_ids(impl.requirement_ids)}",
                    "",
                    "**Files added:**" + _inline_or_list(added),
                    "",
                    "**Files modified:**" + _inline_or_list(modified),
                    "",
                    f"**Test command:** `{_inline(impl.test_command)}`",
                    "",
                    # The pre-existing failing tests the Developer repaired, each with the changed file
                    # that made the repair permitted and its reason. `none` when nothing pre-existing
                    # was touched - said, because "nothing repaired" is a claim the reader is owed.
                    "**Repaired pre-existing tests:**" + _repaired_tests(impl.repaired_tests),
                ]
            )
        )
    parts.append(_guidance_section(plan.guidance))
    return _join(parts)


#: What marks a test file where it is listed among the files of an implementation.
TEST_MARK = "(test)"
#: What marks a per-story test figure that came from a filtered selection, not the whole suite.
SELECTION_MARK = "(selection)"
_SELECTION_RE = re.compile(r"\bselection\b", re.IGNORECASE)
#: What separates a test file from the test named inside it: `path::name`, `path#name`.
_TEST_NAME_RE = re.compile(r"::|#")


def _test_file(entry: str) -> str:
    return _TEST_NAME_RE.split(_inline(entry), maxsplit=1)[0].strip()


def files_once(
    files_added: Sequence[str], files_modified: Sequence[str], tests_added: Sequence[str]
) -> tuple[list[str], list[str]]:
    """The added and the modified files, each path once: a path of `tests_added` carries
    `TEST_MARK` where it is listed, a path listed under both stays under added, and a test file
    listed under neither is appended to the added ones."""
    tests = [path for path in dict.fromkeys(_test_file(entry) for entry in tests_added) if path]
    seen: set[str] = set()

    def listed(paths: Sequence[str]) -> list[str]:
        out: list[str] = []
        for raw in paths:
            path = _inline(raw)
            if not path or path in seen:
                continue
            seen.add(path)
            out.append(f"{path} {TEST_MARK}" if path in tests else path)
        return out

    added = listed(files_added)
    modified = listed(files_modified)
    added += [f"{path} {TEST_MARK}" for path in tests if path not in seen]
    return added, modified


def is_selection(module_scope: Iterable[Any]) -> bool:
    """Whether a verification's `module_scope` says its run was a filtered selection: an entry
    carrying the word `selection`."""
    return any(_SELECTION_RE.search(str(entry)) for entry in module_scope or ())


def repository_of(module: str) -> str:
    """The repository a `module_scope` entry names: `scratch/<repo>` for a clone of an estate,
    else the entry's first directory; `""` for an entry that names none (the selection word
    alone)."""
    plain = re.sub(r"[()]", " ", _SELECTION_RE.sub(" ", str(module))).replace("\\", "/")
    parts = [part.strip() for part in plain.split("/") if part.strip() not in ("", ".")]
    if not parts:
        return ""
    if parts[0] == "scratch" and len(parts) > 1:
        return f"scratch/{parts[1]}"
    return parts[0]


def repositories_of(module_scope: Iterable[Any]) -> list[str]:
    """The distinct repositories a `module_scope` names, first-seen."""
    return [
        repo for repo in dict.fromkeys(repository_of(str(m)) for m in module_scope or ()) if repo
    ]


def _built_word(built: bool | None) -> str:
    return "not run" if built is None else ("yes" if built else "no")


def _verification_section(
    record: Any, story_verification: Mapping[str, Mapping[str, Any]] | None
) -> str:
    """The `## Verification` body, or `""` when there is nothing to say."""
    parts: list[str] = []
    if getattr(record, "ran", False):
        across = ""
        if story_verification:
            count = max(1, len(repositories_of(record.module_scope)))
            across = f" across {count} {'repository' if count == 1 else 'repositories'}"
        lines = [
            (
                f"**Built:** {_built_word(record.built)} · **Tests run:** {record.tests_run}"
                f"{across} · "
                f"**Failed:** {record.tests_failed} · **Modules:** {_codes(record.module_scope)}"
            ),
            "",
            f"**Still failing:** {_codes(record.failing)}",
            "",
            "**Repaired pre-existing tests:**" + _verified_repairs(record.repaired),
        ]
        parts.append("\n".join(lines))
    if story_verification:
        rows = [
            "| Story | Built | Tests run | Failed | Repaired | Modules |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for story, raw in story_verification.items():
            record_map: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
            built = record_map.get("built")
            mark = "—" if built is None else ("✓" if built else "✗")
            modules = record_map.get("module_scope") or []
            rows.append(
                _row(
                    str(story),
                    mark,
                    str(record_map.get("tests_run", 0))
                    + (f" {SELECTION_MARK}" if is_selection(modules) else ""),
                    str(record_map.get("tests_failed", 0)),
                    str(len(record_map.get("repaired") or [])),
                    ", ".join(f"`{_inline(str(m))}`" for m in modules) or "—",
                )
            )
        parts.append("\n".join(rows))
        # The failures a child saw in a sibling story's files, when any.
        notes = sibling_failure_notes(story_verification)
        if notes:
            parts.append("\n".join(notes))
    return "\n\n".join(parts)


def sibling_failures_by_story(
    story_verification: Mapping[str, Any],
) -> dict[str, dict[str, int]]:
    """`{story: {sibling story: count}}` off the per-story records' `sibling` entries
    (`dev_pool.mark_sibling_failures`); stories with none are absent, a record without the entries
    included."""
    out: dict[str, dict[str, int]] = {}
    for story, raw in story_verification.items():
        entries = raw.get("sibling") if isinstance(raw, Mapping) else None
        counts: dict[str, int] = {}
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, Mapping) and entry.get("story"):
                counts[str(entry["story"])] = counts.get(str(entry["story"]), 0) + 1
        if counts:
            out[str(story)] = counts
    return out


def sibling_failure_notes(story_verification: Mapping[str, Any]) -> list[str]:
    """One bullet per story that reported failures in a sibling story's files."""
    notes: list[str] = []
    for story, counts in sibling_failures_by_story(story_verification).items():
        raw = story_verification[story]
        mates = raw.get("shared_tree_with") if isinstance(raw, Mapping) else None
        shared = ", ".join(f"`{_inline(str(m))}`" for m in mates or counts)
        for owner, count in counts.items():
            notes.append(
                f"- `{_inline(story)}`: {count} of its failing tests "
                f"{'is' if count == 1 else 'are'} in a file `{_inline(owner)}` writes - a sibling's "
                f"work in progress, not this story's (it shared a tree with {shared})."
            )
    return notes


def _codes(items: Sequence[Any]) -> str:
    """`` `a`, `b` `` or `none`: identifiers inline, in code spans."""
    return ", ".join(f"`{_inline(str(item))}`" for item in items) or _NONE


def _verified_repairs(repairs: Sequence[Any]) -> str:
    """` none`, or one bullet per repair the Developer declared: `` `test` — reason``."""
    if not repairs:
        return f" {_NONE}"
    lines = []
    for r in repairs:
        related = f" (`{_inline(r.related_file)}`)" if getattr(r, "related_file", "") else ""
        lines.append(f"- `{_inline(r.test)}`{related} — {_inline(r.reason)}")
    return "\n\n" + "\n".join(lines)


def _repaired_tests(repairs: Sequence[Any]) -> str:
    """` none`, or one bullet per declared repair: `` `test` — related to `file`: reason``."""
    if not repairs:
        return f" {_NONE}"
    lines = []
    for r in repairs:
        reason = f": {_inline(r.reason)}" if getattr(r, "reason", "") else ""
        lines.append(f"- `{_inline(r.test)}` — related to `{_inline(r.related_file)}`{reason}")
    return "\n\n" + "\n".join(lines)


def _task_item(task: Task) -> str:
    box = "x" if task.done else " "
    title = _inline(task.title) + (" (optional)" if task.optional else "")
    stories, requirements = _ids(task.story_ids), _ids(task.requirement_ids)
    lines = [f"- [{box}] {task.id}. {title} — stories {stories} — requirements {requirements}"]
    lines.extend(f"    {n}. {_inline(step)}" for n, step in enumerate(task.steps, start=1))
    if task.depends_on:
        lines.append(f"    - depends on: {_ids(task.depends_on)}")
    return "\n".join(lines)


# --- shared sections -----------------------------------------------------------------------------


def _overview(heading: str, markdown: str) -> str:
    """The role's prose under its heading, verbatim; a marker when the role wrote none."""
    body = markdown.strip()
    return f"{heading}\n\n{body if body else '*No overview was recorded.*'}"


def _blast_radius_section(radius: BlastRadius, unit: str) -> str:
    """`## Blast radius`: the changed and traced ids verbatim, one impact per row with the `unit`
    (story or task) that repairs it, and the role's summary. Reports what the role recorded; nothing
    here verifies a repair."""
    lines = [
        "## Blast radius",
        "",
        "**Changed:**" + _inline_or_list(radius.changed, empty="none (purely additive)"),
        "",
        "**Traced:**" + _inline_or_list(radius.traced),
        "",
        "**Impacts:**",
        "",
    ]
    if radius.impacts:
        lines.append(f"| Component | Service | Files | Effect | Repaired by ({unit}) |")
        lines.append("| --- | --- | --- | --- | --- |")
        lines.extend(
            _row(
                impact.component,
                impact.service,
                ", ".join(impact.files) or "—",
                impact.effect,
                impact.repaired_by,
            )
            for impact in radius.impacts
        )
    else:
        lines.append(_NONE)
    lines.extend(["", f"**Summary:** {_inline(radius.summary)}"])
    return "\n".join(lines)


def _guidance_section(record: GuidanceRecord) -> str:
    """`## Guidance`: what the role searched, where the guidance came from, and whether it fell back."""
    fallback = f"used — `{record.fallback_file or _NONE}`" if record.fallback_used else "not used"
    return "\n".join(
        [
            "## Guidance",
            "",
            "**Queries:**" + _inline_or_list(record.queries),
            "",
            "**Sources:**" + _inline_or_list(record.sources),
            "",
            f"**Fallback:** {fallback}",
            "",
            f"**Summary:** {_inline(record.summary)}",
        ]
    )


# --- small shared helpers ------------------------------------------------------------------------


def _join(parts: Iterable[str]) -> str:
    return "\n\n".join(part.rstrip("\n") for part in parts if part) + "\n"


def _inline(text: str) -> str:
    """One line: the text with its line breaks collapsed, so it fits a label, a heading or a cell."""
    return " ".join(text.split())


def _ids(ids: Sequence[str]) -> str:
    return ", ".join(_inline(i) for i in ids) or _NONE


def _inline_or_list(items: Sequence[str], *, empty: str = _NONE) -> str:
    """` none` after a label when empty, otherwise a bullet list on the lines below it."""
    if not items:
        return f" {empty}"
    return "\n\n" + "\n".join(f"- {_inline(item)}" for item in items)


def _row(*cells: str) -> str:
    """One table row; a pipe inside a cell is escaped so it cannot split the row."""
    return "| " + " | ".join(_inline(cell).replace("|", "\\|") or "—" for cell in cells) + " |"

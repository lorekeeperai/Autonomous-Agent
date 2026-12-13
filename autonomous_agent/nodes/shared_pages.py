"""The pages the gates write under `shared/`, and the two notes that point at them.

One renderer per page kind — `requirement_page`, `requirements_index`, `guidance_page`,
`design_overview_page`, `blast_radius_page`, `delivery_page`, `story_page`, `stories_index`,
`business_research_page` — plus
`handoff_note` (a gate's payload to the next role) and `story_note` (a fan-out child's task), and
`SHARED_PATHS`, the fixed run-relative layout every one of them is named under. **Pure, and a leaf**: no
ledger, no model, no I/O, no import from `roles/`, `graph.py` or the dispatcher; each function takes a
contract model and returns markdown, and none raises on a validated artifact. The gates write what these
return.

**Why the pages exist.** The prompt between agents is short — guidance for the next agent only — with
everything else saved as markdown files in the shared workspace and *referenced*: a directory of files is
referenced as a directory ("the stories are under `stories/`; read `stories/S-7.md` when you need S-7").
So a note here lists files and directories, never contents, and the pages carry the contents once.

**The story page has a fixed format**, heading order fixed:
`# Title: <title>` / `## Description` (verbatim — per-service `###` subsections and a mermaid block stay
as written) / `## Requirement IDs` / `## Depends On` / `## Integration Points` / `## Test Plan` /
`## Measurable Done` / `## Priority and Effort` / `## Writes Under` / `## Blast Radius Impacts` (the
impacts of the design's radius whose `repaired_by` is this story). Every other page keeps a fixed heading
set too, writing `none` where a story or requirement declared nothing, so a reader agent finds the same
sections on every page and never has to guess whether one was omitted or empty.

**Reused, not re-invented.** `_inline`, `_row`, `_ids`, `_inline_or_list`, `_join`,
`_blast_radius_section` and `_NONE` are `nodes/render.py`'s, as `nodes/design_backlog.py` imports
them: `_row`'s pipe escaping is the one thing a table cell must get right, and it is defined once.
Every id — requirement, story, component — is copied verbatim, never paraphrased, the same rule the
three documents follow. Nothing here is verified: a page reports what the artifact recorded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    GuidanceRecord,
    Requirement,
    RequirementSet,
    UserStory,
)
from autonomous_agent.grounding.guidance import HANDED_HEADING
from autonomous_agent.nodes.delivery import DeliverySchedule
from autonomous_agent.nodes.render import (
    _NONE,
    EVERY_STORY,
    _blast_radius_section,
    _ids,
    _inline,
    _inline_or_list,
    _join,
    _row,
    producers_line,
    scope_terms_table,
    story_conventions,
)

__all__ = [
    "SHARED_PATHS",
    "SharedPaths",
    "blast_radius_page",
    "business_research_page",
    "conventions_page",
    "delivery_page",
    "design_overview_page",
    "guidance_page",
    "handoff_note",
    "requirement_page",
    "requirement_path",
    "requirements_index",
    "stories_index",
    "story_note",
    "story_page",
    "story_path",
]


# --- the layout ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class SharedPaths:
    """The run-relative layout under `shared/`. Frozen: the gates write to these names, the notes cite
    them, and the roles are told them in their prompts, so nothing moves one at runtime."""

    requirements_index: str = "requirements.md"
    requirements_dir: str = "requirements/"
    guidance_dir: str = "guidance/"
    design_overview: str = "design/overview.md"
    blast_radius: str = "design/blast_radius.md"
    design_guidance: str = "design/guidance.md"
    #: The emitted identifiers' consumers by name, written by the design gate.
    design_consumers: str = "design/consumers.md"
    #: Every shared convention grouped by owner, written by the design gate.
    design_conventions: str = "design/conventions.md"
    delivery: str = "delivery.md"
    stories_index: str = "stories.md"
    stories_dir: str = "stories/"
    #: The accepted digests of the Business Agent's researchers, written by the requirements gate.
    business_research: str = "research/business.md"
    #: The command and properties each repository was built and tested with, written by the
    #: test preflight.
    build_recipe: str = "build_recipe.md"


SHARED_PATHS = SharedPaths()

#: What a bullet says when a story or requirement declared nothing for the section.
_NONE_BULLET = f"- {_NONE}"
#: Whitespace and path separators in an id become one hyphen in its file name; every recorded id is
#: usually a single token already, and this keeps a page inside its directory.
_UNSAFE = re.compile(r"[\s/\\]+")


def requirement_path(requirement_id: str) -> str:
    """`requirements/R7.md` for `R7`: the id as recorded, so the citation and the file name agree."""
    return f"{SHARED_PATHS.requirements_dir}{_file_stem(requirement_id)}.md"


def story_path(story_id: str) -> str:
    """`stories/S-9.md` for `S-9`."""
    return f"{SHARED_PATHS.stories_dir}{_file_stem(story_id)}.md"


def _file_stem(identifier: str) -> str:
    return _UNSAFE.sub("-", identifier.strip()) or _NONE


def _directory_sentence(directory: str, item: str, example: str | None = None) -> str:
    """The sentence for a directory of pages: `one file per <item>; read <dir><id>.md when you
    need <id>`, with an example id when the caller has one and a literal `<id>` when not."""
    shown = example if example else "<id>"
    return f"one file per {item}; read `{directory}{shown}.md` when you need {shown}"


# --- requirements --------------------------------------------------------------------------------


def requirement_page(req: Requirement) -> str:
    """`requirements/<id>.md`: `# <id>: <statement>`, then `## Input`, `## Logic`, `## Measurable output`,
    `## Acceptance criteria` (numbered, each labelled `<id>.<n>` — the granularity a Developer cites and
    `contracts.resolve_requirement_id` resolves), `## Existing surfaces` and `## Assumption`; `none`
    where nothing was recorded, so the heading set is the same on every page. A requirement that
    names producers carries `## Producers` after the assumption, one `render.producers_line` each.
    """
    criteria = [
        f"{n}. **{req.id}.{n}** {_inline(criterion)}"
        for n, criterion in enumerate(req.acceptance_criteria, start=1)
    ] or [_NONE]
    parts = [
        f"# {_inline(req.id)}: {_inline(req.statement)}",
        _section("## Input", _inline(req.input) or _NONE),
        _section("## Logic", _inline(req.logic) or _NONE),
        _section("## Measurable output", _inline(req.measurable_output) or _NONE),
        _section("## Acceptance criteria", "\n".join(criteria)),
        _section("## Existing surfaces", _bullets(req.existing_surfaces, empty=_NONE)),
        _section("## Assumption", _inline(req.assumption or "") or _NONE),
    ]
    if req.producers:
        parts.append(
            _section("## Producers", "\n".join(f"- {producers_line([p])}" for p in req.producers))
        )
    # The ask's looked-up terms, last: `none` keeps the heading set constant.
    parts.append(
        _section(
            "## Scope terms",
            "\n".join(scope_terms_table(req.scope_terms)) if req.scope_terms else _NONE,
        )
    )
    return _join(parts)


def requirements_index(rs: RequirementSet) -> str:
    """`requirements.md`: the directory sentence, then one row per requirement — id, statement, the
    number of acceptance criteria, the existing surfaces verbatim, a link to its page. A blocked set
    (which a gate never writes here, but the renderer is total) states its status and reason."""
    lines = ["# Requirements", ""]
    if rs.status != "validated":
        lines += [f"**Status:** {rs.status} — {_inline(rs.blocked_reason or '') or _NONE}", ""]
    example = rs.requirements[0].id if rs.requirements else None
    lines += [
        "Every requirement has a page: "
        + _directory_sentence(SHARED_PATHS.requirements_dir, "requirement", example)
        + ".",
        "",
    ]
    if rs.requirements:
        lines += [
            "| ID | Statement | Criteria | Existing surfaces | Page |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [
            _row(
                req.id,
                req.statement,
                str(len(req.acceptance_criteria)),
                _ids(req.existing_surfaces),
                _link(requirement_path(req.id)),
            )
            for req in rs.requirements
        ]
    else:
        lines.append("*No requirement was recorded.*")
    return "\n".join(lines) + "\n"


# --- guidance, overview, blast radius ------------------------------------------------------------


def guidance_page(record: GuidanceRecord, role: str, *, answer: Sequence[str] | None = None) -> str:
    """`guidance/<role>.md` or `design/guidance.md`: what the role searched, where the guidance came
    from, whether it fell back to its steering file, and its summary — the `GuidanceRecord` as a page.

    With `answer` - `grounding.guidance.guidance_answer` of the design's record - the page ends
    with `HANDED_HEADING` and the answer's sentences, one bullet each: what the stories'
    Developers do in place of a search of their own. `None` leaves the page without that section.
    """
    fallback = f"used — `{record.fallback_file or _NONE}`" if record.fallback_used else "not used"
    lines = [
        f"# Guidance: {_inline(role)}",
        "",
        "**Queries:**" + _inline_or_list(record.queries),
        "",
        "**Sources:**" + _inline_or_list(record.sources),
        "",
        f"**Fallback:** {fallback}",
        "",
        f"**Summary:** {_inline(record.summary)}",
    ]
    if answer:
        lines += ["", HANDED_HEADING, "", _bullets(list(answer))]
    return "\n".join(lines) + "\n"


def design_overview_page(design: Design) -> str:
    """`design/overview.md`: the Architect's `markdown` — the Overview, the prose the fields do not
    carry — verbatim under `# Design overview`, then one line pointing at the index and the radius.
    """
    body = design.markdown.strip() or "*No overview was recorded.*"
    pointer = (
        f"Stories: {len(design.stories)} — the index is `{SHARED_PATHS.stories_index}`, "
        + _directory_sentence(
            SHARED_PATHS.stories_dir, "story", design.stories[0].id if design.stories else None
        )
        + f". The blast radius is `{SHARED_PATHS.blast_radius}`; the Architect's guidance record is "
        f"`{SHARED_PATHS.design_guidance}`."
    )
    return _join(["# Design overview", body, pointer])


def blast_radius_page(radius: BlastRadius, prefetch: Any = None, reach: Any = None) -> str:
    """`design/blast_radius.md`: `nodes/render.py`'s blast-radius section — changed, traced, one impact
    per row with the story that repairs it, the summary — under a page heading. A `## Pre-fetched pages`
    table opens the page when the run pre-fetched any (page, seed, direction, affected services,
    truncated; an error page reads `error`); a `## Reach` table closes it when `reach` is given.
    """
    section = _blast_radius_section(radius, "story")
    body = section.removeprefix("## Blast radius").lstrip("\n")
    parts = ["# Blast radius"]
    pages = prefetch.get("pages") if isinstance(prefetch, dict) else None
    if isinstance(pages, list) and pages:
        rows = [
            "| Page | Seed | Direction | Affected services | Truncated |",
            "| --- | --- | --- | --- | --- |",
        ]
        for page in pages:
            if not isinstance(page, dict):
                continue
            affected = page.get("affected_services") or []
            cell = "error" if page.get("state") == "error" else (", ".join(affected) or "none")
            rows.append(
                _row(
                    str(page.get("page", "")),
                    str(page.get("space_id", "")),
                    str(page.get("direction", "")),
                    cell,
                    "yes" if page.get("truncated") else "no",
                )
            )
        parts.append(_section("## Pre-fetched pages", "\n".join(rows)))
    parts.append(body)
    if isinstance(reach, dict):
        # The reach check: every service the pages or the names reached, classified.
        rows = ["| Service | Source | Verdict |", "| --- | --- | --- |"]
        for verdict in ("covered", "dismissed", "unaddressed"):
            for entry in reach.get(verdict) or []:
                if isinstance(entry, dict):
                    rows.append(
                        _row(str(entry.get("service", "")), str(entry.get("source", "")), verdict)
                    )
        if len(rows) == 2:
            rows = [_NONE]
        outside = reach.get("changed_outside_pages") or []
        tail = (
            "\n\nChanged outside every fetched page: " + ", ".join(f"`{c}`" for c in outside)
            if outside
            else ""
        )
        parts.append(_section("## Reach", "\n".join(rows) + tail))
    return _join(parts)


# --- research -------------------------------------------------------------------------------------

#: The role a dispatch record of the Business Agent carries.
BUSINESS_DISPATCH_ROLE = "business"


def business_research_page(
    records: Any, *, notes_max: int, role: str = BUSINESS_DISPATCH_ROLE
) -> str:
    """`research/business.md`: the accepted digests of the dispatch records whose `role` is `role`,
    one `## Dispatch <d>, job <j>` section each, in the order they were recorded - the question, the
    components, services and files the digest names, its dependents as a table (component, service,
    file, via, effect) and its notes, cut at `notes_max` characters with a line that says so.

    `records` is the research list as the ledger holds it (dispatch dicts with `jobs`, each job with
    a `digest` dict or none). A job without a digest, a record of another role and anything that is
    not the expected shape are left out. `""` when no digest remains: there is no page to write.
    Never raises on any input.
    """
    sections: list[str] = []
    for record in records if isinstance(records, list) else []:
        if not isinstance(record, Mapping) or record.get("role") != role:
            continue
        jobs = record.get("jobs")
        for job in jobs if isinstance(jobs, list) else []:
            digest = job.get("digest") if isinstance(job, Mapping) else None
            if isinstance(digest, Mapping):
                sections.append(_digest_section(record, job, digest, max(0, notes_max)))
    if not sections:
        return ""
    count = len(sections)
    head = (
        f"{count} accepted digest{'' if count == 1 else 's'} of the Business Agent's researchers: "
        "what each was asked, what it names in the estate and its notes. Every id is as the "
        "researcher copied it from the knowledge store."
    )
    return _join(["# Business research", head, *sections])


def _digest_section(
    record: Mapping[str, Any], job: Mapping[str, Any], digest: Mapping[str, Any], notes_max: int
) -> str:
    question = _text(digest.get("query")) or _text(job.get("query"))
    dependents = [d for d in _items(digest.get("dependents")) if isinstance(d, Mapping)]
    if dependents:
        table = "\n".join(
            [
                "| Component | Service | File | Via | Effect |",
                "| --- | --- | --- | --- | --- |",
                *(
                    _row(
                        _text(d.get("component")),
                        _text(d.get("service")),
                        _text(d.get("file")),
                        _text(d.get("via")),
                        _text(d.get("effect")),
                    )
                    for d in dependents
                ),
            ]
        )
    else:
        table = _NONE
    notes = _text(digest.get("notes")).strip()
    if len(notes) > notes_max:
        notes = f"{notes[:notes_max]}\n\n*Notes cut at {notes_max:,} characters.*"
    return "\n\n".join(
        [
            f"## Dispatch {_text(record.get('dispatch')) or '?'}, job {_text(job.get('job')) or '?'}",
            f"**Question:** {_inline(question) or _NONE}",
            "**Components:**" + _inline_or_list(_names(digest.get("components"))),
            "**Services:**" + _inline_or_list(_names(digest.get("services"))),
            "**Files:**" + _inline_or_list(_names(digest.get("files"))),
            f"### Dependents\n\n{table}",
            f"### Notes\n\n{notes or _NONE}",
        ]
    )


def _text(value: Any) -> str:
    """A recorded scalar as text; nothing for a missing one or a container."""
    return str(value) if isinstance(value, (str, int, float)) else ""


def _items(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _names(value: Any) -> list[str]:
    return [item for item in _items(value) if isinstance(item, str) and item.strip()]


# --- delivery ------------------------------------------------------------------------------------


def delivery_page(schedule: DeliverySchedule) -> str:
    """`delivery.md`: the contract as the Developer is to read it — `**Scope:**`, `## Order` (numbered,
    the build order), `## Waves` (a table, one row per dependency level) and `## Findings` when the
    layering could not place a story. `none` for an empty schedule."""
    order = [f"{n}. {_inline(sid)}" for n, sid in enumerate(schedule.order, start=1)] or [_NONE]
    if schedule.waves:
        waves = [
            "| Wave | Stories |",
            "| --- | --- |",
            *(_row(str(n), _ids(wave)) for n, wave in enumerate(schedule.waves, start=1)),
        ]
    else:
        waves = [_NONE]
    parts = [
        "# Delivery",
        f"**Scope:** {_inline(schedule.scope) or _NONE}",
        _section("## Order", "\n".join(order)),
        _section("## Waves", "\n".join(waves)),
    ]
    if schedule.findings:
        parts.append(_section("## Findings", _bullets(schedule.findings)))
    return _join(parts)


# --- stories -------------------------------------------------------------------------------------


def story_page(
    story: UserStory, radius: BlastRadius | None = None, *, design: Design | None = None
) -> str:
    """`stories/<id>.md`, heading order fixed:
    `# Title: <title>`, `## Description` (verbatim), `## Requirement IDs`, `## Depends On`,
    `## Integration Points` (service, API, direction, evidence), `## Shared Conventions` (one
    row per convention this story owns or consumes - role, name, kind, the exact value,
    the owner, shared with; the consumer rows need `design`, without it the story's own entries are
    the owner rows), `## Test Plan` (numbered), `## Measurable Done`, `## Priority and Effort`,
    `## Writes Under`, `## Blast Radius Impacts` (the impacts of `radius` whose `repaired_by` is this
    story: component, service, effect). `none` where the story declared nothing; the id is the file's
    name and the index's row, not a line of the page.
    """
    if story.integration_points:
        points = "\n".join(
            [
                "| Service | API | Direction | Evidence |",
                "| --- | --- | --- | --- |",
                *(
                    _row(point.service, point.api, point.direction, point.evidence)
                    for point in story.integration_points
                ),
            ]
        )
    else:
        points = _NONE
    plan = (
        "\n".join(f"{n}. {_inline(item)}" for n, item in enumerate(story.test_plan, start=1))
        or _NONE
    )
    repaired = [
        impact
        for impact in (radius.impacts if radius is not None else [])
        if impact.repaired_by == story.id
    ]
    if repaired:
        impacts = "\n".join(
            [
                "| Component | Service | Effect |",
                "| --- | --- | --- |",
                *(_row(impact.component, impact.service, impact.effect) for impact in repaired),
            ]
        )
    else:
        impacts = _NONE_BULLET
    rows = story_conventions(story, design.stories if design is not None else ())
    if rows:
        conventions = "\n".join(
            [
                "| Role | Name | Kind | Value | Owner | Shared with |",
                "| --- | --- | --- | --- | --- | --- |",
                *(
                    _row(
                        role,
                        c.name,
                        c.kind,
                        c.value,
                        c.owner,
                        ", ".join(c.shared_with) or EVERY_STORY,
                    )
                    for role, c in rows
                ),
            ]
        )
    else:
        conventions = _NONE
    parts = [
        f"# Title: {_inline(story.title)}",
        _section("## Description", story.description.rstrip() or f"*{_NONE}*"),
        _section("## Requirement IDs", _bullets(story.requirement_ids)),
        _section("## Depends On", _bullets(story.depends_on)),
        _section("## Integration Points", points),
        _section("## Shared Conventions", conventions),
        _section("## Test Plan", plan),
        _section("## Measurable Done", _inline(story.measurable_done) or _NONE),
        _section(
            "## Priority and Effort",
            f"**Priority:** {story.priority} · **Effort:** {_inline(story.effort or '') or _NONE}",
        ),
        _section("## Writes Under", _bullets(story.writes_under)),
        _section("## Blast Radius Impacts", impacts),
    ]
    return _join(parts)


def conventions_page(design: Design) -> str:
    """`design/conventions.md`: every `shared_conventions` entry of the design under `# Shared conventions`, grouped by
    owner (`## <owner>`, story order), one table each - name, kind, the exact value, shared with, note;
    `none` when no story declares one. The whole set in one `shared_read`, beside the story pages that
    show each story its own rows.
    """
    by_owner: dict[str, list[Any]] = {}
    for story in design.stories:
        for convention in story.shared_conventions:
            by_owner.setdefault(convention.owner, []).append(convention)
    if not by_owner:
        return _join(["# Shared conventions", _NONE])
    parts = ["# Shared conventions"]
    for owner, conventions in by_owner.items():
        table = "\n".join(
            [
                "| Name | Kind | Value | Shared with | Note |",
                "| --- | --- | --- | --- | --- |",
                *(
                    _row(
                        c.name,
                        c.kind,
                        c.value,
                        ", ".join(c.shared_with) or EVERY_STORY,
                        c.note or "",
                    )
                    for c in conventions
                ),
            ]
        )
        parts.append(_section(f"## {_inline(owner)}", table))
    return _join(parts)


def stories_index(design: Design) -> str:
    """`stories.md`: the directory sentence, then one row per story in design order — id, title,
    priority, requirement ids, dependencies, a link to its page. An index, not a copy: no description.
    """
    example = design.stories[0].id if design.stories else None
    lines = [
        "# Stories",
        "",
        "Every story has a page: "
        + _directory_sentence(SHARED_PATHS.stories_dir, "story", example)
        + ".",
        "",
        "| ID | Title | Priority | Requirements | Depends on | Page |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lines += [
        _row(
            story.id,
            story.title,
            story.priority,
            _ids(story.requirement_ids),
            _ids(story.depends_on),
            _link(story_path(story.id)),
        )
        for story in design.stories
    ]
    return "\n".join(lines) + "\n"


# --- the notes -----------------------------------------------------------------------------------


def handoff_note(
    *,
    source: str,
    verdict: str,
    guidance: str | Sequence[str],
    files: Sequence[tuple[str, str]],
    directories: Sequence[tuple[str, str] | tuple[str, str, str]],
) -> str:
    """A gate's payload to the next role: `# Hand-off from <source>`, `**Verdict:** …`, `## Guidance for
    you` (one bullet per sentence) and `## Files in the shared workspace` — one bullet per file,
    `` `path` — what it holds ``, and one per directory in the sentence form, `` `dir/` — one file
    per <item>; read `dir/<id>.md` when you need <id> `` with the example id when given as a third
    element (`("stories/", "story", "S-7")`). Contents are never pasted here; the size is the file list's.
    """
    entries = [f"- `{path}` — {_inline(what) or _NONE}" for path, what in files]
    for entry in directories:
        directory, item = entry[0], entry[1]
        example = entry[2] if len(entry) > 2 else None
        entries.append(f"- `{directory}` — {_directory_sentence(directory, item, example)}")
    parts = [
        f"# Hand-off from {_inline(source)}",
        f"**Verdict:** {_inline(verdict) or _NONE}",
        _section("## Guidance for you", _bullets(_sentences(guidance))),
        _section(
            "## Files in the shared workspace",
            "\n".join(entries) or _NONE_BULLET,
        ),
    ]
    return _join(parts)


def story_note(
    story: UserStory,
    requirement_ids: Sequence[str],
    guidance: str | Sequence[str],
    *,
    radius: BlastRadius | None = None,
    guidance_handed: bool = False,
) -> str:
    """A fan-out child's task: `# Hand-off for story <id>: <title>`, `## Read
    these first` — its own story page, the page of every requirement it cites (`requirement_ids`, the
    citations resolved by the caller, listed once each in order),
    `design/blast_radius.md` and `design/guidance.md`, with the instruction to read them with
    `shared_read` before planning — and `## Guidance for you`. No story text, its own or a sibling's.

    With `radius` - the design's record - the note carries the impact rows whose `repaired_by` is
    this story (`## Blast radius: the rows your story repairs`: component, service, effect; one
    line when there is none) and names `design/blast_radius.md` there, for the rest, to be read
    only when an edit reaches a component the rows do not name; the page is then not on the
    read-first list. Without `radius` the page is on the list and the note has no such section.

    `delivery.md` is not on the read-first list - the page is the whole run's build order and
    waves; the caller's guidance says when a story opens it.

    `guidance_handed` - the design's guidance page carries the run's answer to how tasks are
    written here - and the page's line says so: follow it, make no search of your own. `False`
    names the page as the Architect's guidance record only.
    """
    cited = list(dict.fromkeys(rid.strip() for rid in requirement_ids if rid.strip()))
    reads = [
        (
            f"- `{story_path(story.id)}` — your story: description, requirement ids, dependencies, "
            "integration points, test plan, measurable done, the paths it writes under and the "
            "blast-radius impacts it repairs"
        ),
        *(f"- `{requirement_path(rid)}` — requirement {rid}" for rid in cited),
        *(
            [
                f"- `{SHARED_PATHS.blast_radius}` — the design's blast radius: changed, traced, impacts"
            ]
            if radius is None
            else []
        ),
        (
            f"- `{SHARED_PATHS.design_guidance}` — the Architect's guidance record, and this run's "
            "answer to how tasks are written here: follow it and make no search of your own for "
            "task conventions or coding standards"
            if guidance_handed
            else f"- `{SHARED_PATHS.design_guidance}` — the Architect's guidance record"
        ),
    ]
    parts = [
        f"# Hand-off for story {_inline(story.id)}: {_inline(story.title)}",
        _section(
            "## Read these first",
            f"Read each of these with `shared_read` before planning; plan story {_inline(story.id)} "
            "from the pages, not from this note.\n\n" + "\n".join(reads),
        ),
        *([_own_impacts_section(story, radius)] if radius is not None else []),
        _section("## Guidance for you", _bullets(_sentences(guidance))),
    ]
    return _join(parts)


#: The heading of the note's section that names a story's own impact rows.
OWN_IMPACTS_HEADING = "## Blast radius: the rows your story repairs"


def _own_impacts_section(story: UserStory, radius: BlastRadius) -> str:
    """The impact rows of `radius` whose `repaired_by` is this story, as the story page tables them,
    and the page's path for the rest."""
    repaired = [impact for impact in radius.impacts if impact.repaired_by == story.id]
    sid = _inline(story.id)
    if repaired:
        body = "\n".join(
            [
                (
                    f"{len(repaired)} of the design's {len(radius.impacts)} impact rows name story "
                    f"{sid} as their repair — plan each as a task ordered with the change:"
                ),
                "",
                "| Component | Service | Effect |",
                "| --- | --- | --- |",
                *(
                    _row(f"`{impact.component}`", impact.service, impact.effect)
                    for impact in repaired
                ),
            ]
        )
    else:
        body = f"No impact row of the design names story {sid} as its repair."
    rest = (
        f"- `{SHARED_PATHS.blast_radius}` — the rest of the record (changed, traced, the other "
        "stories' rows): read it with `shared_read` only when an edit of yours reaches a component "
        "these rows do not name"
    )
    return _section(OWN_IMPACTS_HEADING, f"{body}\n\n{rest}")


# --- small shared helpers ------------------------------------------------------------------------


def _section(heading: str, body: str) -> str:
    return f"{heading}\n\n{body}"


def _bullets(items: Sequence[str], *, empty: str = _NONE_BULLET) -> str:
    """One bullet per item, each on one line; `- none` (or `empty`) when there is none."""
    return "\n".join(f"- {_inline(item)}" for item in items if _inline(item)) or empty


def _sentences(guidance: str | Sequence[str]) -> list[str]:
    """A single string is one sentence, not one sentence per character."""
    return [guidance] if isinstance(guidance, str) else list(guidance)


def _link(path: str) -> str:
    return f"[{path}]({path})"

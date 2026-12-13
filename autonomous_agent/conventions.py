"""What the gates say about the design's shared conventions.

`UserStory.shared_conventions` is where a decision two or more stories must agree on lives.
This module reads every declaration of a design and reports - never refuses - on its shape:

* `conventions_report(design)`: the counts (conventions, owners, consumer links) and the findings
  `convention_conflict` (one `name`, two `value`s), `convention_without_owner` (the `owner` names no
  story, or the owning story's own list lacks the entry - it was declared on a consumer),
  `convention_unknown_story` (a `shared_with` id no story has), `convention_oversize` (a bound of
  `contracts.CONVENTION_*_MAX_CHARS` crossed, or a `value` with a newline), `convention_unreferenced`
  (`shared_with` empty and no other story's text names it - a hint: an "every story" convention nobody
  mentions) and the caveated heuristic `convention_in_prose_only` (a backticked identifier in two or
  more story descriptions, or in the Overview and one description, that no convention names - the
  top `PROSE_ONLY_MAX`, a candidate list, not a defect).
* `plan_conventions(design, plan)` / `story_plan_conventions(...)`: per story of the merged plan, an
  owned convention whose `value` or `name` appears in none of the story's task texts (title + steps)
  is `convention_unplanned`; a consumed one likewise `convention_unused` - a child may legitimately
  not need it, so both are records. `produced_by_story(design, plan, read)` gives each story the
  contents of the files the plan's `implementation` names under its `writes_under`; a convention the
  produced files name is built, and the task texts are the secondary signal.

**Findings, never refusals**: a conflict or an oversize value is a design fact to report, and the
integration pass - which has `design/conventions.md` - is where divergence is
resolved. Nothing here raises on a validated design: a malformed plan or story yields fewer findings.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from autonomous_agent.contracts import (
    CONVENTION_NAME_MAX_CHARS,
    CONVENTION_NOTE_MAX_CHARS,
    CONVENTION_VALUE_MAX_CHARS,
    Design,
    SharedConvention,
    TaskPlan,
    UserStory,
)
from autonomous_agent.overlap import _IDENTIFIER, code_fragments

__all__ = [
    "CONVENTIONS",
    "CONVENTION_CONFLICT",
    "CONVENTION_IN_PROSE_ONLY",
    "CONVENTION_OVERSIZE",
    "CONVENTION_UNKNOWN_STORY",
    "CONVENTION_UNPLANNED",
    "CONVENTION_UNREFERENCED",
    "CONVENTION_UNUSED",
    "CONVENTION_WITHOUT_OWNER",
    "PROSE_ONLY_MAX",
    "ConventionFinding",
    "ConventionsReport",
    "conventions_report",
    "plan_conventions",
    "produced_by_story",
    "story_plan_conventions",
]

#: The trace phase on both gates and the ledger key the reports are stashed under
#: (`{"design": …, "plan": …}`), one word for one fact - `overlap.OVERLAP`'s rule.
CONVENTIONS = "conventions"

CONVENTION_CONFLICT = "convention_conflict"
CONVENTION_WITHOUT_OWNER = "convention_without_owner"
CONVENTION_UNKNOWN_STORY = "convention_unknown_story"
CONVENTION_OVERSIZE = "convention_oversize"
CONVENTION_UNREFERENCED = "convention_unreferenced"
CONVENTION_IN_PROSE_ONLY = "convention_in_prose_only"
CONVENTION_UNPLANNED = "convention_unplanned"
CONVENTION_UNUSED = "convention_unused"

#: How many prose-only candidates the report names - the heuristic is a hint, not a list to clear.
PROSE_ONLY_MAX = 5


@dataclass(frozen=True)
class ConventionFinding:
    """One finding: its kind, the convention's name (or the candidate identifier), the story it is
    about (the owner, the declaring story, or `""`), one sentence of detail."""

    kind: str
    convention: str
    story: str
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConventionsReport:
    """The design gate's record: the counts and the findings; `as_dict` is what the ledger stashes
    and the event carries (`finding_kinds` counted so a reader greps one line)."""

    conventions: int
    owners: int
    consumers: int
    findings: tuple[ConventionFinding, ...] = field(default_factory=tuple)

    @property
    def finding_kinds(self) -> dict[str, int]:
        return dict(Counter(f.kind for f in self.findings))

    def as_dict(self) -> dict[str, Any]:
        return {
            "conventions": self.conventions,
            "owners": self.owners,
            "consumers": self.consumers,
            "findings": [f.as_dict() for f in self.findings],
            "finding_kinds": self.finding_kinds,
        }


def _declarations(design: Design) -> list[tuple[UserStory, SharedConvention]]:
    return [(story, c) for story in design.stories for c in story.shared_conventions]


def _story_text(story: UserStory) -> str:
    return "\n".join([story.title, story.description, *story.test_plan, story.measurable_done])


def _oversize(convention: SharedConvention) -> str:
    if len(convention.name) > CONVENTION_NAME_MAX_CHARS:
        return f"name is {len(convention.name)} chars (≤ {CONVENTION_NAME_MAX_CHARS})"
    if "\n" in convention.value:
        return "value spans more than one line"
    if len(convention.value) > CONVENTION_VALUE_MAX_CHARS:
        return f"value is {len(convention.value)} chars (≤ {CONVENTION_VALUE_MAX_CHARS})"
    if len(convention.note) > CONVENTION_NOTE_MAX_CHARS:
        return f"note is {len(convention.note)} chars (≤ {CONVENTION_NOTE_MAX_CHARS})"
    return ""


def _prose_only_candidates(design: Design, declared: set[str]) -> list[ConventionFinding]:
    """Backticked identifiers in ≥ 2 story descriptions, or in the Overview and ≥ 1 description, that
    no convention's `name` or `value` contains; ranked by stories mentioning them (+1 for the
    Overview), the top `PROSE_ONLY_MAX`. The heuristic is the finding's own caveat."""
    per_story: Counter[str] = Counter()
    for story in design.stories:
        for fragment in set(code_fragments(story.description)):
            if _IDENTIFIER.fullmatch(fragment):
                per_story[fragment] += 1
    overview = {f for f in code_fragments(design.markdown) if _IDENTIFIER.fullmatch(f)}
    scored: list[tuple[int, str]] = []
    for fragment, stories in per_story.items():
        if any(fragment in text for text in declared):
            continue
        score = stories + (1 if fragment in overview else 0)
        if stories >= 2 or (fragment in overview and stories >= 1):
            scored.append((score, fragment))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return [
        ConventionFinding(
            CONVENTION_IN_PROSE_ONLY,
            fragment,
            "",
            f"`{fragment}` is backticked in {score} place(s) and no convention names it (heuristic)",
        )
        for score, fragment in scored[:PROSE_ONLY_MAX]
    ]


def conventions_report(design: Design) -> ConventionsReport:
    """The counts and the findings over every `shared_conventions` entry of `design`."""
    declarations = _declarations(design)
    story_ids = [story.id for story in design.stories]
    story_set = set(story_ids)
    findings: list[ConventionFinding] = []
    by_name: dict[str, list[tuple[UserStory, SharedConvention]]] = {}
    for story, c in declarations:
        by_name.setdefault(c.name, []).append((story, c))
    # conflicts: one name, several values
    for name, entries in by_name.items():
        values = list(dict.fromkeys(c.value for _, c in entries))
        if len(values) > 1:
            where = ", ".join(sorted({s.id for s, _ in entries}))
            findings.append(
                ConventionFinding(
                    CONVENTION_CONFLICT, name, where, f"{len(values)} values declared: {values}"
                )
            )
    owners: set[str] = set()
    consumer_links = 0
    texts = {story.id: _story_text(story) for story in design.stories}
    for story, c in declarations:
        owners.add(c.owner)
        consumer_links += len(c.shared_with)
        if c.owner not in story_set:
            findings.append(
                ConventionFinding(
                    CONVENTION_WITHOUT_OWNER, c.name, story.id, f"owner {c.owner!r} is no story"
                )
            )
        elif c.owner != story.id and not any(
            own.name == c.name and own.value == c.value
            for own in next(s for s in design.stories if s.id == c.owner).shared_conventions
        ):
            findings.append(
                ConventionFinding(
                    CONVENTION_WITHOUT_OWNER,
                    c.name,
                    story.id,
                    f"declared on {story.id}; owner {c.owner} does not list it",
                )
            )
        unknown = [sid for sid in c.shared_with if sid not in story_set]
        if unknown:
            findings.append(
                ConventionFinding(
                    CONVENTION_UNKNOWN_STORY,
                    c.name,
                    story.id,
                    f"shared_with names no story: {unknown}",
                )
            )
        oversize = _oversize(c)
        if oversize:
            findings.append(ConventionFinding(CONVENTION_OVERSIZE, c.name, story.id, oversize))
        if not c.shared_with and not any(
            c.name in text for sid, text in texts.items() if sid != c.owner
        ):
            findings.append(
                ConventionFinding(
                    CONVENTION_UNREFERENCED,
                    c.name,
                    story.id,
                    "shared with every story by default and named by no other story (a hint)",
                )
            )
    declared = {c.name for _, c in declarations} | {c.value for _, c in declarations}
    findings.extend(_prose_only_candidates(design, declared))
    return ConventionsReport(len(declarations), len(owners), consumer_links, tuple(findings))


def _mentions(convention: SharedConvention, texts: Iterable[str]) -> bool:
    joined = "\n".join(texts)
    return convention.value in joined or convention.name in joined


def story_plan_conventions(
    story: UserStory,
    design: Design,
    task_texts: Sequence[str],
    produced: Sequence[str] | None = None,
) -> list[ConventionFinding]:
    """For one story's slice of the plan: `convention_unplanned` for an owned convention none of the
    texts name, `convention_unused` for a consumed one (the owner's `shared_with` names the story, or
    is empty); `[]` when the story owns and consumes nothing. `produced` are the contents of
    the files the story's child produced: read first, the task texts second; `None` is "not read".
    """
    findings: list[ConventionFinding] = []
    texts = [*(produced or ()), *task_texts]
    where = "no task and no produced file" if produced is not None else "no task"
    for _owner_story, c in _declarations(design):
        if c.owner == story.id:
            if not _mentions(c, texts):
                findings.append(
                    ConventionFinding(
                        CONVENTION_UNPLANNED,
                        c.name,
                        story.id,
                        f"owned by {story.id}; {where} of the story names its value or name",
                    )
                )
        elif (not c.shared_with or story.id in c.shared_with) and not _mentions(c, texts):
            findings.append(
                ConventionFinding(
                    CONVENTION_UNUSED,
                    c.name,
                    story.id,
                    f"consumed from {c.owner}; {where} of the story names it (may be unneeded)",
                )
            )
    return findings


def _under(path: str, prefixes: Sequence[str]) -> bool:
    clean = path.strip().removeprefix("./")
    return any(clean == p or clean.startswith(p + "/") for p in prefixes)


def produced_by_story(
    design: Design, plan: TaskPlan, read: Callable[[str], str | None]
) -> dict[str, list[str]]:
    """What each story's child produced: the contents - through `read`, `None`
    for a file it cannot give - of every file the plan's `implementation` names (`files_added`,
    `files_modified`, `tests_added`) under one of the story's `writes_under`; a story that declares no
    `writes_under` is given every file. `{}` for a plan that implemented nothing. Never raises."""
    implementation = plan.implementation
    if implementation is None:
        return {}
    paths = list(
        dict.fromkeys(
            [
                *implementation.files_added,
                *implementation.files_modified,
                *implementation.tests_added,
            ]
        )
    )
    contents: dict[str, str] = {}
    for path in paths:
        try:
            text = read(path)
        except Exception:  # noqa: BLE001 - an unreadable file is skipped, never the gate's failure
            text = None
        if isinstance(text, str):
            contents[path] = text
    out: dict[str, list[str]] = {}
    for story in design.stories:
        prefixes = [
            p.strip().removeprefix("./").rstrip("/") for p in story.writes_under if p.strip()
        ]
        out[story.id] = [
            text for path, text in contents.items() if not prefixes or _under(path, prefixes)
        ]
    return out


def plan_conventions(
    design: Design, plan: TaskPlan, produced: Mapping[str, Sequence[str]] | None = None
) -> dict[str, list[ConventionFinding]]:
    """`story_plan_conventions` for every story that owns or consumes a convention, keyed by story id;
    a story's task texts are the title and steps of every task whose `story_ids` names it, `produced`
    (`produced_by_story`) what its child wrote - `None` reads the task texts alone."""
    texts: dict[str, list[str]] = {}
    for task in plan.tasks:
        for sid in task.story_ids:
            texts.setdefault(sid, []).extend([task.title, *task.steps])
    out: dict[str, list[ConventionFinding]] = {}
    declarations = _declarations(design)
    for story in design.stories:
        involved = any(
            c.owner == story.id or not c.shared_with or story.id in c.shared_with
            for _, c in declarations
        )
        if not involved:
            continue
        out[story.id] = story_plan_conventions(
            story,
            design,
            texts.get(story.id, []),
            None if produced is None else list(produced.get(story.id, ())),
        )
    return out

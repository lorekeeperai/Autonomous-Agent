"""The two duplication figures of a design and its plan: measured in code, reported, never refused.

Two pure functions over the artifacts — `story_notes_overlap(design, notes)` and
`task_story_overlap(design, plan)` — each returning an `OverlapReport` with one `StoryOverlap` per story
and the overall figure as the sum of the per-story counts. No ledger, no trace, no I/O, no mutation, and
**no raise on any input**: a `None` artifact, a story without a `test_plan`, a task whose `story_ids` is
missing, a non-string note or step are skipped, because this module measures an artifact and never
validates one (the posture of `verbosity.verbosity_findings`).

**The two figures.** The share of the stories' backticked fragments that also appear verbatim in
`shared/design/notes/*.md`, and the share of the identifiers in the tasks' steps that repeat the
story's, with the tasks' length relative to the story's. The gates (`design_gate`, `task_gate`) and
`autonomous_agent/harness/plan_measures.py` both import *this* module, so a table and `status.md` cannot disagree on
what "overlap" means.

**Story vs notes** — `code_fragments(text)`: the contents of inline backtick spans, `` `…` ``, single
backticks, no newline inside, content of at least four characters, in document order with duplicates
kept (a fragment the story repeats is repeated weight). Fenced code blocks (```` ``` ````) are removed
first and are **not** fragments: the figure is about the prose restating the note's identifiers, not
about a code listing. The regexes are `_FENCE = r"```.*?(?:```|\\Z)"` (DOTALL) and
`_INLINE_SPAN = r"`([^`]*)`"`: every span is consumed, so a short span or one that holds a newline is
skipped **as a span** rather than letting the prose between two spans read as one; the ≥ 4 and no-newline
filters are applied to the content afterwards. Fragments are taken from `description` and each
`test_plan` item; a fragment is matched when it occurs verbatim — plain substring — in the notes joined
with `"\\n"`.

**Task vs story** — `identifier_tokens(text)`: the set of matches of
`_IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_.]{3,}"` (so `foo.bar` is one token and `ab` is none). For each
story, the tasks whose `story_ids` name it; the tokens are the union over those tasks' `steps`; a token
is matched when it is also a token of the story's `title` + `description` + `test_plan`. The share is
`matched / len(tokens)`; the length ratio is
`sum(len(task.title) + sum(len(step)))` over those tasks divided by
`len(description) + sum(len(test_plan))`. Overall, the share is the summed counts and the ratio the
summed lengths over the stories that have at least one task; a story with no tasks reports `total 0`
and `share None` and stays out of the ratio.

`share` and `ratio` are `None`, never `0.0`, when their denominator is 0: "nothing to measure" and
"measured, no overlap" are different facts and the terminal renders them differently.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from autonomous_agent.contracts import Design, TaskPlan

#: The trace phase a gate records and the ledger key it stashes under; nothing here writes either.
OVERLAP = "overlap"

Kind = Literal["story_notes", "task_story"]

#: A fenced code block, closed or running to the end of the text; stripped before inline spans are read.
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
#: Any backtick span; `code_fragments` keeps the contents with ≥ 4 chars and no newline.
_INLINE_SPAN = re.compile(r"`([^`]*)`")
#: An identifier as the measurement counts it: a dotted name of four characters or more.
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{3,}")


def code_fragments(text: str) -> list[str]:
    """Inline backtick spans of `text` with ≥ 4 chars of content, in order, duplicates kept.

    Fenced blocks are not fragments; a span containing a newline is not a fragment; `[]` for anything
    that is not a string.
    """
    if not isinstance(text, str):
        return []
    return [
        span
        for span in _INLINE_SPAN.findall(_FENCE.sub("", text))
        if len(span) >= 4 and "\n" not in span
    ]


def identifier_tokens(text: str) -> set[str]:
    """The identifiers of `text` under `_IDENTIFIER`, as a set; empty for anything not a string."""
    if not isinstance(text, str):
        return set()
    return set(_IDENTIFIER.findall(text))


@dataclass(frozen=True)
class StoryOverlap:
    """One story's figure: `matched` of `total` units, `share` = matched/total, `ratio` for task_story."""

    story_id: str
    matched: int
    total: int
    share: float | None
    ratio: float | None

    def as_dict(self) -> dict[str, Any]:
        """A plain JSON-able dict (the gates stash it in the ledger)."""
        return asdict(self)


@dataclass(frozen=True)
class OverlapReport:
    """The overall figure for one `kind`, with the per-story breakdown it is the sum of."""

    kind: Kind
    matched: int
    total: int
    share: float | None
    ratio: float | None
    per_story: list[StoryOverlap] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """A plain JSON-able dict (the gates stash it in the ledger)."""
        return {
            "kind": self.kind,
            "matched": self.matched,
            "total": self.total,
            "share": self.share,
            "ratio": self.ratio,
            "per_story": [story.as_dict() for story in self.per_story],
        }


def story_notes_overlap(design: Design, notes: Sequence[str]) -> OverlapReport:
    """Per story, the fragments of `description` + `test_plan` found verbatim in the joined notes.

    `notes` are the texts of `shared/design/notes/*.md` as the gate read them (or literals in a test);
    non-string entries are skipped. An unreadable design yields the empty report.
    """
    haystack = "\n".join(_strings(notes))
    per_story: list[StoryOverlap] = []
    for story in _stories(design):
        fragments = code_fragments(_text(story, "description"))
        for item in _strings(_attr(story, "test_plan")):
            fragments.extend(code_fragments(item))
        matched = sum(1 for fragment in fragments if fragment in haystack)
        total = len(fragments)
        per_story.append(
            StoryOverlap(_story_id(story), matched, total, _share(matched, total), None)
        )
    matched = sum(s.matched for s in per_story)
    total = sum(s.total for s in per_story)
    return OverlapReport("story_notes", matched, total, _share(matched, total), None, per_story)


def task_story_overlap(design: Design, plan: TaskPlan) -> OverlapReport:
    """Per story, the share of its tasks' unique step identifiers the story already names, and the
    tasks/story length ratio; overall from the summed counts and lengths over the stories with tasks.

    A task is a story's when its `story_ids` contains the story's id; a task with none is counted for
    no story. An unreadable design or plan yields the empty report (or, for a plan, a report in which
    every story has no tasks).
    """
    tasks = _tasks(plan)
    per_story: list[StoryOverlap] = []
    task_chars_total = 0
    story_chars_total = 0
    for story in _stories(design):
        story_id = _story_id(story)
        own = [task for task in tasks if story_id in _strings(_attr(task, "story_ids"))]
        description = _text(story, "description")
        test_plan = _strings(_attr(story, "test_plan"))
        story_tokens = identifier_tokens(
            "\n".join([_text(story, "title"), description, *test_plan])
        )
        step_tokens: set[str] = set()
        task_chars = 0
        for task in own:
            task_chars += len(_text(task, "title"))
            for step in _strings(_attr(task, "steps")):
                step_tokens |= identifier_tokens(step)
                task_chars += len(step)
        story_chars = len(description) + sum(len(item) for item in test_plan)
        matched = len(step_tokens & story_tokens)
        total = len(step_tokens)
        ratio = _ratio(task_chars, story_chars) if own else None
        per_story.append(StoryOverlap(story_id, matched, total, _share(matched, total), ratio))
        if own:
            task_chars_total += task_chars
            story_chars_total += story_chars
    matched = sum(s.matched for s in per_story)
    total = sum(s.total for s in per_story)
    return OverlapReport(
        "task_story",
        matched,
        total,
        _share(matched, total),
        _ratio(task_chars_total, story_chars_total),
        per_story,
    )


def _share(matched: int, total: int) -> float | None:
    return matched / total if total else None


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _stories(design: Any) -> list[Any]:
    """The design's story items, skipping `None`; `[]` for a design that has no readable list."""
    return _items(_attr(design, "stories"))


def _tasks(plan: Any) -> list[Any]:
    """The plan's task items, skipping `None`; `[]` for a plan that has no readable list."""
    return _items(_attr(plan, "tasks"))


def _items(value: Any) -> list[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [item for item in value if item is not None]


def _attr(obj: Any, name: str) -> Any:
    return getattr(obj, name, None) if obj is not None else None


def _text(obj: Any, name: str) -> str:
    value = _attr(obj, name)
    return value if isinstance(value, str) else ""


def _strings(value: Any) -> list[str]:
    """The string entries of a sequence, in order; `[]` for anything else (including a bare string)."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [item for item in value if isinstance(item, str)]


def _story_id(story: Any) -> str:
    ident = _attr(story, "id")
    return ident if isinstance(ident, str) else str(ident)

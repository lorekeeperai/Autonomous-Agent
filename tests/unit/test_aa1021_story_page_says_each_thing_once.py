"""The `design_tasks/<id>.md` page says each thing once: the test plan under Steps only, the done
condition under Goal only, the shared conventions as one line that points at their page.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from autonomous_agent.contracts import Impact, UserStory
from autonomous_agent.nodes.design_backlog import (
    DESIGN_BACKLOG_DOCUMENT,
    BacklogRow,
    DesignBacklog,
    render_design_task,
    set_status,
)
from autonomous_agent.nodes.render import CONVENTION_OWNER, _inline, story_conventions
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from tests.unit.test_consumers import _story
from tests.unit.test_shared_conventions_pages import _three

NOW = "02/03/2026 09:30"
LOG_LINE = re.compile(r"^- \d{2}/\d{2}/\d{4} \d{2}:\d{2} — (started|done|error) — .*$")


def _backlog(*stories: UserStory) -> DesignBacklog:
    return DesignBacklog(
        rows=[BacklogRow(id=s.id, title=s.title, depends_on=list(s.depends_on)) for s in stories]
    )


def _headings(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith("## ")]


def _section(text: str, heading: str) -> list[str]:
    lines = text.splitlines()
    start = lines.index(heading) + 1
    end = next((n for n in range(start, len(lines)) if lines[n].startswith("## ")), len(lines))
    return [line for line in lines[start:end] if line]


def _page_before(
    backlog: DesignBacklog, story: UserStory, stories: Sequence[UserStory] = ()
) -> str:
    """The page as it was: the test plan under Steps and Tests, the done condition under Goal and
    Acceptance, one line per shared convention with its value."""
    row = backlog.row(story.id)
    conventions = [
        f"- Shared convention ({role}{'' if role == CONVENTION_OWNER else f', from {c.owner}'}): "
        f"{_inline(c.name)} = {_inline(c.value)}"
        for role, c in story_conventions(story, stories)
    ] or ["- Shared conventions: none"]
    parts = [
        f"# {story.id}: {_inline(story.title)}",
        "",
        f"- Priority: {row.priority} · Effort: {row.effort or '—'}",
        f"- Status: tracked in {DESIGN_BACKLOG_DOCUMENT} — do not record it here",
        "",
        "## Goal",
        _inline(story.measurable_done),
        "",
        story.description.rstrip(),
        "",
        "## Depends-On",
        *([f"- {dep}" for dep in row.depends_on] or ["None."]),
        "",
        "## Context",
        f"- Requirements: {', '.join(story.requirement_ids) or '—'}",
        *(
            [
                f"- Integration point: {p.service} · {p.api} · {p.direction}"
                for p in story.integration_points
            ]
            or ["- Integration points: none"]
        ),
        "- Blast radius repaired here: none",
        *conventions,
        "",
        "## Steps",
        *[f"{n}. {_inline(item)}" for n, item in enumerate(story.test_plan, start=1)],
        "",
        "## Files",
        *([f"- `{path}`" for path in story.writes_under] or ["- (not declared)"]),
        "",
        "## Tests",
        *[f"- {_inline(item)}" for item in story.test_plan],
        "",
        "## Acceptance",
        f"- [ ] {_inline(story.measurable_done)}",
        "",
        "## Log",
        *(list(row.log) or ["- (no status change yet)"]),
    ]
    return "\n".join(parts) + "\n"


def test_the_sections_are_goal_depends_on_context_steps_files_log() -> None:
    s1, s3, s4 = _three()
    for story in (s1, s3, s4):
        text = render_design_task(_backlog(s1, s3, s4), story, [], stories=[s1, s3, s4])
        assert _headings(text) == [
            "## Goal",
            "## Depends-On",
            "## Context",
            "## Steps",
            "## Files",
            "## Log",
        ], story.id


def test_goal_is_the_done_sentence_then_the_description() -> None:
    story = _story("S-1").model_copy(
        update={"measurable_done": "the limit test passes", "description": "Cap the list.\nAt 20."}
    )
    text = render_design_task(_backlog(story), story, [])
    assert _section(text, "## Goal") == ["the limit test passes", "Cap the list.", "At 20."]


def test_the_test_plan_is_written_once_under_steps() -> None:
    story = _story("S-1").model_copy(
        update={"test_plan": ["unit: the list is capped", "contract: the cap is in the reply"]}
    )
    text = render_design_task(_backlog(story), story, [])
    assert "## Tests" not in text
    assert _section(text, "## Steps") == [
        "1. unit: the list is capped",
        "2. contract: the cap is in the reply",
    ]
    for item in story.test_plan:
        assert text.count(item) == 1, item
    bare = story.model_copy(update={"test_plan": []})
    assert _section(render_design_task(_backlog(bare), bare, []), "## Steps") == [
        "1. (no test plan)"
    ]


def test_the_done_condition_is_written_once_under_goal() -> None:
    story = _story("S-1").model_copy(update={"measurable_done": "the limit test passes"})
    text = render_design_task(_backlog(story), story, [])
    assert "## Acceptance" not in text and "- [ ]" not in text
    assert text.count("the limit test passes") == 1
    assert _section(text, "## Goal")[0] == "the limit test passes"


def test_shared_conventions_are_one_pointer_line_of_names() -> None:
    s1, s3, s4 = _three()
    stories = [s1, s3, s4]
    backlog = _backlog(*stories)
    assert SHARED_PATHS.design_conventions == "design/conventions.md"

    def lines(story: UserStory) -> list[str]:
        context = _section(render_design_task(backlog, story, [], stories=stories), "## Context")
        return [line for line in context if "onvention" in line]

    assert lines(s4) == [
        "- Shared conventions: design/conventions.md - consumes cacheKeys, ReturnErrors, ReturnStore"
    ]
    assert lines(s1) == [
        "- Shared conventions: design/conventions.md - owns cacheKeys, ReturnErrors"
    ]
    assert lines(s3) == [
        (
            "- Shared conventions: design/conventions.md - "
            "owns ReturnStore; consumes cacheKeys, ReturnErrors"
        )
    ]
    for story in stories:
        text = render_design_task(backlog, story, [], stories=stories)
        for _role, convention in story_conventions(story, stories):
            assert convention.value not in text, (story.id, convention.name)


def test_a_story_without_conventions_has_no_conventions_line() -> None:
    s4 = _three()[2]
    alone = render_design_task(_backlog(s4), s4, [])
    assert "onvention" not in alone
    plain = _story("S-9")
    assert "onvention" not in render_design_task(_backlog(plain), plain, [], stories=[plain])


def test_context_keeps_requirements_integration_points_and_repaired_impacts() -> None:
    story = _story("S-2")
    impact = Impact(
        component="billing-service@main::x.Limit#1:abcd",
        service="billing-service",
        files=["Limit.java"],
        effect="signature changes",
        repaired_by="S-2",
    )
    context = _section(render_design_task(_backlog(story), story, [impact]), "## Context")
    assert context[0] == f"- Requirements: {', '.join(story.requirement_ids) or '—'}"
    assert any(line.startswith("- Integration point") for line in context)
    assert (
        "- Blast radius repaired here: `billing-service@main::x.Limit#1:abcd` (billing-service) "
        "— signature changes [Limit.java]"
    ) in context


def test_the_log_stays_the_last_section_and_its_lines_keep_their_shape() -> None:
    story = _story("S-1")
    backlog = _backlog(story)
    fresh = render_design_task(backlog, story, [])
    assert _section(fresh, "## Log") == ["- (no status change yet)"]
    assert "- Status: tracked in DESIGN_BACKLOG.md — do not record it here" in fresh
    moved = set_status(backlog, "S-1", "started", note="attempt 1 of 3", now=lambda: NOW)
    moved = set_status(moved, "S-1", "done", note="built", now=lambda: NOW)
    text = render_design_task(moved, story, [])
    log = _section(text, "## Log")
    assert log == [f"- {NOW} — started — attempt 1 of 3", f"- {NOW} — done — built"]
    assert all(LOG_LINE.match(line) for line in log)
    assert text.rstrip("\n").splitlines()[-1] == log[-1], "the log is the end of the page"
    assert [ln for ln in text.splitlines() if LOG_LINE.match(ln)] == log, "only the log has them"


def test_the_page_is_a_quarter_shorter_on_the_design_with_conventions() -> None:
    s1, s3, s4 = _three()
    stories = [s1, s3, s4]
    backlog = _backlog(*stories)
    for story in stories:
        before = _page_before(backlog, story, stories)
        after = render_design_task(backlog, story, [], stories=stories)
        assert len(after) <= 0.75 * len(before), (story.id, len(before), len(after))

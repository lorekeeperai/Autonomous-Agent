"""`autonomous_agent/overlap.py`: the two duplication figures, pure and total.

Five tests, one per property: the two tokenisers on literals (so the regexes the module docstring
states are the ones it runs), the story-vs-notes report per story and overall, the task-vs-story share
and length ratio computed by hand, and the no-raise posture on `None` and on partial models. The
fixtures come from the suites that own the shapes (`test_render.py` for stories, designs, tasks and
plans) so this file cannot drift on what a real artifact looks like; the partial models go through
`model_construct` because the measurement has to survive an artifact the loader would refuse.
"""

from __future__ import annotations

import json

import pytest

from autonomous_agent.contracts import Design, Task, TaskPlan, UserStory
from autonomous_agent.overlap import (
    OVERLAP,
    OverlapReport,
    StoryOverlap,
    code_fragments,
    identifier_tokens,
    story_notes_overlap,
    task_story_overlap,
)
from tests.unit.test_render import _design, _plan, _story, _task

S1_DESCRIPTION = "Add `pauseBank(accountId)` to `BankService`; persist via `BankRepository.save`."
S1_TEST_PLAN = ["`pauseBank` returns 204"]
S2_DESCRIPTION = "Call `freezeCard(id)` from `CardService`."
S2_TEST_PLAN = ["check `ab` is skipped", "`freezeCard` rejects a frozen card"]


def _two_stories() -> Design:
    return _design(
        _story("S-1", "Pause bank", description=S1_DESCRIPTION, test_plan=S1_TEST_PLAN),
        _story("S-2", "Freeze card", description=S2_DESCRIPTION, test_plan=S2_TEST_PLAN),
    )


def test_code_fragments_are_inline_backtick_spans_of_four_or_more() -> None:
    """Inline spans with ≥ 4 chars, in order, duplicates kept; no fences, no newlines, no 3-char spans."""
    text = (
        "Use `a.b_c1` then `abc` then `a.b_c1` again.\n"
        "```python\n`inside_fence()`\n```\n"
        "Not `multi\nline` but `last_one`."
    )
    assert code_fragments(text) == ["a.b_c1", "a.b_c1", "last_one"]
    assert code_fragments("") == []
    assert code_fragments("no spans here") == []


def test_identifier_tokens_follow_the_measurement_regex() -> None:
    """`[A-Za-z_][A-Za-z0-9_.]{3,}`: `foo.bar` is one token, `ab` and `x1` are none, digits do not lead."""
    assert identifier_tokens("on foo.bar(ab, x1) at _svc2 42abcd") == {"foo.bar", "_svc2", "abcd"}
    assert identifier_tokens("") == set()
    assert identifier_tokens("a b cd ef1") == set()


def test_story_notes_overlap_per_story_and_overall() -> None:
    """S-1's four fragments all verbatim in the notes, S-2's three none: 1.0 / 0.0, overall 4 of 7."""
    notes = [
        "## Bank\n\nThe service exposes `pauseBank(accountId)` on BankService.",
        "Persistence goes through BankRepository.save; nothing about cards.",
    ]
    report = story_notes_overlap(_two_stories(), notes)
    assert report == OverlapReport(
        kind="story_notes",
        matched=4,
        total=7,
        share=4 / 7,
        ratio=None,
        per_story=[
            StoryOverlap("S-1", 4, 4, 1.0, None),
            StoryOverlap("S-2", 0, 3, 0.0, None),
        ],
    )
    assert OVERLAP == "overlap"
    as_dict = report.as_dict()
    assert json.loads(json.dumps(as_dict)) == as_dict
    assert as_dict["per_story"][0] == {
        "story_id": "S-1",
        "matched": 4,
        "total": 4,
        "share": 1.0,
        "ratio": None,
    }


def test_task_story_overlap_share_and_length_ratio() -> None:
    """Two tasks for S-1 whose steps restate three of four identifiers: 0.75, and the ratio by hand.

    Numerator: `len("Service") + len("pauseBank") + len("BankService")` = 7 + 9 + 11 = 27, plus
    `len("Repo") + len("BankRepository.save") + len("AuditLog")` = 4 + 19 + 8 = 31, so 58. The task
    with `story_ids=[]` counts for no story; S-2 has no tasks, so `total 0`, `share None`, and it
    stays out of the overall ratio.
    """
    plan = _plan(
        _task("T-1", "Service", story_ids=["S-1"], steps=["pauseBank", "BankService"]),
        _task("T-2", "Repo", story_ids=["S-1"], steps=["BankRepository.save", "AuditLog"]),
        _task("T-3", "Orphan", story_ids=[], steps=["freezeCard", "CardService"]),
    )
    denominator = len(S1_DESCRIPTION) + sum(len(item) for item in S1_TEST_PLAN)
    report = task_story_overlap(_two_stories(), plan)
    assert report.kind == "task_story"
    assert (report.matched, report.total, report.share) == (3, 4, 0.75)
    assert report.ratio == pytest.approx(58 / denominator)
    assert report.per_story[0].story_id == "S-1"
    assert (report.per_story[0].matched, report.per_story[0].total) == (3, 4)
    assert report.per_story[0].share == 0.75
    assert report.per_story[0].ratio == pytest.approx(58 / denominator)
    assert report.per_story[1] == StoryOverlap("S-2", 0, 0, None, None)
    assert report.as_dict()["per_story"][1]["share"] is None


def test_overlap_never_raises() -> None:
    """`None`, partial models and non-string items yield an empty or partial report, never an exception."""
    empty_notes = OverlapReport("story_notes", 0, 0, None, None, [])
    empty_tasks = OverlapReport("task_story", 0, 0, None, None, [])
    assert story_notes_overlap(None, []) == empty_notes  # type: ignore[arg-type]
    assert task_story_overlap(None, None) == empty_tasks  # type: ignore[arg-type]
    no_plan = task_story_overlap(_two_stories(), None)  # type: ignore[arg-type]
    assert (no_plan.matched, no_plan.total, no_plan.share, no_plan.ratio) == (0, 0, None, None)
    assert [s.story_id for s in no_plan.per_story] == ["S-1", "S-2"]
    assert all(s == StoryOverlap(s.story_id, 0, 0, None, None) for s in no_plan.per_story)

    odd_story = UserStory.model_construct(
        id="S-9", title="Odd", description="Uses `oddThing()`", test_plan=None
    )
    non_string_story = UserStory.model_construct(id=7, title=None, description=5, test_plan=[None])
    odd_design = Design.model_construct(stories=[odd_story, non_string_story, None])
    notes_report = story_notes_overlap(odd_design, ["prose", None, 5, "`oddThing()` here"])  # type: ignore[list-item]
    assert notes_report.per_story[0] == StoryOverlap("S-9", 1, 1, 1.0, None)
    assert (notes_report.matched, notes_report.total) == (1, 1)

    odd_task = Task.model_construct(
        id="T-9", title=None, story_ids=["S-9"], steps=[None, 3, "oddThing"]
    )
    odd_plan = TaskPlan.model_construct(
        tasks=[odd_task, None, Task.model_construct(story_ids=None)]
    )
    tasks_report = task_story_overlap(odd_design, odd_plan)
    assert tasks_report.kind == "task_story"
    assert tasks_report.per_story[0].story_id == "S-9"
    assert (tasks_report.per_story[0].matched, tasks_report.per_story[0].total) == (1, 1)
    assert story_notes_overlap(Design.model_construct(stories="not a list"), ["x"]) == empty_notes

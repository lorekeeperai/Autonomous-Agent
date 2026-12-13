"""A `Guards:` part answers its entry point only when it says what the check is.

A part that says the guard is undefined, unsettled, unknown, to be decided, an open question, or
that names no check leaves the entry point open: the open finding is raised for it and the
summary of guarded points does not list it. A part that states a check still counts.
"""

from __future__ import annotations

from typing import Any

import pytest

from autonomous_agent.nodes.design_checks import (
    ENTRY_POINT_GUARD_STATED,
    ENTRY_POINT_OPEN_TO_END_USER,
    NO_GUARD_WORDINGS,
    design_check_findings,
    entry_point_findings,
    guarded_entry_points,
    stated_caller,
    stated_guard,
)
from autonomous_agent.nodes.segments import ENTRY_POINT_REASK
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_aa1040_entry_point_asked_once import API, FIRST
from tests.unit.test_aa1045_answered_finding_reads_as_answered import READ, RULE, _end_user, _two

UNSTATED = (
    "access rule only, ownership check undefined",
    "not settled in this design: no ownership check or error code is named",
    "no ownership check",
    "none",
    "unknown",
    "to be decided",
    "open question for the service",
    "not defined",
    "no check",
    "TBD",
    "Undefined",
)
STATED = (
    RULE,
    "refused unless the token's subject owns the order",
)


def _guarded_with(text: str) -> Any:
    return _end_user(description=f"{FIRST}\nGuards: `{API}` - {text}")


@pytest.mark.parametrize("text", UNSTATED)
def test_a_part_that_states_no_check_leaves_the_entry_point_open(text: str) -> None:
    story = _guarded_with(text)
    assert stated_guard(story, API) == ""
    assert guarded_entry_points(story) == []
    (finding,) = entry_point_findings(story)
    assert finding.kind == ENTRY_POINT_OPEN_TO_END_USER and f"`{API}`" in finding.text


@pytest.mark.parametrize("text", UNSTATED)
def test_a_lone_part_that_spells_no_entry_point_and_states_no_check_is_open(text: str) -> None:
    story = _end_user(description=f"{FIRST}\nGuards: {text}")
    assert guarded_entry_points(story) == []
    assert [f.kind for f in entry_point_findings(story)] == [ENTRY_POINT_OPEN_TO_END_USER]


@pytest.mark.parametrize("text", STATED)
def test_a_part_that_states_a_check_still_counts(text: str) -> None:
    story = _guarded_with(text)
    assert stated_guard(story, API) == text.lower()
    assert guarded_entry_points(story) == [API]
    assert entry_point_findings(story) == []


def test_a_hedge_in_a_part_that_names_no_entry_point_leaves_the_guard_standing() -> None:
    text = (
        f"{FIRST}\nGuards: `{API}` - the caller's id must equal the order's; error code undecided"
    )
    story = _two("S-2", text)
    assert guarded_entry_points(story) == [API]
    (open_one,) = entry_point_findings(story)
    assert f"`{READ}`" in open_one.text


def test_an_empty_guard_text_does_not_count() -> None:
    for line in (f"Guards: `{API}`", f"Guards: `{API}` - ", "Guards:"):
        story = _end_user(description=f"{FIRST}\n{line}")
        assert stated_guard(story, API) == ""
        assert guarded_entry_points(story) == []
        assert len(entry_point_findings(story)) == 1


def test_the_wordings_are_whole_words_and_never_read_on_the_callers_line() -> None:
    assert NO_GUARD_WORDINGS
    # A longer word that only holds a wording states a check.
    assert guarded_entry_points(_guarded_with("a nonetheless-owned order only, else 403")) == [API]
    # The caller stated on the `Callers:` line is read as written.
    story = _end_user(description=f"{FIRST}\nCallers: `{API}` - unknown")
    assert stated_caller(story, API) == "unknown"


def test_the_summary_lists_only_the_points_that_state_a_check() -> None:
    text = (
        f"{FIRST}\nGuards: `{API}` - {RULE}; `{READ}` - not settled in this design: no "
        "ownership check or error code is named"
    )
    story = _two("S-2", text)
    assert guarded_entry_points(story) == [API]
    (open_one,) = entry_point_findings(story)
    assert open_one.kind == ENTRY_POINT_OPEN_TO_END_USER and f"`{READ}`" in open_one.text

    findings = design_check_findings(design_gate_fixtures.design(story))
    (summary,) = [f for f in findings if f.kind == ENTRY_POINT_GUARD_STATED]
    assert f"`{API}`" in summary.text and f"`{READ}`" not in summary.text
    opened = [f for f in findings if f.kind == ENTRY_POINT_OPEN_TO_END_USER]
    assert len(opened) == 1 and f"`{READ}`" in opened[0].text


def test_the_reask_says_a_guard_not_yet_defined_is_an_open_question() -> None:
    assert "must say what the check is" in ENTRY_POINT_REASK
    assert "open question" in ENTRY_POINT_REASK

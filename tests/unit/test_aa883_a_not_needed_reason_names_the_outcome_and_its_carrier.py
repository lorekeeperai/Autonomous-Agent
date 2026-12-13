"""A `not needed` reason and a component answer are read against the ask.

`<surface>: not needed` answers only a surface whose citation lay outside it. No model is asked;
the reason is read against the record, and stands only when it

* **names the outcome** - a word of what the ask says for the term (`ask_words`: the outcome
  words, else the phrase's own words); a term the ask does not phrase gives nothing to read a
  reason against, and
* **names what carries it instead** - a story of the answer's sketch by its id, or a component of
  another surface that the store holds.

A component answer where the ask phrases no outcome is read against the ask's words where it has
any: the component's name or route must mention one. What fails either test is `none` - open, a
`scope_open` finding first on the page. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.nodes import left_out, scope_evidence
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_WITHOUT_STORY,
    OUTCOME_UNSTATED,
    OUTSIDE_SURFACE,
    OUTSIDE_SURFACE_PARAGRAPH,
    REUSED_UNSUPPORTED,
    EvidenceIssue,
    StoreLookup,
    ask_words,
    judge,
    not_needed_stands,
)
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface import (
    HELD,
    NEIGHBOUR,
    OUTSIDE,
    STASH,
    WRITES,
    _decision,
    _issue,
    _round,
)
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _story, _term, design, stash

#: The ask: "the seat is released again" - `seat` is the term, `released` / `again` the outcome.
CARRIED = "the seat is released by the desk in S1, which frees it in the slot store too"
BY_COMPONENT = f"the seat is released by the desk through {NEIGHBOUR} and nowhere else"
#: Four own words and more, none of them the ask's: long enough, and no reason.
ACTORS_ONLY = "its job is to watch desk events and S1 emits what the store derives"
NO_CARRIER = "the seat is released by the desk and the slot store derives it from bookings"


def _judged(
    answer: ScopeDecision,
    *,
    verdict: str = OUTSIDE_SURFACE,
    record: Any = STASH,
    store: Store | None = HELD,
    stories: tuple[str, ...] = ("S1",),
    earlier: str = "an earlier decision",
) -> scope_evidence.Standing:
    [standing] = judge(
        record,
        WRITES,
        [answer],
        ["slot-service"],
        None,
        {"slot-service": "seat"},
        StoreLookup(store) if store is not None else None,
        asked=[_issue(REUSED_UNSUPPORTED, verdict, earlier)],
        stories=stories,
    )
    return standing


def _not_needed(why: str) -> ScopeDecision:
    return _decision("kept", f"slot-service: not needed - {why}")


# --- the `not needed` reason ------------------------------------------------------------------------


def test_a_reason_naming_the_outcome_and_a_story_of_the_sketch_stands() -> None:
    standing = _judged(_not_needed(CARRIED))
    assert standing.answered == "not_needed" and standing.verdict == OUTSIDE_SURFACE
    assert scope_evidence.open_after([standing]) == []


def test_a_reason_naming_the_outcome_and_a_held_component_elsewhere_stands() -> None:
    assert _judged(_not_needed(BY_COMPONENT), stories=()).answered == "not_needed"


def test_a_reason_that_names_nothing_of_the_asks_outcome_leaves_the_surface_open() -> None:
    standing = _judged(_not_needed(ACTORS_ONLY))
    assert standing.answered == "none"
    assert "names nothing of what the ask says there" in standing.detail
    assert "released" in standing.detail, "the detail quotes the words it looked for"
    assert scope_evidence.open_after([standing]) == ["slot-service"]


def test_a_reason_that_names_no_carrier_leaves_the_surface_open() -> None:
    standing = _judged(_not_needed(NO_CARRIER))
    assert standing.answered == "none"
    assert "names no story of the sketch and no component of another surface" in standing.detail


def test_a_story_the_sketch_does_not_have_is_no_carrier() -> None:
    assert _judged(_not_needed(CARRIED), stories=("S2", "S10")).answered == "none"
    # An id is a whole word: `S1` is not found inside `S10`.
    ten = _not_needed("the seat is released by the desk in S10, which frees it for the store")
    assert _judged(ten, stories=("S1",)).answered == "none"
    assert _judged(ten, stories=("S10",)).answered == "not_needed"


def test_a_component_elsewhere_counts_only_when_the_store_holds_it() -> None:
    assert _judged(_not_needed(BY_COMPONENT), stories=(), store=Store(SLOT)).answered == "none"
    # Without a store nothing shows the component exists: only a story of the sketch carries.
    assert _judged(_not_needed(BY_COMPONENT), stories=(), store=None).answered == "none"
    assert _judged(_not_needed(CARRIED), store=None).answered == "not_needed"
    # A component of the surface itself is not "elsewhere".
    inside = _not_needed(f"the seat is released by {SLOT} as it stands today")
    assert _judged(inside, stories=()).answered == "none"


def test_a_term_the_ask_does_not_phrase_gives_nothing_to_read_a_reason_against() -> None:
    unphrased = stash(_term("account", "in_scope", LEDGER), _term("seat", "in_scope", SLOT))
    assert ask_words(unphrased, "seat") == []
    standing = _judged(_not_needed(CARRIED), record=unphrased)
    assert standing.answered == "none"
    assert "phrases nothing" in standing.detail


def test_the_asks_words_are_the_outcome_else_the_phrase() -> None:
    assert ask_words(STASH, "seat") == ["released", "again"]
    # Every word of the phrase is a scope term's: the phrase's own words are what can be read.
    only_terms = stash(
        _term("account", "in_scope", LEDGER),
        {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat of the account"},
    )
    assert scope_evidence.outcome_words(only_terms, "seat") == []
    assert ask_words(only_terms, "seat") == ["seat", "account"]


def test_the_earlier_tests_of_length_and_repetition_still_hold() -> None:
    assert _judged(_decision("kept", "slot-service: not needed")).answered == "none"
    reason = f"slot-service: not needed - {CARRIED}"
    repeat = _judged(_decision("kept", reason), earlier=reason)
    assert repeat.answered == "none" and "repeated" in repeat.detail
    # And only a citation outside its surface is answered so.
    inside = _judged(_not_needed(CARRIED), verdict="outcome_unserved")
    assert inside.answered == "none" and "does not answer this surface" in inside.detail


def test_the_stands_reading_says_why_not() -> None:
    lookup = StoreLookup(HELD)
    stands, why = not_needed_stands(
        STASH, "slot-service", "seat", f"slot-service: not needed - {CARRIED}"
    )
    assert not stands and "names no story" in why, "no story list: nothing carries"
    assert not_needed_stands(
        STASH, "slot-service", "seat", f"slot-service: not needed - {CARRIED}", stories=["S1"]
    ) == (True, "")
    assert not_needed_stands(
        STASH,
        "slot-service",
        "seat",
        f"slot-service: not needed - {BY_COMPONENT}",
        lookup=lookup,
    ) == (True, "")


# --- the component answer where the ask phrases no outcome ----------------------------------------

ONLY_TERMS = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat"},
)
SEAT_HANDLER = "slot-service@main::slots.SeatRelease.apply#1"
AUDIT = "slot-service@main::slots.Audit.write#2"


def _component(record: Any, cited: str, held: Store) -> scope_evidence.Standing:
    [standing] = judge(
        record,
        WRITES,
        [_decision("kept", f"already done by {cited}, restated in other words")],
        ["slot-service"],
        None,
        {"slot-service": "seat"},
        StoreLookup(held),
        asked=[
            EvidenceIssue(
                DECIDED_WITHOUT_STORY, "slot-service", "seat", "the seat", "why", OUTCOME_UNSTATED
            )
        ],
    )
    return standing


def test_a_component_is_read_against_the_asks_words_where_it_has_any() -> None:
    held = Store(SEAT_HANDLER, AUDIT)
    named = _component(ONLY_TERMS, SEAT_HANDLER, held)
    assert named.answered == "component" and named.component == SEAT_HANDLER
    unrelated = _component(ONLY_TERMS, AUDIT, held)
    assert unrelated.answered == "none"
    assert "its name says nothing of seat" in unrelated.detail


def test_a_component_where_the_ask_has_no_words_is_taken_restated_as_before() -> None:
    unphrased = stash(_term("account", "in_scope", LEDGER), _term("seat", "in_scope", SLOT))
    assert _component(unphrased, AUDIT, Store(AUDIT)).answered == "component"


# --- the ask and the round ------------------------------------------------------------------------


def test_the_ask_says_what_a_not_needed_reason_must_name() -> None:
    assert "quote the ask's words" in OUTSIDE_SURFACE_PARAGRAPH
    assert "name the story of this sketch (its id)" in OUTSIDE_SURFACE_PARAGRAPH
    assert "component of another surface" in OUTSIDE_SURFACE_PARAGRAPH
    assert "`<surface>: not needed` and why" in OUTSIDE_SURFACE_PARAGRAPH


async def test_the_round_leaves_an_unread_reason_open_and_it_is_the_first_finding(
    tmp_path: Path,
) -> None:
    extra, _ = await _round(tmp_path, OUTSIDE, _not_needed(ACTORS_ONLY))
    [given] = extra["answers"]
    assert given["answered"] == "none" and "names nothing" in given["detail"]
    assert extra["open"] == ["slot-service"] and extra["not_needed"] == []
    d = design(_story("S1", writes=["ledger-service/src/"]))
    found = left_out.left_out_findings(None, d, [extra], stash=STASH)
    assert found[0].kind == "scope_open" and found[0].text.startswith("slot-service ")


async def test_the_round_takes_a_reason_that_names_the_outcome_and_a_story(
    tmp_path: Path,
) -> None:
    extra, _ = await _round(tmp_path, OUTSIDE, _not_needed(CARRIED))
    assert extra["not_needed"] == ["slot-service"] and extra["open"] == []

"""The outcome test and the citation no store could check.

* **A shared stem does not pass.** A word of the outcome and a word of a component's name agree
  only as the same word: equal, or one stem (four letters or more) under an inflection each
  (`refund` / `refunded`, `releases` / `released`); `stat` does not open `station`, nor `port`
  `portal`. A handler whose name says nothing of the outcome fails: nothing is read that would
  accept more than a name shows (the store's text, the decision's own words).
* **A cited decision no store could check is reported.** Any decision whose citation lies in its
  surface and could not be looked up is recorded (`not_looked_up` check on the `reused_lookup`
  event with the decision's word, `unchecked` on the round's answer and on the event) and raises
  the `reused_not_looked_up` finding. It stands - without a store nothing could be answered at
  all - but never unreported.

Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out, scope_evidence
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    NOT_LOOKED_UP,
    OUTCOME_UNSERVED,
    SUPPORTED,
    StoreLookup,
    check_reused,
    judge,
    reused_checks,
    reused_lookup_event,
    same_word,
    serving_word,
    unchecked_after,
)
from autonomous_agent.nodes.segments import ARCHITECT_NODE, DESIGN_SEGMENTS, author_in_segments
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface import (
    INSIDE,
    STASH,
    WRITES,
    _sketch,
)
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _term, stash
from tests.unit.test_segments import StubAgent, _story_details
from tests.unit.test_task_gate import _ledger

# --- one word, not one stem -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("refund", "refund"),
        ("refunded", "refund"),
        ("refund", "refunding"),
        ("releases", "released"),
        ("order", "orders"),
        ("notice", "noticed"),
        ("get", "get"),
    ],
)
def test_an_inflection_of_the_same_word_agrees(one: str, other: str) -> None:
    assert same_word(one, other) and same_word(other, one)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("stat", "station"),
        ("port", "portal"),
        ("refund", "refundable"),
        ("order", "ordinal"),
        ("get", "gets"),  # under four letters only the same word agrees
    ],
)
def test_a_shared_stem_is_not_the_same_word(one: str, other: str) -> None:
    assert not same_word(one, other) and not same_word(other, one)


def test_a_name_that_only_shares_a_stem_does_not_serve_the_outcome() -> None:
    held = "depot-service@main::depot.StationBoard.render#1"
    assert serving_word(["stat"], held) == ""
    record = stash(
        _term("account", "in_scope", LEDGER),
        {**_term("board", "in_scope", held), "ask_phrase": "the board shows a stat"},
    )
    check = check_reused(
        record, "depot-service", "board", f"done by {held}", StoreLookup(Store(held))
    )
    assert check.verdict == OUTCOME_UNSERVED


def test_an_inflected_name_still_serves_the_outcome() -> None:
    refunder = "parcel-service@main::route:POST:/api/v1/parcels/{id}/refund"
    record = stash(
        _term("account", "in_scope", LEDGER),
        {**_term("parcels", "in_scope", refunder), "ask_phrase": "parcels are refunded"},
    )
    check = check_reused(
        record, "parcel-service", "parcels", f"done by {refunder}", StoreLookup(Store(refunder))
    )
    assert check.verdict == SUPPORTED and check.component == refunder


def test_an_unrelated_handler_name_still_fails_and_is_asked() -> None:
    """Nothing is read that would accept more than a name shows."""
    handler = "parcel-service@main::parcel.rules.Handler.process#2"
    record = stash(
        _term("account", "in_scope", LEDGER),
        {**_term("parcels", "in_scope", handler), "ask_phrase": "parcels are refunded"},
    )
    reason = f"refunds are done by {handler}, which refunds every parcel"
    check = check_reused(record, "parcel-service", "parcels", reason, StoreLookup(Store(handler)))
    assert check.verdict == OUTCOME_UNSERVED


# --- a citation no store could check ----------------------------------------------------------------


def _kept(reason: str) -> ScopeDecision:
    return ScopeDecision(term="seat", decision="kept", reason=reason)  # type: ignore[arg-type]


KEPT_INSIDE = _kept(f"seats are held through {SLOT} as they are")


@pytest.mark.parametrize("store", [None, Store(fails=True)])
def test_a_kept_decision_no_store_could_check_is_recorded_unchecked(store: Any) -> None:
    lookup = StoreLookup(store) if store is not None else None
    [standing] = judge(STASH, WRITES, [KEPT_INSIDE], None, None, None, lookup)
    assert standing.answered == "component", "it stands, as it did - and it is reported"
    assert standing.verdict == NOT_LOOKED_UP
    said = standing.as_dict()
    assert said["unchecked"] is True
    assert "not looked up" in said["detail"] or "unchecked" in said["detail"]
    assert unchecked_after([standing]) == ["slot-service"]
    [check] = reused_checks([standing])
    assert check.verdict == NOT_LOOKED_UP and check.as_dict()["decision"] == "kept"
    event = reused_lookup_event(ARCHITECT_NODE, [check], lookup)
    [finding] = left_out.reused_not_looked_up([event])
    assert finding.kind == "reused_not_looked_up"
    assert "decided `kept`" in finding.text and "unchecked" in finding.text
    assert "slot-service" in finding.text


def test_a_reused_decision_reads_as_it_did() -> None:
    [standing] = judge(STASH, WRITES, [INSIDE], None, None, None, None)
    [check] = reused_checks([standing])
    assert "decision" not in check.as_dict(), "`reused` is the event's default word"
    [finding] = left_out.reused_not_looked_up([reused_lookup_event(ARCHITECT_NODE, [check], None)])
    assert "decided `reused`" in finding.text


def test_a_checked_decision_is_not_unchecked() -> None:
    [standing] = judge(STASH, WRITES, [KEPT_INSIDE], None, None, None, StoreLookup(Store(SLOT)))
    assert standing.verdict != NOT_LOOKED_UP and "unchecked" not in standing.as_dict()
    assert unchecked_after([standing]) == []
    assert reused_checks([standing]) == [], "a `kept` decision the store answered has no check"


async def test_the_round_records_an_unchecked_answer(tmp_path: Path) -> None:
    """No store: the first sketch's bare decision is asked about; the answer cites a component of
    the surface, which nothing can look up - taken, and recorded `unchecked`."""
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    first = _kept("seats stay as they are")
    agent = StubAgent([_sketch([first]), _sketch([KEPT_INSIDE]), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=None)
    [extra] = [
        e
        for e in read_trace(led)
        if e.get("node") == ARCHITECT_NODE
        and e.get("phase") == SCOPE_REASK_PHASE
        and e.get("kind") == "evidence"
    ]
    [given] = extra["answers"]
    assert given["answered"] == "component" and given["unchecked"] is True
    assert extra["unchecked"] == ["slot-service"] and extra["open"] == []
    assert extra["lookup"] == scope_evidence.LOOKUP_NOT_POSSIBLE

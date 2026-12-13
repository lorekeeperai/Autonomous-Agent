"""The detail call and the design gate decide with one rule whether an entry a story emits or
pushes to is an identifier, and the entry is counted once.

* `grounding/consumers.is_identifier` is the one rule - what the gate's lookup would search - and
  the detail call's two validators and the gate's set-aside import it;
* an entry accepted at the detail call is never set aside at the gate, and one refused there is
  never searched, in either field;
* an entry that is not an identifier is counted once at the gate (`emits_not_identifiers`), never
  as an oversize identifier as well; length is a finding about identifiers, not part of the rule;
* the prompt sentence, the schema text and both refusals state the rule in the same words
  (`IDENTIFIER_GRAMMAR`).
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent import authoring, contracts
from autonomous_agent.authoring import EMITS_GRAMMAR, AuthoredStory
from autonomous_agent.contracts import EMITS_MAX_CHARS, Design, UserStory
from autonomous_agent.grounding import consumers
from autonomous_agent.grounding.consumers import (
    EMITS_NOT_IDENTIFIERS,
    EMITS_OVERSIZE,
    emits_findings,
    emitted_identifiers,
    prose_entries,
)
from autonomous_agent.nodes.segments import DESIGN_EMITS_SENTENCE
from tests.unit.test_segments import BLAST_RADIUS, GUIDANCE, story

EVIDENCE = "orders@main::OrderService.settle"
LONG_TOKEN = "orders.settlement." + "x" * 80
LONG_ROUTE = "POST /orders/{orderId}/settlements/{settlementId}/lines/{lineId}/" + "y" * 40
LONG_SENTENCE = "an event telling the reports module that an order settled, " + "and more " * 6

#: entry, whether it is an identifier - by both places, in both fields.
TABLE = [
    ("OrderSettled", True),
    ("orders.settled.v1", True),
    ("table:settled_orders", True),
    (LONG_TOKEN, True),
    ("POST /orders/{id}/settle", True),
    (LONG_ROUTE, True),
    ("OrderService.settle(Order order, String reason)", True),
    ("OrderService.settle(Order)", True),
    ("com.example.shared.OrderView (shared DTO)", True),
    ("CreditStore (store the credit is saved through)", False),
    ("an event telling the reports module that an order settled", False),
    (LONG_SENTENCE, False),
    ("POST /orders/{id}/settle and GET /orders/{id}, both read by the reports screen", False),
    ("OrderSettled, OrderReturned", False),
]


def _point(api: str) -> dict[str, Any]:
    return {"service": "orders", "api": api, "direction": "push", "evidence": EVIDENCE}


def _fields(entry: str, where: str) -> dict[str, Any]:
    base = story("S1").model_dump()
    if where == "emits":
        return {**base, "emits": [entry]}
    return {**base, "integration_points": [_point(entry)]}


def _accepted_at_the_detail_call(entry: str, where: str) -> bool:
    try:
        AuthoredStory(**_fields(entry, where))
    except ValidationError:
        return False
    return True


def _design(entry: str, where: str) -> Design:
    return Design(
        markdown="# d",
        stories=[UserStory(**_fields(entry, where))],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )


def _set_aside_at_the_gate(entry: str, where: str) -> bool:
    return prose_entries(_design(entry, where)) == [(entry, "S1")]


def _searched_at_the_gate(entry: str, where: str) -> bool:
    return emitted_identifiers(_design(entry, where)) == [(entry, "S1")]


def test_the_rule_is_defined_once_and_imported_by_both() -> None:
    assert authoring.is_identifier is consumers.is_identifier
    assert not hasattr(contracts, "is_emits_identifier"), "the strict grammar is gone"
    assert not hasattr(consumers, "not_identifiers"), "and its reader at the gate"


@pytest.mark.parametrize(("entry", "identifier"), TABLE)
@pytest.mark.parametrize("where", ["emits", "api"])
def test_both_places_give_an_entry_the_same_verdict(
    where: str, entry: str, identifier: bool
) -> None:
    assert consumers.is_identifier(entry) is identifier
    assert _accepted_at_the_detail_call(entry, where) is identifier
    assert _set_aside_at_the_gate(entry, where) is not identifier
    assert _searched_at_the_gate(entry, where) is identifier


def test_an_entry_accepted_at_the_detail_call_is_not_set_aside_at_the_gate() -> None:
    """Over the table and its mechanical variants (a kind prefix, a gloss, a second word, padding),
    in both fields: accepted means searched, refused means set aside - never both, never neither."""
    variants = [
        variant
        for entry, _ in TABLE
        for variant in (
            entry,
            f"event:{entry}",
            f"{entry} (new)",
            f"{entry} (a note that says rather more than the name it follows does)",
            f"{entry} too",
            f"  {entry} ",
            f"{entry}(a b)",
        )
    ]
    accepted = 0
    for where in ("emits", "api"):
        for entry in variants:
            if _accepted_at_the_detail_call(entry, where):
                accepted += 1
                assert not _set_aside_at_the_gate(entry, where), (where, entry)
                assert prose_entries(_design(entry, where)) == [], (where, entry)
            else:
                assert _set_aside_at_the_gate(entry, where), (where, entry)
                assert emitted_identifiers(_design(entry, where)) == [], (where, entry)
    assert 0 < accepted < 2 * len(variants), "both verdicts occur"


def test_a_blank_entry_is_refused_and_is_nothing_at_the_gate() -> None:
    assert not consumers.is_identifier("  ") and not consumers.is_identifier("event:")
    assert not _accepted_at_the_detail_call("  ", "emits")
    assert prose_entries(_design("  ", "emits")) == []
    assert emitted_identifiers(_design("  ", "emits")) == []


def test_an_entry_that_is_not_an_identifier_is_counted_once() -> None:
    """A long sentence is not an oversize identifier as well; an entry a story both emits and
    pushes to is one entry."""
    assert len(LONG_SENTENCE) > EMITS_MAX_CHARS
    design = _design(LONG_SENTENCE, "emits")
    assert emits_findings(design) == [
        f"{EMITS_NOT_IDENTIFIERS}: S1 has 1 entry that is not an identifier"
    ]
    # Length is a finding about an identifier: searched, and reported as oversize.
    long = _design(LONG_TOKEN, "emits")
    assert emits_findings(long) == [
        f"{EMITS_OVERSIZE}: S1 has 1 identifier(s) over {EMITS_MAX_CHARS} chars"
    ]
    assert emitted_identifiers(long) == [(LONG_TOKEN, "S1")]
    sentence = "an event telling the reports module that an order settled"
    both = Design(
        markdown="# d",
        stories=[
            UserStory(
                **{
                    **story("S1").model_dump(),
                    "emits": [sentence, sentence],
                    "integration_points": [_point(sentence)],
                }
            )
        ],
        guidance=GUIDANCE,
        blast_radius=BLAST_RADIUS,
    )
    assert prose_entries(both) == [(sentence, "S1")]


def test_the_prompt_the_schema_and_the_refusals_state_the_rule_applied() -> None:
    grammar = consumers.IDENTIFIER_GRAMMAR
    assert "`METHOD /path`" in grammar and "signature" in grammar and "note" in grammar
    assert grammar in DESIGN_EMITS_SENTENCE and grammar in EMITS_GRAMMAR
    assert AuthoredStory.model_fields["emits"].description == EMITS_GRAMMAR
    for where in ("emits", "api"):
        with pytest.raises(ValidationError) as refused:
            AuthoredStory(**_fields("OrderSettled, OrderReturned", where))
        message = refused.value.errors()[0]["msg"]
        assert "not an identifier" in message and grammar in message
    # The length bound is told as what it is: a finding, not a refusal.
    for text in (DESIGN_EMITS_SENTENCE, EMITS_GRAMMAR):
        assert f"{EMITS_MAX_CHARS} characters" in text and "oversize" in text
        assert "single token" not in text and "one token" not in text

"""A short remark in brackets attached to a name is not an argument list.

Brackets attached to a name make a signature when they hold an argument list: the characters of
names and types, at most three words an argument. A remark of up to three words
(`settle(see note)`) is written with the same characters, so the rule tells them apart by the
words: an argument of **one** word is a name or a type; an argument of **several** words holds a
type-like token - a capitalised or dotted name, a generic, an array or a pointer, a primitive type
word or a modifier, or `name: type`. A call written with its argument names
(`settle(order, reason)`) stays a signature. Form cannot tell a remark that happens to open with a
capital from a `Type name` pair; that stays a signature.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from autonomous_agent import contracts
from autonomous_agent.authoring import EMITS_GRAMMAR, AuthoredStory
from autonomous_agent.grounding import consumers
from autonomous_agent.grounding.consumers import is_identifier, search_term
from autonomous_agent.nodes.segments import DESIGN_EMITS_SENTENCE
from tests.unit.test_aa717_identifier_rule_closes_its_gaps import SIGNATURES, _fields

#: Remarks of at most three words, attached without a space: no type among their words.
SHORT_REMARKS = [
    "OrderService.settle(see note)",
    "OrderSettled(new event)",
    "orders.settled(read by reports)",
    "settle(not used yet)",
    "OrderStore(one per order)",
    "settle(order, as before)",
]

#: Calls written with their argument names, and typed arguments in the forms languages write.
STILL_SIGNATURES = [
    *SIGNATURES,
    "OrderService.settle(order, reason)",
    "settle(orderId, now, trx)",
    "settle({ order, reason }, now)",
    "settle(order, 'settled', 120)",
    "settle(id string, count int)",
    "settle(count: i32, lines: &[Line])",
    "settle(order = None, reason = 'late')",
    "settle(self, order)",
    "settle( )",
]


def test_a_short_bracketed_remark_is_not_an_identifier() -> None:
    for entry in SHORT_REMARKS:
        assert not is_identifier(entry), entry


def test_argument_names_and_typed_arguments_stay_a_signature() -> None:
    for entry in STILL_SIGNATURES:
        assert is_identifier(entry), entry
    assert search_term("OrderService.settle(order, reason)") == "OrderService.settle"
    assert search_term("settle(id string, count int)") == "settle"


@pytest.mark.parametrize("where", ["emits", "api"])
def test_a_short_remark_is_refused_at_the_detail_call_with_the_rule_stated(where: str) -> None:
    with pytest.raises(ValidationError) as refused:
        AuthoredStory(**_fields(SHORT_REMARKS[0], where))
    assert consumers.IDENTIFIER_GRAMMAR in refused.value.errors()[0]["msg"]


def test_the_text_describes_the_rule_applied() -> None:
    grammar = consumers.IDENTIFIER_GRAMMAR
    assert contracts.IDENTIFIER_GRAMMAR is grammar
    assert "an argument of several words holds a type" in grammar
    assert "not a remark" in grammar
    assert grammar in DESIGN_EMITS_SENTENCE and grammar in EMITS_GRAMMAR

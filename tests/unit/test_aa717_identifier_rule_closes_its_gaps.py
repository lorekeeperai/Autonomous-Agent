"""Three forms of commentary are prose to the one identifier rule.

`grounding/consumers.is_identifier` does not read

* a name with a bracketed sentence attached without a space as a signature;
* a two-word fragment shaped `word: name`, with a space after the colon, as a kind prefix;
* `METHOD token` without a leading slash as a route.

The bracketed part of a signature is bound to argument-like content (types and names separated
by commas, generics, a default - at most three words an argument), a kind prefix has no space after
its colon, and a route's path opens with a slash (or with one `{placeholder}` for its base before
the slash, the way another service's route is written). The rule is defined once; its text
(`IDENTIFIER_GRAMMAR`) says so, and the artifact model's description of an emitted entry
(`UserStory.emits`) states the same text and words the length bound as a finding.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent import contracts
from autonomous_agent.authoring import EMITS_GRAMMAR, AuthoredStory
from autonomous_agent.contracts import EMITS_MAX_CHARS, Design, UserStory
from autonomous_agent.grounding import consumers
from autonomous_agent.grounding.consumers import (
    emitted_identifiers,
    is_identifier,
    leaf_of,
    prose_entries,
    search_term,
)
from autonomous_agent.nodes.segments import DESIGN_EMITS_SENTENCE
from tests.unit.test_segments import BLAST_RADIUS, GUIDANCE, story

EVIDENCE = "orders@main::OrderService.settle"

#: The three forms of commentary the rule reads as prose.
BRACKETED_SENTENCES = [
    "OrderSettled(sent to the reports module once an order has settled)",
    "OrderService.settle(called by the nightly job, never by a screen)",
    "orders.settled(the topic the reports module reads from)",
    "OrderStore(writes one row per order; read by reports)",
    "settle(Order order, the reason it was settled for)",
    "OrderSettled(new event, replaces the old one!)",
]
SPACED_KIND_PREFIXES = [
    "event: OrderSettled",
    "note: OrderSettled",
    "see: orders.settled",
    "table: settled_orders",
]
ROUTES_WITHOUT_A_SLASH = [
    "POST orders",
    "GET OrderSettled",
    "DELETE orders.settled",
    "PUT orders/{id}",
    "GET {OrderSettled}",
    "POST {a}{b}/orders",
]

#: What stays an identifier: argument-like brackets, `kind:name`, `METHOD /path`.
SIGNATURES = [
    "OrderService.settle(Order order, String reason)",
    "OrderService.settle(Order)",
    "OrderService.settle(final Order order, Map<String, List<Line>> lines)",
    "settle(order: Order, reason: str = None)",
    "settle(ctx context.Context, lines []Line)",
    "settle(const Order *order, unsigned int count)",
    "settle(String... reasons)",
    "settle(Order order,\n    String reason)",
    "OrderService.settle()",
]
KINDS = ["event:OrderSettled", "table:settled_orders", "topic:orders.settled.v1"]
ROUTES = [
    "POST /orders/{id}/settle",
    "GET /",
    "DELETE /orders/{orderId}/lines/{lineId}",
    # A route of another service, its base a placeholder - the one form without a leading slash.
    "PUT {ordersBaseUrl}/orders/{id}",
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


def test_a_name_with_a_bracketed_sentence_is_not_an_identifier() -> None:
    for entry in BRACKETED_SENTENCES:
        assert not is_identifier(entry), entry
    for entry in SIGNATURES:
        assert is_identifier(entry), entry


def test_a_kind_prefix_has_no_space_after_its_colon() -> None:
    for entry in SPACED_KIND_PREFIXES:
        assert not is_identifier(entry), entry
    for entry in KINDS:
        assert is_identifier(entry), entry
    assert search_term("event:OrderSettled") == "OrderSettled"


def test_a_route_path_opens_with_a_slash() -> None:
    for entry in ROUTES_WITHOUT_A_SLASH:
        assert not is_identifier(entry), entry
    for entry in ROUTES:
        assert is_identifier(entry), entry
        assert search_term(entry) == entry
    assert leaf_of("POST /orders/{id}/settle") == "settle"


@pytest.mark.parametrize("where", ["emits", "api"])
@pytest.mark.parametrize(
    "entry", [*BRACKETED_SENTENCES, *SPACED_KIND_PREFIXES, *ROUTES_WITHOUT_A_SLASH]
)
def test_the_three_forms_are_refused_at_the_detail_call_and_set_aside_at_the_gate(
    entry: str, where: str
) -> None:
    assert not _accepted_at_the_detail_call(entry, where)
    assert prose_entries(_design(entry, where)) == [(entry, "S1")]
    assert emitted_identifiers(_design(entry, where)) == []


@pytest.mark.parametrize("where", ["emits", "api"])
@pytest.mark.parametrize("entry", [*SIGNATURES, *KINDS, *ROUTES])
def test_what_stays_an_identifier_is_accepted_and_searched(entry: str, where: str) -> None:
    assert _accepted_at_the_detail_call(entry, where)
    assert prose_entries(_design(entry, where)) == []
    assert emitted_identifiers(_design(entry, where)) == [(entry.strip(), "S1")]


def test_a_signature_is_searched_by_its_name() -> None:
    assert search_term("OrderService.settle(Order order, String reason)") == "OrderService.settle"
    assert (
        search_term("OrderService.settle(final Order order, Map<String, List<Line>> lines)")
        == "OrderService.settle"
    )
    # An argument list without whitespace is searched whole.
    assert search_term("OrderService.settle(Order)") == "OrderService.settle(Order)"


def test_the_rule_is_defined_once_and_its_text_describes_it() -> None:
    grammar = consumers.IDENTIFIER_GRAMMAR
    assert contracts.IDENTIFIER_GRAMMAR is grammar, "one text, not a copy"
    assert "no space after the colon" in grammar
    assert "argument list" in grammar and "not a sentence" in grammar
    assert "opens with a slash" in grammar
    assert grammar in DESIGN_EMITS_SENTENCE and grammar in EMITS_GRAMMAR
    with pytest.raises(ValidationError) as refused:
        AuthoredStory(**_fields(BRACKETED_SENTENCES[0], "emits"))
    assert grammar in refused.value.errors()[0]["msg"]
    with pytest.raises(ValidationError) as refused:
        AuthoredStory(**_fields(SPACED_KIND_PREFIXES[0], "api"))
    assert grammar in refused.value.errors()[0]["msg"]


def test_the_artifact_model_states_the_rule_and_the_bound_as_a_finding() -> None:
    text = UserStory.model_fields["emits"].description
    assert text is not None
    assert consumers.IDENTIFIER_GRAMMAR in text
    # The length bound is not part of the entry form: it is what the gate reports.
    assert f"of at most {EMITS_MAX_CHARS} characters" not in text
    assert f"{EMITS_MAX_CHARS} characters" in text and "oversize" in text
    examples = UserStory.model_fields["emits"].examples
    assert examples and all(is_identifier(e) for e in examples[0])

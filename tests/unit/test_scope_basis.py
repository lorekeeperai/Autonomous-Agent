"""An excluded term states its basis.

`exclusion_issues` separates the forbidden from the assumed, and `RequirementSet` refuses the first answer
with issues, inside a Business run only, and accepts the second.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.contracts import RequirementSet, ScopeTerm
from autonomous_agent.scope_basis import (
    ASSUMED_EXCLUSION,
    MISSING_BASIS,
    QUOTE_NOT_IN_ASK,
    SCOPE_BASIS_STATE,
    ScopeBasisState,
    exclusion_issues,
    reask_message,
)

#: The ask, the two sentences the verdicts turn on.
ASK = (
    "Move a group booked together to another train. New fares minus old, plus fee, minus refunds, is "
    "charged or refunded on account, never by card. Done when: all move or nothing changes; one message "
    "lists every seat and the amount."
)
NOTIFY = "ts-notification-service@master::route:POST:/api/v1/notifyservice/notification/order_changed_success"
PAY = "ts-payment-service@master::route:POST:/api/v1/paymentservice/payment"


def term(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "term": "email notification",
        "kind": "channel",
        "resolution": "excluded",
        "evidence": [NOTIFY],
        "reason": "the order-changed email route exists with no callers",
        "basis": "assumption",
        "ask_phrase": "one message",
    }
    return base | over


def card(**over: Any) -> dict[str, Any]:
    return (
        term(
            term="by card",
            evidence=[PAY],
            reason="the ask forbids card",
            basis="ask",
            basis_quote="never by card",
            ask_phrase="never by card",
        )
        | over
    )


def requirement_set(*terms: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "validated",
        "requirements": [
            {
                "id": "R8",
                "statement": "One message lists every seat and the amount.",
                "input": "the move's outcome",
                "logic": "render once",
                "measurable_output": "one response",
                "acceptance_criteria": ["one message"],
                "scope_terms": list(terms),
            }
        ],
        "markdown": "# Requirements",
        "guidance": {
            "sources": ["ts-rebook-service@master"],
            "fallback_used": False,
            "queries": ["rebook"],
            "summary": "read the rebook service",
        },
    }


def reqs(*terms: dict[str, Any]) -> Any:
    return RequirementSet.model_validate(requirement_set(*terms)).requirements


# --- the contract --------------------------------------------------------------------------------


def test_recorded_terms_load_without_a_basis() -> None:
    """A `requirements.json` whose exclusions carry no basis still loads."""
    loaded = ScopeTerm.model_validate(
        {"term": "staff", "kind": "actor", "resolution": "in_scope", "evidence": []}
    )
    assert loaded.basis is None and loaded.basis_quote == "" and loaded.ask_phrase == ""


def test_the_set_carries_no_reask_fields_in_its_schema() -> None:
    """`scope_reasked` / `scope_unresolved_basis` are written by the validator, never asked of the model."""
    schema = RequirementSet.model_json_schema()
    assert "scope_reasked" not in schema["properties"]
    assert "scope_unresolved_basis" not in schema["properties"]


# --- exclusion_issues -----------------------------------------------------------------------------


def test_the_08_11_local_email_exclusion_is_an_assumed_exclusion_of_an_asked_outcome() -> None:
    issues = exclusion_issues(reqs(term()), ASK)
    assert [(i.kind, i.requirement, i.term) for i in issues] == [
        (ASSUMED_EXCLUSION, "R8", "email notification")
    ]
    assert issues[0].surfaces == ("ts-notification-service",)
    assert issues[0].ask_phrase == "one message"


def test_the_card_exclusion_quoted_from_the_ask_is_clean() -> None:
    assert exclusion_issues(reqs(card()), ASK) == []


def test_an_excluded_term_without_a_basis_is_an_issue() -> None:
    issues = exclusion_issues(reqs(term(basis=None)), ASK)
    assert [i.kind for i in issues] == [MISSING_BASIS]


def test_a_basis_quote_the_ask_does_not_contain_is_an_issue() -> None:
    issues = exclusion_issues(reqs(card(basis_quote="card payments are out of scope")), ASK)
    assert [i.kind for i in issues] == [QUOTE_NOT_IN_ASK]


def test_quote_matching_ignores_case_and_whitespace() -> None:
    assert exclusion_issues(reqs(card(basis_quote="Never   BY\ncard")), ASK) == []


def test_an_assumed_exclusion_the_ask_does_not_name_is_not_an_issue() -> None:
    """An excluded rebook screen: the ask names no screen - legitimate."""
    screen = term(
        term="the rebook screen", kind="surface", ask_phrase="", evidence=["ts-ui-dashboard@master"]
    )
    assert exclusion_issues(reqs(screen), ASK) == []


def test_an_assumed_exclusion_without_evidence_is_not_this_issue() -> None:
    """No surface in the estate: the `scope_unlooked` finding covers it, not a re-ask."""
    assert exclusion_issues(reqs(term(evidence=[])), ASK) == []


def test_in_scope_terms_are_never_issues() -> None:
    assert exclusion_issues(reqs(term(resolution="in_scope", basis=None)), ASK) == []


def test_no_ask_no_issues() -> None:
    """A run whose `prompt.md` could not be read judges nothing (never a refusal on a missing ask)."""
    assert exclusion_issues(reqs(term(), term(basis=None)), "") == []


def test_the_reask_message_names_term_surfaces_phrase_and_both_resolutions() -> None:
    message = reask_message(exclusion_issues(reqs(term(), card(basis_quote="no cards")), ASK))
    for needle in (
        "email notification",
        "ts-notification-service",
        "one message",
        "in_scope",
        "basis_quote",
        "by card",
        "no cards",
    ):
        assert needle in message


# --- the validator: one round inside a Business run, inert elsewhere ----------------------------


def test_outside_a_business_run_the_validator_never_refuses() -> None:
    assert SCOPE_BASIS_STATE.get() is None
    loaded = RequirementSet.model_validate(requirement_set(term(), term(basis=None)))
    assert loaded.scope_reasked == [] and loaded.scope_unresolved_basis == []


@pytest.fixture
def armed() -> Any:
    state = ScopeBasisState(ask=ASK)
    token = SCOPE_BASIS_STATE.set(state)
    yield state
    SCOPE_BASIS_STATE.reset(token)


def test_the_first_answer_with_issues_is_refused_once(armed: ScopeBasisState) -> None:
    with pytest.raises(ValidationError) as caught:
        RequirementSet.model_validate(requirement_set(term(), card()))
    assert "email notification" in str(caught.value)
    assert armed.rejections == 1
    assert armed.reasked == ["R8 email notification"]


def test_the_second_answer_is_accepted_and_records_what_was_left(armed: ScopeBasisState) -> None:
    with pytest.raises(ValidationError):
        RequirementSet.model_validate(requirement_set(term()))
    second = RequirementSet.model_validate(requirement_set(term()))
    assert second.scope_reasked == ["R8 email notification"]
    assert len(second.scope_unresolved_basis) == 1
    assert "email notification" in second.scope_unresolved_basis[0]
    assert armed.rejections == 1


def test_an_include_answer_after_the_reask_is_clean(armed: ScopeBasisState) -> None:
    with pytest.raises(ValidationError):
        RequirementSet.model_validate(requirement_set(term()))
    second = RequirementSet.model_validate(
        requirement_set(
            term(resolution="in_scope", basis=None, reason="the notification route sends it")
        )
    )
    assert second.scope_reasked == ["R8 email notification"]
    assert second.scope_unresolved_basis == []


def test_a_clean_first_answer_is_never_refused(armed: ScopeBasisState) -> None:
    loaded = RequirementSet.model_validate(requirement_set(card()))
    assert armed.rejections == 0 and loaded.scope_reasked == []


def test_a_blocked_set_is_never_refused(armed: ScopeBasisState) -> None:
    blocked = {"status": "blocked", "blocked_reason": "irreconcilable", "requirements": []}
    loaded = RequirementSet.model_validate(blocked)
    assert loaded.status == "blocked" and armed.rejections == 0

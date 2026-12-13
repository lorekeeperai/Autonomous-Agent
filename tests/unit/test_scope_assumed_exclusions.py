"""The gate's record of the basis of a scope exclusion, and the page that shows every assumed
exclusion to the Architect."""

from __future__ import annotations

from typing import Any

from autonomous_agent.contracts import RequirementSet
from autonomous_agent.nodes.req_gate import architect_payload, shared_pages
from autonomous_agent.nodes.scope import (
    ASSUMED_EXCLUSIONS_PAGE,
    SCOPE_ASSUMED_EXCLUSION,
    SCOPE_BASIS_QUOTE_MISSING,
    SCOPE_EXCLUDED_WITH_SURFACE,
    assumed_exclusions,
    assumed_exclusions_page,
    scope_record,
)
from tests.unit.test_scope_basis import ASK, card, requirement_set, term


def rs(*terms: dict[str, Any], **over: Any) -> RequirementSet:
    return RequirementSet.model_validate(requirement_set(*terms) | over)


def kinds(record: Any) -> list[str]:
    return [f.kind for f in record.findings]


def test_terms_carry_their_basis_in_the_record() -> None:
    record = scope_record(rs(term(), card()), ASK)
    assert [(t["term"], t["basis"]) for t in record.terms] == [
        ("email notification", "assumption"),
        ("by card", "ask"),
    ]
    assert record.terms[0]["ask_phrase"] == "one message"


def test_an_assumed_exclusion_with_a_surface_is_its_own_finding() -> None:
    record = scope_record(rs(term()), ASK)
    assert SCOPE_ASSUMED_EXCLUSION in kinds(record)
    assert SCOPE_EXCLUDED_WITH_SURFACE in kinds(record)  # the surface finding is kept beside it
    text = next(f.text for f in record.findings if f.kind == SCOPE_ASSUMED_EXCLUSION)
    assert "email notification" in text and "one message" in text


def test_the_card_exclusion_quoted_from_the_ask_is_not_assumed() -> None:
    record = scope_record(rs(card()), ASK)
    assert SCOPE_ASSUMED_EXCLUSION not in kinds(record)
    assert SCOPE_BASIS_QUOTE_MISSING not in kinds(record)


def test_a_quote_the_ask_does_not_hold_is_a_finding() -> None:
    record = scope_record(rs(card(basis_quote="no cards ever")), ASK)
    assert SCOPE_BASIS_QUOTE_MISSING in kinds(record)


def test_the_record_carries_the_reasked_terms() -> None:
    record = scope_record(rs(term(), scope_reasked=["R8 email notification"]), ASK)
    assert record.reasked_terms == ["R8 email notification"]
    assert record.as_dict()["reasked_terms"] == ["R8 email notification"]


def test_recorded_requirements_before_the_feature_record_no_new_finding() -> None:
    old = term(basis=None, ask_phrase="")
    record = scope_record(rs(old), ASK)
    assert SCOPE_ASSUMED_EXCLUSION not in kinds(record)
    assert record.reasked_terms == []


def test_assumed_exclusions_from_the_stash() -> None:
    stash = scope_record(rs(term(), card(), scope_reasked=["R8 email notification"]), ASK).as_dict()
    [item] = assumed_exclusions(stash)
    assert item == {
        "requirement": "R8",
        "term": "email notification",
        "surfaces": ["ts-notification-service"],
        "ask_phrase": "one message",
        "reason": "the order-changed email route exists with no callers",
        "reasked": True,
    }
    assert assumed_exclusions(None) == [] and assumed_exclusions({"terms": "x"}) == []


def test_the_page_lists_each_assumed_exclusion_for_the_architect() -> None:
    page = assumed_exclusions_page(assumed_exclusions(scope_record(rs(term()), ASK).as_dict()))
    assert page.startswith("# Assumed exclusions")
    for needle in (
        "R8",
        "email notification",
        "ts-notification-service",
        "one message",
        "kept",
        "reversed",
    ):
        assert needle in page


def test_the_page_is_written_only_when_there_is_an_assumed_exclusion() -> None:
    with_one = [path for path, _ in shared_pages(rs(term()))]
    without = [path for path, _ in shared_pages(rs(card()))]
    assert ASSUMED_EXCLUSIONS_PAGE in with_one
    assert ASSUMED_EXCLUSIONS_PAGE not in without


def test_the_handoff_note_names_the_page_only_when_written(tmp_path: Any) -> None:
    from tests.unit.test_task_gate import _ledger

    led, _ = _ledger(tmp_path)
    assert ASSUMED_EXCLUSIONS_PAGE in str(architect_payload(rs(term()), led))
    assert ASSUMED_EXCLUSIONS_PAGE not in str(architect_payload(rs(card()), led))

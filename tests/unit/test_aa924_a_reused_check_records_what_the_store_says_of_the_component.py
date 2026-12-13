"""What the store says of a cited component is on the lookup's record.

The evidence round reads a cited component's **name or route** against the outcome the ask
phrases. The lookup's own answer carries, per hit, a type, a name, a file, a signature, a
docstring and a summary; none of them changes the verdict.

Each check of a component the store holds carries `described` - what the store's own answer says
of it, bounded - so a run's record holds the texts a rule could be replayed on. No call is added
for it, and nothing the Architect reads holds it.

Synthetic names only.
"""

from __future__ import annotations

import json
from typing import Any

from autonomous_agent.nodes import scope_evidence
from autonomous_agent.nodes.scope_evidence import (
    OUTCOME_UNSERVED,
    OUTSIDE_SURFACE,
    SUPPORTED,
    StoreLookup,
    check_reused,
    reused_lookup_event,
)

ROUTE = "ledger-service@main::route:GET:/api/v1/ledger/entry/{entryId}"
METHOD = "ledger-service@main::ledger.service.EntryService.refundEntry#2:ab12cd"
ELSEWHERE = "audit-service@main::audit.Reader.read"

STASH = {
    "terms": [
        {
            "term": "entries",
            "resolution": "in_scope",
            "ask_phrase": "entries are refunded when the batch is withdrawn",
            "evidence": ["ledger-service"],
        },
        {"term": "batch", "resolution": "in_scope", "ask_phrase": "", "evidence": []},
    ]
}


def _hit(component: str, **fields: Any) -> dict[str, Any]:
    stem = component.split("#", 1)[0]
    return {
        "id": stem,
        "type": "route" if "::route:" in stem else "method",
        "name": stem.split("::", 1)[1],
        "qualified_name": stem.split("::", 1)[1],
        "file_path": "src/main/java/ledger/controller/EntryController.java",
        "start_line": 41,
        "signature": None,
        "docstring": None,
        "summary": None,
        "space_id": stem.split("::", 1)[0],
        **fields,
    }


class Store:
    """A `search_code` caller over a fixed set of hits, answering as the store does (JSON)."""

    def __init__(self, *hits: dict[str, Any], wrap: bool = True) -> None:
        self.hits = list(hits)
        self.wrap = wrap
        self.queries: list[str] = []

    def __call__(self, query: str) -> str:
        self.queries.append(query)
        return json.dumps({"results": self.hits} if self.wrap else self.hits)


def test_a_check_records_what_the_store_says_of_the_component_and_no_verdict_moves() -> None:
    store = Store(_hit(ROUTE))
    lookup = StoreLookup(store)
    check = check_reused(STASH, "ledger-service", "entries", f"reused: {ROUTE}", lookup)

    # The verdict is the name test's: the route's name says nothing of the outcome.
    assert check.verdict == OUTCOME_UNSERVED
    assert not check.passes
    # What the store says of it is on the record: its type, name and file - it holds no more.
    assert check.described.startswith("route ")
    assert "/api/v1/ledger/entry/{entryId}" in check.described
    assert "EntryController.java:41" in check.described
    assert check.as_dict()["described"] == check.described
    # No call beyond the one the lookup already made.
    assert lookup.calls == 1 and len(store.queries) == 1

    event = reused_lookup_event("architect_design", [check], lookup)
    assert event["checks"][0]["described"] == check.described
    assert event["calls"] == 1


def test_a_signature_a_docstring_and_a_summary_are_recorded_bounded() -> None:
    long = "Marks the entry refunded and releases the hold. " * 40
    store = Store(
        _hit(METHOD, signature="Entry refundEntry(String entryId, Headers h)", summary=long),
        wrap=False,
    )
    lookup = StoreLookup(store)
    check = check_reused(STASH, "ledger-service", "entries", f"reused: {METHOD}", lookup)

    assert check.verdict == SUPPORTED  # by its name
    assert "signature: Entry refundEntry(String entryId, Headers h)" in check.described
    assert "summary: Marks the entry refunded" in check.described
    assert len(check.described) <= scope_evidence.DESCRIBED_CHARS + 40  # the cut's own note
    assert lookup.described(METHOD) == check.described


def test_a_description_does_not_open_what_the_name_test_refuses() -> None:
    # A summary that names the outcome changes no verdict.
    store = Store(_hit(ROUTE, summary="Returns the entry; refunded entries are included."))
    check = check_reused(STASH, "ledger-service", "entries", f"reused: {ROUTE}", StoreLookup(store))
    assert check.verdict == OUTCOME_UNSERVED
    assert "refunded entries" in check.described


def test_nothing_is_recorded_where_nothing_was_fetched() -> None:
    # A citation outside the surface makes no call; a component the store does not hold has no hit.
    outside = check_reused(
        STASH, "ledger-service", "entries", f"reused: {ELSEWHERE}", StoreLookup(Store())
    )
    assert outside.verdict == OUTSIDE_SURFACE
    assert outside.described == "" and "described" not in outside.as_dict()

    absent = check_reused(
        STASH, "ledger-service", "entries", f"reused: {ROUTE}", StoreLookup(Store())
    )
    assert absent.described == "" and "described" not in absent.as_dict()

    unstored = check_reused(STASH, "ledger-service", "entries", f"reused: {ROUTE}", None)
    assert unstored.described == ""


def test_an_answer_that_is_not_the_stores_json_gives_the_line_that_carries_the_id() -> None:
    stem = ROUTE.split("#", 1)[0]

    def caller(query: str) -> str:
        return f"components: 2\n{stem}  route  src/EntryController.java:41\nother@main::x.Y  class"

    lookup = StoreLookup(caller)
    assert lookup.holds(ROUTE) is True
    assert lookup.described(ROUTE) == f"{stem} route src/EntryController.java:41"
    # A lookup double without the method records nothing and raises nothing.
    assert scope_evidence.described_by(object(), ROUTE) == ""

"""An `emits` entry that is prose is not looked up.

The identifier rule runs before the consumers lookup, for `emits` entries and `push` integration
points alike: one token, a dotted name, a `kind:name`, `METHOD /path` or a name with a short gloss
is searched; several words, or a name under a gloss longer than itself, is counted in
`emits_not_identifiers` and never searched.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import BlastRadius, Design, IntegrationPoint, UserStory
from autonomous_agent.grounding.consumers import (
    CONSUMERS_PHASE,
    EMITS_NOT_IDENTIFIERS,
    REACH_CONSUMER_UNADDRESSED,
    emits_findings,
    emitted_identifiers,
    is_prose,
    prose_entries,
    search_caller_for,
    search_term,
)
from autonomous_agent.ledger import new_run, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY
from tests.unit.test_aa651_lookup_space_ids import _Client, _members_root, _tools
from tests.unit.test_design_gate import GUIDANCE


@pytest.mark.parametrize(
    "entry",
    [
        # Sentences.
        "seat dispatch through the existing helper",
        "queue seed `kindName` (on conflict ignore)",
        "Broker topic-notify-event, action order-return",
        "POST /orders via Requests.postCustom(url, body, headers)",
        "POST /orders, PUT /orders/{id} at Config.SOURCE_URL",
        "Mailer.send as used by the notifier",
        "orders, orderLines inserts",
        "MockRequests test double",
        "ExecutorConfig.async() executor for the payout mail",
        # A name under a gloss longer than the name.
        "CreditStore (store the credit is saved through)",
        "event:paid (emitted on the returns topic)",
    ],
)
def test_prose_is_prose(entry: str) -> None:
    assert is_prose(entry) is True


@pytest.mark.parametrize(
    ("entry", "term"),
    [
        ("refund_requested", "refund_requested"),
        ("com.example.shared.OrderView", "com.example.shared.OrderView"),
        ("OrderView.refundState", "OrderView.refundState"),
        ("event:payment.returned", "payment.returned"),
        ("POST /orders/{id}/refund", "POST /orders/{id}/refund"),
        ("POST:/orders/{id}/refund", "POST:/orders/{id}/refund"),
        ("Registry::lookup", "Registry::lookup"),
        (
            "billing.SecurityConfig.configure(HttpSecurity)",
            "billing.SecurityConfig.configure(HttpSecurity)",
        ),
        # A signature is one name: its spaced argument list is not searched.
        ("MailService.sendEmail(Mail mail, String template)", "MailService.sendEmail"),
        # A gloss no longer than the name is a gloss.
        ("com.example.shared.OrderView (shared DTO)", "com.example.shared.OrderView"),
        ("GET /api/v1/consigns/order/{id} (the lookup)", "GET /api/v1/consigns/order/{id}"),
    ],
)
def test_an_identifier_is_searched_by_its_name(entry: str, term: str) -> None:
    assert is_prose(entry) is False
    assert search_term(entry) == term


def _story(**fields: Any) -> UserStory:
    base: dict[str, Any] = {
        "id": "S-1",
        "requirement_ids": ["R1"],
        "title": "t",
        "description": "d",
        "test_plan": ["one"],
        "measurable_done": "done",
        "writes_under": ["alpha-service/src/"],
    }
    return UserStory(**{**base, **fields})


def _design(*stories: UserStory) -> Design:
    return Design(
        markdown="# d",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="purely additive"),
    )


PUSH_PROSE = "seat dispatch through the existing helper"
PUSH_GLOSS = "CreditStore (store the credit is saved through)"
LONG = "Broker topic-notify-event, action mail-notifier, messageDetails.action sendReturnEmail now"


def _prose_design() -> Design:
    points = [
        IntegrationPoint(service="beta-reports", api=api, direction="push", evidence="e")
        for api in (PUSH_PROSE, PUSH_GLOSS, "POST /orders/{id}/refund", "Mailer.send")
    ]
    return _design(
        _story(
            emits=["paid_event", "orders, orderLines inserts", LONG, "OrderView.refundState"],
            integration_points=points,
        )
    )


def test_only_identifiers_are_emitted_for_the_lookup() -> None:
    assert len(LONG) > 80
    design = _prose_design()
    assert emitted_identifiers(design) == [
        ("paid_event", "S-1"),
        ("OrderView.refundState", "S-1"),
        ("POST /orders/{id}/refund", "S-1"),
        ("Mailer.send", "S-1"),
    ]
    # Counted once each: the short sentence, the oversize one, the two prose `push` apis.
    assert prose_entries(design) == [
        ("orders, orderLines inserts", "S-1"),
        (LONG, "S-1"),
        (PUSH_PROSE, "S-1"),
        (PUSH_GLOSS, "S-1"),
    ]
    assert any(
        f.startswith(f"{EMITS_NOT_IDENTIFIERS}: S-1 has 4 entries") for f in emits_findings(design)
    )
    # A `pull` point is nobody's emission, prose or not.
    pull = _design(
        _story(
            integration_points=[
                IntegrationPoint(service="x", api=PUSH_PROSE, direction="pull", evidence="e")
            ]
        )
    )
    assert prose_entries(pull) == [] and emitted_identifiers(pull) == []


def test_the_gate_searches_no_prose_and_reports_no_consumer_for_it(tmp_path: Path) -> None:
    settings = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_RUNS_DIR": str(tmp_path / "runs")})
    led = new_run(settings, "r1")
    led["requirement_ids"] = ["R1"]
    led[REQUIREMENTS_KEY] = [{"id": "R1", "statement": "s", "acceptance_criteria": ["R1.1 so"]}]
    led["workspace"] = str(_members_root(tmp_path / "trial"))
    client = _Client()
    gate = build_design_gate(
        led, search_caller=search_caller_for(_tools(client)), settings=settings
    )
    asyncio.run(gate.invoke_async(_prose_design().model_dump_json(), led))
    event = next(
        e
        for e in read_trace(led)
        if e["node"] == "blast_radius" and e.get("phase") == CONSUMERS_PHASE
    )
    queries = [s["query"] for s in client.searches()]
    for word in ("seat", "CreditStore", "orders,", "orders", "Broker"):
        assert word not in queries, word
    # The `push` apis are always asked; `paid_event` is spelled in the tree, so it is asked too.
    assert {"paid_event", "POST /orders/{id}/refund", "Mailer.send"} <= set(queries)
    assert set(queries) <= {
        "paid_event",
        "POST /orders/{id}/refund",
        "Mailer.send",
        "OrderView.refundState",
    }
    assert event[EMITS_NOT_IDENTIFIERS] == 4
    assert event["identifiers"] == 4
    unaddressed = [f["text"] for f in event["findings"] if f["kind"] == REACH_CONSUMER_UNADDRESSED]
    for text in unaddressed:
        for prose in (PUSH_PROSE, PUSH_GLOSS, "orders, orderLines inserts", LONG):
            assert prose not in text

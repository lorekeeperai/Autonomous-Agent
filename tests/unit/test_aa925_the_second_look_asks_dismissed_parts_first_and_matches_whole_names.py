"""The second look asks the parts the design set aside first, and a component answer matches a
whole name.

* **The order.** A part the design's `blast_radius.summary` dismissed is a needed one more
  often than the others. Within the page-first order the dismissed parts come first, then the
  identifier count, then the name. The ask's text says nothing of the dismissal: only the order
  reflects it.
* **The component rule.** `mentions` takes an identifier's leaf's words as whole words of the
  component's name (split at punctuation and camel-case humps, in order) and a route path as
  whole path segments: a short leaf does not pass a look-alike (`pay` in `Repayment`), nor a
  route path a substring (`/order` in `/orders`). A part the rule refuses stays open, a finding.

Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import BlastRadius
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.reach_reask import (
    REACH_REASK_PHASE,
    Part,
    ReachAnswer,
    asked,
    mentions,
    parts,
    ranked,
    reach_prompt,
)
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger

CONSUMERS = {
    "alpha-service": {"a.One": ["alpha-service@main::x.A"], "a.Two": [], "a.Three": []},
    "beta-service": {"a.One": [], "a.Two": []},
    "gamma-service": {"a.One": []},
    "delta-service": {"a.One": [], "a.Two": []},
    "omega-service": {"a.One": []},
}


def _order(**given: Any) -> list[str]:
    return [p.part for p in ranked(CONSUMERS, written=[], named=[], **given)]


def test_without_a_dismissal_the_order_is_the_one_it_was() -> None:
    assert _order() == [
        "alpha-service",
        "beta-service",
        "delta-service",
        "gamma-service",
        "omega-service",
    ]
    assert _order(affected=["omega-service@main"])[0] == "omega-service"
    assert not any(p.dismissed for p in ranked(CONSUMERS, written=[], named=[]))


def test_a_dismissed_part_is_asked_before_the_others_of_its_group() -> None:
    # No page: the dismissed ones first (by identifiers, then name), then the rest.
    assert _order(dismissed=["gamma-service", "delta-service"]) == [
        "delta-service",
        "gamma-service",
        "alpha-service",
        "beta-service",
        "omega-service",
    ]
    # A page comes first: the dismissal orders within the page's parts and within the rest.
    rows = ranked(
        CONSUMERS,
        written=[],
        named=[],
        affected=["omega-service@main", "beta-service@main"],
        dismissed=["omega-service", "gamma-service@main"],
    )
    assert [p.part for p in rows] == [
        "omega-service",
        "beta-service",
        "gamma-service",
        "alpha-service",
        "delta-service",
    ]
    assert [p.part for p in rows if p.dismissed] == ["omega-service", "gamma-service"]


def test_the_bound_cuts_a_part_that_was_not_dismissed_before_one_that_was() -> None:
    kept, cut = parts(CONSUMERS, written=[], named=[], dismissed=["omega-service"], cap=1)
    assert [p.part for p in kept] == ["omega-service"] and cut == 4
    assert [p.part for p in parts(CONSUMERS, written=[], named=[], cap=1)[0]] == ["alpha-service"]


class Caller:
    def __call__(self, term: str, *_: Any) -> str:
        return (
            "mail-service@main::mail.SettledListener.on#1\n"
            "audit-service@main::audit.Settled.read#1\n"
            "zeta-service@main::zeta.Settled.read#1"
        )


async def test_the_look_asks_the_dismissed_part_first_and_says_how_it_ordered(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(
        update={"emits": ["event:ledger.settled"]}
    )
    made = design(story).model_copy(
        update={"blast_radius": BlastRadius(summary="zeta-service only reads it; no change")}
    )
    agent = StubAgent([ReachAnswer()])
    await asked(agent, made, led, None, None, Caller())
    event = next(e for e in read_trace(led) if e.get("phase") == REACH_REASK_PHASE)
    assert [i["part"] for i in event["issues"]] == ["zeta-service", "audit-service", "mail-service"]
    assert [bool(i.get("dismissed")) for i in event["issues"]] == [True, False, False]
    assert event["ordered_by"] == "dismissed, identifiers"
    assert event["dismissed_asked"] == 1 and event["all_dismissed"] is False
    # The ask's text does not say which part was set aside: only the order shows it.
    prompt = reach_prompt(made, [Part("zeta-service", ("event:ledger.settled",), (), False, True)])
    assert prompt == reach_prompt(made, [Part("zeta-service", ("event:ledger.settled",), ())])
    assert "set aside" not in prompt and "dismissed" not in prompt


def test_a_leaf_is_matched_as_whole_words_of_the_name() -> None:
    assert mentions("pay-service@main::pay.PayHandler.handle#1", ["ledger.pay"])
    assert mentions("pay-service@main::pay.Handler.pay#1", ["event:ledger.Pay"])
    # A look-alike: the leaf is part of another word.
    assert not mentions("pay-service@main::loan.RepaymentHandler.handle#1", ["ledger.pay"])
    assert not mentions("pay-service@main::loan.Payments.list#1", ["ledger.pay"])
    # A leaf of several words is matched as those words, in order, side by side.
    wanted = ["ledger.model.SettledBatch"]
    assert mentions("mail-service@main::mail.SettledBatchListener.on#1", wanted)
    assert mentions("mail-service@main::mail.settled_batch.read#1", wanted)
    assert not mentions("mail-service@main::mail.BatchSettledListener.on#1", wanted)
    assert not mentions("mail-service@main::mail.SettledListener.batch#1", wanted)
    assert not mentions("mail-service@main::mail.UnsettledBatches.on#1", wanted)


def test_a_route_is_matched_by_whole_path_segments() -> None:
    wanted = ["POST /api/v1/ledger/order"]
    assert mentions("audit-service@main::route:POST:/api/v1/ledger/order", wanted)
    assert mentions("audit-service@main::route:POST:/gateway/api/v1/ledger/order/{id}", wanted)
    # `/order` is not `/orders`, and a path that only ends alike is another route.
    assert not mentions("audit-service@main::route:POST:/api/v1/ledger/orders", wanted)
    assert not mentions("audit-service@main::route:POST:/api/v2/ledger/reorder", wanted)
    # A placeholder stands for any placeholder.
    assert mentions(
        "audit-service@main::route:GET:/api/v1/ledger/{entryId}/lines",
        ["GET /api/v1/ledger/{id}/lines"],
    )
    # The leaf of a route is a name like any other: a client method named after it mentions it.
    assert mentions("audit-service@main::audit.LedgerClient.order#1", wanted)
    assert not mentions("audit-service@main::audit.LedgerClient.reorder#1", wanted)

"""The second look's component answer is read against what the part consumes, and a look whose
every candidate the role already dismissed is marked, not skipped.

The part is asked about because its code mentions identifiers the design emits (the `consumes` of
its line), so the component that "already serves the change" is one whose name or route carries
one of them: an identifier's leaf name, or its route path. A component that lies in the part and
names none leaves the part `none` - a `reach_open` finding, never a halt.

The look is made also when the design's summary dismissed every candidate: dismissed parts are
often needed ones. The event says `all_dismissed`. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import BlastRadius
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.reach_reask import (
    REACH_OPEN,
    REACH_REASK_PHASE,
    Part,
    ReachAnswer,
    ReachDecision,
    asked,
    findings,
    judge,
    mentions,
    reach_prompt,
)
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger

LISTENER = "mail-service@main::mail.SettledListener.on#1"
SENDER = "mail-service@main::mail.Sender.send#1"
ROUTE = "audit-service@main::route:POST:/api/v1/ledger/settle"
READER = "audit-service@main::audit.Reader.read#1"


class Caller:
    """A `search_code` caller: every identifier is mentioned by the two consumer parts."""

    def __call__(self, term: str, *_: Any) -> str:
        return f"{LISTENER}\n{SENDER}\n{ROUTE}\n{READER}"


def _emitting(summary: str = "purely additive") -> Any:
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(
        update={"emits": ["event:ledger.settled", "POST /api/v1/ledger/settle"]}
    )
    made = design(story)
    return made.model_copy(update={"blast_radius": BlastRadius(summary=summary)})


def _event(ledger: Any) -> dict[str, Any]:
    return next(e for e in read_trace(ledger) if e.get("phase") == REACH_REASK_PHASE)


def _decide(part: str, component: str) -> ReachDecision:
    return ReachDecision(part=part, answer="component", component=component, reason="serves it")


def test_a_component_mentions_an_identifier_by_its_leaf_or_its_route() -> None:
    consumes = ["event:ledger.settled", "POST /api/v1/ledger/settle"]
    assert mentions(LISTENER, consumes), "the leaf name, whatever its case"
    assert mentions(ROUTE, consumes), "the route path"
    assert not mentions(SENDER, consumes) and not mentions(READER, consumes)
    # The space id is not the component's name; a leaf too short to tell is no mention.
    assert not mentions("settled-service@main::x.Y.z#1", ["event:ledger.settled"])
    assert not mentions("mail-service@main::mail.Sender.on#1", ["ledger.on"])
    assert not mentions(LISTENER, [])


def test_a_component_that_names_nothing_the_part_consumes_leaves_the_part_open() -> None:
    parts = [
        Part("mail-service", ("event:ledger.settled",), (LISTENER, SENDER)),
        Part("audit-service", ("POST /api/v1/ledger/settle",), (ROUTE, READER)),
    ]
    served = judge(
        parts,
        _emitting(),
        [],
        [_decide("mail-service", LISTENER), _decide("audit-service", ROUTE)],
        None,
    )
    assert [a["answered"] for a in served] == ["component", "component"]
    assert [a["component"] for a in served] == [LISTENER, ROUTE]
    alike = judge(
        parts,
        _emitting(),
        [],
        [_decide("mail-service", SENDER), _decide("audit-service", READER)],
        None,
    )
    assert [a["answered"] for a in alike] == ["none", "none"]
    assert alike[0]["detail"] == "the component names nothing the part consumes"
    # Of several cited, the one that names an identifier is the answer.
    both = ReachDecision(
        part="mail-service", answer="component", reason=f"{SENDER} and {LISTENER} serve it"
    )
    assert judge(parts[:1], _emitting(), [], [both], None)[0]["component"] == LISTENER


async def test_the_open_part_is_a_finding_and_the_design_stands(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    answer = ReachAnswer(
        decisions=[_decide("mail-service", SENDER), _decide("audit-service", ROUTE)]
    )
    before = _emitting()
    out = await asked(StubAgent([answer]), before, led, None, None, Caller())
    event = _event(led)
    assert out == before
    assert event["resolved"] == {"by_story": 0, "by_component": 1, "not_needed": 0, "left": 1}
    assert event["open"] == ["mail-service"]
    found = findings(read_trace(led))
    assert [f.kind for f in found] == [REACH_OPEN] and "mail-service" in found[0].text


def test_the_ask_says_what_a_component_answer_is_read_against() -> None:
    prompt = reach_prompt(_emitting(), [Part("mail-service", ("event:ledger.settled",), ())])
    assert (
        "one whose name or route carries an identifier of that part's line (a component that "
        "only looks alike is a `not_needed` decision with the reason)" in prompt
    )


async def test_a_look_whose_every_part_was_dismissed_is_asked_and_marked(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    agent = StubAgent([ReachAnswer()])
    summary = "mail-service and audit-service only read the event; no change there"
    await asked(agent, _emitting(summary), led, None, None, Caller())
    event = _event(led)
    assert len(agent.calls) == 1 and event["asked"] is True, "the look is not skipped"
    assert event["all_dismissed"] is True and event["dismissed_asked"] == 2


async def test_a_look_with_a_part_the_summary_does_not_name_is_not_all_dismissed(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    await asked(
        StubAgent([ReachAnswer()]), _emitting("mail-service only"), led, None, None, Caller()
    )
    assert _event(led)["all_dismissed"] is False and _event(led)["dismissed_asked"] == 1
    # A look that names no part says `false` too: nothing was dismissed.
    led2, _ = _ledger(tmp_path / "none")

    def nothing(term: str, *_: Any) -> str:
        return ""

    await asked(StubAgent([]), _emitting(), led2, None, None, nothing)
    assert _event(led2)["asked"] is False and _event(led2)["all_dismissed"] is False

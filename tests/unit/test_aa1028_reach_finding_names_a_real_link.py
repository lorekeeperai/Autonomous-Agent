"""A `not needed` answer of the second look is a finding only when a real link ties the part
to the design.

The look asks about every candidate part as before. Of the parts answered `not needed`, the
design gate's page names the ones a component carrying an emitted identifier (its leaf as whole
words, its route path as whole segments) or a caller or callee edge ties to the design; the
parts a search hit alone named are counted in one line and listed in the event. No sentence
calls a `not needed` answer a recall loss. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.reach_reask import (
    ARCHITECT_NODE,
    REACH_NOT_NEEDED,
    REACH_OPEN,
    REACH_REASK_PHASE,
    Part,
    ReachAnswer,
    ReachDecision,
    asked,
    findings,
    link_of,
    linked,
    open_first,
    reach_prompt,
)
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger

LISTENER = "mail-service@main::mail.SettledListener.on#1"
ROUTE = "billing-service@main::route:POST:/api/v1/ledger/settle"
HANDLER = "billing-service@main::billing.LedgerSettledHandler.handle#1"
READER = "audit-service@main::audit.Reader.read#1"
UNSETTLED = "orders@main::orders.UnsettledReport.build#1"
PAGER = "pager-service@main::pager.Notifier.send#1"
CONSUMES = ["event:ledger.settled", "POST /api/v1/ledger/settle"]
SUMMARY = "reach: 2 name-only matches answered not needed"


class Caller:
    """A `search_code` caller: every identifier is mentioned by the five consumer parts."""

    def __call__(self, term: str, *_: Any) -> str:
        return f"{LISTENER}\n{HANDLER}\n{READER}\n{UNSETTLED}\n{PAGER}"


def _emitting() -> Any:
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(update={"emits": CONSUMES})
    return design(story)


def _not_needed(part: str, **more: Any) -> dict[str, Any]:
    return {"part": part, "answered": "not_needed", "reason": f"{part} only reads", **more}


def _event(*answers: dict[str, Any], issues: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": REACH_REASK_PHASE,
        "asked": True,
        "taken": True,
        "issues": issues or [],
        "answers": list(answers),
        "open": [],
    }


async def _looked(tmp_path: Path, answer: ReachAnswer) -> tuple[Any, StubAgent, Any]:
    led, _ = _ledger(tmp_path)
    agent = StubAgent([answer])
    await asked(agent, _emitting(), led, None, None, Caller())
    return led, agent, next(e for e in read_trace(led) if e.get("phase") == REACH_REASK_PHASE)


ALL_NOT_NEEDED = ReachAnswer(
    decisions=[
        ReachDecision(part=p, answer="not_needed", reason=f"{p} only reads")
        for p in ("mail-service", "billing-service", "audit-service", "orders")
    ]
)


async def test_the_second_look_asks_about_every_candidate_as_before(tmp_path: Path) -> None:
    _, agent, event = await _looked(tmp_path, ALL_NOT_NEEDED)
    every = ["audit-service", "billing-service", "mail-service", "orders", "pager-service"]
    assert [i["part"] for i in event["issues"]] == every, "name-only candidates are asked too"
    assert len(agent.calls) == 1 and agent.calls[0].output_model is ReachAnswer
    asked_parts = [
        Part(i["part"], tuple(i["consumes"]), tuple(i["components"])) for i in event["issues"]
    ]
    assert agent.calls[0].prompt == reach_prompt(_emitting(), asked_parts)
    assert event["resolved"] == {"by_story": 0, "by_component": 0, "not_needed": 4, "left": 1}
    assert event["open"] == ["pager-service"]


async def test_a_not_needed_answer_is_a_finding_only_for_a_part_an_identifier_names(
    tmp_path: Path,
) -> None:
    led, _, _ = await _looked(tmp_path, ALL_NOT_NEEDED)
    found = findings(read_trace(led))
    named = [f.text.split(" ", 1)[0] for f in found if f.kind == REACH_NOT_NEEDED]
    # The leaf as whole words of the component's name; `settled` inside `Unsettled` and a
    # component that carries no identifier are a search hit alone.
    assert named == ["billing-service", "mail-service"]
    assert not any("audit-service" in f.text or "orders" in f.text for f in found)


def test_a_caller_or_callee_edge_is_a_link_too() -> None:
    assert link_of(CONSUMES, [READER]) == "name" and link_of(CONSUMES, [UNSETTLED]) == "name"
    assert link_of(CONSUMES[1:], [ROUTE]) == "identifier", "the route path as whole segments"
    assert link_of(["POST /api/v1/ledger"], [ROUTE]) == "identifier"
    assert link_of(["POST /api/v1/ledg"], [ROUTE]) == "name"
    assert link_of(CONSUMES, [READER], edge=True) == "edge"
    assert link_of(CONSUMES, [READER, LISTENER], edge=True) == "identifier"
    assert link_of(CONSUMES, []) == "name" and link_of([], [LISTENER]) == "name"
    part = Part("audit-service", ("event:ledger.settled",), (READER,), both=True)
    rows = linked([_not_needed("audit-service"), {"part": "x", "answered": "none"}], [part])
    assert rows[0]["link"] == "edge" and rows[1] == {"part": "x", "answered": "none"}
    found = findings([_event(rows[0], issues=[part.as_dict()])])
    assert [f.kind for f in found] == [REACH_NOT_NEEDED]
    # An event that carries no mark is read from the part's issue.
    unmarked = _event(_not_needed("audit-service"), issues=[part.as_dict()])
    assert [f.kind for f in findings([unmarked])] == [REACH_NOT_NEEDED]


def test_the_link_is_read_over_every_component_the_lookup_found() -> None:
    # The event's issue quotes the first components only; the mark is made on all of them.
    part = Part("mail-service", ("event:ledger.settled",), (PAGER, READER, LISTENER))
    assert LISTENER not in part.as_dict()["components"]
    rows = linked([_not_needed("mail-service")], [part])
    assert rows[0]["link"] == "identifier"
    assert [f.kind for f in findings([_event(*rows, issues=[part.as_dict()])])] == [
        REACH_NOT_NEEDED
    ]


async def test_name_only_matches_are_one_summary_line_and_listed_in_the_trace(
    tmp_path: Path,
) -> None:
    led, _, event = await _looked(tmp_path, ALL_NOT_NEEDED)
    found = findings(read_trace(led))
    lines = open_first(["scope_open: a", "other: b"], found)
    assert lines.count(SUMMARY) == 1 and lines[-1] == SUMMARY
    assert not any("audit-service" in line or "orders " in line for line in lines)
    # The trace lists them: every `not needed` answer of the event says its link.
    links = {a["part"]: a.get("link") for a in event["answers"]}
    assert links == {
        "audit-service": "name",
        "billing-service": "identifier",
        "mail-service": "identifier",
        "orders": "name",
        "pager-service": None,
    }
    # No name-only match, no line.
    linked_only = _event(_not_needed("mail-service", link="identifier"))
    assert [f.kind for f in findings([linked_only])] == [REACH_NOT_NEEDED]


def test_an_older_event_without_marks_is_read_from_its_issues() -> None:
    issues = [
        {"part": "mail-service", "consumes": CONSUMES, "components": [LISTENER]},
        {"part": "audit-service", "consumes": CONSUMES, "components": [READER]},
        # An event cut to its budget holds no components: it cannot say, the finding stays.
        {"part": "orders", "consumes": CONSUMES[:1], "consumes_of": 2},
    ]
    event = _event(*(_not_needed(i["part"]) for i in issues), issues=issues)
    found = findings([event])
    assert [f.text.split(" ", 1)[0] for f in found if f.kind == REACH_NOT_NEEDED] == [
        "mail-service",
        "orders",
    ]
    assert found[-1].kind == "reach" and found[-1].text.startswith("1 name-only matches")
    # A record of an unexpected shape costs nothing.
    odd = _event(_not_needed("mail-service"), issues=[{"part": "mail-service", "components": 3}])
    assert [f.kind for f in findings([odd])] == [REACH_NOT_NEEDED]


def test_a_not_needed_finding_is_the_design_roles_decision_not_a_recall_loss() -> None:
    found = findings([_event(_not_needed("mail-service", link="identifier"))])
    assert found[0].text.endswith("— the design role's decision; read it beside recall")
    assert "mail-service only reads" in found[0].text
    assert not any("recall loss" in f.text for f in found)


def test_reach_open_findings_are_unchanged() -> None:
    issues = [{"part": "pager-service", "consumes": ["ledger.settled"], "components": [PAGER]}]
    event = {**_event(issues=issues), "answers": [{"part": "pager-service", "answered": "none"}]}
    event["open"] = ["pager-service"]
    found = findings([event])
    text = (
        "pager-service mentions ledger.settled and no story writes it; asked once after the "
        "design was finished, it got no story, component or reason — read it beside recall: "
        "give a story a path in it if the ask needs it changed"
    )
    assert [(f.kind, f.text) for f in found] == [(REACH_OPEN, text)]
    failed = findings([{**event, "taken": False, "answers": []}])
    assert [f.kind for f in failed] == [REACH_OPEN] and "and the ask failed" in failed[0].text
    assert open_first(["scope_open: a", "other: b"], found)[1].startswith("reach_open: pager-")

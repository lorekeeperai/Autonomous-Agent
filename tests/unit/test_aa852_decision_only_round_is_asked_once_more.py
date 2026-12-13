"""A scope re-ask round settled by stated decisions and no story is asked once more, and what stays
open is named first.

After a round that resolved every in-scope surface it named by a `scope_decisions` entry and none
by a story, the Architect is asked once more, in the sketch's conversation, per surface: a story
that writes it, or the id of the existing component that already delivers what the ask says
there. The round is recorded (`scope_reask`, `round: 3`, `kind: evidence`, the `resolved` split,
one answer per surface); a surface still without a story and without a component id is `open`:
one `scope_open` finding per surface, first in the delivery findings and in the first lines of
`status.md`. Never a halt. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_WITHOUT_STORY,
    EVIDENCE_KIND,
    EVIDENCE_PROMPT_MAX_CHARS,
    EVIDENCE_ROUND,
    SCOPE_EVIDENCE_ISSUES_MAX,
    EvidenceIssue,
    evidence_prompt,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from autonomous_agent.nodes.terminal import open_scope_block
from tests.unit.test_consumers import _ledger as _gate_ledger
from tests.unit.test_design_gate import _state
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

MAIL = "mail-service@main::mail.Sender.send"
#: `slot-service` and `mail-service` are in scope beside the surface the stories write.
STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is given back"},
    {**_term("message", "in_scope", MAIL), "ask_phrase": "staff get a message"},
)
KEPT = ScopeDecision(term="seat", decision="kept", reason="the ask says 'seats stay as they are'")
KEPT_BY_ID = ScopeDecision(
    term="seat", decision="kept", reason=f"the seat is given back by {SLOT} as it is today"
)
REUSED = ScopeDecision(
    term="message", decision="reused", reason=f"the sender already mails it - {MAIL}"
)


def _sketch(*, writes: list[str], decisions: list[ScopeDecision] | None = None) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [skeleton("S1").model_copy(update={"writes_under": writes})],
            "scope_decisions": decisions or [],
        }
    )


def _rounds(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


FIRST = _sketch(writes=["ledger-service/src/"])
DECIDED = _sketch(writes=["ledger-service/src/"], decisions=[KEPT, REUSED])


async def _author(tmp_path: Path, *answers: DesignSketch, fails_on: int | None = None) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent([FIRST, DECIDED, *answers, _story_details("S1")], fails_on=fails_on)
    made = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    return led, agent, made


async def test_a_decision_only_round_is_asked_once_more_per_surface(tmp_path: Path) -> None:
    written = _sketch(writes=["ledger-service/src/", "slot-service/src/"], decisions=[REUSED])
    led, agent, _ = await _author(tmp_path, written)
    assert [c.output_model for c in agent.calls[:3]] == [DesignSketch] * 3
    # What stays without a story is asked for one once more, in its own fresh call.
    assert len(agent.calls) == 5, "the sketch, the re-ask, ONE more ask, the follow-up, the detail"
    prompt = str(agent.calls[2].prompt)
    # The surface settled by a bare decision is named with what the ask needs there ...
    assert "slot-service" in prompt and "the seat is given back" in prompt
    # ... and the one whose decision already cites a component is not asked again.
    assert "mail-service" not in prompt
    assert "`writes_under`" in prompt and "component" in prompt and "asked once" in prompt
    first, extra = _rounds(led)
    assert first["resolved"] == {"by_story": 0, "by_decision": 2, "left": 0}
    assert extra["round"] == EVIDENCE_ROUND == 3 and extra["kind"] == EVIDENCE_KIND
    assert extra["issues"] == [
        {"kind": DECIDED_WITHOUT_STORY, "surface": "slot-service", "term": "seat"}
    ]
    assert extra["taken"] is True and extra["left"] == [] and extra["open"] == []
    assert extra["resolved"] == {
        "by_story": 1,
        "by_decision": 0,
        "left": 0,
        # Neither settled nor left - their own keys.
        "not_needed": 0,
        "not_asked": 0,
    }
    assert [(a["surface"], a["answered"]) for a in extra["answers"]] == [("slot-service", "story")]


async def test_a_component_id_is_the_other_accepted_answer(tmp_path: Path) -> None:
    cited = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    led, _, made = await _author(tmp_path, cited)
    extra = _rounds(led)[-1]
    [answer] = extra["answers"]
    assert answer["answered"] == "component" and answer["component"] == SLOT
    assert extra["open"] == [] and extra["resolved"]["by_decision"] == 1
    assert [d.reason for d in made.scope_decisions if d.term == "seat"] == [KEPT_BY_ID.reason]


async def test_a_surface_still_without_either_is_open_and_nothing_is_asked_again(
    tmp_path: Path,
) -> None:
    led, agent, _ = await _author(tmp_path, DECIDED)
    assert len(agent.calls) == 5, "one extra scope ask at most, then the follow-up (AA-886)"
    extra = _rounds(led)[-1]
    assert extra["open"] == ["slot-service"]
    assert [i["surface"] for i in extra["left"]] == ["slot-service"]
    assert extra["resolved"] == {
        "by_story": 0,
        "by_decision": 0,
        "left": 1,
        "not_needed": 0,
        "not_asked": 0,
    }
    assert extra["answers"][0]["answered"] == "none"


async def test_a_failed_extra_ask_keeps_the_sketch_and_records_the_surface_open(
    tmp_path: Path,
) -> None:
    led, _, made = await _author(tmp_path, fails_on=3)
    extra = _rounds(led)[-1]
    assert extra["round"] == EVIDENCE_ROUND and extra["taken"] is False
    assert "Bedrock said no" in extra["error"] and extra["open"] == ["slot-service"]
    assert sorted(d.decision for d in made.scope_decisions) == ["kept", "reused"]


async def test_a_round_a_story_answered_is_not_asked_again(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    written = _sketch(
        writes=["ledger-service/src/", "slot-service/src/", "mail-service/src/"], decisions=[]
    )
    agent = StubAgent([FIRST, written, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(agent.calls) == 3 and [e["round"] for e in _rounds(led)] == [1]


def test_the_extra_ask_stays_short_and_says_what_is_cut() -> None:
    issues = [
        EvidenceIssue(DECIDED_WITHOUT_STORY, f"surface-{n}", "seat", "the seat is given back " * 9)
        for n in range(SCOPE_EVIDENCE_ISSUES_MAX + 2)
    ]
    prompt = evidence_prompt(issues)
    # More surfaces and what answers one - the bound is the module's.
    assert len(prompt) <= EVIDENCE_PROMPT_MAX_CHARS and "(+2 more)" in prompt
    assert "surface-0" in prompt and f"surface-{SCOPE_EVIDENCE_ISSUES_MAX}" not in prompt


# --- the gate, the delivery page and the status page ----------------------------------------------


def _evidence_round(open_: list[str]) -> dict[str, Any]:
    issue = {"kind": DECIDED_WITHOUT_STORY, "surface": "slot-service", "term": "seat"}
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": EVIDENCE_ROUND,
        "kind": EVIDENCE_KIND,
        "issues": [issue],
        "taken": True,
        "left": [issue] if open_ else [],
        "resolved": {"by_story": 0, "by_decision": 0 if open_ else 1, "left": len(open_)},
        "answers": [
            {
                "surface": "slot-service",
                "term": "seat",
                "answered": "none" if open_ else "component",
                "detail": "decided `kept`, its reason cites no component id",
            }
        ],
        "open": open_,
    }


def _decided_design() -> Any:
    return design(
        _story("S1", writes=["ledger-service/src/"]),
        decisions=[KEPT.model_dump(), REUSED.model_dump()],
    )


async def test_an_open_surface_is_the_first_finding_and_never_a_halt(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    append_trace(led, _evidence_round(["slot-service"]))
    result = await build_design_gate(led).invoke_async(_decided_design().model_dump_json(), led)
    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    stashed = led[left_out.LEFT_OUT_KEY]
    assert stashed[0]["kind"] == left_out.SCOPE_OPEN
    assert stashed[0]["text"].startswith("slot-service ")
    assert "the seat is given back" in stashed[0]["text"], "what the ask needed there"
    assert led[DELIVERY_KEY]["findings"][0].startswith(f"{left_out.SCOPE_OPEN}: slot-service ")
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.SCOPE_OPEN] == 1
    unwritten = next(e for e in read_trace(led) if e.get("phase") == "unwritten")
    assert unwritten["evidence_open"] == ["slot-service"]


async def test_a_surface_the_extra_ask_settled_is_not_open(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    append_trace(led, _evidence_round([]))
    await build_design_gate(led).invoke_async(_decided_design().model_dump_json(), led)
    assert [f for f in led[left_out.LEFT_OUT_KEY] if f["kind"] == left_out.SCOPE_OPEN] == []


def test_the_status_page_names_each_open_surface_in_its_first_lines() -> None:
    findings = left_out.scope_open(
        STASH, _decided_design(), [_evidence_round(["slot-service"])], None
    )
    block = open_scope_block({left_out.LEFT_OUT_KEY: [f.as_dict() for f in findings]})
    lines = block.splitlines()
    assert lines[0].startswith("**Open in-scope surfaces:** 1")
    assert lines[1].startswith("- slot-service ") and "the seat is given back" in lines[1]
    assert open_scope_block({left_out.LEFT_OUT_KEY: []}) == "" and open_scope_block({}) == ""


def test_an_undecided_surface_is_open_without_any_round() -> None:
    undecided = design(_story("S1", writes=["ledger-service/src/"]))
    findings = left_out.scope_open(STASH, undecided, [], None)
    assert [f.text.split(" ")[0] for f in findings] == ["mail-service", "slot-service"]
    assert "no decision names" in findings[0].text
    # Total on shapes it does not know.
    assert left_out.scope_open(None, undecided, [None, {"phase": SCOPE_REASK_PHASE}], None) == []


def test_the_dump_reads_the_extra_round_beside_the_other_two() -> None:
    from autonomous_agent.harness.flow_facts import NO_EVIDENCE_ROUND, _scope

    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    old = _scope([gate])
    assert old is not None and old["design_evidence"] == {"not_applicable": NO_EVIDENCE_ROUND}
    counted = {
        "node": "design_gate",
        "phase": left_out.PHASE,
        "counts": {left_out.SCOPE_OPEN: 1},
        "findings": [],
    }
    assert (_scope([gate, counted]) or {})["design_evidence"] is None, "checked, no round"
    scope = _scope([gate, _evidence_round(["slot-service"]), counted])
    assert scope is not None
    facts = scope["design_evidence"]
    assert facts["round"] == EVIDENCE_ROUND and facts["open"] == ["slot-service"]
    assert facts["resolved"] == {"by_story": 0, "by_decision": 0, "left": 1}
    assert facts["answers"] == [{"surface": "slot-service", "answered": "none"}]

"""Each scope re-ask round says how its issues ended, and a round settled only by words is a finding.

Each `scope_reask` event carries `resolved` - `by_story` (a story writes the surface in the
answer), `by_decision` (a stated `scope_decisions` entry and still no story), `left` - and the
design gate reports a taken round with `by_story 0` and `by_decision n` as `scope_kept_unwritten`,
naming the count. No new model call; a finding, never a halt. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.base import payload_of
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_gate import build_design_gate, design_ready
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE, UNWRITTEN_UNDECIDED
from autonomous_agent.nodes.segments import ARCHITECT_NODE, DESIGN_SEGMENTS, author_in_segments
from tests.unit.test_aa640_scope_second_refusal import KEPT, REUSED, STASH, _reasks, _sketch
from tests.unit.test_design_gate import _ledger as _gate_ledger
from tests.unit.test_design_gate import _state, design, story
from tests.unit.test_segments import StubAgent, _story_details
from tests.unit.test_task_gate import _ledger


def _issue(surface: str) -> dict[str, str]:
    return {"kind": UNWRITTEN_UNDECIDED, "surface": surface, "term": "t"}


def _round(
    n: int, issues: int, resolved: dict[str, int] | None, taken: bool = True
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": n,
        "issues": [_issue(f"s{i}") for i in range(issues)],
        "taken": taken,
        "left": [],
    }
    if resolved is not None:
        event["resolved"] = resolved
    return event


async def test_a_round_that_only_states_surfaces_kept_reads_by_decision(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT, REUSED])
    # A round settled by decisions alone is asked about once more (the bare
    # `kept`; `round: 3`), so the stub answers a fourth sketch - the same one.
    agent = StubAgent([same, same, decided, decided, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    # Plus the one follow-up ask for the surface left without a story.
    assert len(agent.calls) == 6, "two re-ask turns, the extra ask, the follow-up, the detail"
    first, second, extra = _reasks(led)
    assert extra["round"] == 3 and [i["surface"] for i in extra["issues"]] == ["slot-service"]
    # Round 1 was taken with every issue left; round 2 settled both by a stated decision.
    assert first["resolved"] == {"by_story": 0, "by_decision": 0, "left": 2}
    assert second["resolved"] == {"by_story": 0, "by_decision": 2, "left": 0}
    findings = left_out.scope_kept_unwritten(read_trace(led))
    assert [f.kind for f in findings] == [left_out.SCOPE_KEPT_UNWRITTEN]
    assert "round 2" in findings[0].text and "2 of 2" in findings[0].text


async def test_a_round_that_adds_stories_is_not_a_finding(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    first = _sketch(writes=["ledger-service/src/"])
    written = _sketch(writes=["ledger-service/src/", "mail-service/src/", "slot-service/src/"])
    agent = StubAgent([first, written, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    (only,) = _reasks(led)
    assert only["resolved"] == {"by_story": 2, "by_decision": 0, "left": 0}
    assert left_out.scope_kept_unwritten(read_trace(led)) == []


def test_only_a_taken_round_with_no_story_and_a_decision_is_a_finding() -> None:
    kinds = lambda *events: [f.kind for f in left_out.scope_kept_unwritten(events)]
    kept = {"by_story": 0, "by_decision": 3, "left": 1}
    assert kinds(_round(1, 4, kept)) == [left_out.SCOPE_KEPT_UNWRITTEN]
    assert "3 of 4" in left_out.scope_kept_unwritten([_round(1, 4, kept)])[0].text
    assert kinds(_round(1, 4, {"by_story": 1, "by_decision": 3, "left": 0})) == []
    assert kinds(_round(1, 4, {"by_story": 0, "by_decision": 0, "left": 4})) == []
    assert kinds(_round(1, 4, kept, taken=False)) == []
    # An event without the split says nothing.
    assert kinds(_round(1, 4, None)) == []


async def test_the_gate_reports_it_and_does_not_refuse(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    append_trace(led, _round(2, 6, {"by_story": 0, "by_decision": 6, "left": 0}))
    result = await build_design_gate(led).invoke_async(design(story("S-1")).model_dump_json(), led)
    assert design_ready(_state(payload_of(result.results["design_gate"])), invocation_state={})
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.SCOPE_KEPT_UNWRITTEN] == 1
    assert [f for f in led[DELIVERY_KEY]["findings"] if f.startswith(left_out.SCOPE_KEPT_UNWRITTEN)]


def test_the_dump_carries_the_split() -> None:
    from autonomous_agent.harness.flow_facts import _scope

    events = [
        {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []},
        _round(1, 6, {"by_story": 0, "by_decision": 0, "left": 6}),
        _round(2, 6, {"by_story": 0, "by_decision": 6, "left": 0}),
    ]
    scope = _scope(events)
    assert scope is not None
    assert scope["design_reask"]["resolved"] == {"by_story": 0, "by_decision": 0, "left": 6}
    assert scope["design_refusal"]["resolved"] == {"by_story": 0, "by_decision": 6, "left": 0}
    # An event without the split carries no such key.
    old = _scope([events[0], _round(1, 6, None)])
    assert old is not None and "resolved" not in old["design_reask"]

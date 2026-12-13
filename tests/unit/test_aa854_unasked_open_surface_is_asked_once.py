"""An in-scope surface no story writes, no decision names and no round asked about is asked about
once.

Two ways lead there. A sketch's round can end without having quoted the surface - the re-ask
failed at the provider, or the ask's bound cut it: the surface joins the one extra ask as
`unwritten_unasked`. And an Architect that runs in its own container reads the scope record the
rounds read because the record travels with the ledger stash. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent import agent_protocol
from autonomous_agent.agent_main import local_ledger
from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.scope import (
    SCOPE_KEY,
    SCOPE_REASK_ISSUES_MAX,
    SCOPE_REASK_PHASE,
    UNWRITTEN_PHASE,
    UNWRITTEN_UNDECIDED,
)
from autonomous_agent.nodes.scope_evidence import UNWRITTEN_UNASKED, evidence_issues
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from tests.unit.test_consumers import _ledger as _gate_ledger
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("seat", "in_scope", SLOT), "ask_phrase": "the seat is given back"},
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


OPEN = _sketch(writes=["ledger-service/src/"])


async def test_a_surface_the_failed_reask_never_put_is_asked_about_once(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    written = _sketch(writes=["ledger-service/src/", "slot-service/src/"])
    # The re-ask (call 2) fails at the provider: the first sketch is kept and nothing was asked.
    agent = StubAgent([OPEN, written, _story_details("S1")], fails_on=2)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(agent.calls) == 4, "the sketch, the failed re-ask, ONE more ask, the detail call"
    prompt = str(agent.calls[2].prompt)
    assert "slot-service" in prompt and "the seat is given back" in prompt
    assert "not asked before" in prompt
    failed, extra = _rounds(led)
    assert failed["taken"] is False
    assert extra["round"] == 3 and extra["taken"] is True
    assert extra["issues"] == [
        {"kind": UNWRITTEN_UNASKED, "surface": "slot-service", "term": "seat"}
    ]
    assert extra["answers"][0]["answered"] == "story" and extra["open"] == []


async def test_a_surface_a_round_put_and_left_is_not_asked_a_third_time(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent([OPEN, OPEN, OPEN, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    # Not a third scope round - the one follow-up ask, in its own call and phase.
    assert len(agent.calls) == 5 and [e["round"] for e in _rounds(led)] == [1, 2]


def test_a_surface_past_the_reasks_bound_was_not_asked() -> None:
    # Only the surfaces a taken round quoted count as asked: one the bound cut is asked here.
    assert SCOPE_REASK_ISSUES_MAX == 4
    issues = evidence_issues(STASH, [["ledger-service/src/"]], [], named=["slot-service"])
    assert [i.kind for i in issues] == [UNWRITTEN_UNASKED]
    assert evidence_issues(STASH, [["ledger-service/src/"]], [], quoted=["slot-service"]) == []


# --- a contained Architect reads the scope record --------------------------------------------------


def test_the_scope_record_travels_to_a_contained_role(tmp_path: Path) -> None:
    assert SCOPE_KEY in agent_protocol.LEDGER_STASH_KEYS
    carried = agent_protocol.ledger_subset({"run_id": "r", SCOPE_KEY: STASH, "run_dir": "/x"})
    assert carried[SCOPE_KEY] == STASH
    inside = local_ledger(tmp_path / "agent", carried)
    assert inside[SCOPE_KEY] == STASH, "the sketch's scope rounds read this key"
    assert SCOPE_KEY not in local_ledger(tmp_path / "other", {"run_id": "r"})


async def test_the_gate_reads_a_contained_round_from_the_trace(tmp_path: Path) -> None:
    # The ledger flag of a round is set where the Architect ran; the gate reads the round's event.
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    append_trace(
        led,
        {
            "node": ARCHITECT_NODE,
            "phase": SCOPE_REASK_PHASE,
            "round": 1,
            "issues": [{"kind": UNWRITTEN_UNDECIDED, "surface": "slot-service", "term": "seat"}],
            "taken": True,
            "left": [],
        },
    )
    d = design(
        _story("S1", writes=["ledger-service/src/"]),
        decisions=[{"term": "seat", "decision": "kept", "reason": "the ask keeps seats"}],
    )
    await build_design_gate(led).invoke_async(d.model_dump_json(), led)
    event = next(e for e in read_trace(led) if e.get("phase") == UNWRITTEN_PHASE)
    assert event["reasked"] is True

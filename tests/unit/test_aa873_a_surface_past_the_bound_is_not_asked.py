"""A surface the extra scope ask could not name for its bound is reported `not asked`, never
`open`.

The one extra ask names at most `SCOPE_EVIDENCE_ISSUES_MAX` surfaces. The event lists the ones
past the bound under `not_asked` with the kind each would have had, they are neither in `issues`
nor in `open`, and the design gate reports each as `scope_not_asked` ("not asked for the bound")
directly after the `scope_open` and `scope_not_needed` findings. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out, scope_evidence
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    DECIDED_UNASKED,
    EVIDENCE_KIND,
    EVIDENCE_ROUND,
    SCOPE_EVIDENCE_ISSUES_MAX,
    EvidenceIssue,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from tests.unit.test_scope_reads_writes import LEDGER, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

#: Ten in-scope surfaces beside the one the story writes: two more than the ask's bound.
EXTRA = SCOPE_EVIDENCE_ISSUES_MAX + 2
NAMES = [f"unit{n:02d}-service" for n in range(EXTRA)]
TERMS = [f"thing{n:02d}" for n in range(EXTRA)]
STASH = stash(
    _term("account", "in_scope", LEDGER),
    *[
        {
            **_term(term, "in_scope", f"{name}@main::route:POST:/api/v1/{term}"),
            "ask_phrase": f"the {term} is settled again",
        }
        for name, term in zip(NAMES, TERMS, strict=True)
    ],
)


def _sketch() -> DesignSketch:
    # Every surface is kept by a stated decision the first sketch made: no round asks, the extra
    # ask does (`decided_unasked`).
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [
                skeleton("S1").model_copy(update={"writes_under": ["ledger-service/src/"]})
            ],
            "scope_decisions": [
                ScopeDecision(term=term, decision="kept", reason="it stays as it is")  # type: ignore[arg-type]
                for term in TERMS
            ],
        }
    )


def _rounds(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


async def test_surfaces_past_the_bound_are_not_asked_and_not_open(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent([_sketch(), _sketch(), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    [extra] = _rounds(led)
    named, cut = NAMES[:SCOPE_EVIDENCE_ISSUES_MAX], NAMES[SCOPE_EVIDENCE_ISSUES_MAX:]
    assert [i["surface"] for i in extra["issues"]] == named
    assert extra["not_asked"] == [
        {"kind": DECIDED_UNASKED, "surface": surface, "term": term}
        for surface, term in zip(cut, TERMS[SCOPE_EVIDENCE_ISSUES_MAX:], strict=True)
    ]
    assert extra["open"] == named, "the answer changed nothing: the ASKED ones are open"
    assert [a["surface"] for a in extra["answers"]] == named
    assert not set(cut) & {i["surface"] for i in extra["left"]}
    assert extra["resolved"] == {
        "by_story": 0,
        "by_decision": 0,
        "left": SCOPE_EVIDENCE_ISSUES_MAX,
        "not_needed": 0,
        "not_asked": 2,
    }
    prompt = str(agent.calls[1].prompt)
    assert cut[0] not in prompt and "(+2 more" in prompt


async def test_an_ask_within_its_bound_records_none_not_asked(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = stash(*STASH["terms"][:3])
    agent = StubAgent([_sketch(), _sketch(), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    [extra] = _rounds(led)
    assert extra["not_asked"] == [] and extra["resolved"]["not_asked"] == 0
    assert len(extra["issues"]) == 2 == len(extra["open"])


def test_the_bound_splits_the_issues() -> None:
    issues = [EvidenceIssue(DECIDED_UNASKED, name, "t") for name in NAMES]
    asked, cut = scope_evidence.within_bound(issues)
    assert asked == issues[:SCOPE_EVIDENCE_ISSUES_MAX] and cut == issues[SCOPE_EVIDENCE_ISSUES_MAX:]
    assert scope_evidence.within_bound(issues[:3]) == (issues[:3], [])


# --- the findings ---------------------------------------------------------------------------------


def _event(open_: list[str], not_asked: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": EVIDENCE_ROUND,
        "kind": EVIDENCE_KIND,
        "issues": [{"kind": DECIDED_UNASKED, "surface": s, "term": "t"} for s in open_],
        "taken": True,
        "left": [],
        "resolved": {"by_story": 0, "by_decision": 0, "left": len(open_)},
        "answers": [{"surface": s, "term": "t", "answered": "none"} for s in open_],
        "open": open_,
        "not_needed": [],
        "not_asked": not_asked,
    }


CUT = [
    {"kind": DECIDED_UNASKED, "surface": NAMES[8], "term": TERMS[8]},
    # Neither written nor decided in the finished design: the gate's own reading calls it open.
    {"kind": "unwritten_unasked", "surface": NAMES[9], "term": TERMS[9]},
]


def _design() -> Any:
    return design(
        _story("S1", writes=["ledger-service/src/"]),
        decisions=[
            {"term": term, "decision": "kept", "reason": "it stays as it is"} for term in TERMS[:9]
        ],
    )


def test_a_surface_past_the_bound_reads_not_asked_in_the_findings() -> None:
    event = _event(NAMES[:1], CUT)
    found = left_out.scope_not_asked(STASH, _design(), [event], None)
    assert [f.kind for f in found] == [left_out.SCOPE_NOT_ASKED] * 2 == ["scope_not_asked"] * 2
    assert found[0].text.startswith(f"{NAMES[8]} ") and found[1].text.startswith(f"{NAMES[9]} ")
    assert all("not asked for the bound" in f.text for f in found)
    assert DECIDED_UNASKED in found[0].text and f"the {TERMS[8]} is settled again" in found[0].text
    assert left_out.SCOPE_NOT_ASKED in left_out.KINDS
    assert left_out.SCOPE_NOT_ASKED in left_out.SCOPE_LEFT_OUT_KINDS
    # One a story of the finished design writes is no finding.
    wrote = design(_story("S1", writes=["ledger-service/src/", f"{NAMES[8]}/src/"]))
    assert [
        f.text.split(" ", 1)[0] for f in left_out.scope_not_asked(STASH, wrote, [event], None)
    ] == [NAMES[9]]


def test_not_asked_is_reported_once_after_open_and_not_needed() -> None:
    event = _event(NAMES[:1], CUT)
    found = left_out.left_out_findings({}, _design(), [event], [NAMES[9]], stash=STASH)
    by_kind: dict[str, list[str]] = {}
    for f in found:
        by_kind.setdefault(f.kind, []).append(f.text.split(" ", 1)[0])
    # The undecided one past the bound is `not asked`, not `open` and not `scope_open_unasked`.
    assert by_kind[left_out.SCOPE_OPEN] == [NAMES[0]]
    assert by_kind[left_out.SCOPE_NOT_ASKED] == [NAMES[8], NAMES[9]]
    assert left_out.SCOPE_OPEN_UNASKED not in by_kind
    assert [f.kind for f in found][:3] == [
        left_out.SCOPE_OPEN,
        left_out.SCOPE_NOT_ASKED,
        left_out.SCOPE_NOT_ASKED,
    ]
    sentences = left_out.open_first(["layering: x"], found)
    assert [s.split(":", 1)[0] for s in sentences[:4]] == [
        "scope_open",
        "scope_not_asked",
        "scope_not_asked",
        "layering",
    ]


def test_the_status_page_and_the_dump_carry_them() -> None:
    from autonomous_agent.harness.flow_facts import _scope
    from autonomous_agent.nodes.terminal import open_scope_block

    event = _event([], CUT)
    found = left_out.scope_not_asked(STASH, _design(), [event], None)
    block = open_scope_block({left_out.LEFT_OUT_KEY: [f.as_dict() for f in found]})
    assert block.startswith("**Not asked for the ask's bound:** 2")
    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    facts = (_scope([gate, event]) or {})["design_evidence"]
    assert facts["not_asked"] == CUT
    old = {k: v for k, v in event.items() if k != "not_asked"}
    assert "not_applicable" in (_scope([gate, old]) or {})["design_evidence"]["not_asked"]

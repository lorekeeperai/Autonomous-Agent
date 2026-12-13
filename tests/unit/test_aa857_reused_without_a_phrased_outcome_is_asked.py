"""A `reused` decision whose term phrases no outcome is asked about, not passed.

When the cited component lies in the surface and the store holds it, **and the ask phrases no
outcome to look for** - the term's own words are all the ask says - the store lookup of the
decision reads `outcome_unstated` and joins the one extra ask: state what the cited component
already does for the ask there and cite the component whose name or route shows it, or write a
story. On the answer a component of the surface is taken when the reason was restated; the same
decision repeated is no answer and the surface is open. `supported` is for a component that
serves an outcome the ask phrases. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import (
    REUSED_LOOKUP_PHASE,
    REUSED_UNSUPPORTED,
    SUPPORTED,
    StoreLookup,
    check_reused,
    outcome_words,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
)
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_consumers import _ledger as _gate_ledger
from tests.unit.test_scope_reads_writes import LEDGER, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

#: `parcel-service` is in scope. The ask's words for `parcel owners` are the term's own and another
#: term's: nothing of an outcome is left. For `parcels` the ask says what happens: they are refunded.
LISTER = "parcel-service@main::route:GET:/api/v1/parcels/{date}"
REFUNDER = "parcel-service@main::route:POST:/api/v1/parcels/{id}/refund"
UNSTATED = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("parcel owners", "in_scope", LISTER), "ask_phrase": "its parcel owners are told"},
    {**_term("told", "in_scope", LEDGER), "ask_phrase": "are told"},
)
PHRASED = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("parcels", "in_scope", LISTER), "ask_phrase": "parcels are refunded"},
)


def _reused(term: str, reason: str) -> ScopeDecision:
    return ScopeDecision(term=term, decision="reused", reason=reason)


FIRST_REASON = f"owners are listed through {LISTER}, which already returns them"


def test_a_term_with_no_phrased_outcome_is_not_supported() -> None:
    assert outcome_words(UNSTATED, "parcel owners") == []
    check = check_reused(
        UNSTATED, "parcel-service", "parcel owners", FIRST_REASON, StoreLookup(Store(LISTER))
    )
    assert check.verdict == "outcome_unstated" and not check.passes
    assert check.component == LISTER, "the component the store holds is still named"
    assert "no outcome" in check.detail and "parcel owners" in check.detail


def test_a_component_that_serves_a_phrased_outcome_is_still_supported() -> None:
    check = check_reused(
        PHRASED, "parcel-service", "parcels", f"done by {REFUNDER}", StoreLookup(Store(REFUNDER))
    )
    assert check.verdict == SUPPORTED and check.passes and check.component == REFUNDER


# --- the sketch ----------------------------------------------------------------------------------


def _sketch(*, writes: list[str], decisions: list[ScopeDecision] | None = None) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [skeleton("S1").model_copy(update={"writes_under": writes})],
            "scope_decisions": decisions or [],
        }
    )


def _events(ledger: Any, phase: str) -> list[dict[str, Any]]:
    return [
        e for e in read_trace(ledger) if e.get("node") == ARCHITECT_NODE and e.get("phase") == phase
    ]


async def _author(tmp_path: Path, *sketches: DesignSketch) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = UNSTATED
    agent = StubAgent([*sketches, _story_details("S1")])
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=Store(LISTER, REFUNDER)
    )
    return led, agent


FIRST = _sketch(writes=["ledger-service/src/"], decisions=[_reused("parcel owners", FIRST_REASON)])


async def test_the_decision_is_in_the_extra_ask_with_what_is_asked_of_it(tmp_path: Path) -> None:
    written = _sketch(writes=["ledger-service/src/", "parcel-service/src/"])
    led, agent = await _author(tmp_path, FIRST, written)
    assert len(agent.calls) == 3, "the sketch, ONE more ask, the detail call"
    prompt = str(agent.calls[1].prompt)
    assert "parcel-service" in prompt and "[outcome unstated]" in prompt
    assert "what the cited component already does" in prompt and "repeated" in prompt
    [looked] = _events(led, REUSED_LOOKUP_PHASE)
    assert [(c["surface"], c["verdict"]) for c in looked["checks"]] == [
        ("parcel-service", "outcome_unstated")
    ]
    [extra] = _events(led, SCOPE_REASK_PHASE)
    assert extra["round"] == 3
    assert extra["issues"] == [
        {
            "kind": REUSED_UNSUPPORTED,
            "surface": "parcel-service",
            "term": "parcel owners",
            "verdict": "outcome_unstated",
        }
    ]
    assert extra["answers"][0]["answered"] == "story" and extra["open"] == []


async def test_the_same_decision_repeated_leaves_the_surface_open(tmp_path: Path) -> None:
    led, _ = await _author(tmp_path, FIRST, FIRST)
    [extra] = _events(led, SCOPE_REASK_PHASE)
    assert extra["open"] == ["parcel-service"]
    [answer] = extra["answers"]
    assert answer["answered"] == "none" and "repeated" in answer["detail"]


async def test_a_restated_reason_citing_a_component_of_the_surface_is_taken(
    tmp_path: Path,
) -> None:
    restated = _sketch(
        writes=["ledger-service/src/"],
        decisions=[
            _reused(
                "parcel owners",
                f"the owners of a day's parcels are already returned by {LISTER}; the notice "
                "reads them there and nothing in the surface changes",
            )
        ],
    )
    led, _ = await _author(tmp_path, FIRST, restated)
    [extra] = _events(led, SCOPE_REASK_PHASE)
    [answer] = extra["answers"]
    assert answer["answered"] == "component" and answer["component"] == LISTER
    assert answer["verdict"] == "outcome_unstated", "the record says no outcome was there to test"
    assert extra["open"] == []


# --- the gate and the dump ------------------------------------------------------------------------


async def test_the_gate_reports_such_a_decision_open_on_a_design_no_sketch_checked(
    tmp_path: Path,
) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = UNSTATED
    d = design(
        _story("S1", writes=["ledger-service/src/"]),
        decisions=[_reused("parcel owners", FIRST_REASON).model_dump()],
    )
    await build_design_gate(led, search_caller=Store(LISTER)).invoke_async(d.model_dump_json(), led)
    event = next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )
    assert event["counts"][left_out.SCOPE_OPEN] == 1
    assert led[left_out.LEFT_OUT_KEY][0]["text"].startswith("parcel-service ")


def test_the_dump_counts_the_verdict_and_names_the_surface_asked_again() -> None:
    from autonomous_agent.harness.flow_facts import _scope

    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    looked = {
        "node": ARCHITECT_NODE,
        "phase": REUSED_LOOKUP_PHASE,
        "lookup": "store",
        "calls": 1,
        "lookup_s": 0.2,
        "checks": [
            {"term": "parcel owners", "surface": "parcel-service", "verdict": "outcome_unstated"}
        ],
    }
    facts = (_scope([gate, looked]) or {})["reused_lookup"]
    assert facts["verdicts"] == {"outcome_unstated": 1}
    assert facts["asked_again"] == ["parcel-service"]

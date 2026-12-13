"""A `reused` scope decision is looked up in the store.

The cited component is resolved with the store's search caller. The decision passes only when the
component **lies in the surface** it is about, **the store holds it**, and **its name or route
mentions a word of the outcome** the ask names there (the term's `ask_phrase` without the scope
terms' own words). One that fails is asked again once, with the lookup's result, in the one extra
ask; still unsupported, the surface is `open`. Without a store the decision stands and a finding
says the lookup was not possible. Synthetic names only.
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
    DECIDED_WITHOUT_STORY,
    EVIDENCE_PROMPT_MAX_CHARS,
    NO_CITATION,
    NOT_FOUND,
    NOT_LOOKED_UP,
    OUTCOME_UNSERVED,
    OUTSIDE_SURFACE,
    REUSED_LOOKUP_PHASE,
    REUSED_UNSUPPORTED,
    SCOPE_EVIDENCE_ISSUES_MAX,
    SUPPORTED,
    EvidenceIssue,
    StoreLookup,
    check_reused,
    evidence_prompt,
    lookup_query,
    outcome_words,
)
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

#: `parcel-service` is in scope: the ask wants parcels refunded. It holds a reader and a refunder.
READER = "parcel-service@main::parcel.repository.ParcelRepository.findByOrderId#1:b2ef23"
REFUNDER = "parcel-service@main::route:POST:/api/v1/parcels/{id}/refund"
ELSEWHERE = "price-service@main::price.PriceTable.refundRate#1"
UNKNOWN = "parcel-service@main::parcel.service.ParcelRefunds.refund#2"
STASH = stash(
    _term("account", "in_scope", LEDGER),
    {**_term("parcels", "in_scope", READER), "ask_phrase": "parcels are refunded"},
)


class Store:
    """A `search_code` caller over a fixed set of ids: a query answers the ids whose text holds it."""

    accepts_space_ids = False

    def __init__(self, *held: str, fails: bool = False) -> None:
        self.held = list(held)
        self.fails = fails
        self.queries: list[str] = []

    def __call__(self, query: str) -> str:
        self.queries.append(query)
        if self.fails:
            return "error: TimeoutError: no answer"
        return "\n".join(f"- {i}" for i in self.held if query.lower() in i.lower())


def _reused(*cited: str) -> ScopeDecision:
    return ScopeDecision(
        term="parcels",
        decision="reused",
        reason="the existing route already does this: " + ", ".join(cited),
    )


def _check(store: Store | None, *cited: str) -> Any:
    lookup = StoreLookup(store) if store is not None else None
    return check_reused(STASH, "parcel-service", "parcels", _reused(*cited).reason, lookup)


def test_the_outcome_is_the_asks_words_without_the_terms() -> None:
    assert outcome_words(STASH, "parcels") == ["refunded"]
    # A term the ask does not phrase names no outcome; nothing can be asked of a name then.
    assert outcome_words(STASH, "account") == []


def test_a_component_that_exists_in_the_surface_and_names_the_outcome_passes() -> None:
    check = _check(Store(REFUNDER, READER), REFUNDER)
    assert check.verdict == SUPPORTED and check.component == REFUNDER


def test_a_citation_the_store_does_not_hold_fails() -> None:
    check = _check(Store(READER), UNKNOWN)
    assert check.verdict == NOT_FOUND and UNKNOWN in check.detail
    assert "store" in check.detail


def test_a_component_that_does_not_name_the_outcome_fails() -> None:
    check = _check(Store(READER), READER)
    assert check.verdict == OUTCOME_UNSERVED
    assert "refunded" in check.detail and "findByOrderId" in check.detail


def test_a_component_of_another_surface_fails_without_a_store_call() -> None:
    store = Store(ELSEWHERE)
    check = _check(store, ELSEWHERE)
    assert check.verdict == OUTSIDE_SURFACE and "price-service" in check.detail
    assert store.queries == []


def test_no_citation_and_no_store_are_told_apart() -> None:
    assert _check(Store(READER)).verdict == NO_CITATION
    assert _check(None, READER).verdict == NOT_LOOKED_UP
    assert _check(Store(fails=True), READER).verdict == NOT_LOOKED_UP


def test_the_query_is_the_components_name_or_its_route() -> None:
    assert lookup_query(READER) == "findByOrderId"
    assert lookup_query(REFUNDER) == "/api/v1/parcels/{id}/refund"
    assert lookup_query("a@main::x.y.Go#1") == "y Go", "a short leaf is searched with its owner"


def test_the_lookup_is_bounded_and_asks_an_id_once() -> None:
    store = Store(READER)
    lookup = StoreLookup(store, max_calls=1)
    assert lookup.holds(READER) is True and lookup.holds(READER) is True
    assert lookup.holds(UNKNOWN) is None, "past the bound nothing is looked up"
    assert lookup.calls == 1 and store.queries == ["findByOrderId"]


# --- the sketch: asked again once, with the lookup's result ---------------------------------------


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


async def _author(tmp_path: Path, store: Store | None, *sketches: DesignSketch) -> Any:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent([*sketches, _story_details("S1")])
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=store
    )
    return led, agent


async def test_an_unsupported_reused_decision_is_asked_again_with_the_lookups_result(
    tmp_path: Path,
) -> None:
    # The first sketch already states `reused` with a component id: no earlier round fires.
    first = _sketch(writes=["ledger-service/src/"], decisions=[_reused(READER)])
    written = _sketch(writes=["ledger-service/src/", "parcel-service/src/"])
    led, agent = await _author(tmp_path, Store(READER), first, written)
    assert len(agent.calls) == 3, "the sketch, ONE more ask, the detail call"
    prompt = str(agent.calls[1].prompt)
    assert "parcel-service" in prompt and "findByOrderId" in prompt and "refunded" in prompt
    [extra] = _events(led, SCOPE_REASK_PHASE)
    assert extra["round"] == 3 and extra["issues"][0]["kind"] == REUSED_UNSUPPORTED
    assert extra["answers"][0]["answered"] == "story" and extra["open"] == []
    [looked] = _events(led, REUSED_LOOKUP_PHASE)
    assert looked["lookup"] == "store" and looked["calls"] == 1
    assert [(c["surface"], c["verdict"]) for c in looked["checks"]] == [
        ("parcel-service", OUTCOME_UNSERVED)
    ]


async def test_a_supported_reused_decision_is_not_asked_again(tmp_path: Path) -> None:
    first = _sketch(writes=["ledger-service/src/"], decisions=[_reused(REFUNDER)])
    led, agent = await _author(tmp_path, Store(REFUNDER), first)
    assert len(agent.calls) == 2 and _events(led, SCOPE_REASK_PHASE) == []
    assert _events(led, REUSED_LOOKUP_PHASE)[0]["checks"][0]["verdict"] == SUPPORTED


async def test_still_unsupported_after_the_ask_the_surface_is_open(tmp_path: Path) -> None:
    first = _sketch(writes=["ledger-service/src/"], decisions=[_reused(UNKNOWN)])
    led, agent = await _author(tmp_path, Store(READER), first, first)
    assert len(agent.calls) == 4  # + the follow-up ask for the surface left open
    [extra] = _events(led, SCOPE_REASK_PHASE)
    assert extra["open"] == ["parcel-service"] and extra["answers"][0]["answered"] == "none"
    assert "store" in extra["answers"][0]["detail"]


async def test_without_a_store_the_decision_stands_and_the_record_says_so(tmp_path: Path) -> None:
    first = _sketch(writes=["ledger-service/src/"], decisions=[_reused(READER)])
    led, agent = await _author(tmp_path, None, first)
    # No scope round asks - and the citation no store could check is put to the role
    # once, for a story or an explicit `left_open`.
    assert len(agent.calls) == 3, "no scope round; the follow-up ask; the detail call"
    [looked] = _events(led, REUSED_LOOKUP_PHASE)
    assert looked["lookup"] == "not possible" and looked["checks"][0]["verdict"] == NOT_LOOKED_UP


async def test_both_kinds_share_the_one_extra_ask(tmp_path: Path) -> None:
    # `slot-service` is settled by a bare `kept` in the re-ask; `parcel-service` by a
    # `reused` decision the store does not bear out: one more call names both.
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = stash(*STASH["terms"], _term("seat", "in_scope", SLOT))
    kept = ScopeDecision(term="seat", decision="kept", reason="the ask keeps seats")
    first = _sketch(writes=["ledger-service/src/"], decisions=[_reused(READER)])
    second = _sketch(writes=["ledger-service/src/"], decisions=[_reused(READER), kept])
    agent = StubAgent([first, second, second, _story_details("S1")])
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=Store(READER)
    )
    assert len(agent.calls) == 5, "the sketch, the re-ask, ONE extra ask, the follow-up, the detail"
    extra = _events(led, SCOPE_REASK_PHASE)[-1]
    assert [(i["surface"], i["kind"]) for i in extra["issues"]] == [
        ("parcel-service", REUSED_UNSUPPORTED),
        ("slot-service", DECIDED_WITHOUT_STORY),
    ]
    assert extra["open"] == ["parcel-service", "slot-service"]


def test_the_ask_stays_within_its_bound_with_every_lookup_result() -> None:
    issues = [
        EvidenceIssue(REUSED_UNSUPPORTED, f"surface-{n}", "parcels", "x " * 60, "y " * 200)
        for n in range(SCOPE_EVIDENCE_ISSUES_MAX)
    ]
    # The bound is the module's.
    assert len(evidence_prompt(issues)) <= EVIDENCE_PROMPT_MAX_CHARS, "quotes are cut by characters"


# --- the gate ------------------------------------------------------------------------------------


def _design(*cited: str) -> Any:
    return design(
        _story("S1", writes=["ledger-service/src/"]),
        decisions=[_reused(*cited).model_dump()],
    )


def _left_out(led: Any) -> dict[str, Any]:
    return next(
        e for e in read_trace(led) if e["node"] == "design_gate" and e["phase"] == left_out.PHASE
    )


async def test_the_gate_looks_up_a_design_no_sketch_checked(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    store = Store(READER)
    await build_design_gate(led, search_caller=store).invoke_async(
        _design(READER).model_dump_json(), led
    )
    event = _left_out(led)
    assert event["counts"][left_out.SCOPE_OPEN] == 1
    assert event["counts"][left_out.REUSED_NOT_LOOKED_UP] == 0
    first = led[left_out.LEFT_OUT_KEY][0]
    assert first["kind"] == left_out.SCOPE_OPEN and first["text"].startswith("parcel-service ")
    assert "parcels are refunded" in first["text"] and "findByOrderId" in first["text"]
    looked = next(e for e in read_trace(led) if e.get("phase") == REUSED_LOOKUP_PHASE)
    assert looked["node"] == "design_gate" and looked["lookup"] == "store"


async def test_without_a_caller_the_gate_says_the_lookup_was_not_possible(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    await build_design_gate(led).invoke_async(_design(READER).model_dump_json(), led)
    event = _left_out(led)
    assert event["counts"][left_out.SCOPE_OPEN] == 0, "treated as before"
    assert event["counts"][left_out.REUSED_NOT_LOOKED_UP] == 1
    [finding] = [f for f in event["findings"] if f["kind"] == left_out.REUSED_NOT_LOOKED_UP]
    assert "'parcels'" in finding["text"] and "not possible" in finding["text"]
    assert left_out.REUSED_NOT_LOOKED_UP in left_out.SCOPE_LEFT_OUT_KINDS


async def test_a_sketch_that_was_checked_is_not_looked_up_again_at_the_gate(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    from autonomous_agent.ledger import append_trace

    append_trace(
        led,
        {
            "node": ARCHITECT_NODE,
            "phase": REUSED_LOOKUP_PHASE,
            "lookup": "store",
            "calls": 1,
            "checks": [{"term": "parcels", "surface": "parcel-service", "verdict": SUPPORTED}],
        },
    )
    store = Store(READER)
    await build_design_gate(led, search_caller=store).invoke_async(
        _design(READER).model_dump_json(), led
    )
    assert "findByOrderId" not in store.queries, "the sketch's lookup is the record"
    assert _left_out(led)["counts"][left_out.SCOPE_OPEN] == 0


async def test_the_gate_looks_up_what_a_sketch_without_a_store_could_not(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    from autonomous_agent.ledger import append_trace

    append_trace(
        led,
        {
            "node": ARCHITECT_NODE,
            "phase": REUSED_LOOKUP_PHASE,
            "lookup": "not possible",
            "calls": 0,
            "checks": [{"term": "parcels", "surface": "parcel-service", "verdict": NOT_LOOKED_UP}],
        },
    )
    await build_design_gate(led, search_caller=Store(READER)).invoke_async(
        _design(READER).model_dump_json(), led
    )
    event = _left_out(led)
    assert event["counts"][left_out.SCOPE_OPEN] == 1
    assert event["counts"][left_out.REUSED_NOT_LOOKED_UP] == 0, "the gate's lookup is the last"


def test_the_dump_reads_the_lookup() -> None:
    from autonomous_agent.harness.flow_facts import NO_REUSED_LOOKUP, _scope

    gate = {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []}
    assert (_scope([gate]) or {})["reused_lookup"] == {"not_applicable": NO_REUSED_LOOKUP}
    looked = {
        "node": ARCHITECT_NODE,
        "phase": REUSED_LOOKUP_PHASE,
        "lookup": "store",
        "calls": 2,
        "lookup_s": 1.5,
        "checks": [
            {"term": "parcels", "surface": "parcel-service", "verdict": OUTCOME_UNSERVED},
            {"term": "food", "surface": "food-service", "verdict": SUPPORTED},
        ],
    }
    facts = (_scope([gate, looked]) or {})["reused_lookup"]
    assert facts["lookup"] == "store" and facts["calls"] == 2 and facts["checks"] == 2
    assert facts["verdicts"] == {OUTCOME_UNSERVED: 1, SUPPORTED: 1}
    assert facts["asked_again"] == ["parcel-service"]

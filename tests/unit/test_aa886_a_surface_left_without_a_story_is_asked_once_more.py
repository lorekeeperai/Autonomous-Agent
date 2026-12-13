"""A surface the scope rounds leave without a story is put to the design role once more, before
the detail calls.

It is asked for a surface the extra scope ask left open, answered `not needed`, could not name
for its bound or settled by a citation no store could check. One more call per design at most
(`nodes/scope_followup.py`), in a fresh conversation, answered with the additions only
(`segments.ScopeFollowup`): a story skeleton that writes the surface, or `left_open` with a
reason - recorded as a finding. `not needed` is not offered. Stories are only added, and only in
a surface the ask named; a failure keeps the sketch; the design is never halted. One event,
`architect_design`/`scope_followup`. The answer tool is met through the real role construction.
Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import agent_main
from autonomous_agent.agent_protocol import KIND_ROLE, AgentSpec
from autonomous_agent.contracts import Design, ScopeDecision
from autonomous_agent.guardrails.hooks import GuardrailViolation
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import left_out, scope_followup
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import SCOPE_EVIDENCE_ISSUES_MAX, StoreLookup, judge
from autonomous_agent.nodes.scope_followup import (
    FOLLOWUP_MAX,
    FOLLOWUP_PHASE,
    LEFT_OPEN_SENTENCE,
    Left,
    followup_prompt,
    left_surfaces,
    merged,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    LeftOpen,
    ScopeFollowup,
    StoryDetails,
    author_in_segments,
    segment_output_models,
)
from tests.unit.test_aa853_reused_decision_is_looked_up import Store
from tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface import (
    HELD,
    INSIDE,
    OUTSIDE,
    REASONED,
    STASH,
)
from tests.unit.test_roles import Built, _build, _guardrail_of
from tests.unit.test_scope_reads_writes import LEDGER, SLOT, _story, _term, stash
from tests.unit.test_scope_reads_writes import design as _design
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger


def _sketch(decisions: list[ScopeDecision], *more: Any) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [
                skeleton("S1").model_copy(update={"writes_under": ["ledger-service/src/"]}),
                *more,
            ],
            "scope_decisions": decisions,
        }
    )


def _new(sid: str = "S2", *, writes: str = "slot-service/src/", **fields: Any) -> Any:
    return skeleton(sid, depends_on=("S1",)).model_copy(update={"writes_under": [writes], **fields})


SLOTS = ["slot-service/src/"]
#: The finished design as the gate reads it when the ask added nothing.
ONE_STORY = _design(_story("S1", writes=["ledger-service/src/"]))
LEFT = ScopeFollowup(left_open=[LeftOpen(surface="slot-service", reason="the desk does it all")])


async def _author(
    tmp_path: Path,
    followup: Any,
    *,
    first: ScopeDecision = INSIDE,
    answer: ScopeDecision = REASONED,
    details: tuple[str, ...] = ("S1",),
    fails_on: int | None = None,
) -> tuple[Any, StubAgent, Any]:
    """The sketch, the one extra scope ask (which leaves `slot-service` open), then `followup`."""
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent(
        [
            _sketch([first]),
            _sketch([answer]),
            *([] if followup is None else [followup]),
            *[_story_details(sid) for sid in details],
        ],
        fails_on=fails_on,
    )
    agent.scripts_followup = True  # the script holds the follow-up's answer, whatever its shape
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD
    )
    return led, agent, design


def _event(led: Any) -> dict[str, Any]:
    [event] = [
        e
        for e in read_trace(led)
        if e.get("node") == ARCHITECT_NODE and e["phase"] == FOLLOWUP_PHASE
    ]
    return event


# --- the round ------------------------------------------------------------------------------------


async def test_an_open_surface_is_asked_once_more_and_gets_a_story(tmp_path: Path) -> None:
    led, agent, design = await _author(
        tmp_path, ScopeFollowup(stories=[_new()]), details=("S1", "S2")
    )
    assert [c.output_model.__name__ for c in agent.calls] == [  # type: ignore[union-attr]
        "DesignSketch",
        "DesignSketch",
        "ScopeFollowup",
        "StoryDetails",
        "StoryDetails",
    ], "ONE added call, before the detail calls"
    assert isinstance(design, Design) and [s.id for s in design.stories] == ["S1", "S2"]
    # The added skeleton reaches its detail call whole, like every skeleton of the sketch.
    assert '"slot-service/src/"' in str(agent.calls[4].prompt)
    event = _event(led)
    assert event["asked"] is True and event["taken"] is True
    assert event["issues"] == [{"surface": "slot-service", "term": "seat", "state": "open"}]
    assert event["answers"] == [{"surface": "slot-service", "answered": "story", "stories": ["S2"]}]
    assert event["resolved"] == {"by_story": 1, "left_open": 0, "unanswered": 0, "not_asked": 0}
    assert event["added_stories"] == ["S2"] and event["open"] == []
    assert event["refused_stories"] == []
    # Never a dropped or merged story - the answer holds additions only.
    assert event["dropped_stories"] == [] and event["merged_stories"] == []
    assert event["stories"] == {"before": 1, "after": 2}
    # The surface has its story: it is no finding, whatever the round before recorded.
    written = _design(_story("S1", writes=["ledger-service/src/"]), _story("S2", writes=SLOTS))
    found = left_out.left_out_findings(None, written, read_trace(led), stash=STASH)
    assert [f for f in found if f.kind.startswith("scope_")] == []


async def test_the_ask_is_a_fresh_conversation_and_the_sketchs_is_put_back(
    tmp_path: Path,
) -> None:
    _, agent, _ = await _author(tmp_path, LEFT)
    ask = agent.calls[2]
    assert ask.history == [], "a fresh conversation, as a detail call has"
    prompt = str(ask.prompt)
    assert "- S1 [R1] story S1 - writes ledger-service/src/" in prompt
    assert "`slot-service` ('seat'; the ask: \"the seat is released again\")" in prompt
    assert LEFT_OPEN_SENTENCE in prompt
    # `not needed` is not offered.
    assert "`<surface>: not needed`" not in prompt
    assert "`not needed` is not an answer to this ask" in prompt
    assert "not the sketch again" in prompt
    # The first detail call starts fresh too - and the follow-up's turns are not what it resets.
    assert agent.calls[3].history == []


async def test_a_surface_left_open_stays_the_first_finding_with_the_reason(
    tmp_path: Path,
) -> None:
    led, agent, design = await _author(tmp_path, LEFT)
    assert len(agent.calls) == 4 and [s.id for s in design.stories] == ["S1"]
    event = _event(led)
    assert event["answers"] == [
        {"surface": "slot-service", "answered": "left_open", "reason": "the desk does it all"}
    ]
    assert event["resolved"] == {"by_story": 0, "left_open": 1, "unanswered": 0, "not_asked": 0}
    assert event["open"] == ["slot-service"] and event["added_stories"] == []
    found = left_out.left_out_findings(None, ONE_STORY, read_trace(led), stash=STASH)
    assert found[0].kind == "scope_open" and found[0].text.startswith("slot-service ")
    assert "asked for a story once more before the details" in found[0].text
    assert "the desk does it all" in found[0].text


async def test_a_failed_ask_keeps_the_sketch_and_never_halts(tmp_path: Path) -> None:
    led, agent, design = await _author(tmp_path, None, fails_on=3)
    assert isinstance(design, Design) and [s.id for s in design.stories] == ["S1"]
    event = _event(led)
    assert event["taken"] is False and "Bedrock said no" in event["error"]
    assert event["open"] == ["slot-service"] and event["added_stories"] == []
    assert event["resolved"]["unanswered"] == 1
    assert agent.calls[3].history == [], "the detail call is as it would have been"
    found = left_out.left_out_findings(None, ONE_STORY, read_trace(led), stash=STASH)
    assert found[0].kind == "scope_open" and "the ask failed" in found[0].text


async def test_an_answer_of_another_shape_keeps_the_sketch(tmp_path: Path) -> None:
    # The role answers with a sketch instead of the additions: not taken, nothing dropped.
    other = _sketch([REASONED]).model_copy(update={"stories": [skeleton("S9")]})
    led, _, design = await _author(tmp_path, other)
    assert [s.id for s in design.stories] == ["S1"]
    assert _event(led)["taken"] is False and "ScopeFollowup" in _event(led)["error"]


async def test_a_story_that_does_not_fit_is_refused_and_the_sketch_stands(
    tmp_path: Path,
) -> None:
    answer = ScopeFollowup(
        stories=[
            _new("S1"),  # the sketch's own id
            _new("S3", writes="yard-service/src/"),  # a surface the ask did not name
            _new("S4", requirement_ids=["R99"]),
            _new("S5", depends_on=["S77"]),
        ]
    )
    led, _, design = await _author(tmp_path, answer)
    assert [s.id for s in design.stories] == ["S1"]
    event = _event(led)
    assert event["added_stories"] == [] and event["open"] == ["slot-service"]
    assert {r["story"]: r["why"] for r in event["refused_stories"]} == {
        "S1": "the sketch already has a story with this id",
        "S3": "it writes none of the surfaces this ask named",
        "S4": "a requirement id the design does not know",
        "S5": "a dependency that names no story of the sketch",
    }
    assert event["answers"] == [{"surface": "slot-service", "answered": "none"}]


async def test_a_not_needed_answer_is_asked_once_more_too(tmp_path: Path) -> None:
    reason = (
        "slot-service: not needed - the seat is released again by the desk in S1 and the slot "
        "store derives it"
    )
    led, _, _ = await _author(
        tmp_path,
        LEFT,
        first=OUTSIDE,
        answer=ScopeDecision(term="seat", decision="kept", reason=reason),  # type: ignore[arg-type]
    )
    [extra] = [e for e in read_trace(led) if e.get("phase") == SCOPE_REASK_PHASE]
    assert extra["not_needed"] == ["slot-service"]
    event = _event(led)
    assert event["issues"] == [{"surface": "slot-service", "term": "seat", "state": "not_needed"}]


async def test_nothing_left_asks_nothing(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    written = _sketch([], _new())
    agent = StubAgent([written, _story_details("S1"), _story_details("S2")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD)
    assert len(agent.calls) == 3, "no added call"
    event = _event(led)
    assert event == {**event, "asked": False, "issues": [], "not_asked": []}
    assert "taken" not in event


# --- what is asked --------------------------------------------------------------------------------


def _standings(decisions: list[ScopeDecision], store: Store | None = HELD) -> list[Any]:
    lookup = StoreLookup(store) if store is not None else None
    return judge(STASH, [["ledger-service/src/"]], decisions, None, None, None, lookup)


def _extra(**fields: Any) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 3,
        "kind": "evidence",
        "taken": True,
        **fields,
    }


def test_the_states_a_surface_is_asked_under() -> None:
    def state(decisions: list[ScopeDecision], events: list[Any], store: Any = HELD) -> list[str]:
        return [item.state for item in left_surfaces(_standings(decisions, store), events)]

    assert state([], []) == ["undecided"]
    assert state([INSIDE], []) == ["decided"]
    assert state([INSIDE], [_extra(open=["slot-service"])]) == ["open"]
    assert state([REASONED], [_extra(not_needed=["slot-service"])]) == ["not_needed"]
    cut = [{"kind": "decided_unasked", "surface": "slot-service", "term": "seat"}]
    assert state([INSIDE], [_extra(not_asked=cut)]) == ["not_asked"]
    # A citation no store could check stands - and is asked about here.
    assert state([INSIDE], [], store=None) == ["unchecked"]


def test_a_surface_the_store_bore_out_is_not_asked_again() -> None:
    release = "slot-service@main::route:POST:/api/v1/slots/released"
    borne = ScopeDecision(term="seat", decision="reused", reason=f"done by {release}")  # type: ignore[arg-type]
    assert left_surfaces(_standings([borne], Store(release)), []) == []
    # Nor one the extra ask settled by a component of the surface, whatever a fresh reading says.
    taken = _extra(answers=[{"surface": "slot-service", "answered": "component"}])
    assert left_surfaces(_standings([INSIDE]), [taken]) == []
    unchecked = _extra(
        answers=[{"surface": "slot-service", "answered": "component", "unchecked": True}]
    )
    assert [i.state for i in left_surfaces(_standings([INSIDE], None), [unchecked])] == [
        "unchecked"
    ]


def test_only_the_events_of_the_sketch_in_hand_are_read() -> None:
    earlier = _extra(not_needed=["slot-service"])
    shape = {"node": ARCHITECT_NODE, "phase": "shape", "round": 1}
    assert scope_followup.round_events([earlier, shape]) == [shape]
    assert scope_followup.round_events([shape, earlier]) == [shape, earlier]


def test_the_bound_cuts_the_ask_and_says_those_surfaces_are_not_asked() -> None:
    many = [Left(f"part{n:02d}-service", "seat", "open", "the seat", "") for n in range(11)]
    named, cut = scope_followup.within_bound(many)
    assert len(named) == FOLLOWUP_MAX == SCOPE_EVIDENCE_ISSUES_MAX and len(cut) == 3
    prompt = followup_prompt(_sketch([]), named, len(cut))
    assert "(+3 more surfaces, not asked here" in prompt
    assert "part07-service" in prompt and "part08-service" not in prompt
    assert len(prompt) < 5000


# --- only additions, only in a named surface ------------------------------------------------------


def test_the_sketchs_own_stories_are_never_touched() -> None:
    sketch = _sketch([INSIDE])
    result, refused, writes = merged(sketch, [_new()], ["slot-service"])
    assert refused == [] and writes == {"slot-service": ["S2"]}
    assert result.stories[0] == sketch.stories[0] and [s.id for s in result.stories] == ["S1", "S2"]
    assert result.scope_decisions == sketch.scope_decisions
    assert [s.id for s in sketch.stories] == ["S1"], "the sketch handed in is not changed"
    # Nothing acceptable: the very same sketch comes back.
    same, refused, _ = merged(sketch, [_new("S1")], ["slot-service"])
    assert same is sketch and len(refused) == 1


def test_additions_that_break_the_sketch_are_all_refused() -> None:
    class Brittle(DesignSketch):
        @classmethod
        def model_validate(cls, *args: Any, **kwargs: Any) -> Any:
            raise ValueError("no")

    sketch = Brittle.model_construct(**dict(_sketch([INSIDE])))
    result, refused, writes = merged(sketch, [_new()], ["slot-service"])
    assert result is sketch and writes == {}
    assert refused == [
        {"story": "S2", "why": "the sketch with the added stories does not validate: ValueError"}
    ]


# --- the answer is the design role's own output, through the real role construction ---------------


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    return _build(tmp_path_factory.mktemp("aa886"), implement_code=True)


def test_the_answer_is_registered_for_the_design_role_only() -> None:
    assert ScopeFollowup in segment_output_models("architect_design")
    assert ScopeFollowup not in segment_output_models("developer")


def test_the_real_guard_of_the_design_role_permits_the_answer(built: Built) -> None:
    payload = {
        "stories": [],
        "left_open": [{"surface": "slot-service", "reason": "reads /etc/hosts, never writes"}],
    }
    for agent in (built.roles.architect_design, built.roles.architect_segment_factory(1)):
        guard = _guardrail_of(agent)
        guard.check_tool_name("ScopeFollowup")  # must not raise
        assert guard.check_call("ScopeFollowup", payload) == payload
        assert "ScopeFollowup" in guard.output_tools
    spec = AgentSpec(kind=KIND_ROLE, role="architect_design", label="architect_design")
    agent, _ = agent_main.build_agent_and_factory(spec, built.settings, [], built.ledger)
    _guardrail_of(agent).check_tool_name("ScopeFollowup")
    for other in (built.roles.business, built.roles.developer, built.roles.integration):
        with pytest.raises(GuardrailViolation, match="not permitted"):
            _guardrail_of(other).check_tool_name("ScopeFollowup")


def test_the_call_goes_through_the_engines_forcing_call() -> None:
    source = Path(scope_followup.__file__).read_text()
    assert "seg._call(" in source and "invoke_async" not in source
    assert StoryDetails is not ScopeFollowup


def test_an_unphrased_term_is_asked_without_a_quote() -> None:
    bare = stash(_term("account", "in_scope", LEDGER), _term("seat", "in_scope", SLOT))
    [item] = left_surfaces(judge(bare, [["ledger-service/src/"]], [], None, None, None, None), [])
    line = [ln for ln in followup_prompt(_sketch([]), [item]).splitlines() if "slot-service" in ln]
    assert line == ["- `slot-service` ('seat'): no story writes it and no decision names its term"]

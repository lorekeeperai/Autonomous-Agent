"""Every outcome of the ask has a producer.

A requirement may name, per outcome its criteria state, the system that must produce it and
whether that system can today. The requirements document and the Architect's hand-off show the
producers only when filled; a design sketch that leaves unwritten a system that cannot produce
its outcome today is asked about once, and what stays open is a standing finding of the design
gate. Nothing is asked, and nothing renders differently, when no producer is recorded.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from autonomous_agent.config import Settings
from autonomous_agent.contracts import (
    BlastRadius,
    Design,
    IntegrationPoint,
    OutcomeProducer,
    Requirement,
    RequirementSet,
    UserStory,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import design_checks
from autonomous_agent.nodes.delivery import DELIVERY_KEY
from autonomous_agent.nodes.design_checks import (
    OUTCOME_WITHOUT_PRODUCER,
    design_check_findings,
    design_checks_event,
    open_producers,
    outcome_without_producer,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.render import render_requirements
from autonomous_agent.nodes.req_gate import REQUIREMENTS_KEY, architect_payload, requirement_brief
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    PRODUCER_REASK_NODE,
    PRODUCER_REASK_PHASE,
    DesignSketch,
    StorySkeleton,
    author_in_segments,
    producer_reask_prompt,
)
from autonomous_agent.nodes.story_merge import STORY_MERGE_PHASE
from autonomous_agent.nodes.terminal import HALT_REASON_KEY
from autonomous_agent.standing import standing_findings
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_segments import StubAgent, _story_details
from tests.unit.test_task_gate import GUIDANCE, _ledger

pytestmark = pytest.mark.unit

RECORDED = (
    Path(__file__).parents[1]
    / "fixtures/recorded_run/run-sample-task-fixture/aa-runs/sample-task-x-1/requirements.json"
)
#: The rendering and the brief of the recorded set, as they were before a requirement could
#: name a producer.
RECORDED_DOCUMENT_SHA256 = "140ee233ee961ab39ddb9202729e6161b5c667cb57df052e3de6fee3eb906680"
RECORDED_BRIEF_SHA256 = "bbe7da9fe4b0155716df3a69ca765015ec558a7777c254fa28d87cfec295f3f6"

ORDERS = "orders/src/main/java/orders/"
DECLINES = {"outcome": "the card declines", "system": "billing-stub", "today": False}
RECEIPT = {"outcome": "the receipt is sent", "system": "orders", "today": True}
ASKED_LINE = (
    "the card declines must be produced by billing-stub, which cannot today, and no story "
    "writes it: add a story for it, give an existing story a path in it, or state why the ask "
    "does not need it"
)


def _requirement(*producers: dict[str, Any], rid: str = "R1") -> dict[str, Any]:
    fields: dict[str, Any] = {
        "id": rid,
        "statement": "A declined card leaves the order unpaid.",
        "input": "an order and a card",
        "logic": "the payment is attempted once",
        "measurable_output": "the order stays unpaid",
        "acceptance_criteria": ["When the card declines the order stays unpaid."],
    }
    if producers:
        fields["producers"] = list(producers)
    return fields


def _set(*producers: dict[str, Any]) -> RequirementSet:
    return RequirementSet.model_validate(
        {
            "status": "validated",
            "markdown": "## Overview\n\nOne outcome.\n",
            "requirements": [_requirement(*producers)],
            "guidance": GUIDANCE.model_dump(),
        }
    )


def _briefs(*producers: dict[str, Any]) -> list[dict[str, Any]]:
    return requirement_brief(_set(*producers))


def sk(ident: str, *writes: str, reqs: tuple[str, ...] = ("R1",)) -> StorySkeleton:
    return StorySkeleton(
        id=ident,
        title=f"story {ident}",
        requirement_ids=list(reqs),
        writes_under=list(writes),
        intent=f"build {ident}",
    )


def _sketch(*stories: StorySkeleton) -> DesignSketch:
    return DesignSketch(
        markdown="## Overview\n\nOne service.\n",
        stories=list(stories),
        guidance=GUIDANCE,
        blast_radius=BlastRadius(summary="additive", changed=[], traced=[], impacts=[]),
    )


def _story(sid: str = "S-1", **kw: Any) -> UserStory:
    fields: dict[str, Any] = {
        "id": sid,
        "requirement_ids": ["R-1"],
        "title": sid,
        "description": "Adds a read of the order list.",
        "test_plan": ["the list is returned"],
        "measurable_done": "the test passes",
    }
    return UserStory(**(fields | kw))


def _design(*stories: UserStory) -> Design:
    return design_gate_fixtures.design(*stories)


def _events(ledger: Any) -> list[dict[str, Any]]:
    return [e for e in read_trace(ledger) if e.get("phase") == PRODUCER_REASK_PHASE]


# --- the requirement --------------------------------------------------------------------------------


def test_a_requirement_names_its_producers_and_none_by_default() -> None:
    bare = Requirement.model_validate(_requirement())
    assert bare.producers == []
    assert Requirement.model_validate(_requirement() | {"producers": None}).producers == []
    filled = Requirement.model_validate(_requirement(DECLINES, RECEIPT))
    assert filled.producers == [
        OutcomeProducer(outcome="the card declines", system="billing-stub", today=False),
        OutcomeProducer(outcome="the receipt is sent", system="orders", today=True),
    ]


def test_a_recorded_requirement_set_validates_and_renders_as_before() -> None:
    recorded = RequirementSet.model_validate_json(RECORDED.read_text(encoding="utf-8"))
    assert all(r.producers == [] for r in recorded.requirements)
    document = render_requirements(recorded)
    assert hashlib.sha256(document.encode()).hexdigest() == RECORDED_DOCUMENT_SHA256
    assert "**Producers:**" not in document
    brief = json.dumps(requirement_brief(recorded), sort_keys=True)
    assert hashlib.sha256(brief.encode()).hexdigest() == RECORDED_BRIEF_SHA256


def test_the_document_shows_one_producers_line_only_when_filled() -> None:
    document = render_requirements(_set(DECLINES, RECEIPT))
    lines = [line for line in document.splitlines() if line.startswith("**Producers:**")]
    expected = (
        "**Producers:** the card declines - billing-stub (not today); "
        "the receipt is sent - orders (today)"
    )
    assert lines == [expected]
    assert "**Producers:**" not in render_requirements(_set())


def test_the_brief_carries_the_producers_only_when_filled() -> None:
    assert _briefs(DECLINES, RECEIPT)[0]["producers"] == [DECLINES, RECEIPT]
    assert "producers" not in _briefs()[0]
    json.dumps(_briefs(DECLINES))


def test_the_hand_off_note_tells_the_architect_the_producers(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    note = architect_payload(_set(DECLINES, RECEIPT), led)
    assert isinstance(note, str)
    assert "R1: the card declines - billing-stub (not today); the receipt is sent" in note
    bare = architect_payload(_set(), led)
    assert isinstance(bare, str) and "not today" not in bare and "roducer" not in bare


# --- the check --------------------------------------------------------------------------------------


def test_a_producer_that_cannot_today_and_no_story_writes_is_a_finding() -> None:
    found = outcome_without_producer([_story(writes_under=[ORDERS])], _briefs(DECLINES, RECEIPT))
    assert [f.kind for f in found] == [OUTCOME_WITHOUT_PRODUCER]
    assert found[0].text.startswith(
        "R1: the card declines must be produced by billing-stub, which cannot today, and no "
        "story writes it"
    )
    assert open_producers([sk("S-1", ORDERS)], _briefs(DECLINES)) == [
        {"requirement": "R1", "outcome": "the card declines", "system": "billing-stub"}
    ]


@pytest.mark.parametrize(
    "path",
    [
        "billing-stub/src/main/",
        "Billing-Stub/README.md",
        "scratch/billing-stub/src/",
        "./billing-stub/src/",
    ],
)
def test_a_story_writing_under_the_system_answers_it(path: str) -> None:
    assert outcome_without_producer([_story(writes_under=[ORDERS, path])], _briefs(DECLINES)) == []
    assert open_producers([sk("S-1", path)], _briefs(DECLINES)) == []


def test_an_integration_point_to_the_system_answers_it() -> None:
    point = IntegrationPoint(
        service="Billing-Stub",
        api="POST /charges",
        direction="push",
        evidence="billing-stub@main::charges.create",
    )
    story = _story(writes_under=[ORDERS], integration_points=[point])
    assert outcome_without_producer([story], _briefs(DECLINES)) == []


def test_a_system_that_can_today_is_never_a_finding() -> None:
    assert outcome_without_producer([_story(writes_under=["web/"])], _briefs(RECEIPT)) == []
    assert outcome_without_producer([_story()], _briefs()) == []


def test_the_check_is_total_over_its_inputs() -> None:
    assert outcome_without_producer(None, None) == []  # type: ignore[arg-type]
    assert outcome_without_producer([object()], ["cut", 3, {"producers": "x"}]) == []
    assert open_producers([_story()], [{"id": "R1", "producers": [{"system": "x"}, 7]}]) == []
    design = _design(_story(writes_under=[ORDERS]))
    assert design_check_findings(design) == design_check_findings(design, [])
    assert design_check_findings(design, object()) == []  # type: ignore[arg-type]


def test_the_event_counts_the_kind_only_when_it_was_found() -> None:
    design = _design(_story(writes_under=[ORDERS]))
    nothing = design_checks_event(design_check_findings(design, _briefs()))
    assert nothing["counts"] == dict.fromkeys(sorted(design_checks.KINDS), 0)
    found = design_checks_event(design_check_findings(design, _briefs(DECLINES)))
    assert found["counts"][OUTCOME_WITHOUT_PRODUCER] == 1
    assert [f["kind"] for f in found["findings"]] == [OUTCOME_WITHOUT_PRODUCER]


# --- the sketch round -------------------------------------------------------------------------------


def test_the_question_is_one_line_per_open_producer_and_removes_nothing() -> None:
    prompt = producer_reask_prompt(open_producers([sk("S-1", ORDERS)], _briefs(DECLINES)))
    assert [line for line in prompt.splitlines() if line.startswith("- ")] == [f"- {ASKED_LINE}"]
    assert "remove" not in prompt.lower() and "drop" not in prompt.lower()


async def test_a_sketch_that_leaves_a_producer_unwritten_is_asked_once(tmp_path: Path) -> None:
    first = _sketch(sk("S-1", ORDERS))
    revised = _sketch(sk("S-1", ORDERS), sk("S-2", "billing-stub/src/"))
    agent = StubAgent([first, revised, _story_details("S-1", "S-2")])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, briefs=_briefs(DECLINES, RECEIPT)
    )
    assert [s.id for s in design.stories] == ["S-1", "S-2"], "the second answer is the sketch"
    sketches = [c for c in agent.calls if c.output_model is DesignSketch]
    assert len(sketches) == 2, "one sketch call and one question, never a second"
    assert ASKED_LINE in str(sketches[1].prompt)
    assert sketches[1].history, "asked in the sketch's own conversation"
    events = _events(led)
    assert len(events) == 1
    assert events[0]["node"] == PRODUCER_REASK_NODE == "design"
    assert (events[0]["asked"], events[0]["still_open"]) == (1, 0)
    assert events[0]["kept_first"] is False


async def test_the_question_comes_before_the_story_merge(tmp_path: Path) -> None:
    chain = [sk("S-1", ORDERS), sk("S-2", ORDERS).model_copy(update={"depends_on": ["S-1"]})]
    revised = _sketch(*chain, sk("S-3", "billing-stub/src/"))
    agent = StubAgent([_sketch(*chain), revised, _story_details("S-1", "S-3")])
    led, _ = _ledger(tmp_path)
    base = Settings.from_env({"LOREKEEPER_PYTHON": "/x", "AA_CONFIG": "/no-such/project.toml"})
    design = await author_in_segments(
        agent,
        DESIGN_SEGMENTS,
        "the brief",
        size=4,
        ledger=led,
        settings=dataclasses.replace(base, merge_module_chain_max=3),
        briefs=_briefs(DECLINES),
    )
    assert [s.id for s in design.stories] == ["S-1", "S-3"], "merged after the answer was taken"
    phases = [e.get("phase") for e in read_trace(led)]
    assert phases.index(PRODUCER_REASK_PHASE) < phases.index(STORY_MERGE_PHASE)
    assert not [p for p in phases[phases.index(PRODUCER_REASK_PHASE) :] if p == "scope_reask"]


async def test_the_second_answer_is_accepted_whatever_it_leaves_open(tmp_path: Path) -> None:
    first = _sketch(sk("S-1", ORDERS))
    agent = StubAgent([first, first, _story_details("S-1")])
    led, _ = _ledger(tmp_path)
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, briefs=_briefs(DECLINES)
    )
    assert len([c for c in agent.calls if c.output_model is DesignSketch]) == 2
    assert [(e["asked"], e["still_open"]) for e in _events(led)] == [(1, 1)]


@pytest.mark.parametrize(
    "revised",
    [
        _sketch(sk("S-2", "billing-stub/src/")),
        _sketch(sk("S-1", ORDERS, reqs=("R1",)), sk("S-2", "billing-stub/src/")),
    ],
    ids=["a story is gone", "a requirement id is gone"],
)
async def test_an_answer_that_drops_a_story_or_a_requirement_keeps_the_first_sketch(
    tmp_path: Path, revised: DesignSketch
) -> None:
    first = _sketch(sk("S-1", ORDERS, reqs=("R1", "R2")))
    agent = StubAgent([first, revised, _story_details("S-1")])
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, briefs=_briefs(DECLINES)
    )
    assert [s.id for s in design.stories] == ["S-1"]
    events = _events(led)
    assert [e["kept_first"] for e in events] == [True]
    assert (events[0]["asked"], events[0]["still_open"]) == (1, 1)


async def test_a_question_that_fails_keeps_the_first_sketch(tmp_path: Path) -> None:
    agent = StubAgent([_sketch(sk("S-1", ORDERS)), _story_details("S-1")], fails_on=2)
    agent.answers.insert(1, None)
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, briefs=_briefs(DECLINES)
    )
    assert [s.id for s in design.stories] == ["S-1"]
    events = _events(led)
    assert [(e["asked"], e["still_open"], e["kept_first"]) for e in events] == [(1, 1, True)]
    assert "Bedrock said no" in events[0]["error"]


@pytest.mark.parametrize("producers", [(), (RECEIPT,)], ids=["none recorded", "all can today"])
async def test_nothing_is_asked_without_an_open_producer(
    tmp_path: Path, producers: tuple[dict[str, Any], ...]
) -> None:
    agent = StubAgent([_sketch(sk("S-1", ORDERS)), _story_details("S-1")])
    led, _ = _ledger(tmp_path)
    await author_in_segments(
        agent, DESIGN_SEGMENTS, "the brief", size=4, ledger=led, briefs=_briefs(*producers)
    )
    assert len([c for c in agent.calls if c.output_model is DesignSketch]) == 1
    assert _events(led) == []


# --- the design gate --------------------------------------------------------------------------------


async def test_the_gate_raises_the_finding_for_what_is_still_open(tmp_path: Path) -> None:
    led = design_gate_fixtures._ledger(tmp_path)
    led[REQUIREMENTS_KEY] = [
        {
            "id": "R-1",
            "statement": "A declined card leaves the order unpaid.",
            "acceptance_criteria": ["When the card declines the order stays unpaid."],
            "producers": [DECLINES, RECEIPT],
        }
    ]

    await build_design_gate(led).invoke_async(_design(_story()).model_dump_json(), led)

    assert HALT_REASON_KEY not in led and DESIGN_KEY in led
    standing = [f for f in standing_findings(led) if f["kind"] == OUTCOME_WITHOUT_PRODUCER]
    assert len(standing) == 1 and standing[0]["node"] == "design_gate"
    assert "the card declines must be produced by billing-stub" in standing[0]["text"]
    assert any(s.startswith(f"{OUTCOME_WITHOUT_PRODUCER}: ") for s in led[DELIVERY_KEY]["findings"])
    events = [e for e in read_trace(led) if e.get("phase") == design_checks.PHASE]
    assert [e["counts"][OUTCOME_WITHOUT_PRODUCER] for e in events] == [1]

"""A finished design is looked at once more.

A part of the estate no scope term names is invisible to every scope check. The consumers lookup
does name such parts: a surface whose code mentions an identifier a story emits. So the assembled
design's emitted identifiers are looked up once, and the parts no story writes, no scope term or
decision names and no earlier scope ask named are put to the design role in ONE call
(`architect_design`/`reach_reask`): a story that writes the part, a component of that part that
already serves the change, or `not needed` with the reason. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.ledger import append_trace, read_trace
from autonomous_agent.nodes import reach_reask
from autonomous_agent.nodes.reach_reask import (
    REACH_NOT_NEEDED,
    REACH_OPEN,
    REACH_REASK_MAX,
    REACH_REASK_PHASE,
    ReachAnswer,
    ReachDecision,
    asked,
    findings,
    open_first,
    parts,
    reach_prompt,
)
from autonomous_agent.nodes.scope import SCOPE_KEY, SCOPE_REASK_PHASE
from autonomous_agent.nodes.segments import ARCHITECT_NODE, DESIGN_SEGMENTS, author_in_segments
from tests.unit.test_scope_reads_writes import LEDGER, _story, _term, design, stash
from tests.unit.test_segments import StubAgent, _story_details, design_sketch
from tests.unit.test_task_gate import _ledger

MAIL = "mail-service@main::mail.Sender.send#1"
AUDIT = "audit-service@main::audit.Reader.read#1"
CONSUMERS = {
    "mail-service": {"POST /api/v1/ledger/settle": [MAIL], "ledger.settled": [MAIL]},
    "audit-service": {"ledger.settled": [AUDIT]},
    "slot-service": {"ledger.settled": ["slot-service@main::slot.Listener.on#1"]},
}
STASH = stash(_term("account", "in_scope", LEDGER))
DESIGN = design(_story("S1", writes=["ledger-service/src/"]))


class Caller:
    """A `search_code` caller: every identifier is mentioned by the three consumer surfaces."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, term: str, *_: Any) -> str:
        self.calls += 1
        return f"{MAIL}\n{AUDIT}\nslot-service@main::slot.Listener.on#1"


def _event(ledger: Any) -> dict[str, Any]:
    return next(e for e in read_trace(ledger) if e.get("phase") == REACH_REASK_PHASE)


def _emitting(*emits: str) -> Any:
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(
        update={"emits": list(emits or ("ledger.settled",))}
    )
    return design(story)


# --- which parts are asked about ---------------------------------------------------------------


def test_only_parts_nothing_names_are_asked_strongest_evidence_first() -> None:
    kept, cut = parts(
        CONSUMERS,
        written={"ledger-service"},
        named={"slot-service"},
        affected={"audit-service@main"},
    )
    # slot-service is a scope term's surface: the scope asks own it. audit-service is named by a
    # pre-fetched page too (two records agree), so it comes before the part with more identifiers.
    assert [p.part for p in kept] == ["audit-service", "mail-service"] and cut == 0
    assert kept[0].both is True and kept[1].consumes == (
        "POST /api/v1/ledger/settle",
        "ledger.settled",
    )
    assert kept[1].as_dict()["components"] == [MAIL]


def test_the_list_is_bounded_and_says_what_it_cut() -> None:
    many = {f"svc-{i:02d}": {"ledger.settled": [f"svc-{i:02d}@main::a.B.c#1"]} for i in range(28)}
    kept, cut = parts(many, written=set(), named=set())
    # The bound is the module's.
    assert REACH_REASK_MAX == 24 and len(kept) == 24 and cut == 4


def test_the_ask_says_why_each_part_is_named_and_the_three_answers() -> None:
    kept, _ = parts(CONSUMERS, written={"ledger-service"}, named={"slot-service"})
    prompt = reach_prompt(DESIGN, kept)
    assert "mail-service" in prompt and "ledger.settled" in prompt and MAIL in prompt
    assert "S1" in prompt, "the stories the design already has are listed"
    assert "not_needed" in prompt and "component" in prompt and "story" in prompt
    assert "Do not write a story for a part the ask does not need changed" in prompt


# --- the one call ------------------------------------------------------------------------------


async def test_a_named_part_is_put_to_the_role_once_and_its_story_joins_the_design(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    led["requirement_ids"] = ["R1"]
    added = _story("S2", writes=["mail-service/src/"])
    answer = ReachAnswer(
        stories=[added],
        decisions=[ReachDecision(part="audit-service", answer="not_needed", reason="read only")],
    )
    agent = StubAgent([answer])
    out = await asked(agent, _emitting(), led, None, None, Caller())
    assert len(agent.calls) == 1 and agent.calls[0].output_model is ReachAnswer
    assert agent.calls[0].history == [], "a fresh conversation, as a detail call has"
    assert [s.id for s in out.stories] == ["S1", "S2"]
    event = _event(led)
    assert event["node"] == ARCHITECT_NODE and event["taken"] is True
    assert [i["part"] for i in event["issues"]] == ["audit-service", "mail-service", "slot-service"]
    by_part = {a["part"]: a for a in event["answers"]}
    assert by_part["mail-service"]["answered"] == "story"
    assert by_part["audit-service"]["answered"] == "not_needed"
    assert by_part["slot-service"]["answered"] == "none"
    assert event["resolved"] == {"by_story": 1, "by_component": 0, "not_needed": 1, "left": 1}
    assert event["open"] == ["slot-service"] and event["added_stories"] == ["S2"]
    assert event["dropped_stories"] == [] and event["retried"] is False
    assert not any(e.get("phase") == SCOPE_REASK_PHASE for e in read_trace(led))


async def test_a_component_answers_only_inside_its_part(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    answer = ReachAnswer(
        decisions=[
            ReachDecision(part="mail-service", answer="component", component=MAIL, reason="sends"),
            ReachDecision(part="audit-service", answer="component", component=MAIL, reason="x"),
        ]
    )
    # The component names an identifier the part consumes (`send`).
    emitting = _emitting("ledger.settled", "ledger.send")
    out = await asked(StubAgent([answer]), emitting, led, None, None, Caller())
    by_part = {a["part"]: a for a in _event(led)["answers"]}
    assert by_part["mail-service"]["answered"] == "component"
    assert by_part["audit-service"]["answered"] == "none", "a component of another part"
    assert [s.id for s in out.stories] == ["S1"]


async def test_a_failed_call_keeps_the_design_and_every_part_is_open(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    before = _emitting()
    out = await asked(StubAgent([ReachAnswer()], fails_on=1), before, led, None, None, Caller())
    event = _event(led)
    assert out is before and event["taken"] is False and event["error"]
    assert event["open"] == ["audit-service", "mail-service", "slot-service"]


async def test_a_story_that_would_break_the_design_is_refused_not_the_design(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    led["requirement_ids"] = ["R1"]
    unknown = _story("S2", writes=["mail-service/src/"]).model_copy(
        update={"requirement_ids": ["R9"]}
    )
    twice = _story("S1", writes=["audit-service/src/"])
    agent = StubAgent([ReachAnswer(stories=[unknown, twice])])
    out = await asked(agent, _emitting(), led, None, None, Caller())
    event = _event(led)
    assert [s.id for s in out.stories] == ["S1"] and event["added_stories"] == []
    assert {r["story"] for r in event["refused_stories"]} == {"S1", "S2"}
    assert event["open"] == ["audit-service", "mail-service", "slot-service"]


async def test_nothing_to_ask_is_no_call(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    agent = StubAgent([ReachAnswer()])
    plain = design(_story("S1", writes=["ledger-service/src/"]))  # emits nothing
    assert await asked(agent, plain, led, None, None, Caller()) is plain
    assert await asked(agent, _emitting(), led, None, None, None) is not None  # no caller
    assert agent.calls == []
    events = [e for e in read_trace(led) if e.get("phase") == REACH_REASK_PHASE]
    assert [e["asked"] for e in events] == [False, False]
    assert events[1]["skipped"] == "no search_code caller"


async def test_an_earlier_scope_ask_owns_its_surface(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    append_trace(
        led,
        {
            "node": ARCHITECT_NODE,
            "phase": SCOPE_REASK_PHASE,
            "round": 1,
            "issues": [{"kind": "unwritten_undecided", "surface": "mail-service", "term": "t"}],
            "taken": True,
        },
    )
    await asked(StubAgent([ReachAnswer()]), _emitting(), led, None, None, Caller())
    assert [i["part"] for i in _event(led)["issues"]] == ["audit-service", "slot-service"]


async def test_the_segmented_architect_asks_at_most_once_and_only_with_a_caller(
    tmp_path: Path, monkeypatch: Any
) -> None:
    led, _ = _ledger(tmp_path)
    agent = StubAgent([design_sketch("S1"), _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(agent.calls) == 2, "no store caller: the sketch and the detail call, nothing more"
    seen: list[Any] = []

    async def spy(agent: Any, artifact: Any, *args: Any) -> Any:
        seen.append(artifact)
        return artifact

    monkeypatch.setattr(reach_reask, "asked", spy)
    agent = StubAgent([design_sketch("S1"), _story_details("S1")])
    out = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert seen == [out], "one call site, after the design is assembled"


# --- what stays open is a finding ----------------------------------------------------------------


def test_what_stays_open_and_each_not_needed_answer_is_a_finding() -> None:
    event = {
        "node": ARCHITECT_NODE,
        "phase": REACH_REASK_PHASE,
        "asked": True,
        "taken": True,
        "issues": [
            {"part": "slot-service", "consumes": ["ledger.settled"], "components": []},
            {
                "part": "audit-service",
                "consumes": ["ledger.settled"],
                "components": ["audit-service@main::audit.SettledListener.on#1"],
            },
        ],
        "answers": [
            {"part": "slot-service", "answered": "none"},
            {"part": "audit-service", "answered": "not_needed", "reason": "read only"},
        ],
        "open": ["slot-service"],
    }
    found = findings([event])
    assert [f.kind for f in found] == [REACH_OPEN, REACH_NOT_NEEDED]
    assert found[0].text.startswith("slot-service ") and "ledger.settled" in found[0].text
    assert "read only" in found[1].text and found[1].text.startswith("audit-service ")
    assert findings([]) == [] and findings([{"phase": REACH_REASK_PHASE, "asked": False}]) == []
    first = open_first(["scope_open: a", "other: b"], found)
    assert first[0] == "scope_open: a" and first[1].startswith(f"{REACH_OPEN}: slot-service")
    assert first[2] == "other: b" and first[3].startswith(f"{REACH_NOT_NEEDED}: audit-service")


def test_the_status_page_and_the_dump_carry_it() -> None:
    from autonomous_agent.harness.flow_facts import _reach_reask_facts
    from autonomous_agent.nodes.left_out import LEFT_OUT_KEY
    from autonomous_agent.nodes.terminal import open_scope_block

    block = open_scope_block(
        {LEFT_OUT_KEY: [{"kind": REACH_OPEN, "text": "slot-service mentions x"}]}
    )
    assert block.startswith("**Open consumer parts:** 1") and "slot-service" in block
    assert open_scope_block({LEFT_OUT_KEY: []}) == ""
    assert "not_applicable" in _reach_reask_facts([])
    event = {
        "node": ARCHITECT_NODE,
        "phase": REACH_REASK_PHASE,
        "asked": True,
        "taken": True,
        "issues": [{"part": "slot-service"}],
        "answers": [{"part": "slot-service", "answered": "none", "detail": "x"}],
        "open": ["slot-service"],
        "named": 1,
        "cut": 0,
    }
    facts = _reach_reask_facts([event])
    assert facts["parts"] == ["slot-service"] and facts["open"] == ["slot-service"]
    assert facts["answers"] == [{"part": "slot-service", "answered": "none"}]


async def test_the_gate_reports_what_the_look_left_open_first(tmp_path: Path) -> None:
    from autonomous_agent.nodes.delivery import DELIVERY_KEY
    from autonomous_agent.nodes.design_gate import build_design_gate
    from autonomous_agent.nodes.left_out import LEFT_OUT_KEY
    from tests.unit.test_consumers import _ledger as gate_ledger

    led = gate_ledger(tmp_path)
    append_trace(
        led,
        {
            "node": ARCHITECT_NODE,
            "phase": REACH_REASK_PHASE,
            "asked": True,
            "taken": True,
            "issues": [{"part": "slot-service", "consumes": ["ledger.settled"]}],
            "answers": [{"part": "slot-service", "answered": "none"}],
            "open": ["slot-service"],
        },
    )
    await build_design_gate(led).invoke_async(DESIGN.model_dump_json(), led)
    assert any(f["kind"] == REACH_OPEN for f in led[LEFT_OUT_KEY])
    assert led[DELIVERY_KEY]["findings"][0].startswith(f"{REACH_OPEN}: slot-service")

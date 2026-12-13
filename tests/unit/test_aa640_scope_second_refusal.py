"""A sketch that still neither writes nor decides a named in-scope surface is refused once more, and
one record feeds the re-ask, the finding and the dump.

The answer to the one scope re-ask is measured again: a surface it still leaves unwritten and
undecided is named in one refusal that asks for a `scope_decisions` entry, the third sketch is taken
as it is, and what is left is recorded - at most two extra Architect turns per design.
`scope.unwritten_rows` is the one list the re-ask, the `scope_in_scope_unwritten` finding and the
`unwritten` event read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_gate import build_design_gate
from autonomous_agent.nodes.scope import (
    SCOPE_IN_SCOPE_UNTOUCHED,
    SCOPE_IN_SCOPE_UNWRITTEN,
    SCOPE_KEY,
    SCOPE_REASK_PHASE,
    SCOPE_REASK_ROUNDS_MAX,
    UNWRITTEN_PHASE,
    UNWRITTEN_UNDECIDED,
    design_scope_findings,
    in_scope_unwritten,
    scope_refusal_prompt,
    sketch_scope_issues,
    unwritten_event,
    unwritten_rows,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    DesignSketch,
    author_in_segments,
    without_reasoning,
)
from tests.unit.test_consumers import _ledger as _gate_ledger
from tests.unit.test_scope_reads_writes import (
    LEDGER,
    SLOT,
    _point,
    _story,
    _term,
    design,
    stash,
)
from tests.unit.test_segments import StubAgent, _story_details, design_sketch, skeleton
from tests.unit.test_task_gate import _ledger

MAIL = "mail-service@main::mail.Sender.send"
STASH = stash(
    _term("account", "in_scope", LEDGER),
    _term("seat", "in_scope", SLOT),
    _term("message", "in_scope", LEDGER, MAIL),
)
KEPT = ScopeDecision(term="seat", decision="kept", reason="the ask says 'seats stay as they are'")
REUSED = ScopeDecision(
    term="message", decision="reused", reason=f"the sender already mails it - {MAIL}"
)
#: A decision that cites the component behind it - a bare `kept` on a surface a round named is
#: asked about once more, which is not what the tests below are about.
KEPT_BY_ID = ScopeDecision(
    term="seat",
    decision="kept",
    reason=f"the ask says 'seats stay as they are' - {SLOT} holds them",
)


def _sketch(*, writes: list[str], decisions: list[ScopeDecision] | None = None) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [skeleton("S1").model_copy(update={"writes_under": writes})],
            "scope_decisions": decisions or [],
        }
    )


def _reasks(ledger: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(ledger)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == SCOPE_REASK_PHASE
    ]


async def test_a_repeated_sketch_is_refused_once_with_the_surfaces_named(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    agent = StubAgent([same, same, same, _story_details("S1")])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert [c.output_model for c in agent.calls[:3]] == [DesignSketch] * 3
    # The surface the refusal left is asked for a story once more, in its own call.
    assert len(agent.calls) == 5, "two extra Architect turns at most, the follow-up, the detail"
    refusal = str(agent.calls[2].prompt)
    assert "mail-service" in refusal and "slot-service" in refusal
    assert "`scope_decisions`" in refusal and "`kept`" in refusal and "`reused`" in refusal
    first, second = _reasks(led)
    assert first["round"] == 1 and second["round"] == 2
    assert [i["surface"] for i in second["issues"]] == ["mail-service", "slot-service"]
    # The third answer is taken as it is; what it leaves is recorded.
    assert second["taken"] is True
    assert [i["surface"] for i in second["left"]] == ["mail-service", "slot-service"]
    assert SCOPE_REASK_ROUNDS_MAX == 2


async def test_a_decision_after_the_refusal_is_accepted_and_counted(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    agent = StubAgent([same, same, decided, _story_details("S1")])
    made = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert sorted(d.decision for d in made.scope_decisions) == ["kept", "reused"]
    second = _reasks(led)[1]
    assert second["taken"] is True and second["left"] == []


async def test_a_second_sketch_that_decides_is_not_refused(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    agent = StubAgent(
        [
            _sketch(writes=["ledger-service/src/"]),
            _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED]),
            _story_details("S1"),
        ]
    )
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert len(agent.calls) == 4 and len(_reasks(led)) == 1  # + the follow-up ask


async def test_a_failed_refusal_keeps_the_second_sketch(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    agent = StubAgent([same, same, _story_details("S1")], fails_on=3)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    second = _reasks(led)[1]
    assert second["taken"] is False and "Bedrock said no" in second["error"]
    assert [i["surface"] for i in second["left"]] == ["mail-service", "slot-service"]


def test_the_refusal_names_the_surfaces_within_the_word_bound() -> None:
    issues = sketch_scope_issues(STASH, [["ledger-service/src/"]], [])
    assert [i.kind for i in issues] == [UNWRITTEN_UNDECIDED, UNWRITTEN_UNDECIDED]
    prompt = scope_refusal_prompt(issues * 3)
    assert len(prompt.split()) <= 120 and "(+2 more)" in prompt
    assert "last" in prompt


def test_one_list_feeds_the_reask_the_finding_and_the_event() -> None:
    # `mail-service` is unwritten and no story calls it; `slot-service` is unwritten and called.
    d = design(_story("S1", writes=["ledger-service/src/"], calls=[_point("slot-service", SLOT)]))
    writes = [s.writes_under for s in d.stories]
    rows = in_scope_unwritten(STASH, d)
    assert rows == [
        {"surface": "mail-service", "terms": ["message"], "stories": []},
        {"surface": "slot-service", "terms": ["seat"], "stories": ["S1"]},
    ]
    assert rows == unwritten_rows(STASH, writes, {"slot-service": {"S1"}})
    surfaces = [r["surface"] for r in rows]
    assert [i.surface for i in sketch_scope_issues(STASH, writes, [])] == surfaces
    event = unwritten_event(STASH, d)
    assert event is not None and [s["surface"] for s in event["surfaces"]] == surfaces
    findings = [f for f in design_scope_findings(STASH, d) if f.kind == SCOPE_IN_SCOPE_UNWRITTEN]
    assert len(findings) == 2
    assert "slot-service by S1" in findings[0].text
    assert "mail-service (no story calls it)" in findings[1].text


def test_a_term_no_story_names_is_reported_untouched_once() -> None:
    # Every surface of the term unnamed: the `untouched` finding says it, `unwritten` does not repeat it.
    record = stash(_term("seat", "in_scope", SLOT))
    unnamed = design(_story("S1", writes=["ledger-service/src/"]))
    assert [f.kind for f in design_scope_findings(record, unnamed)] == [SCOPE_IN_SCOPE_UNTOUCHED]
    assert [r["surface"] for r in in_scope_unwritten(record, unnamed)] == ["slot-service"]


async def test_the_gate_names_the_open_surfaces_on_the_unwritten_event(tmp_path: Path) -> None:
    led = _gate_ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    d = design(
        _story("S1", writes=["ledger-service/src/"], calls=[_point("slot-service", SLOT)]),
        decisions=[{"term": "seat", "decision": "kept", "reason": "the ask keeps seats"}],
    )
    await build_design_gate(led).invoke_async(d.model_dump_json(), led)
    [event] = [
        e
        for e in read_trace(led)
        if e["node"] == "design_gate" and e.get("phase") == UNWRITTEN_PHASE
    ]
    assert [s["surface"] for s in event["surfaces"]] == ["mail-service", "slot-service"]
    assert event["open"] == ["mail-service"], "the surfaces still neither written nor decided"


def test_flow_facts_reads_the_refusal_and_the_open_surfaces() -> None:
    from autonomous_agent.harness.flow_facts import _scope
    from autonomous_agent.harness.scope_followup_facts import NO_BEHAVIOUR, NO_CHANGED, NO_SKETCHES

    issue = {"kind": UNWRITTEN_UNDECIDED, "surface": "mail-service", "term": "message"}
    events = [
        {"node": "design_gate", "phase": "scope", "surfaces": [], "findings": []},
        {
            "node": ARCHITECT_NODE,
            "phase": SCOPE_REASK_PHASE,
            "round": 1,
            "issues": [issue, issue],
            "taken": True,
            "left": [issue],
        },
        {
            "node": ARCHITECT_NODE,
            "phase": SCOPE_REASK_PHASE,
            "round": 2,
            "issues": [issue],
            "taken": True,
            "left": [],
        },
        {
            "node": "design_gate",
            "phase": UNWRITTEN_PHASE,
            "surfaces": [{"surface": "mail-service", "terms": ["message"], "stories": []}],
            "open": ["mail-service"],
        },
    ]
    scope = _scope(events)
    assert scope is not None
    older = {
        "changed": {"not_applicable": NO_CHANGED},
        "beside_entries": {"not_applicable": NO_CHANGED},
        "dropped_behaviour": {"not_applicable": NO_BEHAVIOUR},
        "sketches": {"not_applicable": NO_SKETCHES},
    }
    # The dump also carries the round and what the call took.
    outcome = {
        "not_applicable": "recorded before AA-657: the event does not say what the call took"
    }
    assert scope["design_reask"] == {
        "issues": 2,
        "taken": True,
        "left": 1,
        "round": 1,
        "retried": outcome,
        "reasoning_dropped": outcome,
        # The stories the answer dropped; these events carry no such field.
        "dropped_stories": {
            "not_applicable": "recorded before AA-860: the answer's stories were not compared"
        },
        # The merged stories and the sketch before the ask, likewise.
        "merged_stories": {
            "not_applicable": "recorded before AA-874: a merged story was listed as dropped"
        },
        "before": {
            "not_applicable": "recorded before AA-874: the sketch the ask was put to was not "
            "recorded"
        },
        # What the answer changed, the behaviour a merge lost and where the round's sketches
        # are kept - these events carry none of them.
        **older,
    }
    assert scope["design_refusal"] == {
        "issues": 1,
        "taken": True,
        "left": 0,
        "round": 2,
        "retried": outcome,
        "reasoning_dropped": outcome,
        "dropped_stories": scope["design_reask"]["dropped_stories"],
        "merged_stories": scope["design_reask"]["merged_stories"],
        "before": scope["design_reask"]["before"],
        **older,
    }
    assert scope["unwritten_open"] == ["mail-service"]
    assert len(scope["unwritten"]) == 1
    # A run without the refusal and the field reads `None`.
    old = _scope(events[:2])
    assert old is not None and old["design_refusal"] is None and old["unwritten_open"] is None


def test_without_reasoning_drops_only_the_reasoning_blocks() -> None:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": "ask"}]},
        {
            "role": "assistant",
            "content": [
                {"reasoningContent": {"reasoningText": {"text": "t", "signature": "s"}}},
                {"toolUse": {"toolUseId": "u1", "name": "x", "input": {}}},
            ],
        },
        {"role": "user", "content": [{"toolResult": {"toolUseId": "u1", "content": []}}]},
        {"role": "assistant", "content": [{"reasoningContent": {"redactedContent": "r"}}]},
    ]
    assert without_reasoning(messages) == 2
    assert messages[1]["content"] == [{"toolUse": {"toolUseId": "u1", "name": "x", "input": {}}}]
    # A message that held nothing else keeps a block, so the turn order the provider checks stands.
    assert messages[3]["content"] == [{"text": "(reasoning omitted)"}]
    assert without_reasoning(messages) == 0 and without_reasoning(None) == 0


class _BoundAgent(StubAgent):
    """A stub whose provider refuses a later turn while the conversation holds a reasoning block;
    every answer carries one."""

    def __init__(self, answers: list[Any], *, refuses: bool) -> None:
        super().__init__(answers)
        self.refuses = refuses
        self.refused = 0

    async def invoke_async(self, prompt: Any = None, **kwargs: Any) -> Any:
        held = any("reasoningContent" in b for m in self.messages for b in m["content"])
        if self.refuses and held and self.calls:
            self.messages.append({"role": "user", "content": [{"text": str(prompt)}]})
            self.refused += 1
            raise ValueError("Invalid `signature` in `thinking` block. The block is bound to ...")
        result = await super().invoke_async(prompt, **kwargs)
        self.messages[-1]["content"].insert(
            0, {"reasoningContent": {"reasoningText": {"text": "t", "signature": "s"}}}
        )
        return result


async def test_a_reask_refused_over_a_reasoning_block_is_sent_once_more_without_them(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    agent = _BoundAgent([same, decided, _story_details("S1")], refuses=True)
    made = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert agent.refused == 1, "the refused turn is repeated once"
    [event] = _reasks(led)
    assert event["taken"] is True and event["left"] == [] and "error" not in event
    assert len(made.scope_decisions) == 2
    # The repeated turn held no reasoning block and the refused prompt was not left in twice.
    retried = agent.calls[1].history
    assert not any("reasoningContent" in b for m in retried for b in m["content"])
    assert sum(1 for m in retried if m["role"] == "user") == 2


async def test_an_accepted_conversation_keeps_its_reasoning_blocks(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    decided = _sketch(writes=["ledger-service/src/"], decisions=[KEPT_BY_ID, REUSED])
    agent = _BoundAgent([same, decided, _story_details("S1")], refuses=False)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    reask = agent.calls[1].history
    assert any("reasoningContent" in b for m in reask for b in m["content"])


async def test_another_failure_of_the_reask_is_not_retried(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    same = _sketch(writes=["ledger-service/src/"])
    # The failed re-ask is not repeated; the surfaces it never put are asked about once in the
    # one extra ask (`round: 3`), so the stub answers one further sketch.
    agent = StubAgent([same, same, _story_details("S1")], fails_on=2)
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    event, extra = _reasks(led)
    assert event["taken"] is False and len(agent.calls) == 5  # + the follow-up ask
    assert extra["round"] == 3 and extra["taken"] is True

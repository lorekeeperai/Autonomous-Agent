"""A contained design role orders the second look by the pre-fetched names too, and a part the
design's summary dismissed is not hidden from it.

The one look at a finished design (`nodes/reach_reask.py`) asks first about the parts a
pre-fetched blast-radius page names too. A role in a container is not handed the pre-fetch record
(its researchers' preamble reads that key), so the names alone travel, under their own key. The
parts a design's `blast_radius.summary` dismisses stay eligible; the event marks them. Synthetic
names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent import agent_protocol
from autonomous_agent.agent_main import local_ledger
from autonomous_agent.agent_protocol import ledger_subset
from autonomous_agent.grounding.prefetch import PREFETCH_KEY, REACH_AFFECTED_KEY, prefetch_block
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.reach_reask import REACH_REASK_PHASE, ReachAnswer, asked, reach_prompt
from tests.unit.test_scope_reads_writes import _story, design
from tests.unit.test_segments import StubAgent
from tests.unit.test_task_gate import _ledger

MAIL = "mail-service@main::mail.Sender.send#1"
AUDIT = "audit-service@main::audit.Reader.read#1"
SLOT = "slot-service@main::slot.Listener.on#1"


class Caller:
    """Two identifiers: mail-service mentions both, the other two parts one."""

    def __call__(self, term: str, *_: Any) -> str:
        return f"{MAIL}\n{AUDIT}\n{SLOT}" if term == "ledger.settled" else MAIL


def _emitting(summary: str = "purely additive") -> Any:
    story = _story("S1", writes=["ledger-service/src/"]).model_copy(
        update={"emits": ["ledger.settled", "ledger.reversed"]}
    )
    made = design(story)
    return made.model_copy(
        update={"blast_radius": made.blast_radius.model_copy(update={"summary": summary})}
    )


def _event(ledger: Any) -> dict[str, Any]:
    return next(e for e in read_trace(ledger) if e.get("phase") == REACH_REASK_PHASE)


def test_the_affected_names_travel_under_their_own_key_not_the_records(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[PREFETCH_KEY] = {"affected": ["slot-service@main"], "pages": [{"page": "p.md"}]}
    led[REACH_AFFECTED_KEY] = ["slot-service@main"]
    handed = ledger_subset(led)
    assert handed[REACH_AFFECTED_KEY] == ["slot-service@main"]
    assert PREFETCH_KEY not in handed and PREFETCH_KEY not in agent_protocol.LEDGER_STASH_KEYS
    contained = local_ledger(tmp_path / "agent", handed)
    assert contained[REACH_AFFECTED_KEY] == ["slot-service@main"]
    # What the researchers' preamble reads is the record's key: a contained role has none.
    assert prefetch_block(contained.get(PREFETCH_KEY)) == prefetch_block(None) == ""


def test_the_prefetch_stashes_the_names_beside_its_record() -> None:
    from autonomous_agent.grounding import prefetch

    source = Path(prefetch.__file__).read_text(encoding="utf-8")
    assert source.count("ledger[REACH_AFFECTED_KEY] = ") == 2, "at the fetch and at a late fetch"


async def test_a_contained_role_orders_by_the_handed_names(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[REACH_AFFECTED_KEY] = ["slot-service@main"]  # no pre-fetch record, as in a container
    await asked(StubAgent([ReachAnswer()]), _emitting(), led, None, None, Caller())
    event = _event(led)
    assert [i["part"] for i in event["issues"]] == ["slot-service", "mail-service", "audit-service"]
    assert event["ordered_by"] == "blast_radius page, identifiers"
    assert event["issues"][0]["also"] == "blast_radius page"


async def test_the_record_in_this_process_is_read_as_before(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    led[PREFETCH_KEY] = {"affected": ["audit-service@main"]}
    led[REACH_AFFECTED_KEY] = ["slot-service@main"]  # the record wins where both are present
    await asked(StubAgent([ReachAnswer()]), _emitting(), led, None, None, Caller())
    assert _event(led)["issues"][0]["part"] == "audit-service"


async def test_without_any_names_the_order_is_by_identifier_count(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    await asked(StubAgent([ReachAnswer()]), _emitting(), led, None, None, Caller())
    event = _event(led)
    assert event["issues"][0]["part"] == "mail-service"
    assert event["ordered_by"] == "identifiers"


async def test_a_part_the_summary_dismissed_is_asked_and_marked(tmp_path: Path) -> None:
    led, _ = _ledger(tmp_path)
    agent = StubAgent([ReachAnswer()])
    summary = "audit-service only reads the ledger and is not touched"
    await asked(agent, _emitting(summary), led, None, None, Caller())
    event = _event(led)
    by_part = {i["part"]: i for i in event["issues"]}
    assert set(by_part) == {"mail-service", "audit-service", "slot-service"}, "nothing is hidden"
    assert by_part["audit-service"]["dismissed"] is True
    assert "dismissed" not in by_part["mail-service"]
    assert event["dismissed_asked"] == 1
    # The ask itself is the same text for a dismissed part: the mark is the record's.
    assert "dismiss" not in agent.calls[0].prompt.lower()
    assert reach_prompt(_emitting(summary), []) == reach_prompt(_emitting(), [])

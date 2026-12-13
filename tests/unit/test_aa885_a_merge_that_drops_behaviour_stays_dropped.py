"""A merge that keeps a surface and drops the merged story's behaviour is not read as merged.

A surface is where a story writes, not what it delivers: an answer to a scope ask that drops a
story and leaves another story writing the same surface may carry neither the requirement the
dropped story discharged nor an identifier it emitted. A story is merged only when the stories
that write its surfaces also carry **every requirement id** it had and **every identifier it
emitted**; otherwise it stays under `dropped_stories`, the event says what was lost
(`dropped_behaviour`) and the gate's `scope_answer_dropped_story` finding names it. A record,
never a refusal. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from autonomous_agent.nodes import left_out
from autonomous_agent.nodes.scope import SCOPE_REASK_PHASE
from autonomous_agent.nodes.scope_evidence import behaviour_lost
from autonomous_agent.nodes.segments import ARCHITECT_NODE, DesignSketch, dropped_stories
from tests.unit.test_aa874_the_sketch_before_each_scope_ask_is_recorded import _author, _rounds
from tests.unit.test_segments import design_sketch, skeleton


def _sketch(stories: dict[str, tuple[list[str], tuple[str, ...]]]) -> DesignSketch:
    """`id -> (writes_under, requirement ids)`."""
    base = design_sketch(*stories)
    return base.model_copy(
        update={
            "stories": [
                skeleton(sid, reqs=reqs).model_copy(update={"writes_under": paths})
                for sid, (paths, reqs) in stories.items()
            ]
        }
    )


BEFORE = _sketch(
    {
        "S1": (["ledger-service/src/"], ("R1",)),
        "S2": (["depot-service/src/"], ("R2", "R3")),
    }
)
#: S2 is gone, S1 writes its surface and carries its requirements: merged.
ABSORBED = _sketch({"S1": (["ledger-service/src/", "depot-service/src/"], ("R1", "R2", "R3"))})
#: S2 is gone, S1 writes its surface - and nothing carries R3.
SURFACE_ONLY = _sketch({"S1": (["ledger-service/src/", "depot-service/src/"], ("R1", "R2"))})


def test_a_merge_that_carries_the_requirements_is_merged() -> None:
    got = dropped_stories(None, BEFORE, ABSORBED)
    assert got["merged_stories"] == [{"id": "S2", "into": ["S1"]}]
    assert got["dropped_stories"] == [] and got["dropped_behaviour"] == []


def test_a_merge_that_keeps_the_surface_and_drops_a_requirement_stays_dropped() -> None:
    got = dropped_stories(None, BEFORE, SURFACE_ONLY)
    assert got["merged_stories"] == []
    assert got["dropped_stories"] == ["S2"]
    assert got["dropped_writes"] == [], "the surface is still written - that was the whole test"
    assert got["dropped_behaviour"] == [{"id": "S2", "into": ["S1"], "requirement_ids": ["R3"]}]


def test_a_requirement_carried_by_a_story_of_another_surface_does_not_count() -> None:
    """R3 lives on in a story that writes somewhere else: the surface lost what it did for R3."""
    after = _sketch(
        {
            "S1": (["ledger-service/src/", "depot-service/src/"], ("R1", "R2")),
            "S5": (["yard-service/src/"], ("R3",)),
        }
    )
    got = dropped_stories(None, BEFORE, after)
    assert got["dropped_stories"] == ["S2"]
    assert got["dropped_behaviour"][0]["requirement_ids"] == ["R3"]


def test_requirements_spread_over_the_absorbing_stories_are_carried() -> None:
    before = _sketch(
        {
            "S1": (["ledger-service/src/"], ("R1",)),
            "S2": (["depot-service/src/", "yard-service/src/"], ("R2", "R3")),
        }
    )
    after = _sketch(
        {
            "S1": (["ledger-service/src/", "depot-service/src/"], ("R1", "R2")),
            "S7": (["yard-service/src/"], ("R3",)),
        }
    )
    got = dropped_stories(None, before, after)
    assert got["merged_stories"] == [{"id": "S2", "into": ["S1", "S7"]}]
    assert got["dropped_stories"] == []


def test_an_emitted_identifier_no_absorbing_story_emits_is_lost_behaviour() -> None:
    """A finished design's stories emit identifiers; a sketch's do not, and are not asked."""
    gone = SimpleNamespace(id="S2", requirement_ids=["R2"], emits=["topic:seat-freed", "GET /x"])
    keeps = SimpleNamespace(id="S1", requirement_ids=["R1", "R2"], emits=["GET /x"])
    assert behaviour_lost(gone, [keeps]) == {"emits": ["topic:seat-freed"]}
    both = SimpleNamespace(id="S1", requirement_ids=["R2"], emits=["GET /x", "topic:seat-freed"])
    assert behaviour_lost(gone, [both]) == {}
    # Never raises on a shape it cannot read: nothing is shown lost.
    assert behaviour_lost(object(), [object()]) == {}
    assert behaviour_lost(gone, []) == {"requirement_ids": ["R2"], "emits": gone.emits}


def test_a_failed_call_records_nothing_lost() -> None:
    got = dropped_stories(None, BEFORE, None)
    assert got["dropped_behaviour"] == [] and got["dropped_stories"] == []


def _event(**fields: Any) -> dict[str, Any]:
    return {
        "node": ARCHITECT_NODE,
        "phase": SCOPE_REASK_PHASE,
        "round": 3,
        "taken": True,
        "stories": {"before": 2, "after": 1},
        "dropped_writes": [],
        "merged_stories": [],
        **fields,
    }


def test_the_finding_says_what_the_merge_lost() -> None:
    got = dropped_stories(None, BEFORE, SURFACE_ONLY)
    [finding] = left_out.scope_answer_dropped_story([_event(**got)])
    assert finding.kind == "scope_answer_dropped_story"
    assert "S2" in finding.text and "R3" in finding.text
    assert "still written by S1" in finding.text
    # An event without the field raises no finding for lost behaviour.
    old = {k: v for k, v in got.items() if k != "dropped_behaviour"}
    [before] = left_out.scope_answer_dropped_story([_event(**old)])
    assert "S2" in before.text and "R3" not in before.text
    # And a true merge is no finding.
    assert (
        left_out.scope_answer_dropped_story([_event(**dropped_stories(None, BEFORE, ABSORBED))])
        == []
    )


async def test_the_round_records_the_lost_behaviour_and_the_gate_reports_it(
    tmp_path: Path,
) -> None:
    # The answer also writes the in-scope surface the ask named, so the rounds end with it.
    answer = _sketch(
        {"S1": (["ledger-service/src/", "depot-service/src/", "slot-service/src/"], ("R1", "R2"))}
    )
    led = await _author(tmp_path, BEFORE, answer)
    event = _rounds(led)[0]
    assert event["dropped_stories"] == ["S2"] and event["merged_stories"] == []
    assert event["dropped_behaviour"] == [{"id": "S2", "into": ["S1"], "requirement_ids": ["R3"]}]
    [finding] = left_out.scope_answer_dropped_story(_rounds(led))
    assert "R3" in finding.text

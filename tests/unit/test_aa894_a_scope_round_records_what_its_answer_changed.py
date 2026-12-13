"""A scope round records what its answer changed.

Every scope round re-emits the whole sketch to change a few entries. Each `scope_reask` event of
an answered round carries `changed` (`nodes/sketch_delta.answer_changes`): the stories the answer
added, the stories it changed with the fields that differ, how many decisions it added and
changed, and `beside_entries` - everything an answer holding only the changed and added entries
could not carry (a story removed or moved, another part of the sketch rewritten). Synthetic names
only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.activity import MAX_EVENT_BYTES
from autonomous_agent.contracts import ScopeDecision
from autonomous_agent.nodes.segments import dropped_stories
from autonomous_agent.nodes.sketch_delta import (
    BESIDE_DECISIONS_REMOVED,
    BESIDE_STORIES_REMOVED,
    BESIDE_STORIES_REORDERED,
    CHANGED_KEY,
    CHANGED_LISTED_MAX,
    answer_changes,
)
from tests.unit.test_aa874_the_sketch_before_each_scope_ask_is_recorded import (
    DECIDED,
    FIRST,
    MERGED,
    _author,
    _rounds,
    _sketch,
    _wide,
)

LEDGER_PATHS = ["ledger-service/src/"]
DEPOT_PATHS = ["depot-service/src/", "depot-service/db/"]


def test_an_answer_that_only_adds_a_decision_changes_nothing_beside_its_entries() -> None:
    assert answer_changes(FIRST, DECIDED) == {
        "stories_added": [],
        "stories_changed": [],
        "decisions_added": 1,
        "decisions_changed": 0,
        "beside_entries": [],
    }
    assert answer_changes(FIRST, FIRST)["beside_entries"] == []


def test_an_added_and_a_changed_story_are_entries_and_name_their_fields() -> None:
    answer = _sketch(
        {"S1": LEDGER_PATHS, "S2": [*DEPOT_PATHS, "slot-service/src/"], "S3": ["yard-service/src/"]}
    )
    answer.stories[0].intent = "build S1 and say when it is done"
    got = answer_changes(FIRST, answer)
    assert got["stories_added"] == ["S3"]
    assert got["stories_changed"] == [
        {"id": "S1", "fields": ["intent"]},
        {"id": "S2", "fields": ["writes_under"]},
    ]
    assert got["beside_entries"] == []


def test_a_changed_and_a_removed_decision_are_told_apart() -> None:
    other = ScopeDecision(term="seat", decision="reused", reason="another reason")  # type: ignore[arg-type]
    assert answer_changes(DECIDED, _sketch({"S1": LEDGER_PATHS, "S2": DEPOT_PATHS}, [other])) == {
        "stories_added": [],
        "stories_changed": [],
        "decisions_added": 0,
        "decisions_changed": 1,
        "beside_entries": [],
    }
    gone = answer_changes(DECIDED, FIRST)
    assert gone["beside_entries"] == [BESIDE_DECISIONS_REMOVED]


def test_what_a_changed_entries_answer_could_not_carry_is_named() -> None:
    # A story gone, the others in another order, and the overview rewritten.
    before = _sketch({"S1": LEDGER_PATHS, "S2": DEPOT_PATHS, "S3": ["yard-service/src/"]})
    answer = _sketch({"S3": ["yard-service/src/"], "S1": LEDGER_PATHS})
    answer = answer.model_copy(update={"markdown": "## Overview\n\nTwo services.\n"})
    got = answer_changes(before, answer)
    assert got["beside_entries"] == [
        BESIDE_STORIES_REMOVED,
        BESIDE_STORIES_REORDERED,
        "markdown",
    ]
    # A renumbering reads as stories removed and stories added: it is not an entry change.
    renumbered = answer_changes(FIRST, _sketch({"S1": LEDGER_PATHS, "S9": DEPOT_PATHS}))
    assert renumbered["stories_added"] == ["S9"]
    assert renumbered["beside_entries"] == [BESIDE_STORIES_REMOVED]


def test_the_record_is_bounded_and_never_raises() -> None:
    wide = _wide(90, 40)
    grown = wide.model_copy(
        update={"stories": [s.model_copy(update={"intent": "another"}) for s in wide.stories]}
    )
    got = answer_changes(wide, grown)
    assert len(got["stories_changed"]) == CHANGED_LISTED_MAX + 1
    assert got["stories_changed"][-1] == f"«{90 - CHANGED_LISTED_MAX} more»"
    assert len(json.dumps(got).encode()) < 1200
    assert answer_changes(object(), None) == {}
    assert answer_changes(FIRST, object()) == {}


def test_a_failed_call_carries_no_record_and_an_answered_one_does() -> None:
    assert CHANGED_KEY not in dropped_stories(None, FIRST, None)
    assert dropped_stories(None, FIRST, DECIDED)[CHANGED_KEY] == answer_changes(FIRST, DECIDED)
    merged: dict[str, Any] = dropped_stories(None, FIRST, MERGED)
    assert merged[CHANGED_KEY]["beside_entries"] == [BESIDE_STORIES_REMOVED]
    assert merged[CHANGED_KEY]["stories_changed"] == [{"id": "S1", "fields": ["writes_under"]}]


async def test_every_answered_scope_round_carries_what_it_changed(tmp_path: Path) -> None:
    led = await _author(tmp_path, FIRST, DECIDED, MERGED)
    first, extra = _rounds(led)
    assert first["round"] == 1 and first[CHANGED_KEY] == {
        "stories_added": [],
        "stories_changed": [],
        "decisions_added": 1,
        "decisions_changed": 0,
        "beside_entries": [],
    }
    assert extra["round"] == 3
    assert extra[CHANGED_KEY]["beside_entries"] == [
        BESIDE_STORIES_REMOVED,
        BESIDE_DECISIONS_REMOVED,
    ]
    for event in (first, extra):
        assert len(json.dumps(event).encode()) <= MAX_EVENT_BYTES


async def test_a_round_whose_call_failed_carries_none(tmp_path: Path) -> None:
    led = await _author(tmp_path, FIRST, DECIDED, fails_on=2)
    event = _rounds(led)[0]
    assert event["taken"] is False and CHANGED_KEY not in event

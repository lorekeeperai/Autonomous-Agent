"""The dump names an output-tool refusal on a nested field by the field, and reads the per-story
re-ask event.

A validator on a container field refuses for a field of its entries (the `api` of an integration
point): the refusal line's path ends at the container, and the message names the field, so the dump
counts it under that name. `trace.story_reask` lists the `segment`/`story_reask` event per role and
segment with totals, and reads `not_applicable` with the reason on a trace without the event.
Synthetic names only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autonomous_agent.harness.flow_facts import (
    NO_ONCE_PER_ENTRY_TOTALS,
    NO_STORY_REASK,
    _rejected_fields,
    _story_reask,
    _trace,
)

HEADING = "Validation failed for StoryDetails. Please fix the following errors:"
TOO_LONG = "- Field 'stories -> 2 -> description': String should have at most 2400 characters"
NOT_AN_ID = "- Field 'stories -> 1 -> emits': Value error, 1 entry is not an identifier ('a b')"
NESTED = (
    "- Field 'stories -> 0 -> integration_points': Value error, the `api` of 2 `push` integration "
    "points is not an identifier ('calls the other side'; 'a b'): write each as the code spells it"
)
CONTAINER = "- Field 'stories -> 1 -> integration_points': Input should be a valid list"


def _write(path: Path, events: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def _result(seq: int, tool: str, **extra: Any) -> dict[str, Any]:
    return {
        "node": "tool",
        "phase": "result",
        "role": "architect_design[segment-1]",
        "seq": seq,
        "tool": tool,
        **extra,
    }


def _reask(role: str, segment: int, stories: list[dict[str, Any]], **counts: Any) -> dict[str, Any]:
    return {
        "node": "segment",
        "phase": "story_reask",
        "role": role,
        "segment": segment,
        "stories": stories,
        "taken": sum(1 for s in stories if s["taken"]),
        **counts,
    }


def _row(story: str, field: str, taken: bool) -> dict[str, Any]:
    return {"story": story, "field": field, "taken": taken}


def test_a_refusal_the_message_locates_at_a_nested_field_is_named_by_the_field() -> None:
    assert _rejected_fields(f"{HEADING}\n{NESTED}") == ["api"]
    # A refusal of the container itself, and of a leaf, stay under the last segment of the path.
    assert _rejected_fields(f"{HEADING}\n{CONTAINER}\n{TOO_LONG}\n{NOT_AN_ID}") == [
        "integration_points",
        "description",
        "emits",
    ]
    # A message naming the field its own path ends at changes nothing; prose that merely quotes a
    # word in backticks later in the sentence is not a field name.
    same = "- Field 'stories -> 0 -> emits': Value error, the `emits` of the story is prose"
    assert _rejected_fields(same) == ["emits"]
    later = "- Field 'stories -> 0 -> notes': Value error, write it as `METHOD /path` of the route"
    assert _rejected_fields(later) == ["notes"]
    assert _rejected_fields(None) == []


def test_the_dump_counts_the_nested_refusal_under_the_field(tmp_path: Path) -> None:
    x_dir = tmp_path / "task-x-1"
    _write(
        x_dir / "trace.jsonl",
        [
            _result(1, "StoryDetails", ok=False, error=f"{HEADING}\n{NESTED}\n{TOO_LONG}"),
            _result(2, "StoryDetails", ok=False, error=f"{HEADING}\n{NESTED}\n{CONTAINER}"),
            _result(3, "StoryDetails", ok=True),
        ],
    )
    trace = _trace(x_dir)
    assert trace is not None
    assert trace["output_tools"]["StoryDetails"]["rejected_fields"] == {
        "api": 2,
        "description": 1,
        "integration_points": 1,
    }


# The events below carry no once-per-entry total, and the block says so on every row, role and
# total rather than summing the per-field rows.
NOT_CARRIED = {"not_applicable": NO_ONCE_PER_ENTRY_TOTALS}
BEFORE_AA718 = {"not_identifiers": NOT_CARRIED, "stories_reasked": NOT_CARRIED}


def test_the_per_story_re_ask_events_yield_the_block() -> None:
    events = [
        _reask(
            "architect_design",
            1,
            [_row("S-1", "description", True), _row("S-2", "emits", False)],
            held=["S-3", "S-4"],
            emits_not_identifiers=2,
            api_not_identifiers=0,
            description_truncated=0,
        ),
        _reask(
            "architect_design",
            2,
            [_row("S-5", "api", True), _row("S-5", "description", False)],
            held=[],
            emits_not_identifiers=0,
            api_not_identifiers=0,
            description_truncated=1,
        ),
        _reask(
            "developer[S-1]",
            1,
            [_row("S-1", "api", False)],
            held=["S-9"],
            emits_not_identifiers=0,
            api_not_identifiers=3,
            description_truncated=0,
        ),
        {"node": "segment", "phase": "description_truncated", "role": "architect_design"},
    ]
    block = _story_reask(events)
    assert block["events"] == 3
    assert block["segments"] == [
        {
            "role": "architect_design",
            "segment": 1,
            "events": 1,
            "asked": 2,
            "taken": 1,
            "held": 2,
            "held_overlap": 0,
            "fields": {
                "description": {"asked": 1, "taken": 1},
                "emits": {"asked": 1, "taken": 0},
            },
            "emits_not_identifiers": 2,
            "api_not_identifiers": 0,
            "description_truncated": 0,
            **BEFORE_AA718,
        },
        {
            "role": "architect_design",
            "segment": 2,
            "events": 1,
            "asked": 2,
            "taken": 1,
            "held": 0,
            "held_overlap": 0,
            "fields": {"api": {"asked": 1, "taken": 1}, "description": {"asked": 1, "taken": 0}},
            "emits_not_identifiers": 0,
            "api_not_identifiers": 0,
            "description_truncated": 1,
            **BEFORE_AA718,
        },
        {
            "role": "developer[S-1]",
            "segment": 1,
            "events": 1,
            "asked": 1,
            "taken": 0,
            "held": 1,
            "held_overlap": 0,
            "fields": {"api": {"asked": 1, "taken": 0}},
            "emits_not_identifiers": 0,
            "api_not_identifiers": 3,
            "description_truncated": 0,
            **BEFORE_AA718,
        },
    ]
    assert block["by_role"] == {
        "architect_design": {
            "segments": 2,
            "asked": 4,
            "taken": 2,
            "held": 2,
            "held_overlap": 0,
            "stories_reasked": NOT_CARRIED,
        },
        "developer[S-1]": {
            "segments": 1,
            "asked": 1,
            "taken": 0,
            "held": 1,
            "held_overlap": 0,
            "stories_reasked": NOT_CARRIED,
        },
    }
    assert block["totals"] == {
        "asked": 5,
        "taken": 2,
        "held": 3,
        "held_overlap": 0,
        "fields": {
            "description": {"asked": 2, "taken": 1},
            "emits": {"asked": 1, "taken": 0},
            "api": {"asked": 2, "taken": 1},
        },
        "emits_not_identifiers": 2,
        "api_not_identifiers": 3,
        "description_truncated": 1,
        **BEFORE_AA718,
        # The same total read across events, and the segments with more than one event.
        "not_identifiers_across_events": NOT_CARRIED,
        "segments_repeated": 0,
    }


def test_two_events_of_one_segment_are_one_row_and_odd_shapes_never_raise() -> None:
    events = [
        _reask("architect_design", 1, [_row("S-1", "emits", True)], held=["S-2"]),
        _reask("architect_design", 1, [_row("S-3", "emits", False)], held="S-4"),
        {"node": "segment", "phase": "story_reask", "stories": "not a list"},
    ]
    block = _story_reask(events)
    first, odd = block["segments"]
    assert (first["events"], first["asked"], first["taken"], first["held"]) == (2, 2, 1, 1)
    assert first["emits_not_identifiers"] == 0, "an event before the count reads zero"
    assert (odd["role"], odd["segment"], odd["asked"]) == ("?", None, 0)
    assert block["events"] == 3 and block["totals"]["asked"] == 2


def test_a_trace_without_the_event_reads_not_applicable(tmp_path: Path) -> None:
    assert _story_reask([]) == {"not_applicable": NO_STORY_REASK}
    assert "AA-692" in NO_STORY_REASK and "refused" in NO_STORY_REASK
    x_dir = tmp_path / "task-x-1"
    _write(x_dir / "trace.jsonl", [_result(1, "StoryDetails", ok=True)])
    trace = _trace(x_dir)
    assert trace is not None and trace["story_reask"] == {"not_applicable": NO_STORY_REASK}
    _write(
        x_dir / "trace.jsonl",
        [_reask("architect_design", 1, [_row("S-1", "api", True)], held=[])],
    )
    read = _trace(x_dir)
    assert read is not None and read["story_reask"]["totals"]["fields"] == {
        "api": {"asked": 1, "taken": 1}
    }


def test_the_new_keys_are_documented() -> None:
    import autonomous_agent.harness.flow_facts as module

    flat = " ".join((module.__doc__ or "").split())
    assert "story_reask" in flat and "counts_exact" in flat

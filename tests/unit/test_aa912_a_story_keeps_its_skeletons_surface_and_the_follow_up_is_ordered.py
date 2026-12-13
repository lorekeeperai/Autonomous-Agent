"""A story keeps the surface its skeleton declared when the detail call does not restate it, and
the follow-up puts a bounded, ordered list.

(a) A detail answer may omit or empty `writes_under` for a story whose skeleton declared paths.
The assembly keeps the skeleton's paths there (`nodes/skeleton_writes.py`) and records the ids
(`writes_from_skeleton`, on the `segment`/`reconciled` event); paths the detail answer states
win. Only ever adds declared surface.

(b) Without a store caller every decision citing its own surface is `unchecked` and goes to the
follow-up. Its list is ordered by how a surface stands (`STATE_ORDER`: open first, unchecked
last), so the bound of `FOLLOWUP_MAX` cuts the least likely to matter; the cut ones are on the
event (`not_asked`); and the ask holds `FOLLOWUP_PROMPT_MAX_CHARS` itself - one line per story
always, shorter titles and fewer quoted paths only past the bound. Synthetic names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.contracts import Design
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import scope_followup
from autonomous_agent.nodes.scope import SCOPE_KEY
from autonomous_agent.nodes.scope_followup import (
    FOLLOWUP_MAX,
    FOLLOWUP_PHASE,
    FOLLOWUP_PROMPT_MAX_CHARS,
    STATE_ORDER,
    Left,
    followup_prompt,
    within_bound,
)
from autonomous_agent.nodes.segments import (
    ARCHITECT_NODE,
    DESIGN_SEGMENTS,
    SEGMENT_RECONCILED,
    TRACE_NODE,
    DesignSketch,
    StoryDetails,
    assemble_design,
    author_in_segments,
)
from autonomous_agent.nodes.skeleton_writes import WRITES_FROM_SKELETON_KEY, kept_writes
from tests.unit.test_aa882_not_needed_answers_only_a_citation_outside_its_surface import (
    HELD,
    INSIDE,
    STASH,
)
from tests.unit.test_segments import StubAgent, design_sketch, skeleton, story
from tests.unit.test_task_gate import _ledger

LEDGER_PATHS = ["ledger-service/src/"]
SLOT_PATHS = ["slot-service/src/main/", "slot-service/src/test/"]


def _sketch(**writes: list[str]) -> DesignSketch:
    base = design_sketch(*writes)
    return base.model_copy(
        update={
            "stories": [
                skeleton(sid).model_copy(update={"writes_under": paths})
                for sid, paths in writes.items()
            ]
        }
    )


def _detail(sid: str, writes: list[str] | None = None) -> Any:
    return story(sid).model_copy(update={"writes_under": list(writes or [])})


# --- (a) the skeleton's surface -------------------------------------------------------------------


def test_assembly_keeps_the_skeletons_paths_a_detail_answer_did_not_restate() -> None:
    sketch = _sketch(S1=LEDGER_PATHS, S2=SLOT_PATHS, S3=[])
    stated = ["ledger-service/src/main/java/Desk.java"]
    stories, ids = kept_writes(
        sketch.stories, [_detail("S1", stated), _detail("S2"), _detail("S3")]
    )
    assert ids == ["S2"]
    assert [s.writes_under for s in stories] == [stated, SLOT_PATHS, []]
    # Paths the detail answer states win - also when the skeleton had others.
    assert stories[0].writes_under == stated
    # A story of no skeleton is not touched (the assembly refuses it by its own rule).
    assert kept_writes(sketch.stories, [_detail("S9")]) == ([_detail("S9")], [])


def test_the_assembled_design_holds_the_surface_and_says_where_it_came_from() -> None:
    sketch = _sketch(S1=LEDGER_PATHS, S2=SLOT_PATHS)
    repairs: list[Any] = []
    design = assemble_design(
        sketch, [[_detail("S1", LEDGER_PATHS)], [_detail("S2")]], findings=repairs
    )
    assert [s.writes_under for s in design.stories] == [LEDGER_PATHS, SLOT_PATHS]
    assert [(r.kind, r.story) for r in repairs] == [("writes", "S2")]
    assert "S2" in repairs[0].text and "skeleton" in repairs[0].text
    # Nothing to keep: no finding, and the design is not changed.
    none: list[Any] = []
    same = assemble_design(
        sketch, [[_detail("S1", LEDGER_PATHS), _detail("S2", SLOT_PATHS)]], findings=none
    )
    assert none == [] and [s.writes_under for s in same.stories] == [LEDGER_PATHS, SLOT_PATHS]


async def test_the_segment_event_records_the_stories_that_kept_a_skeletons_paths(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    agent = StubAgent(
        [
            _sketch(S1=LEDGER_PATHS, S2=SLOT_PATHS),
            StoryDetails(stories=[_detail("S1", LEDGER_PATHS)]),
            StoryDetails(stories=[_detail("S2")]),  # the detail call does not restate the paths
        ]
    )
    design = await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert isinstance(design, Design)
    assert [s.writes_under for s in design.stories] == [LEDGER_PATHS, SLOT_PATHS]
    [event] = [
        e
        for e in read_trace(led)
        if e.get("node") == TRACE_NODE and e.get("phase") == SEGMENT_RECONCILED
    ]
    assert event[WRITES_FROM_SKELETON_KEY] == ["S2"]
    assert event["supplied"] == [] and event["dropped"] == []


async def test_a_design_whose_details_restate_every_path_writes_no_such_event(
    tmp_path: Path,
) -> None:
    led, _ = _ledger(tmp_path)
    agent = StubAgent(
        [_sketch(S1=LEDGER_PATHS), StoryDetails(stories=[_detail("S1", LEDGER_PATHS)])]
    )
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led)
    assert [e for e in read_trace(led) if e.get("phase") == SEGMENT_RECONCILED] == []


# --- (b) the follow-up's list ---------------------------------------------------------------------


def _left(n: int, state: str) -> Left:
    return Left(f"part{n:02d}-service", "seat", state, "the seat is released again", "")


def test_the_list_is_ordered_by_how_a_surface_stands_then_by_surface() -> None:
    assert STATE_ORDER == (
        "open",
        "not_needed",
        "not_asked",
        "undecided",
        "decided",
        "unchecked",
    )
    mixed = [
        _left(1, "unchecked"),
        _left(2, "decided"),
        _left(3, "open"),
        _left(4, "unchecked"),
        _left(5, "not_needed"),
        _left(6, "undecided"),
        _left(7, "open"),
        _left(8, "not_asked"),
    ]
    ordered = scope_followup.in_order(mixed)
    assert [(i.state, i.surface[:6]) for i in ordered] == [
        ("open", "part03"),
        ("open", "part07"),
        ("not_needed", "part05"),
        ("not_asked", "part08"),
        ("undecided", "part06"),
        ("decided", "part02"),
        ("unchecked", "part01"),
        ("unchecked", "part04"),
    ]
    # The same list in any order gives the same ask.
    assert scope_followup.in_order(list(reversed(mixed))) == ordered


def test_the_bound_cuts_the_unchecked_ones_first() -> None:
    # No store caller: nine decisions stand unchecked, beside two surfaces left open.
    many = [*(_left(n, "unchecked") for n in range(9)), _left(20, "open"), _left(21, "open")]
    named, cut = within_bound(scope_followup.in_order(many))
    assert len(named) == FOLLOWUP_MAX and [i.state for i in named[:2]] == ["open", "open"]
    assert {i.state for i in cut} == {"unchecked"} and len(cut) == 3
    assert [i.surface for i in cut] == ["part06-service", "part07-service", "part08-service"]


async def test_without_a_store_the_event_says_which_surfaces_were_not_asked(
    tmp_path: Path, monkeypatch: Any
) -> None:
    led, _ = _ledger(tmp_path)
    led[SCOPE_KEY] = STASH
    monkeypatch.setattr(scope_followup, "FOLLOWUP_MAX", 0)
    sketch = _sketch(S1=LEDGER_PATHS).model_copy(update={"scope_decisions": [INSIDE]})
    agent = StubAgent([sketch, sketch, StoryDetails(stories=[_detail("S1", LEDGER_PATHS)])])
    await author_in_segments(agent, DESIGN_SEGMENTS, "brief", size=1, ledger=led, scope_lookup=HELD)
    [event] = [
        e
        for e in read_trace(led)
        if e.get("node") == ARCHITECT_NODE and e.get("phase") == FOLLOWUP_PHASE
    ]
    assert event["asked"] is False and event["issues"] == []
    assert [i["surface"] for i in event["not_asked"]] == ["slot-service"]
    assert event["not_asked"][0]["state"] in STATE_ORDER


def _wide_sketch(stories: int, paths: int, name_chars: int) -> DesignSketch:
    base = design_sketch("S1")
    return base.model_copy(
        update={
            "stories": [
                skeleton(f"S{n}").model_copy(
                    update={
                        "title": f"story {n} " + "t" * 200,
                        "requirement_ids": [f"R{r}" for r in range(1, 9)],
                        "writes_under": [
                            f"part{n:02d}-service/src/main/{'p' * name_chars}/{k}/"
                            for k in range(paths)
                        ],
                    }
                )
                for n in range(1, stories + 1)
            ]
        }
    )


def _asked(count: int = FOLLOWUP_MAX) -> list[Left]:
    return [
        Left(f"{'s' * 60}{n:02d}", "t" * 60, "decided", "n" * 400, "d" * 400) for n in range(count)
    ]


def test_the_ask_holds_its_maximum_and_keeps_a_line_per_story() -> None:
    assert FOLLOWUP_PROMPT_MAX_CHARS == 16000
    for stories, paths, name_chars in ((40, 12, 60), (120, 6, 40), (300, 3, 30)):
        sketch = _wide_sketch(stories, paths, name_chars)
        prompt = followup_prompt(sketch, _asked(), 5)
        assert len(prompt) <= FOLLOWUP_PROMPT_MAX_CHARS, (stories, paths, len(prompt))
        for n in range(1, stories + 1):
            assert f"\n- S{n} [" in prompt, "never a story dropped"
        for item in _asked():
            assert f"`{item.surface}`" in prompt, "never a surface dropped"
        assert "(+5 more surfaces, not asked here" in prompt
        assert scope_followup.LEFT_OPEN_SENTENCE in prompt


def test_an_ask_within_the_maximum_reads_as_it_did() -> None:
    # A story list of about 7,100 characters (18 stories, up
    # to 7 paths each): such an ask is not shortened by a character.
    sketch = _wide_sketch(18, 7, 30)
    prompt = followup_prompt(sketch, _asked(), 0)
    assert len(prompt) <= FOLLOWUP_PROMPT_MAX_CHARS
    for s in sketch.stories:
        title = s.title[:80] + f"…(+{len(s.title) - 80} more chars)"
        line = f"- {s.id} [{', '.join(s.requirement_ids)}] {title} - writes {', '.join(s.writes_under)}"
        assert line in prompt
    assert "more paths" not in prompt

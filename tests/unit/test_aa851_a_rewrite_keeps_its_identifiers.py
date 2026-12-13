"""A rewrite keeps its identifiers.

A story's description is the contract a Developer child builds from: a file, a route, a
signature or an error code that disappears from it is a part of the design that is not built.
The identifier check decides whatever the rewrite's length: of the rewrite and the first text's
cut, the one that keeps more of the first text's identifiers is loaded (the rewrite on a tie),
and the names the loaded text still lost are appended to it within the cap as one line
(`carry_lost_names`), so they reach the child. The plain cut paths - an accepted small overage,
the cut after a refused or failed re-ask - carry the names their cut lost the same way, and the
`description_truncated` row counts them. Never a refusal, never another model call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autonomous_agent.authoring import (
    CARRIED_NAMES_LEAD,
    CARRIED_NAMES_MAX_CHARS,
    DESCRIPTION_CAP_STATE,
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_OVERAGE_ACCEPTED_CHARS,
    DESCRIPTION_SHORT_REWRITE_CHARS,
    AuthoredStory,
    DescriptionCapState,
    carry_lost_names,
    identifiers_lost,
    truncate_at_sentence,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    IDENTIFIERS_LOST_NAMED,
    SEGMENT_DESCRIPTION_TRUNCATED,
    author_in_segments,
)
from tests.unit.test_aa813_length_reask_alone import (
    OTHER,
    SHORT,
    _agent,
    _described,
    _one,
    _reask_event,
)
from tests.unit.test_segment_description_cap import ScriptedModel
from tests.unit.test_segments import design_sketch
from tests.unit.test_task_gate import _ledger

#: A first text whose contract is in its first sentences: the sentence-end cut keeps all of it.
CONTRACT = (
    "Edit `src/ledger/Settle.java`: export `settle(order, clock)` and raise `E_DUPLICATE` on a "
    "repeat and LEDGER_CLOSED after the day closes. Config lives in conf/ledger.yaml. "
)
FIRST = CONTRACT + _described(DESCRIPTION_MAX_CHARS + 400 - len(CONTRACT))
#: A sentence past the cap of the first text: its cut loses the name.
TAIL = "It also writes `audit/trail.log` when done."


def _line(*names: str) -> str:
    return "\n\n" + CARRIED_NAMES_LEAD + ", ".join(f"`{n}`" for n in names) + "."


def _tailed(chars: int) -> str:
    """A text of `chars` characters that ends with `TAIL`."""
    return _described(chars - len(TAIL) - 1) + " " + TAIL


async def _design(model: ScriptedModel, tmp_path: Path) -> tuple[Any, Any]:
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    return design, led


def _script(first: str, *rewrites: Any) -> ScriptedModel:
    return ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=first), _one("S2", description=OTHER)]},
            ),
            *rewrites,
        ]
    )


def _truncated(led: Any) -> list[dict[str, Any]]:
    return [
        s
        for e in read_trace(led)
        if e.get("phase") == SEGMENT_DESCRIPTION_TRUNCATED
        for s in e["stories"]
    ]


# --- the carried line -----------------------------------------------------------------------


def test_a_text_that_lost_nothing_is_left_as_it_is() -> None:
    first = "Edit `Ledger.java`; raise `E_DUPLICATE`. " + "More prose. " * 10
    carried = carry_lost_names(first, "Raise E_DUPLICATE in Ledger.java.")
    assert carried.text == "Raise E_DUPLICATE in Ledger.java."
    assert carried.lost == 0 and carried.names == [] and carried.left == 0


def test_the_lost_names_are_appended_as_one_line() -> None:
    first = "Edit `Ledger.java`; export `settle(order)`; raise `E_DUPLICATE` and LEDGER_CLOSED."
    carried = carry_lost_names(first, "Export `settle(order)` in the ledger.")
    assert carried.text == "Export `settle(order)` in the ledger." + _line(
        "Ledger.java", "E_DUPLICATE", "LEDGER_CLOSED"
    )
    assert carried.lost == 3 and carried.left == 0
    assert carried.names == ["Ledger.java", "E_DUPLICATE", "LEDGER_CLOSED"]
    assert identifiers_lost(first, carried.text) == [], "every name of the first text is spelled"


def test_a_text_at_the_cap_gives_up_a_sentence_for_the_line_and_keeps_every_name() -> None:
    first = _tailed(DESCRIPTION_MAX_CHARS + 200)
    cut = truncate_at_sentence(first)
    assert len(cut) + len(_line("audit/trail.log")) > DESCRIPTION_MAX_CHARS, "no room as cut"
    carried = carry_lost_names(first, cut)
    assert len(carried.text) <= DESCRIPTION_MAX_CHARS, "within the cap"
    assert carried.text.endswith(_line("audit/trail.log"))
    body = carried.text.removesuffix(_line("audit/trail.log"))
    assert cut.startswith(body) and body.endswith("."), "the body ends at an earlier sentence end"
    assert carried.lost == 1 and carried.names == ["audit/trail.log"] and carried.left == 0
    assert identifiers_lost(first, carried.text) == []


def test_the_line_is_bounded_and_what_it_could_not_carry_is_counted() -> None:
    names = [f"mod{n}/File{n}.java" for n in range(60)]
    first = "Short body. " + " ".join(f"`{n}`" for n in names)
    carried = carry_lost_names(first, "Short body.")
    line = carried.text.removeprefix("Short body.")
    assert len(line) <= CARRIED_NAMES_MAX_CHARS
    assert carried.lost == 60 and 0 < len(carried.names) < 60
    assert carried.names == names[: len(carried.names)], "in the first text's order"
    assert carried.left == 60 - len(carried.names) == len(identifiers_lost(first, carried.text))


# --- the lone rewrite: the identifier check decides -----------------------------------------


async def test_a_rewrite_that_dropped_a_file_name_or_an_error_code_is_set_aside_whatever_its_length(
    tmp_path: Path,
) -> None:
    kept = _described(DESCRIPTION_MAX_CHARS - 200)
    assert len(kept) >= DESCRIPTION_SHORT_REWRITE_CHARS, "not a short rewrite"
    model = _script(FIRST, ("DescriptionRewrite", {"description": kept}))
    design, led = await _design(model, tmp_path)
    cut = truncate_at_sentence(FIRST)
    assert design.stories[0].description == cut, "the first text's cut: it lost nothing"
    assert not model.script and len(model.calls) == 3, "never another call"
    (row,) = _reask_event(led)["alone"]
    assert row["short"] is False
    assert row["identifiers_lost"] == 3
    assert row["identifiers_lost_names"] == [
        "src/ledger/Settle.java",
        "conf/ledger.yaml",
        "LEDGER_CLOSED",
    ]
    assert row["took"] == "first_cut" and row["cut_lost"] == 0 and row["taken"] is False
    assert "carried" not in row, "nothing was lost by the text loaded"
    assert _truncated(led) == [
        {"story": "S1", "from": len(FIRST), "to": len(cut), "rewrite_set_aside": True}
    ]


async def test_on_a_tie_the_rewrite_is_taken_and_carries_what_it_lost(tmp_path: Path) -> None:
    first = _tailed(DESCRIPTION_MAX_CHARS + 400)
    model = _script(first, ("DescriptionRewrite", {"description": SHORT}))
    design, led = await _design(model, tmp_path)
    assert design.stories[0].description == SHORT + _line("audit/trail.log")
    assert len(model.calls) == 3
    (row,) = _reask_event(led)["alone"]
    assert row["took"] == "rewrite" and row["taken"] is True
    assert row["identifiers_lost"] == 1 and row["cut_lost"] == 1
    assert row["carried"] == 1 and row["carried_names"] == ["audit/trail.log"]
    assert row["to"] == len(design.stories[0].description)
    assert _truncated(led) == []


async def test_when_both_lose_the_one_that_loses_fewer_is_taken_with_the_names(
    tmp_path: Path,
) -> None:
    # The cut loses the tail's name; the rewrite loses that and three of the contract's.
    first = CONTRACT + _tailed(DESCRIPTION_MAX_CHARS + 400 - len(CONTRACT))
    kept = _described(DESCRIPTION_MAX_CHARS - 200)
    model = _script(first, ("DescriptionRewrite", {"description": kept}))
    design, led = await _design(model, tmp_path)
    written = design.stories[0].description
    assert len(written) <= DESCRIPTION_MAX_CHARS
    assert written.startswith(CONTRACT) and written.endswith(_line("audit/trail.log"))
    assert identifiers_lost(first, written) == [], "no name of the first text is gone"
    assert len(model.calls) == 3
    (row,) = _reask_event(led)["alone"]
    assert row["took"] == "first_cut" and row["identifiers_lost"] == 4 and row["cut_lost"] == 1
    assert row["carried"] == 1 and row["carried_names"] == ["audit/trail.log"]
    assert _truncated(led) == [
        {
            "story": "S1",
            "from": len(first),
            "to": len(written),
            "rewrite_set_aside": True,
            "identifiers_lost": 1,
            "carried": 1,
        }
    ]


async def test_a_rewrite_that_kept_every_identifier_is_loaded_untouched(tmp_path: Path) -> None:
    model = _script(FIRST, ("DescriptionRewrite", {"description": CONTRACT.strip()}))
    design, led = await _design(model, tmp_path)
    assert design.stories[0].description == CONTRACT.strip()
    (row,) = _reask_event(led)["alone"]
    assert row["took"] == "rewrite" and row["identifiers_lost"] == 0 and row["cut_lost"] == 0
    assert "carried" not in row


async def test_the_carried_names_on_the_row_are_capped_and_their_count_is_not(
    tmp_path: Path,
) -> None:
    names = " ".join(f"`m{n}/F{n}.py`" for n in range(IDENTIFIERS_LOST_NAMED + 5))
    first = _described(DESCRIPTION_MAX_CHARS + 400 - len(names) - 1) + " " + names
    model = _script(first, ("DescriptionRewrite", {"description": SHORT}))
    design, led = await _design(model, tmp_path)
    assert identifiers_lost(first, design.stories[0].description) == []
    (row,) = _reask_event(led)["alone"]
    assert row["took"] == "rewrite", "a tie: the cut lost them too"
    assert row["carried"] == IDENTIFIERS_LOST_NAMED + 5
    assert len(row["carried_names"]) == IDENTIFIERS_LOST_NAMED


# --- the plain cut paths --------------------------------------------------------------------


async def test_a_lone_ask_that_fails_leaves_a_cut_that_carries_its_lost_names(
    tmp_path: Path,
) -> None:
    first = _tailed(DESCRIPTION_MAX_CHARS + 400)
    model = _script(first, ("NoSuchTool", {}), ("NoSuchTool", {}), ("NoSuchTool", {}))
    design, led = await _design(model, tmp_path)
    written = design.stories[0].description
    assert len(written) <= DESCRIPTION_MAX_CHARS and written.endswith(_line("audit/trail.log"))
    (row,) = _reask_event(led)["alone"]
    assert row["took"] == "first_cut" and row["why"] and row["taken"] is False
    assert row["carried"] == 1 and row["carried_names"] == ["audit/trail.log"]
    assert _truncated(led) == [
        {"story": "S1", "from": len(first), "to": len(written), "identifiers_lost": 1, "carried": 1}
    ]


async def test_a_rewrite_still_over_the_cap_is_cut_and_carries_what_its_cut_lost(
    tmp_path: Path,
) -> None:
    first = _tailed(DESCRIPTION_MAX_CHARS + 400)
    still = _tailed(DESCRIPTION_MAX_CHARS + 90)
    rewrite = ("DescriptionRewrite", {"description": still})
    model = _script(first, rewrite, rewrite)
    design, led = await _design(model, tmp_path)
    written = design.stories[0].description
    assert len(written) <= DESCRIPTION_MAX_CHARS and written.endswith(_line("audit/trail.log"))
    assert len(model.calls) == 4, "the one refusal of the lone rewrite, as before; no call more"
    (row,) = _reask_event(led)["alone"]
    assert row["took"] == "rewrite_cut" and row["refused_again"] is True
    assert row["identifiers_lost"] == 0, "the rewrite as written spelled it"
    assert row["cut_lost"] == 1 and row["carried"] == 1
    assert _truncated(led) == [
        {"story": "S1", "from": len(still), "to": len(written), "identifiers_lost": 1, "carried": 1}
    ]


def test_an_accepted_small_overage_carries_the_names_its_cut_lost() -> None:
    over = _tailed(DESCRIPTION_MAX_CHARS + DESCRIPTION_OVERAGE_ACCEPTED_CHARS)
    state = DescriptionCapState()
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        loaded = AuthoredStory.model_validate(_one("S1", description=over))
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    assert len(loaded.description) <= DESCRIPTION_MAX_CHARS
    assert loaded.description.endswith(_line("audit/trail.log"))
    assert identifiers_lost(over, loaded.description) == []
    assert state.truncated == [
        {
            "story": "S1",
            "from": len(over),
            "to": len(loaded.description),
            "asked": False,
            "identifiers_lost": 1,
            "carried": 1,
        }
    ]
    assert state.description_refused == [] and state.rejections == 0, "no re-ask"


def test_the_cut_after_a_refused_re_ask_carries_the_names_it_lost() -> None:
    over = _tailed(DESCRIPTION_MAX_CHARS + 400)
    state = DescriptionCapState()
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        with pytest.raises(ValidationError):
            AuthoredStory.model_validate(_one("S1", description=over))
        loaded = AuthoredStory.model_validate(_one("S1", description=over))
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    assert len(loaded.description) <= DESCRIPTION_MAX_CHARS
    assert loaded.description.endswith(_line("audit/trail.log"))
    assert state.truncated == [
        {
            "story": "S1",
            "from": len(over),
            "to": len(loaded.description),
            "identifiers_lost": 1,
            "carried": 1,
        }
    ]


def test_a_cut_that_lost_no_name_is_recorded_as_before() -> None:
    over = _described(DESCRIPTION_MAX_CHARS + 100)
    state = DescriptionCapState()
    token = DESCRIPTION_CAP_STATE.set(state)
    try:
        loaded = AuthoredStory.model_validate(_one("S1", description=over))
    finally:
        DESCRIPTION_CAP_STATE.reset(token)
    assert loaded.description == truncate_at_sentence(over), "nothing appended"
    assert state.truncated == [
        {"story": "S1", "from": len(over), "to": len(loaded.description), "asked": False}
    ]

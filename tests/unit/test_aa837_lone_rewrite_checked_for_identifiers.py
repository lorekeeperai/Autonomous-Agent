"""A lone rewrite of a description is checked against the first text.

A lone length re-ask hands the model one description and asks for a shorter one that keeps the
contract. The identifiers of the first text - backticked names, file paths, call signatures, error
codes (`contract_identifiers`) - that the rewrite does not spell are counted and named on the
ask's `alone` row (`identifiers_lost`, `identifiers_lost_names`, capped), and `took` says which
text was loaded. A rewrite of any length that lost identifiers is set aside for the first text's
sentence-end cut when that cut lost fewer of them: no refusal, no further call. The names the
loaded text lost are carried at its end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_SHORT_REWRITE_CHARS,
    truncate_at_sentence,
)
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    IDENTIFIERS_LOST_NAMED,
    SEGMENT_DESCRIPTION_TRUNCATED,
    author_in_segments,
    contract_identifiers,
    identifiers_lost,
)
from tests.unit.test_aa813_length_reask_alone import (
    LONG,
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
#: Under half the cap, and the path, the second code and the config file are gone.
THIN = "Export `settle(order, clock)`; raise `E_DUPLICATE` on a repeat."


async def _design(model: ScriptedModel, tmp_path: Path) -> tuple[Any, Any]:
    led, _ = _ledger(tmp_path)
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led
    )
    return design, led


def _script(first: str, rewrite: str) -> ScriptedModel:
    return ScriptedModel(
        [
            ("DesignSketch", design_sketch("S1", "S2").model_dump()),
            (
                "StoryDetails",
                {"stories": [_one("S1", description=first), _one("S2", description=OTHER)]},
            ),
            ("DescriptionRewrite", {"description": rewrite}),
        ]
    )


def test_the_identifiers_of_a_text_are_its_names_paths_signatures_and_codes() -> None:
    text = (
        "Edit `src/ledger/Settle.java` and conf/ledger.yaml. Export `settle(order, clock)`; "
        "the handler calls Ledger.close(day) and answers `POST /orders/{id}/settle`. Raise "
        "`E_DUPLICATE`, LEDGER_CLOSED or ERR-4012; see README.md. It is fast, e.g. at 3.5 ms."
    )
    assert contract_identifiers(text) == [
        "src/ledger/Settle.java",
        "settle",
        "POST",
        "/orders/{id}/settle",
        "E_DUPLICATE",
        "conf/ledger.yaml",
        "README.md",
        "LEDGER_CLOSED",
        "ERR-4012",
        "Ledger.close",
    ], "backticked names first, then paths, codes and signatures of the plain text, once each"
    assert contract_identifiers("It is fast, e.g. at 3.5 ms. No names (none) here.") == []
    assert contract_identifiers("") == []


def test_an_identifier_is_lost_when_the_rewrite_no_longer_spells_it() -> None:
    first = "Edit `Ledger.java`; export `settle(order)`; raise `E_DUPLICATE` and LEDGER_CLOSED."
    assert identifiers_lost(first, first) == []
    # Backticks, argument lists and order do not matter - the spelling of the name does.
    assert identifiers_lost(first, "LEDGER_CLOSED, E_DUPLICATE; settle(o) in Ledger.java") == []
    assert identifiers_lost(first, "Export `settle(order)` in the ledger.") == [
        "Ledger.java",
        "E_DUPLICATE",
        "LEDGER_CLOSED",
    ]


async def test_a_rewrite_that_kept_every_identifier_is_recorded_with_none_lost(
    tmp_path: Path,
) -> None:
    design, led = await _design(_script(LONG, SHORT), tmp_path)
    assert design.stories[0].description == SHORT
    (row,) = _reask_event(led)["alone"]
    assert row["short"] is True and row["taken"] is True
    assert row["identifiers_lost"] == 0 and row["identifiers_lost_names"] == []
    assert row["took"] == "rewrite"


async def test_a_short_rewrite_that_lost_identifiers_gives_way_to_the_first_texts_cut(
    tmp_path: Path,
) -> None:
    model = _script(FIRST, THIN)
    design, led = await _design(model, tmp_path)
    cut = truncate_at_sentence(FIRST)
    assert len(THIN) < DESCRIPTION_SHORT_REWRITE_CHARS
    assert design.stories[0].description == cut, "the first text's sentence-end cut is loaded"
    assert not model.script and len(model.calls) == 3, "never another call"

    event = _reask_event(led)
    (row,) = event["alone"]
    assert row["short"] is True
    assert row["identifiers_lost"] == 3
    assert row["identifiers_lost_names"] == [
        "src/ledger/Settle.java",
        "conf/ledger.yaml",
        "LEDGER_CLOSED",
    ]
    assert row["took"] == "first_cut" and row["cut_lost"] == 0
    assert row["taken"] is False and row["to"] == len(cut)
    assert event["stories"] == [
        {"story": "S1", "field": "description", "taken": False, "alone": True}
    ]
    (truncated,) = [e for e in read_trace(led) if e.get("phase") == SEGMENT_DESCRIPTION_TRUNCATED]
    assert truncated["stories"] == [
        {"story": "S1", "from": len(FIRST), "to": len(cut), "rewrite_set_aside": True}
    ]


async def test_a_short_rewrite_stands_when_the_cut_would_lose_as_much(tmp_path: Path) -> None:
    # The lost name sits past the cap of the first text: its cut loses it too.
    tail = "It also writes `audit/trail.log` when done."
    first = _described(DESCRIPTION_MAX_CHARS + 400 - len(tail) - 1) + " " + tail
    design, led = await _design(_script(first, SHORT), tmp_path)
    # The rewrite stands and the name both texts lost is carried at its end.
    assert design.stories[0].description.startswith(SHORT)
    assert design.stories[0].description.endswith("`audit/trail.log`.")
    (row,) = _reask_event(led)["alone"]
    assert row["short"] is True and row["identifiers_lost_names"] == ["audit/trail.log"]
    assert row["took"] == "rewrite" and row["cut_lost"] == 1 and row["taken"] is True


async def test_a_rewrite_that_is_not_short_is_weighed_too_and_its_losses_recorded(
    tmp_path: Path,
) -> None:
    # The check decides whatever the length - the
    # first text's cut lost nothing, so it stands.
    kept = _described(DESCRIPTION_MAX_CHARS - 200)
    design, led = await _design(_script(FIRST, kept), tmp_path)
    assert design.stories[0].description == truncate_at_sentence(FIRST)
    (row,) = _reask_event(led)["alone"]
    assert row["short"] is False and row["took"] == "first_cut" and row["taken"] is False
    assert row["identifiers_lost"] == 3 and row["cut_lost"] == 0, "never a refusal"


async def test_the_names_recorded_are_capped_and_the_count_is_not(tmp_path: Path) -> None:
    names = " ".join(f"`mod{n}/File{n}.java`" for n in range(IDENTIFIERS_LOST_NAMED + 5))
    first = _described(DESCRIPTION_MAX_CHARS + 400 - len(names) - 1) + " " + names
    _, led = await _design(_script(first, _described(DESCRIPTION_MAX_CHARS - 200)), tmp_path)
    (row,) = _reask_event(led)["alone"]
    assert row["identifiers_lost"] == IDENTIFIERS_LOST_NAMED + 5
    assert len(row["identifiers_lost_names"]) == IDENTIFIERS_LOST_NAMED

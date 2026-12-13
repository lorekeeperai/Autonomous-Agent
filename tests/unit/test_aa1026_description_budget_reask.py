"""A story description over its budget is asked for once.

A description longer than the design's description budget and inside the hard cap is asked for
again with the story alone: one request that states the budget and asks for the boundary
contract only. The second answer is loaded whatever its length, one trace event says what the
ask did, and a story is never asked twice.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from autonomous_agent.authoring import (
    DESCRIPTION_MAX_CHARS,
    DESCRIPTION_OVERAGE_ACCEPTED_CHARS,
    DescriptionRewrite,
)
from autonomous_agent.contracts import Design
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.segments import (
    BUDGET_REASK_NODE,
    BUDGET_REASK_PHASE,
    DESCRIPTION_BUDGET_CHARS,
    DESIGN_SEGMENTS,
    LONE_REQUEST_MAX_CHARS,
    LONE_SYSTEM_PROMPT,
    SEGMENT_STORY_REASK,
    author_in_segments,
    budget_reask_prompt,
    segment_output_models,
)
from autonomous_agent.verbosity import FIELD_BUDGETS
from tests.unit.test_aa867_a_lone_reask_is_small import (
    MeasuringModel,
    _agent,
    _described,
    _one,
    _text,
)
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

#: Over the budget and inside the hard cap.
WORDY = _described(DESCRIPTION_BUDGET_CHARS + 600)
#: A boundary contract within the budget that spells every identifier of `WORDY`.
CONTRACT = "`settle(order)` settles an order once; a repeat raises `E_DUPLICATE`."
WITHIN = "Edit `Report.java`; export `summary(day)` for the reports page."


def _events(led: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(led)
        if e.get("node") == BUDGET_REASK_NODE and e.get("phase") == BUDGET_REASK_PHASE
    ]


def _script(*answers: tuple[str, dict[str, Any]], stories: list[dict[str, Any]]) -> MeasuringModel:
    idents = [s["id"] for s in stories]
    return MeasuringModel(
        [
            ("DesignSketch", design_sketch(*idents).model_dump()),
            ("StoryDetails", {"stories": stories}),
            *answers,
        ]
    )


def test_the_budget_is_the_design_description_budget_under_the_hard_cap() -> None:
    assert DESCRIPTION_BUDGET_CHARS == FIELD_BUDGETS[Design.__name__]["description"]
    assert DESCRIPTION_BUDGET_CHARS < len(WORDY) <= DESCRIPTION_MAX_CHARS
    assert (BUDGET_REASK_NODE, BUDGET_REASK_PHASE) == ("design", "description_budget_reask")


def test_the_request_states_the_budget_and_asks_for_the_boundary_contract_only() -> None:
    prompt = budget_reask_prompt("S1", "Settle an order", WORDY)
    head = prompt.split("## The description as you wrote it")[0]
    assert "Story S1: Settle an order" in head
    assert f"{len(WORDY):,} characters" in head, "the measured length"
    assert f"the budget is {DESCRIPTION_BUDGET_CHARS:,} characters" in head
    assert "boundary contract only" in head
    assert all(word in head for word in ("routes", "shapes", "state names", "limits"))
    assert "Implementation detail" in head and "Open questions:" in head
    assert prompt.endswith(WORDY)
    assert "Segment " not in prompt and "Overview" not in prompt


async def test_a_description_over_its_budget_is_asked_for_once_alone(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    assert settings.description_budget_reask is True
    model = _script(
        ("DescriptionRewrite", {"description": CONTRACT}),
        stories=[_one("S1", description=WORDY), _one("S2", description=WITHIN)],
    )
    agent = _agent(model, led)
    design = await author_in_segments(
        agent, DESIGN_SEGMENTS, "brief", size=2, ledger=led, settings=settings
    )
    assert [s.description for s in design.stories] == [CONTRACT, WITHIN]
    assert not model.script and len(model.calls) == 3, "sketch, details, one lone ask"

    alone = model.calls[2]
    assert alone["tool_specs"] == [DescriptionRewrite.__name__], "the one output tool"
    assert alone["system_prompt"] == LONE_SYSTEM_PROMPT
    assert len(alone["messages"]) == 1
    request = _text(alone["messages"])
    assert request == budget_reask_prompt("S1", story("S1").title, WORDY)
    assert alone["chars"] <= LONE_REQUEST_MAX_CHARS + len(WORDY), "a lone request's size"
    assert DescriptionRewrite in segment_output_models(DESIGN_SEGMENTS.role)

    (event,) = _events(led)
    assert event["story"] == "S1"
    assert (event["before"], event["after"]) == (len(WORDY), len(CONTRACT))
    assert not [
        e for e in read_trace(led) if e.get("phase") == SEGMENT_STORY_REASK
    ], "the hard cap refused nothing"


async def test_the_second_answer_is_accepted_whatever_its_length(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    still = _described(DESCRIPTION_BUDGET_CHARS + 300)
    model = _script(
        ("DescriptionRewrite", {"description": still}),
        stories=[_one("S1", description=WORDY)],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    (written,) = design.stories
    assert written.description == still, "over its budget, loaded as it was sent"
    assert not model.script and len(model.calls) == 3, "no further ask"
    (event,) = _events(led)
    assert (event["before"], event["after"]) == (len(WORDY), len(still))


async def test_a_second_answer_over_the_hard_cap_follows_the_caps_rule_and_ends_there(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    longer = _described(DESCRIPTION_MAX_CHARS + 90)
    model = _script(
        ("DescriptionRewrite", {"description": longer}),
        ("DescriptionRewrite", {"description": longer}),
        stories=[_one("S1", description=WORDY)],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    (written,) = design.stories
    assert len(written.description) <= DESCRIPTION_MAX_CHARS
    assert not model.script and len(model.calls) == 4, "refused once with its figures, then cut"
    (event,) = _events(led)
    assert event["before"] == len(WORDY) and event["after"] == len(written.description)


async def test_a_failed_ask_keeps_the_first_answer_and_is_not_repeated(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(
        ("NoSuchTool", {}),
        ("NoSuchTool", {}),
        ("NoSuchTool", {}),
        stories=[_one("S1", description=WORDY)],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == WORDY
    (event,) = _events(led)
    assert event["before"] == event["after"] == len(WORDY) and event["why"]


async def test_a_name_the_rewrite_dropped_is_carried_so_the_design_still_reaches_it(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(
        ("DescriptionRewrite", {"description": "`settle(order)` settles an order once."}),
        stories=[_one("S1", description=WORDY)],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert "`E_DUPLICATE`" in design.stories[0].description
    (event,) = _events(led)
    assert event["carried"] == 1 and event["after"] == len(design.stories[0].description)


async def test_a_story_is_asked_at_most_once_per_run(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    still = _described(DESCRIPTION_BUDGET_CHARS + 300)
    first = _script(
        ("DescriptionRewrite", {"description": still}),
        stories=[_one("S1", description=WORDY)],
    )
    await author_in_segments(
        _agent(first, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    again = _script(stories=[_one("S1", description=WORDY)])
    design = await author_in_segments(
        _agent(again, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == WORDY
    assert len(again.calls) == 2, "the same run authored the story again: no second budget ask"
    assert len(_events(led)) == 1


async def test_a_story_asked_again_for_the_hard_cap_is_not_asked_for_its_budget(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    over_cap = _described(DESCRIPTION_MAX_CHARS + DESCRIPTION_OVERAGE_ACCEPTED_CHARS + 60)
    rewrite = _described(DESCRIPTION_BUDGET_CHARS + 400)
    model = _script(
        ("DescriptionRewrite", {"description": rewrite}),
        stories=[_one("S1", description=over_cap)],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == rewrite, "over its budget, inside the cap"
    assert not model.script and len(model.calls) == 3, "the cap's own re-ask and no other"
    assert _events(led) == []


async def test_a_description_cut_for_a_small_overage_is_not_asked_for_its_budget(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(stories=[_one("S1", description=_described(DESCRIPTION_MAX_CHARS + 40))])
    await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert len(model.calls) == 2 and _events(led) == []


async def test_a_description_within_its_budget_is_not_asked_for(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(stories=[_one("S1", description=_described(DESCRIPTION_BUDGET_CHARS))])
    await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert len(model.calls) == 2 and _events(led) == []


async def test_the_setting_switches_the_ask_off(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(stories=[_one("S1", description=WORDY)])
    design = await author_in_segments(
        _agent(model, led),
        DESIGN_SEGMENTS,
        "brief",
        size=1,
        ledger=led,
        settings=replace(settings, description_budget_reask=False),
    )
    assert design.stories[0].description == WORDY
    assert len(model.calls) == 2 and _events(led) == []

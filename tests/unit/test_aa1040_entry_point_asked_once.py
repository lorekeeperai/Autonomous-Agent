"""A story whose entry point leaves a question about its caller is asked about once.

After the story details are authored, a story that opens an entry point without a caller, or
opens one to the end user that changes state, is asked again alone with the finding's text: the
answer names the caller of each entry point in a `Callers:` line of the description, states what
stops a caller acting on another's record, or narrows the caller. The second answer is accepted,
a story is asked once per run, and one trace event carries the finding counts before and after.
An assumed identifier is corrected by a deviation that names its leaf.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.authoring import DESCRIPTION_MAX_CHARS, DescriptionRewrite
from autonomous_agent.contracts import Deviation, IntegrationPoint, UserStory
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes.design_checks import (
    CALLERS_LINE,
    ENTRY_POINT_OPEN_TO_END_USER,
    ENTRY_POINT_WITHOUT_CALLER,
    assumed_deviations,
    design_check_findings,
    entry_point_findings,
    entry_points,
    split_callers,
    stated_caller,
)
from autonomous_agent.nodes.segments import (
    BUDGET_REASK_PHASE,
    DESCRIPTION_BUDGET_CHARS,
    DESIGN_SEGMENTS,
    ENTRY_POINT_REASK_NODE,
    ENTRY_POINT_REASK_PHASE,
    LONE_REQUEST_MAX_CHARS,
    LONE_SYSTEM_PROMPT,
    SEGMENT_STORY_REASK,
    author_in_segments,
    entry_point_reask_prompt,
)
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_aa867_a_lone_reask_is_small import (
    MeasuringModel,
    _agent,
    _described,
    _one,
    _text,
)
from tests.unit.test_segments import design_sketch, story
from tests.unit.test_task_gate import _ledger

ROUTE = "POST /orders/{id}/settle"
API = "OrderService.settle"
FIRST = "Edit `Orders.java`; the route settles an order and sets its status to `SETTLED`."
ANSWERED = f"{FIRST}\nCallers: `{ROUTE}` - billing-service; `{API}` - billing-service"


def _point(**kw: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "service": "orders",
        "api": API,
        "direction": "push",
        "evidence": "orders@main::svc.f",
    }
    return fields | kw


def _open(ident: str = "S1", **changes: Any) -> dict[str, Any]:
    """A story that emits a route and writes through a `push` point, and names no caller."""
    fields: dict[str, Any] = {
        "description": FIRST,
        "emits": [ROUTE],
        "integration_points": [_point()],
    }
    return _one(ident, **(fields | changes))


def _as_story(fields: dict[str, Any]) -> UserStory:
    return UserStory.model_validate(fields)


def _events(led: Any) -> list[dict[str, Any]]:
    return [
        e
        for e in read_trace(led)
        if e.get("node") == ENTRY_POINT_REASK_NODE and e.get("phase") == ENTRY_POINT_REASK_PHASE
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


# --- the checks on one story ----------------------------------------------------------------------


def test_the_two_entry_point_checks_run_on_one_authored_story() -> None:
    assert (ENTRY_POINT_REASK_NODE, ENTRY_POINT_REASK_PHASE) == ("design", "entry_point_reask")
    subject = _as_story(_open())
    assert entry_points(subject) == [ROUTE, API]
    assert [f.kind for f in entry_point_findings(subject)] == [ENTRY_POINT_WITHOUT_CALLER]

    open_to_all = _as_story(_open(integration_points=[_point(caller="End  user")]))
    assert [f.kind for f in entry_point_findings(open_to_all)] == [ENTRY_POINT_OPEN_TO_END_USER]

    assert entry_point_findings(story("S1")) == [], "a story that opens nothing"
    assert entry_point_findings(None) == [] and entry_point_findings({"id": "S1"}) == []
    # The per-story findings are the design's own for these two kinds.
    design = design_gate_fixtures.design(subject, open_to_all.model_copy(update={"id": "S2"}))
    assert [f.kind for f in design_check_findings(design)] == [
        ENTRY_POINT_WITHOUT_CALLER,
        ENTRY_POINT_OPEN_TO_END_USER,
    ]


def test_a_callers_line_that_names_each_entry_point_answers_the_missing_caller() -> None:
    assert CALLERS_LINE == "Callers:"
    answered = _as_story(_open(description=ANSWERED))
    assert stated_caller(answered, ROUTE) == "billing-service"
    assert stated_caller(answered, API) == "billing-service"
    assert entry_point_findings(answered) == []

    # One entry point named, the other not: the finding lists what is left.
    half = _as_story(_open(description=f"{FIRST}\nCallers: `{API}` - operator"))
    (finding,) = entry_point_findings(half)
    assert finding.kind == ENTRY_POINT_WITHOUT_CALLER
    assert f"`{ROUTE}`" in finding.text and f"`{API}`" not in finding.text

    # A longer path or name that only holds the entry point does not name it.
    other = f"{FIRST}\nCallers: `{ROUTE}/lines` - operator; `Other{API}` - operator"
    assert stated_caller(_as_story(_open(description=other)), ROUTE) == ""
    assert stated_caller(_as_story(_open(description=other)), API) == ""

    # A line without a caller, and the word elsewhere in the text, answer nothing.
    for text in (f"{FIRST}\nCallers: `{API}`", f"{FIRST} Callers: `{API}` - operator"):
        only = _as_story(_open(emits=[], description=text))
        assert [f.kind for f in entry_point_findings(only)] == [ENTRY_POINT_WITHOUT_CALLER]


def test_a_story_with_one_entry_point_is_answered_by_a_line_that_names_only_the_caller() -> None:
    lone = _as_story(_open(emits=[], description=f"{FIRST}\ncallers: operator"))
    assert stated_caller(lone, API) == "operator"
    assert entry_point_findings(lone) == []
    two = _as_story(_open(description=f"{FIRST}\nCallers: operator"))
    assert [f.kind for f in entry_point_findings(two)] == [ENTRY_POINT_WITHOUT_CALLER]


def test_a_stated_caller_opens_or_narrows_an_entry_point() -> None:
    # Stated as the end user, the point is checked as one open to the end user.
    stated = _as_story(_open(emits=[], description=f"{FIRST}\nCallers: `{API}` - the end user"))
    assert [f.kind for f in entry_point_findings(stated)] == [ENTRY_POINT_OPEN_TO_END_USER]
    # Narrowed in the description, a point recorded as open to the end user is answered.
    narrowed = _as_story(
        _open(
            emits=[],
            integration_points=[_point(caller="end user")],
            description=f"{FIRST}\nCallers: `{API}` - operator",
        )
    )
    assert entry_point_findings(narrowed) == []
    # The line itself names no state change.
    plain = _as_story(
        _open(
            emits=[],
            integration_points=[_point(api="OrderService.list", caller="end user")],
            description="Lists the orders.\nCallers: `OrderService.list` - end user, any status",
        )
    )
    assert entry_point_findings(plain) == []


def test_the_callers_lines_are_split_from_the_text() -> None:
    assert split_callers(ANSWERED) == (FIRST, ANSWERED.splitlines()[1])
    assert split_callers(FIRST) == (FIRST, "")


# --- the ask --------------------------------------------------------------------------------------


def test_the_request_holds_the_finding_and_asks_for_the_caller_and_the_guard() -> None:
    findings = entry_point_findings(_as_story(_open()))
    prompt = entry_point_reask_prompt("S1", "Settle an order", FIRST, findings, [ROUTE, API])
    head = prompt.split("## The description as you wrote it")[0]
    assert "Story S1: Settle an order" in head
    assert all(f.text in head for f in findings), "the finding's text"
    assert f"`{ROUTE}`" in head and f"`{API}`" in head
    assert "starting `Callers:`" in head
    assert "what stops a caller acting on another's record" in head
    assert "narrow the caller" in head
    assert prompt.endswith(FIRST)
    assert "Segment " not in prompt and "Overview" not in prompt


async def test_a_story_with_an_entry_point_finding_is_asked_once_alone(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(
        ("DescriptionRewrite", {"description": ANSWERED}),
        stories=[_open("S1"), _one("S2")],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led, settings=settings
    )
    assert [s.description for s in design.stories] == [ANSWERED, story("S2").description]
    assert not model.script and len(model.calls) == 3, "sketch, details, one lone ask"

    alone = model.calls[2]
    assert alone["tool_specs"] == [DescriptionRewrite.__name__], "the one output tool"
    assert alone["system_prompt"] == LONE_SYSTEM_PROMPT
    assert len(alone["messages"]) == 1
    subject = _as_story(_open("S1"))
    assert _text(alone["messages"]) == entry_point_reask_prompt(
        "S1", subject.title, FIRST, entry_point_findings(subject), entry_points(subject)
    )
    assert alone["chars"] <= LONE_REQUEST_MAX_CHARS + len(FIRST), "a lone request's size"

    (event,) = _events(led)
    assert event["story"] == "S1" and event["kinds"] == [ENTRY_POINT_WITHOUT_CALLER]
    assert (event["before"], event["after"]) == (1, 0)
    assert entry_point_findings(design.stories[0]) == []
    assert not [e for e in read_trace(led) if e.get("phase") == SEGMENT_STORY_REASK]


async def test_the_second_answer_is_accepted_with_its_finding_standing(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    guarded = f"{FIRST} A caller settles only an order it owns, else `E_FORBIDDEN`."
    model = _script(
        ("DescriptionRewrite", {"description": guarded}),
        stories=[_open("S1", emits=[], integration_points=[_point(caller="end user")])],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == guarded
    assert not model.script and len(model.calls) == 3, "no further ask"
    (event,) = _events(led)
    assert event["kinds"] == [ENTRY_POINT_OPEN_TO_END_USER]
    assert (event["before"], event["after"]) == (1, 1)
    assert "what stops a caller acting on another's record" in _text(model.calls[2]["messages"])


async def test_a_story_is_asked_about_its_entry_points_once_per_run(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    first = _script(("DescriptionRewrite", {"description": FIRST}), stories=[_open("S1")])
    await author_in_segments(
        _agent(first, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    again = _script(stories=[_open("S1")])
    design = await author_in_segments(
        _agent(again, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == FIRST
    assert len(again.calls) == 2, "the same run authored the story again: no second ask"
    (event,) = _events(led)
    assert (event["before"], event["after"]) == (1, 1)


async def test_a_story_over_its_budget_is_asked_for_both_in_one_request(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    wordy = _described(DESCRIPTION_BUDGET_CHARS + 600)
    model = _script(
        ("DescriptionRewrite", {"description": ANSWERED}),
        stories=[_open("S1", description=wordy)],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert not model.script and len(model.calls) == 3, "sketch, details, one ask for both"
    request = _text(model.calls[2]["messages"])
    subject = _as_story(_open("S1", description=wordy))
    assert request == entry_point_reask_prompt(
        "S1",
        subject.title,
        wordy,
        entry_point_findings(subject),
        entry_points(subject),
        over_budget=True,
    )
    assert f"the budget is {DESCRIPTION_BUDGET_CHARS:,}" in request
    assert "Keep the rest of the description as it is" not in request
    assert design.stories[0].description.splitlines()[-1] == ANSWERED.splitlines()[1]
    assert entry_point_findings(design.stories[0]) == []
    asks = (BUDGET_REASK_PHASE, ENTRY_POINT_REASK_PHASE)
    asked = [e for e in read_trace(led) if e.get("phase") in asks]
    assert sorted(e["phase"] for e in asked) == sorted(asks), "one event of each kind"
    budget = next(e for e in asked if e["phase"] == BUDGET_REASK_PHASE)
    assert budget["with"] == ENTRY_POINT_REASK_PHASE
    loaded = len(design.stories[0].description)
    assert (budget["before"], budget["after"]) == (len(wordy), loaded)
    assert loaded <= DESCRIPTION_BUDGET_CHARS
    assert _events(led)[0]["after"] == 0


async def test_a_story_inside_its_budget_is_asked_about_its_entry_point_only(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(("DescriptionRewrite", {"description": ANSWERED}), stories=[_open("S1")])
    await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    request = _text(model.calls[2]["messages"])
    assert "Keep the rest of the description as it is" in request
    assert "longer than its budget" not in request
    assert not [e for e in read_trace(led) if e.get("phase") == BUDGET_REASK_PHASE]


async def test_an_answer_over_the_cap_keeps_its_callers_line(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    callers = ANSWERED.splitlines()[1]
    longer = f"{_described(DESCRIPTION_MAX_CHARS + 90)}\n{callers}"
    model = _script(
        ("DescriptionRewrite", {"description": longer}),
        ("DescriptionRewrite", {"description": longer}),
        stories=[_open("S1")],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    written = design.stories[0].description
    assert len(written) <= DESCRIPTION_MAX_CHARS and written.endswith(callers)
    assert "`Orders.java`" in written and "`SETTLED`" in written, "the first text's names"
    (event,) = _events(led)
    assert event["cut"] is True and (event["before"], event["after"]) == (1, 0)


async def test_a_failed_ask_keeps_the_first_answer_and_is_not_repeated(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    model = _script(
        ("NoSuchTool", {}), ("NoSuchTool", {}), ("NoSuchTool", {}), stories=[_open("S1")]
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == FIRST
    (event,) = _events(led)
    assert (event["before"], event["after"]) == (1, 1) and event["why"]


async def test_a_story_without_a_finding_is_not_asked(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    named = _open("S1", integration_points=[_point(caller="billing-service")])
    model = _script(stories=[named, _open("S2", description=ANSWERED)])
    await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=2, ledger=led, settings=settings
    )
    assert len(model.calls) == 2 and _events(led) == []


# --- assumed identifiers --------------------------------------------------------------------------


def _deviation(design_said: str) -> Deviation:
    return Deviation(design_said=design_said, built="what the code holds", why="the body differs")


def _assuming(*assumed: str, ident: str = "S-1") -> UserStory:
    return UserStory(
        id=ident,
        requirement_ids=["R-1"],
        title=ident,
        description="Adds a read of the order list.",
        integration_points=[IntegrationPoint(**_point(direction="pull"))],
        test_plan=["the list is returned"],
        measurable_done="the test passes",
        assumed=list(assumed),
    )


def test_a_deviation_that_names_the_leaf_of_an_assumed_identifier_corrects_it() -> None:
    design = design_gate_fixtures.design(
        _assuming("OrderRepository.findOpen", "Ledger#post", "billing::Invoice", "a.b.id")
    )
    for said in (
        "S-1 description: `findOpen` returns a page",
        "the design's post takes two arguments",
        "S-1: Invoice is a record, not a class",
    ):
        assert assumed_deviations(design, [_deviation(said)]) == {"assumed": 4, "corrected": 1}
    # A leaf inside another word, and a leaf under three characters, correct nothing.
    for said in ("`findOpenOrders` and `repost` exist", "the id is a string"):
        assert assumed_deviations(design, [_deviation(said)]) == {"assumed": 4, "corrected": 0}
    # The whole name still corrects it, and a named story still bounds the correction.
    assert assumed_deviations(design, [_deviation("`a.b.id` is a string")])["corrected"] == 1
    assert assumed_deviations(design, [_deviation("S-9: findOpen")])["corrected"] == 1
    two = design_gate_fixtures.design(
        _assuming("Ledger.post"), _assuming("Ledger.post", ident="S-2")
    )
    assert assumed_deviations(two, [_deviation("S-2 description: `post`")]) == {
        "assumed": 2,
        "corrected": 1,
    }

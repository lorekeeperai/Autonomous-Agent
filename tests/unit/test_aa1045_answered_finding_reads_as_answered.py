"""An entry point whose story states a guard for it reads as answered.

A description line starting `Guards:` names an entry point and what stops a caller acting on
another's record. A point open to the end user that changes state and has such a part is
`guarded (stated)`: it raises no open finding, the story's guarded points are listed in one
summary finding, the re-ask asks for the line, its event counts what is still open and what is
guarded, and the line survives the over-cap cut beside the `Callers:` line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from autonomous_agent.authoring import DESCRIPTION_MAX_CHARS
from autonomous_agent.nodes.design_checks import (
    CALLERS_LINE,
    ENTRY_POINT_GUARD_STATED,
    ENTRY_POINT_OPEN_TO_END_USER,
    ENTRY_POINT_WITHOUT_CALLER,
    GUARDS_LINE,
    KINDS,
    STATED_LINES,
    design_check_findings,
    design_checks_event,
    entry_point_findings,
    guarded_entry_points,
    split_callers,
    stated_caller,
    stated_guard,
)
from autonomous_agent.nodes.segments import (
    DESIGN_SEGMENTS,
    ENTRY_POINT_REASK,
    LONE_REQUEST_MAX_CHARS,
    author_in_segments,
    entry_point_reask_prompt,
)
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_aa867_a_lone_reask_is_small import _agent, _described
from tests.unit.test_aa1040_entry_point_asked_once import (
    API,
    FIRST,
    _as_story,
    _events,
    _open,
    _point,
    _script,
)
from tests.unit.test_task_gate import _ledger

READ = "GET /orders/{id}/attempt"
RULE = "the caller's user id must equal the order's"
GUARD = f"Guards: `{API}` - {RULE}, else `E_FORBIDDEN`"
SUMMARY = "entry points open to the end user state a guard - read each beside the code"


def _end_user(ident: str = "S1", description: str = FIRST, **changes: Any) -> Any:
    """A story with one `push` point the end user may call, in a text that names a status."""
    fields: dict[str, Any] = {
        "emits": [],
        "integration_points": [_point(caller="end user")],
        "description": description,
    }
    return _as_story(_open(ident, **(fields | changes)))


def _two(ident: str, description: str) -> Any:
    points = [_point(caller="end user"), _point(api=READ, caller="end user")]
    return _end_user(ident, description, integration_points=points)


# --- the reading ----------------------------------------------------------------------------------


def test_a_guards_line_marks_the_entry_point_it_names_guarded() -> None:
    assert GUARDS_LINE == "Guards:" and STATED_LINES == (CALLERS_LINE, GUARDS_LINE)
    assert [f.kind for f in entry_point_findings(_end_user())] == [ENTRY_POINT_OPEN_TO_END_USER]
    assert guarded_entry_points(_end_user()) == []

    for line in (GUARD, GUARD.replace("Guards:", "guards:"), f"  GUARDS: `{API}` - {RULE}"):
        guarded = _end_user(description=f"{FIRST}\n{line}")
        assert stated_guard(guarded, API).startswith(RULE)
        assert guarded_entry_points(guarded) == [API]
        assert entry_point_findings(guarded) == [], "not raised as open to the end user"

    assert guarded_entry_points(None) == [] and guarded_entry_points({"id": "S1"}) == []


def test_the_parts_of_a_guards_line_are_separated_and_each_names_its_entry_point() -> None:
    both = _two("S2", f"{FIRST}\nGuards: `{READ}` - {RULE}; `{API}` - only the order's owner")
    assert stated_guard(both, READ) == RULE
    assert stated_guard(both, API) == "only the order's owner"
    assert guarded_entry_points(both) == [API, READ]

    # One part of two: the other point stays open.
    half = _two("S2", f"{FIRST}\nGuards: `{READ}` - {RULE}")
    assert guarded_entry_points(half) == [READ]
    (open_one,) = entry_point_findings(half)
    assert open_one.kind == ENTRY_POINT_OPEN_TO_END_USER and f"`{API}`" in open_one.text

    # A longer path that only holds the entry point, a part without a guard, and the word
    # elsewhere in the text state nothing.
    for text in (
        f"{FIRST}\nGuards: `{READ}/lines` - {RULE}; `Other{API}` - {RULE}",
        f"{FIRST}\nGuards: `{API}`; `{READ}`",
        f"{FIRST} Guards: `{API}` - {RULE}; `{READ}` - {RULE}",
    ):
        assert guarded_entry_points(_two("S2", text)) == []
        assert len(entry_point_findings(_two("S2", text))) == 2


def test_callers_and_guards_are_read_by_one_parser() -> None:
    # A story with one entry point is answered by a part that spells none, on either line.
    lone = _end_user(description=f"{FIRST}\nGuards: {RULE}")
    assert stated_guard(lone, API) == RULE and stated_caller(lone, API) == ""
    assert _two("S2", f"{FIRST}\nGuards: {RULE}").description and not guarded_entry_points(
        _two("S2", f"{FIRST}\nGuards: {RULE}")
    )
    # A line states only what its own opening is about.
    mixed = _end_user(description=f"{FIRST}\nCallers: `{API}` - end user\n{GUARD}")
    assert stated_caller(mixed, API) == "end user"
    assert stated_guard(mixed, API).startswith(RULE)
    assert guarded_entry_points(mixed) == [API]
    # Both lines are split from the text, in their order.
    callers = f"Callers: `{API}` - end user"
    assert split_callers(f"{FIRST}\n{callers}\n{GUARD}") == (FIRST, f"{callers}\n{GUARD}")
    assert split_callers(f"{FIRST}\n{GUARD}") == (FIRST, GUARD)
    # The guard's own words name no state change.
    plain = _end_user(
        integration_points=[_point(api="OrderService.list", caller="end user")],
        description="Lists the orders.\nGuards: `OrderService.list` - any status, own orders",
    )
    assert entry_point_findings(plain) == [] and guarded_entry_points(plain) == []


# --- the findings ---------------------------------------------------------------------------------


def test_one_summary_finding_lists_the_guarded_points_of_a_story() -> None:
    assert ENTRY_POINT_GUARD_STATED == "entry_point_guard_stated"
    assert ENTRY_POINT_GUARD_STATED not in KINDS
    both = _two("S-2", f"{FIRST}\nGuards: `{READ}` - {RULE}; `{API}` - {RULE}")
    one = _end_user("S-3", f"{FIRST}\n{GUARD}")
    half = _two("S-4", f"{FIRST}\nGuards: `{READ}` - {RULE}")
    design = design_gate_fixtures.design(both, one, half, _end_user("S-5"))
    found = design_check_findings(design)
    assert [(f.kind, f.text.split(":")[0]) for f in found] == [
        (ENTRY_POINT_GUARD_STATED, "S-2"),
        (ENTRY_POINT_GUARD_STATED, "S-3"),
        (ENTRY_POINT_OPEN_TO_END_USER, "S-4"),
        (ENTRY_POINT_GUARD_STATED, "S-4"),
        (ENTRY_POINT_OPEN_TO_END_USER, "S-5"),
    ]
    assert found[0].text.startswith(f"S-2: 2 {SUMMARY}")
    assert f"`{API}`" in found[0].text and f"`{READ}`" in found[0].text
    assert found[1].text.startswith(
        "S-3: 1 entry point open to the end user states a guard - read each beside the code"
    )
    assert f"`{READ}`" in found[3].text and f"`{API}`" not in found[3].text

    counts = design_checks_event(found)["counts"]
    assert counts[ENTRY_POINT_GUARD_STATED] == 3 and counts[ENTRY_POINT_OPEN_TO_END_USER] == 2
    assert ENTRY_POINT_GUARD_STATED not in design_checks_event([])["counts"]


def test_a_stated_guard_and_a_stated_other_caller_is_simply_answered() -> None:
    answered = _end_user(description=f"{FIRST}\nCallers: `{API}` - billing-service\n{GUARD}")
    assert entry_point_findings(answered) == [] and guarded_entry_points(answered) == []
    assert design_check_findings(design_gate_fixtures.design(answered)) == []
    # A guard does not answer a missing caller.
    unnamed = _as_story(_open(emits=[], description=f"{FIRST}\n{GUARD}"))
    assert [f.kind for f in entry_point_findings(unnamed)] == [ENTRY_POINT_WITHOUT_CALLER]
    assert guarded_entry_points(unnamed) == []


# --- the ask --------------------------------------------------------------------------------------


def test_the_request_asks_for_the_guards_line_in_those_words() -> None:
    findings = entry_point_findings(_end_user())
    prompt = entry_point_reask_prompt("S1", "Settle an order", FIRST, findings, [API])
    head = prompt.split("## The description as you wrote it")[0]
    assert "starting `Callers:`" in head and "starting `Guards:`" in head
    assert "Guards: `<entry point>` - <what stops a caller acting on another's record>" in head
    assert "narrow the caller on the `Callers:` line" in head
    assert len(ENTRY_POINT_REASK) < LONE_REQUEST_MAX_CHARS // 2, "a lone request stays small"


async def test_the_event_counts_what_is_still_open_and_what_is_guarded(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    asked = _open("S1", emits=[], integration_points=[_point(caller="end user")])
    model = _script(("DescriptionRewrite", {"description": f"{FIRST}\n{GUARD}"}), stories=[asked])
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    assert design.stories[0].description == f"{FIRST}\n{GUARD}"
    (event,) = _events(led)
    assert event["kinds"] == [ENTRY_POINT_OPEN_TO_END_USER]
    assert (event["before"], event["after"], event["guarded"]) == (1, 0, 1)

    # A story that states its guard from the start is not asked.
    again, settings = _ledger(tmp_path / "again")
    stated = _script(stories=[asked | {"description": f"{FIRST}\n{GUARD}"}])
    await author_in_segments(
        _agent(stated, again), DESIGN_SEGMENTS, "brief", size=1, ledger=again, settings=settings
    )
    assert len(stated.calls) == 2 and _events(again) == []


async def test_an_answer_without_a_guard_stays_open_and_counts_none_guarded(
    tmp_path: Path,
) -> None:
    led, settings = _ledger(tmp_path)
    asked = _open("S1", emits=[], integration_points=[_point(caller="end user")])
    model = _script(("DescriptionRewrite", {"description": FIRST}), stories=[asked])
    await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    (event,) = _events(led)
    assert (event["before"], event["after"], event["guarded"]) == (1, 1, 0)


async def test_an_answer_over_the_cap_keeps_its_callers_and_guards_lines(tmp_path: Path) -> None:
    led, settings = _ledger(tmp_path)
    # The entry point names the state change itself, so the cut text does not decide it.
    change = "POST /orders/{id}/status"
    lines = f"Callers: `{change}` - end user\nGuards: `{change}` - {RULE}"
    longer = f"{_described(DESCRIPTION_MAX_CHARS + 90)}\n{lines}"
    model = _script(
        ("DescriptionRewrite", {"description": longer}),
        ("DescriptionRewrite", {"description": longer}),
        stories=[_open("S1", emits=[], integration_points=[_point(api=change, caller="end user")])],
    )
    design = await author_in_segments(
        _agent(model, led), DESIGN_SEGMENTS, "brief", size=1, ledger=led, settings=settings
    )
    written = design.stories[0].description
    assert len(written) <= DESCRIPTION_MAX_CHARS and written.endswith(lines)
    (event,) = _events(led)
    assert event["cut"] is True
    assert (event["before"], event["after"], event["guarded"]) == (1, 0, 1)

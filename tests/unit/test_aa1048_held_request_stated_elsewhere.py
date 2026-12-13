"""A wait held inside a request whose duration is stated elsewhere.

A sentence that says a request waits "to the limit" takes its duration from what the same text
gives for that limit: a sentence naming the limit with a duration, or a setting whose key names
the limit and a unit. A duration written in words counts. The design's own text is read the same
way and yields one finding for the design when no story yields one.
"""

from __future__ import annotations

from typing import Any

import pytest

from autonomous_agent.nodes.design_checks import (
    HELD_REQUEST,
    design_check_findings,
    held_request,
    held_request_in_design,
)
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_aa1040_entry_point_asked_once import FIRST
from tests.unit.test_aa1045_answered_finding_reads_as_answered import _end_user


def _waiting(description: str, ident: str = "S1") -> Any:
    return _end_user(ident, description, measurable_done="the test passes")


BY_SETTING = (
    "- `service/LedgerClient`: ledger call on a background executor, waits to the limit.\n"
    "- `orders.ledger.limit-seconds=60`, `orders.ledger.late-window-seconds=240`."
)


def test_a_wait_to_the_limit_takes_the_limit_from_a_setting() -> None:
    (finding,) = held_request(_waiting(f"{FIRST}\n{BY_SETTING}"), 30)
    assert finding.kind == HELD_REQUEST
    assert "S1: a request is held for up to 60 s - " in finding.text


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("The request thread waits up to the limit.\nThe limit is 90 seconds.", "90"),
        (
            "The handler blocks until the timeout before the response.\n`ledgerTimeoutMs: 45000`",
            "45",
        ),
        ("The call waits to the deadline.\n`ledger.deadline_minutes = 2`", "120"),
        ("The route waits up to the limit.\nThe limit is sixty seconds, the last included.", "60"),
        ("The handler waits up to forty-five seconds for the answer to the request.", "45"),
        ("The handler waits up to two minutes before the response is sent.", "120"),
    ],
)
def test_the_limit_is_read_where_the_text_states_it(text: str, seconds: str) -> None:
    (finding,) = held_request(_waiting(text), 30)
    assert f"held for up to {seconds} s - " in finding.text


@pytest.mark.parametrize(
    "text",
    [
        "The limit is 120 seconds. The handler waits for the response.",
        "The request thread waits up to the limit.",
        "The request thread waits up to the limit.\n`orders.ledger.late-window-seconds=240`",
        "The request thread waits up to the limit.\nThe limit is 20 seconds.",
        "The request thread waits up to the limit.\n`orders.ledger.limit-seconds=20`",
        "The answer is awaited off the request thread up to the limit.\nThe limit is 90 seconds.",
        "The request thread waits up to the limit.\n`orders.page.limit=500`",
        "The handler waits for sixty orders before the response is sent.",
    ],
)
def test_no_limit_stated_or_a_short_one_raises_nothing(text: str) -> None:
    assert held_request(_waiting(text), 30) == []


DECISION = (
    "- **Held request, background call.** The ledger call runs on an executor; the request "
    "thread waits up to the limit.\n"
    "The traveller is answered within the limit of sixty seconds."
)


def test_the_design_text_yields_one_finding_when_no_story_does() -> None:
    quiet = _waiting(FIRST)
    design = design_gate_fixtures.design(quiet).model_copy(update={"markdown": DECISION})
    (finding,) = held_request_in_design(design, 30)
    assert finding.kind == HELD_REQUEST
    assert finding.text.startswith("design: a request is held for up to 60 s - ")
    kinds = [f.kind for f in design_check_findings(design, (), 30)]
    assert kinds.count(HELD_REQUEST) == 1


def test_a_story_finding_is_not_repeated_for_the_design() -> None:
    story = _waiting(f"{FIRST}\n{BY_SETTING}")
    design = design_gate_fixtures.design(story).model_copy(update={"markdown": DECISION})
    found = [f for f in design_check_findings(design, (), 30) if f.kind == HELD_REQUEST]
    assert [f.text.split(":")[0] for f in found] == ["S1"]


def test_the_design_check_is_off_at_zero_and_never_raises() -> None:
    design = design_gate_fixtures.design(_waiting(FIRST)).model_copy(update={"markdown": DECISION})
    assert held_request_in_design(design, 0) == []
    assert held_request_in_design(object(), 30) == []  # type: ignore[arg-type]

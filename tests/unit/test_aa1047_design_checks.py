"""Three design checks: a guard continued after a semicolon, a wait held inside a request, and
the producer of an outcome that depends on time.

A `Guards:` part that names no entry point and follows a named one continues that part when it
states no check, so the point stays open. A story whose text waits inside a request for longer
than `held_request_seconds` raises `held_request`, left standing by the design gate. An outcome
that arrives late or not at all has a producer like any other outcome.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from autonomous_agent import config, project_config
from autonomous_agent.config import Settings
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.ledger import read_trace
from autonomous_agent.nodes import design_checks
from autonomous_agent.nodes.design_checks import (
    ENTRY_POINT_OPEN_TO_END_USER,
    HELD_REQUEST,
    HELD_REQUEST_OFF_WORDS,
    HELD_REQUEST_REQUEST_WORDS,
    HELD_REQUEST_WAIT_WORDS,
    KINDS,
    design_check_findings,
    design_checks_event,
    entry_point_findings,
    guarded_entry_points,
    held_request,
    held_request_seconds,
    open_producers,
    stated_caller,
    stated_guard,
)
from autonomous_agent.nodes.design_gate import DESIGN_KEY, build_design_gate
from autonomous_agent.nodes.terminal import HALT_REASON_KEY
from autonomous_agent.roles.factory import load_prompt
from autonomous_agent.standing import standing_findings
from tests.unit import test_design_gate as design_gate_fixtures
from tests.unit.test_aa1039_every_outcome_has_a_producer import ORDERS, _briefs, _story, sk
from tests.unit.test_aa1040_entry_point_asked_once import API, FIRST
from tests.unit.test_aa1045_answered_finding_reads_as_answered import READ, RULE, _end_user, _two

#: The sizes of the Business prompt and its steering file before the timing sentence, in characters.
BUSINESS_PROMPT_CHARS = 10_532
BUSINESS_STEERING_CHARS = 2_266

HEDGED = f"{FIRST}\nGuards: `{API}` - access rule only; ownership check undefined"


# --- a guard continued after a semicolon ------------------------------------------------------------


def test_a_hedged_continuation_leaves_its_entry_point_open_among_several() -> None:
    story = _two("S-2", HEDGED)
    assert stated_guard(story, API) == ""
    assert guarded_entry_points(story) == []
    opened = entry_point_findings(story)
    assert [f.kind for f in opened] == [ENTRY_POINT_OPEN_TO_END_USER] * 2
    assert f"`{API}`" in opened[0].text and f"`{READ}`" in opened[1].text


def test_a_hedged_continuation_leaves_a_lone_entry_point_open() -> None:
    story = _end_user(description=HEDGED)
    assert stated_guard(story, API) == ""
    assert [f.kind for f in entry_point_findings(story)] == [ENTRY_POINT_OPEN_TO_END_USER]


@pytest.mark.parametrize(
    "tail",
    ["error code undecided", "else `E_FORBIDDEN`", "checked before the write", ""],
)
def test_a_continuation_that_states_no_hedge_changes_nothing(tail: str) -> None:
    story = _two("S-2", f"{FIRST}\nGuards: `{API}` - {RULE}; {tail}")
    assert stated_guard(story, API) == RULE
    assert guarded_entry_points(story) == [API]


def test_a_continuation_belongs_to_the_named_part_before_it_only() -> None:
    text = f"{FIRST}\nGuards: `{API}` - {RULE}; `{READ}` - only the order's owner; check undefined"
    story = _two("S-2", text)
    assert guarded_entry_points(story) == [API]
    assert stated_guard(story, READ) == ""
    # A hedge before any named part, or on another line, continues nothing.
    for line in (
        f"Guards: not settled; `{API}` - {RULE}",
        f"Guards: `{API}` - {RULE}\nGuards: undefined",
        f"Guards: `{API}` - {RULE}; `Other.read` - undefined",
    ):
        assert guarded_entry_points(_two("S-2", f"{FIRST}\n{line}")) == [API], line


def test_the_callers_line_is_read_as_before() -> None:
    story = _two("S-2", f"{FIRST}\nCallers: `{API}` - billing-service; unknown")
    assert stated_caller(story, API) == "billing-service"


# --- a wait held inside a request -------------------------------------------------------------------


def _waiting(description: str = FIRST, done: str = "the test passes", ident: str = "S1") -> Any:
    return _end_user(ident, description, measurable_done=done)


HELD = "The handler waits up to 120 seconds for the bank's answer before the response is sent."


def test_a_wait_inside_a_request_over_the_limit_is_a_finding() -> None:
    (finding,) = held_request(_waiting(f"{FIRST} {HELD}"), 30)
    assert finding.kind == HELD_REQUEST == "held_request"
    assert finding.text == (
        "S1: a request is held for up to 120 s - say how its callers and the gateway allow a "
        "request that long, or answer at once and let the caller poll"
    )


@pytest.mark.parametrize(
    ("sentence", "seconds"),
    [
        ("The request is held for 45 s until the ledger answers.", "45"),
        ("The call blocks for up to 2 minutes.", "120"),
        ("A synchronous route with a timeout of 90000 ms.", "90"),
        ("The endpoint answers within 1.5 minutes.", "90"),
        ("THE RESPONSE IS AWAITED FOR 31 SECONDS.", "31"),
        ("The handler waits 40 s, then 75 s, for the response.", "75"),
    ],
)
def test_the_duration_is_read_with_its_unit(sentence: str, seconds: str) -> None:
    (finding,) = held_request(_waiting(sentence), 30)
    assert f"held for up to {seconds} s - " in finding.text


def test_the_measurable_done_is_read_too_and_a_story_is_raised_once() -> None:
    (finding,) = held_request(_waiting(done=HELD), 30)
    assert "up to 120 s" in finding.text
    both = _waiting("The call blocks for 60 seconds.", HELD)
    assert len(held_request(both, 30)) == 1


@pytest.mark.parametrize(
    "sentence",
    [
        "The handler waits up to 30 seconds for the answer before the response is sent.",
        "The response arrives within 200 ms.",
        "The handler waits for the bank's answer before the response is sent.",
        "The job runs for 120 seconds every night.",
        "The order waits 120 seconds in the queue.",
        "The limit is 120 seconds. The handler waits for the response.",
        "The unrequested recall is withheld 120 seconds.",
        "The answer is awaited off the request thread for up to 120 seconds; the route returns.",
        "An asynchronous worker waits 120 seconds for the response.",
        "The result is polled by the caller: the request never waits the 120 seconds.",
        "The call waits on port 8080 for the response.",
    ],
)
def test_what_is_not_a_long_wait_inside_a_request_is_not_raised(sentence: str) -> None:
    assert held_request(_waiting(sentence), 30) == []


def test_the_limit_is_a_parameter_and_zero_turns_the_check_off() -> None:
    story = _waiting(HELD)
    assert held_request(story, 119) and not held_request(story, 120)
    assert held_request(story, 0) == []
    assert held_request(object(), 30) == []  # type: ignore[arg-type]
    design = design_gate_fixtures.design(story)
    assert HELD_REQUEST in [f.kind for f in design_check_findings(design, (), 30)]
    assert HELD_REQUEST not in [f.kind for f in design_check_findings(design, (), 0)]
    assert HELD_REQUEST not in [f.kind for f in design_check_findings(design, (), 300)]


def test_the_word_lists_are_constants_matched_as_whole_words() -> None:
    assert {"wait", "waits", "awaited", "held", "blocks", "blocking", "synchronous"} <= set(
        HELD_REQUEST_WAIT_WORDS
    )
    assert {"timeout", "within"} <= set(HELD_REQUEST_WAIT_WORDS)
    assert {"request", "call", "response", "route", "endpoint", "handler"} <= set(
        HELD_REQUEST_REQUEST_WORDS
    )
    assert {"asynchronous", "polled", "off the request thread"} <= set(HELD_REQUEST_OFF_WORDS)


def test_the_kind_is_counted_only_when_found() -> None:
    assert HELD_REQUEST not in KINDS
    design = design_gate_fixtures.design(_waiting(HELD))
    assert design_checks_event(design_check_findings(design, (), 30))["counts"][HELD_REQUEST] == 1
    assert HELD_REQUEST not in design_checks_event([])["counts"]


def _env(tmp_path: Path, body: str) -> dict[str, str]:
    """An environment whose project file holds `body`."""
    cfg = tmp_path / "operator.toml"
    cfg.write_text(body + "\n", encoding="utf-8")
    return {"LOREKEEPER_PYTHON": "/tmp/py", "AA_CONFIG": str(cfg)}


def test_the_setting_defaults_to_thirty_and_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert project_config.default("held_request_seconds") == 30
    assert config.DEFAULT_HELD_REQUEST_SECONDS == 30
    assert config.HELD_REQUEST_SECONDS_ENV == "AA_HELD_REQUEST_SECONDS"
    assert Settings.from_env(_env(tmp_path, "")).held_request_seconds == 30
    filed = _env(tmp_path, "held_request_seconds = 0")
    assert Settings.from_env(filed).held_request_seconds == 0
    named = filed | {config.HELD_REQUEST_SECONDS_ENV: "200"}
    assert Settings.from_env(named).held_request_seconds == 200
    with pytest.raises(ValueError, match=config.HELD_REQUEST_SECONDS_ENV):
        Settings.from_env(filed | {config.HELD_REQUEST_SECONDS_ENV: "-1"})
    for name, value in named.items():
        monkeypatch.setenv(name, value)
    # Without a value handed in, the check reads the process's setting and never raises.
    assert held_request_seconds() == 200
    design = design_gate_fixtures.design(_waiting(HELD))
    assert HELD_REQUEST not in [f.kind for f in design_check_findings(design)]
    monkeypatch.setenv(config.HELD_REQUEST_SECONDS_ENV, "not a number")
    assert held_request_seconds() == 30


@pytest.mark.parametrize(("limit", "raised"), [(30, 1), (0, 0)])
async def test_the_gate_leaves_the_finding_standing_and_refuses_nothing(
    tmp_path: Path, limit: int, raised: int
) -> None:
    led = design_gate_fixtures._ledger(tmp_path)
    story = _story(description=f"Adds a read of the order list. {HELD}")
    settings = Settings.from_env(_env(tmp_path, f"held_request_seconds = {limit}"))

    gate = build_design_gate(led, settings=settings)
    await gate.invoke_async(design_gate_fixtures.design(story).model_dump_json(), led)

    assert HALT_REASON_KEY not in led and DESIGN_KEY in led
    standing = [f for f in standing_findings(led) if f["kind"] == HELD_REQUEST]
    assert len(standing) == raised
    events = [e for e in read_trace(led) if e.get("phase") == design_checks.PHASE]
    assert events[-1]["counts"].get(HELD_REQUEST, 0) == raised
    if raised:
        assert standing[0]["node"] == "design_gate"
        assert standing[0]["text"].startswith("S-1: a request is held for up to 120 s - ")


# --- the producer of an outcome that depends on time ------------------------------------------------


LATE = {"outcome": "the bank answers after the limit", "system": "bank-stub", "today": False}
SILENT = {"outcome": "the bank does not answer in time", "system": "bank-stub", "today": False}


def test_a_timing_outcome_whose_system_no_story_writes_is_asked_about_once() -> None:
    asked = open_producers([sk("S-1", ORDERS)], _briefs(LATE, LATE, SILENT))
    assert asked == [
        {"requirement": "R1", "outcome": LATE["outcome"], "system": "bank-stub"},
        {"requirement": "R1", "outcome": SILENT["outcome"], "system": "bank-stub"},
    ]
    assert open_producers([sk("S-1", ORDERS, "bank-stub/src/")], _briefs(LATE, SILENT)) == []


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_business_prompt_names_a_timing_outcome_as_an_outcome_with_a_producer() -> None:
    prompt = _flat(load_prompt("business"))
    assert "An outcome that depends on time" in prompt
    assert "an answer after a limit, no answer in time" in prompt
    assert "the system that must be able to make the answer late or absent" in prompt
    assert "`today` or not" in prompt
    steering = _flat(steering_text("business"))
    assert "late or absent" in steering and "producer like any other" in steering


def test_neither_file_grew() -> None:
    assert len(load_prompt("business")) <= BUSINESS_PROMPT_CHARS
    assert len(steering_text("business")) <= BUSINESS_STEERING_CHARS

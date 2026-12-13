"""The Architect's prompt asks for a boundary contract.

A story's description states what crosses its boundary and names existing code only as far as it
was read; everything else the story relies on is listed as assumed and asked as a question. The
prompt, its research section and the design steering file say so without growing.
"""

from __future__ import annotations

import re

from autonomous_agent.contracts import IntegrationPoint, UserStory
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt

#: The sizes the three files had before the rules below were written, in characters.
DESIGN_PROMPT_CHARS = 19_270
DESIGN_STEERING_CHARS = 2_065
RESEARCH_SECTION_CHARS = 1_390
RESEARCH_SECTION_GROWTH = 600


def _collapsed(text: str) -> str:
    return " ".join(text.split())


def _prompt() -> str:
    return _collapsed(load_prompt("architect_design"))


def _research() -> str:
    return _collapsed(factory._architect_research_section())


def _steering() -> str:
    return _collapsed(steering_text("architect_design"))


def test_a_description_states_the_boundary_contract() -> None:
    prompt = _prompt()
    assert "boundary contract" in prompt
    for part in ("routes", "message shapes", "state names", "limits"):
        assert part in prompt, part
    assert (
        "no list of the classes, methods, annotations, fields or persistence calls of code you "
        "did not read in this run" in prompt
    )
    assert "boundary contract" in _steering()


def test_an_existing_identifier_is_read_or_assumed() -> None:
    prompt = _prompt()
    assert "An existing identifier is read or assumed." in prompt
    assert "only when you read its body in this run" in prompt
    assert "every other existing identifier the story relies on in `assumed`" in prompt
    assert "what the Developer must confirm about it as a question" in prompt
    assert "`Open questions:`" in prompt
    assert "assumed" in UserStory.model_fields
    steering = _steering()
    assert "`assumed`" in steering and "question" in steering


def test_no_build_or_test_command_is_written() -> None:
    prompt = _prompt()
    assert "Write no build or test command." in prompt
    assert "`measurable_done` is behaviour" in prompt
    assert f"`{SHARED_PATHS.build_recipe}`" in prompt
    assert "mvn" not in prompt and "npm " not in prompt
    assert "never a build or test command" in _steering()


def test_a_test_plan_has_at_most_six_behaviours_each_naming_its_criterion() -> None:
    prompt = _prompt()
    assert "at most six behaviours" in prompt
    assert "names the acceptance criterion it proves" in prompt
    assert "repeats no row of a contract table" in prompt
    steering = _steering()
    assert "at most six behaviours" in steering and "naming its criterion" in steering


def test_a_module_is_split_only_into_stories_that_run_at_the_same_time() -> None:
    prompt = _prompt()
    assert (
        "Split one module into several stories only when they can be built at the same time"
        in prompt
    )
    assert "a dependency chain inside one module is one story" in prompt


def test_an_unreproduced_preflight_failure_is_recorded_as_observed() -> None:
    prompt = _prompt()
    assert "A preflight failure you did not reproduce is recorded as observed" in prompt
    assert "never given a cause" in prompt


def test_every_new_route_or_entry_point_fills_caller() -> None:
    prompt = _prompt()
    assert "Every new route or entry point fills `caller`" in prompt
    for who in ("a service name", "`end user`", "`operator`", "`test only`"):
        assert who in prompt, who
    assert "caller" in IntegrationPoint.model_fields


def test_a_multi_write_story_carries_a_failure_between_the_writes() -> None:
    prompt = _prompt()
    assert (
        "A story that writes to more than one store or service carries one behaviour for a "
        "failure between the writes" in prompt
    )


def test_research_starts_from_the_business_digests() -> None:
    research = _research()
    page = f"`{SHARED_PATHS.business_research}`"
    assert page in research
    assert "only for a question that page leaves open" in research
    assert "never two for one file" in research
    # The page is named where the Architect reads its hand-off note, too.
    assert page in _prompt()
    # A tool that exists only behind a setting is described by the code that hands it over.
    assert "source_read" not in research and "source_read" not in _prompt()


def test_nothing_narrows_what_a_design_reaches() -> None:
    prompt = _prompt()
    research = _research()
    # The reach rules stand as they were.
    for kept in (
        "Every service and file the trace reaches is in scope",
        "the trace is a floor",
        "a consumer the graph did not show is as much in scope as one it did",
        "Every requirement id you were given must be covered by at least one story.",
        "`upstream` and `downstream` both",
    ):
        assert kept in prompt, kept
    assert "every space in scope" in research
    assert "what the page does not cover is open" in research
    # The contract rule is about what a description says, and says so.
    assert "limits what a `description` says, never which services a design reaches" in prompt
    for text in (prompt, research, _steering()):
        assert not re.search(r"\b(fewer|skip|ignore) (services|surfaces|repositories)\b", text)


def test_the_files_did_not_grow() -> None:
    assert len(load_prompt("architect_design")) <= DESIGN_PROMPT_CHARS
    assert len(steering_text("architect_design")) <= DESIGN_STEERING_CHARS
    grown = len(factory._architect_research_section()) - RESEARCH_SECTION_CHARS
    assert grown <= RESEARCH_SECTION_GROWTH

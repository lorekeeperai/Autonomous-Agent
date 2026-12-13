"""The role prompts say what the outcome, budget and citation checks measure, so each question
the pipeline asks afterwards is the exception: the Business Agent names each outcome's producer,
the Architect accounts for every outcome and is told the description budget in its first
authoring request, research does not repeat the Business page, and a task cites the criterion
its test proves. No file grew."""

from __future__ import annotations

from pathlib import Path

from autonomous_agent.contracts import IntegrationPoint, OutcomeProducer, Requirement
from autonomous_agent.grounding.guidance import steering_text
from autonomous_agent.nodes.design_checks import CALLERS_LINE
from autonomous_agent.nodes.segments import (
    DESCRIPTION_BUDGET_CHARS,
    DESIGN_SEGMENT_RULE,
    PLAN_SEGMENT_RULE,
    segment_prompt,
)
from autonomous_agent.nodes.shared_pages import SHARED_PATHS
from autonomous_agent.nodes.terminal import CITED_AS_A_WHOLE
from autonomous_agent.roles import factory
from autonomous_agent.roles.factory import load_prompt
from tests.unit.test_segments import design_sketch, plan_sketch, skeleton, task_skeleton

PROMPTS = Path(factory.__file__).resolve().parents[1] / "grounding" / "prompts"

#: The size of each file, in characters, before this change.
BUSINESS_PROMPT_CHARS = 10_575
DESIGN_PROMPT_CHARS = 19_255
DEVELOPER_PROMPT_CHARS = 12_014
STEERING_CHARS = {"business": 2_281, "architect_design": 2_063, "developer": 1_832}
RESEARCH_SECTION_CHARS = 1_739
RESEARCH_SECTION_GROWTH = 150


def _flat(text: str) -> str:
    return " ".join(text.split())


def _business() -> str:
    return _flat(load_prompt("business"))


def _design() -> str:
    return _flat(load_prompt("architect_design"))


def _developer() -> str:
    return _flat(load_prompt("developer"))


def _research() -> str:
    return _flat(factory._architect_research_section())


def test_the_business_agent_names_each_outcomes_producer() -> None:
    prompt = _business()
    assert "| `producers` |" in prompt
    assert "For each outcome the ask states, fill `producers`" in prompt
    assert "the system that must produce it" in prompt
    assert "`today`" in prompt
    assert {"outcome", "system", "today"} == set(OutcomeProducer.model_fields)
    assert "producers" in Requirement.model_fields
    assert "names its producer" in _flat(steering_text("business"))


def test_an_outcome_todays_system_cannot_produce_is_part_of_the_ask() -> None:
    prompt = _business()
    assert (
        "An outcome today's system cannot produce is a requirement on that system: part of the "
        "ask, never an `Assumed:` criterion and never left to a design decision." in prompt
    )
    assert "never `Assumed:`" in _flat(steering_text("business"))


def test_the_architect_accounts_for_every_outcome_before_the_details() -> None:
    prompt = _design()
    assert "Before the story details, account for every outcome of the requirements" in prompt
    assert "`Producers:`" in prompt
    assert "producible in the running system, not only in a test double" in prompt
    assert "running system" in _flat(steering_text("architect_design"))


def test_an_outcome_no_story_produces_is_added_or_reasoned() -> None:
    prompt = _design()
    assert (
        "An outcome no story produces is added to a story, or the Overview states why the ask "
        "does not need it." in prompt
    )


def test_a_blast_radius_summary_is_at_most_three_sentences() -> None:
    prompt = _design()
    assert "`summary`, at most three sentences" in prompt
    # Every dismissal is still written: the bound is on sentences, not on names.
    assert "dismissed by name in `blast_radius.summary` with a reason" in prompt


def test_a_file_the_business_page_names_is_not_researched_again() -> None:
    research = _research()
    assert f"Start from `{SHARED_PATHS.business_research}`" in research
    assert "a file the page already names is not researched again" in research
    assert "Dispatch a researcher only for a question that page leaves open" in research
    assert "what the page does not cover is open" in research


def test_the_first_authoring_request_states_the_budget_and_the_contract_only_rule() -> None:
    design = segment_prompt(design_sketch("S1", "S2"), [skeleton("S1")], [], number=1, of=2)
    assert DESIGN_SEGMENT_RULE in design
    assert DESCRIPTION_BUDGET_CHARS == 1_200
    assert f"the budget is {DESCRIPTION_BUDGET_CHARS:,} characters" in DESIGN_SEGMENT_RULE
    assert "the boundary contract only" in DESIGN_SEGMENT_RULE
    assert "asked for again" in DESIGN_SEGMENT_RULE
    plan = segment_prompt(
        plan_sketch(task_skeleton("1", "S-1")), [task_skeleton("1", "S-1")], [], number=1, of=1
    )
    assert "the budget is" not in plan and PLAN_SEGMENT_RULE in plan


def test_a_new_entry_point_names_its_caller_so_the_question_is_the_exception() -> None:
    prompt = _design()
    assert "Every new route or entry point fills `caller`" in prompt
    assert f"`{CALLERS_LINE}`" in prompt or "asked about once" in prompt
    assert "asked about once" in prompt
    assert "caller" in IntegrationPoint.model_fields


def test_a_task_cites_the_criterion_its_test_proves() -> None:
    prompt = _developer()
    assert "Cite the criterion a task's test proves (`R3.2`), not only its requirement" in prompt
    assert f"`{CITED_AS_A_WHOLE}`" in prompt
    steering = _flat(steering_text("developer"))
    assert "the criterion its test proves" in steering


def test_nothing_tells_a_role_to_reach_less() -> None:
    assert "never which services a design reaches" in _design()
    assert "Every service and file the trace reaches is in scope" in _design()
    assert "Every service and file the trace reaches is in scope" in _developer()
    assert "The feature not existing there yet is never a reason to exclude it" in _business()
    assert "List every actor, surface and channel the ask names" in _business()
    assert "what the page does not cover is open" in _research()


def test_no_file_grew() -> None:
    assert len(load_prompt("business")) <= BUSINESS_PROMPT_CHARS
    assert len(load_prompt("architect_design")) <= DESIGN_PROMPT_CHARS
    assert len(load_prompt("developer")) <= DEVELOPER_PROMPT_CHARS
    for role, before in STEERING_CHARS.items():
        assert len(steering_text(role)) <= before, role
    grown = len(factory._architect_research_section()) - RESEARCH_SECTION_CHARS
    assert grown <= RESEARCH_SECTION_GROWTH
    assert (PROMPTS / "architect_research_section.md").is_file()
